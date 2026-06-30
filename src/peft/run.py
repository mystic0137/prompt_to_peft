"""Model-specific PEFT pipeline with statistical gating.

Flow (default Llama): select target class -> build targeted SFT data -> QLoRA train
into a STAGING dir -> evaluate pre/post on the cached harness with a McNemar test ->
**promote the adapter to models/finetuned/ only if the improvement is statistically
validated**, otherwise leave it in staging marked REJECTED.

    python -m src.peft.run --model llama            # full flow (trains)
    python -m src.peft.run --model llama --no-train  # re-validate an existing staged adapter

Rationale: the cross-model analysis found failures are model-specific (not a shared
prior), so PEFT is applied per-model against that model's own dominant confusion route.
"""
import argparse
import json
import os
import shutil

from src.config import FINETUNED_DIR, PRIMARY_DATASET_VERSION
from src.eval import stats
from src.eval.analysis import compute_metrics, config_frame
from src.eval.data import load_primary
from src.eval.models import ModelSpec, get_spec, register_spec
from src.eval.runner import run_experiments
from src.peft.build_dataset import build
from src.peft.target import select_target_class, top_confusion_partner

PROMPT = "zeroshot_v3"
ALPHA = 0.05


def _staging_dir(model_key, tag):
    return os.path.join(FINETUNED_DIR, "_staging", f"{model_key}-lora-{tag}")


def _final_dir(model_key, tag):
    return os.path.join(FINETUNED_DIR, f"{model_key}-lora-{tag}")


def validate(model_key, adapter_path, target_class, dataset_version=PRIMARY_DATASET_VERSION,
             limit=None, alpha=ALPHA):
    """Run the adapter on the harness and compare to the cached base model.

    Promotion gate: global McNemar shows a *significant* improvement (post corrects
    more than it breaks, p < alpha) AND macro-F1 does not drop.
    """
    base = get_spec(model_key)
    ft_key = f"{model_key}-ft-{target_class.replace(' ', '_')}"
    register_spec(ModelSpec(
        key=ft_key, path=base.path, batch_size=base.batch_size,
        supports_system_role=base.supports_system_role, adapter_path=adapter_path,
    ))

    df = load_primary(limit=limit)
    run_experiments([ft_key], [PROMPT], df, dataset_version)  # cache-first

    pre = config_frame(model_key, PROMPT, dataset_version)
    post = config_frame(ft_key, PROMPT, dataset_version)
    pre_m, post_m = compute_metrics(pre), compute_metrics(post)

    g = stats.mcnemar_global(pre, post)        # b=pre-correct&post-wrong, c=pre-wrong&post-correct
    improving = g["c"] > g["b"]
    significant = g["p_value"] < alpha
    macro_ok = post_m["macro_f1"] >= pre_m["macro_f1"]
    promote = bool(improving and significant and macro_ok)

    per_class = {
        cls: {"recall_pre": pre_m["per_class"][cls]["recall"],
              "recall_post": post_m["per_class"][cls]["recall"]}
        for cls in pre_m["per_class"]
    }
    return {
        "model": model_key, "target_class": target_class, "prompt": PROMPT,
        "n": int(min(pre_m["n"], post_m["n"])),
        "accuracy_pre": round(pre_m["accuracy"], 4), "accuracy_post": round(post_m["accuracy"], 4),
        "macro_f1_pre": round(pre_m["macro_f1"], 4), "macro_f1_post": round(post_m["macro_f1"], 4),
        "mcnemar_b": g["b"], "mcnemar_c": g["c"], "mcnemar_p": g["p_value"], "mcnemar_method": g["method"],
        "improving": improving, "significant": significant, "macro_f1_not_worse": macro_ok,
        "promote": promote, "alpha": alpha, "per_class": per_class,
    }


def run_peft_pipeline(model_key="llama", strategy="fallback", tag="fallback", epochs=1,
                      limit=None, do_train=True, oversample=3):
    # 1. target + contrast class (data-driven from the cache)
    target, rationale = select_target_class(model_key, strategy)
    partner = top_confusion_partner(model_key, target)
    print(f"[peft] target={target!r} contrast_partner={partner!r} ({rationale.get('strategy')})")

    staging = _staging_dir(model_key, tag)

    if do_train:
        # 2. targeted SFT dataset
        build(target_class=target, confusion_partner=partner, oversample=oversample, limit=limit)
        # 3. train -> staging (NOT the final dir; promotion is gated on validation)
        from src.peft.train_qlora import train
        os.makedirs(os.path.dirname(staging), exist_ok=True)
        train(model_key=model_key, target_tag=tag, epochs=epochs, out_dir=staging)
    elif not os.path.exists(staging):
        raise FileNotFoundError(f"--no-train but no staged adapter at {staging}")

    # 4. statistical validation
    verdict = validate(model_key, staging, target, limit=limit)
    print("\n[peft] validation:")
    print(f"  accuracy {verdict['accuracy_pre']} -> {verdict['accuracy_post']} | "
          f"macro_f1 {verdict['macro_f1_pre']} -> {verdict['macro_f1_post']}")
    print(f"  McNemar b={verdict['mcnemar_b']} c={verdict['mcnemar_c']} "
          f"p={verdict['mcnemar_p']:.4g} ({verdict['mcnemar_method']}) "
          f"-> improving={verdict['improving']} significant={verdict['significant']}")
    for cls, d in verdict["per_class"].items():
        print(f"    {cls:<22} recall {d['recall_pre']:.2f} -> {d['recall_post']:.2f}")

    # 5. promote or reject
    final = _final_dir(model_key, tag)
    if verdict["promote"]:
        if os.path.exists(final):
            shutil.rmtree(final)
        shutil.move(staging, final)
        verdict["adapter_path"] = final
        verdict["status"] = "PROMOTED"
        print(f"\n[peft] PROMOTED -> {final}")
    else:
        verdict["adapter_path"] = staging
        verdict["status"] = "REJECTED"
        print(f"\n[peft] REJECTED (not statistically validated). Adapter left in {staging}")

    with open(os.path.join(verdict["adapter_path"], "validation.json"), "w") as f:
        json.dump(verdict, f, indent=2)
    return verdict


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="llama")
    parser.add_argument("--strategy", default="fallback", choices=["fallback", "recall"])
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-train", action="store_true", help="re-validate an existing staged adapter")
    args = parser.parse_args()
    run_peft_pipeline(model_key=args.model, strategy=args.strategy, epochs=args.epochs,
                      limit=args.limit, do_train=not args.no_train)
