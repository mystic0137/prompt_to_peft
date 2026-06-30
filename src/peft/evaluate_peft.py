"""Re-evaluate a fine-tuned adapter with the cache-first harness (pre/post compare).

Registers the base+adapter as a ModelSpec, runs the chosen prompt(s) into the
prediction cache under the same dataset_version as the base, then reports the
change on the target class (recall + error-destination share) vs the base model.
"""
import os

from src.config import FINETUNED_DIR, PRIMARY_DATASET_VERSION
from src.eval.analysis import compute_metrics, config_frame
from src.eval.data import load_primary
from src.eval.models import ModelSpec, get_spec, register_spec
from src.eval.runner import run_experiments


def evaluate(model_key="llama", target_tag="fallback", prompt="zeroshot_v3",
             limit=None, dataset_version=PRIMARY_DATASET_VERSION):
    base = get_spec(model_key)
    adapter_path = os.path.join(FINETUNED_DIR, f"{model_key}-lora-{target_tag}")
    if not os.path.exists(adapter_path):
        raise FileNotFoundError(f"No adapter at {adapter_path}. Train with src.peft.train_qlora first.")

    ft_key = f"{model_key}-ft-{target_tag}"
    register_spec(ModelSpec(
        key=ft_key, path=base.path, batch_size=base.batch_size,
        supports_system_role=base.supports_system_role, adapter_path=adapter_path,
    ))

    df = load_primary(limit=limit)
    run_experiments([ft_key], [prompt], df, dataset_version)

    base_m = compute_metrics(config_frame(model_key, prompt, dataset_version))
    ft_m = compute_metrics(config_frame(ft_key, prompt, dataset_version))

    print(f"\n[{prompt}] accuracy {base_m['accuracy']:.4f} -> {ft_m['accuracy']:.4f}")
    for cls in base_m["per_class"]:
        br = base_m["per_class"][cls]["recall"]
        ar = ft_m["per_class"][cls]["recall"]
        print(f"    {cls:<22} recall {br:.2f} -> {ar:.2f}")
    return {"base": base_m, "finetuned": ft_m}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="llama")
    parser.add_argument("--target-tag", default="fallback")
    parser.add_argument("--prompt", default="zeroshot_v3")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    evaluate(model_key=args.model, target_tag=args.target_tag, prompt=args.prompt, limit=args.limit)
