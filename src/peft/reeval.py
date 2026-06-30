"""Held-out re-evaluation of a promoted adapter, then optional merge-to-disk.

The adapter was trained on the primary 1909 set; the in-sample validation therefore
overlaps training. This re-evaluates on master-corpus papers NOT present in the
training set (genuine held-out, same distribution) using the cached base-master
predictions as the pre baseline. For speed the adapter is merged into the base
weights IN MEMORY (numerically equivalent to the adapter). The merged model is
PERSISTED to disk only if the held-out improvement is statistically consistent.
"""
import argparse
import gc
import json
import os

import pandas as pd
import torch

from src.config import (CSV_FILE_PATH, FINETUNED_DIR, MASTER_DATASET_VERSION)
from src.eval import stats
from src.eval.analysis import compute_metrics, config_frame
from src.eval.cache import (build_row, capture_versions, prompt_hash,
                            write_predictions)
from src.eval.data import load_master, to_hf_dataset
from src.eval.experiments import get_experiment
from src.eval.inference import run_inference
from src.eval.models import get_spec

PROMPT = "zeroshot_v3"


def load_merged(model_key, adapter_path):
    """Base (bf16) + adapter, merged and unloaded -> a plain fast model."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = get_spec(model_key)
    base = AutoModelForCausalLM.from_pretrained(spec.path, dtype=torch.bfloat16, device_map="auto")
    merged = PeftModel.from_pretrained(base, adapter_path).merge_and_unload()
    tok = AutoTokenizer.from_pretrained(spec.path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    merged.eval()
    return merged, tok, spec


def heldout_master(model_key):
    """Master rows whose (title, abstract) are NOT in the PEFT training corpus."""
    master = load_master()
    train = pd.read_csv(CSV_FILE_PATH).drop_duplicates(["ArticleTitle", "Abstract"])
    train_keys = set(zip(train["ArticleTitle"], train["Abstract"]))
    mask = ~master.apply(lambda r: (r["ArticleTitle"], r["Abstract"]) in train_keys, axis=1)
    return master[mask].reset_index(drop=True)


def reeval(model_key="llama", tag="fallback", limit=None, persist_if_consistent=True,
           min_acc_gain=0.10, alpha=0.05):
    adapter = os.path.join(FINETUNED_DIR, f"{model_key}-lora-{tag}")
    if not os.path.exists(adapter):
        raise FileNotFoundError(f"No promoted adapter at {adapter}")

    heldout = heldout_master(model_key)
    if limit:
        heldout = heldout.groupby("BroadCategory", group_keys=False).head(max(1, limit // 5))
    print(f"[reeval] held-out master papers (not in training): {len(heldout)} "
          f"of {len(load_master())} master")

    # PRE: cached base-master predictions, restricted to held-out sample_ids.
    base_master = config_frame(model_key, PROMPT, MASTER_DATASET_VERSION)
    if base_master.empty:
        raise RuntimeError("No base master predictions cached. Run `make primary-master` first.")
    base_sub = base_master[base_master["sample_id"].isin(heldout["SampleId"])].copy()

    # POST: run the merged model over the held-out set; cache the predictions.
    merged, tok, spec = load_merged(model_key, adapter)
    versions = capture_versions(merged, tok)
    exp = get_experiment(PROMPT)
    p_hash = prompt_hash(exp.canonical_prompt())
    ft_key = f"{model_key}-merged-{tag}"
    label_map = dict(zip(heldout["SampleId"], heldout["BroadCategory"]))
    try:
        preds = run_inference(merged, tok, to_hf_dataset(heldout), exp, spec)
    finally:
        del merged
        gc.collect()
        torch.cuda.empty_cache()

    rows = [build_row(sample_id=p["SampleId"], true_label=label_map[p["SampleId"]],
                      raw_output=p["raw"], parsed=p["prediction"], model_name=ft_key,
                      versions=versions, prompt_name=PROMPT, p_hash=p_hash,
                      dataset_version=MASTER_DATASET_VERSION,
                      generation_parameters={"do_sample": False, "max_new_tokens": exp.max_new_tokens,
                                             "merged_adapter": adapter})
            for p in preds]
    write_predictions(rows)

    post = pd.DataFrame([{"sample_id": r["sample_id"], "true_label": r["true_label"],
                          "parsed_prediction": r["parsed_prediction"]} for r in rows])

    pre_m, post_m = compute_metrics(base_sub), compute_metrics(post)
    g = stats.mcnemar_global(base_sub, post)
    acc_gain = post_m["accuracy"] - pre_m["accuracy"]
    consistent = bool(g["c"] > g["b"] and g["p_value"] < alpha
                      and post_m["macro_f1"] > pre_m["macro_f1"] and acc_gain >= min_acc_gain)

    verdict = {
        "model": model_key, "scope": "held_out_master", "n": int(len(post)),
        "accuracy_pre": round(pre_m["accuracy"], 4), "accuracy_post": round(post_m["accuracy"], 4),
        "accuracy_gain": round(acc_gain, 4),
        "macro_f1_pre": round(pre_m["macro_f1"], 4), "macro_f1_post": round(post_m["macro_f1"], 4),
        "mcnemar_b": g["b"], "mcnemar_c": g["c"], "mcnemar_p": g["p_value"], "method": g["method"],
        "per_class": {c: {"recall_pre": round(pre_m["per_class"][c]["recall"], 4),
                          "recall_post": round(post_m["per_class"][c]["recall"], 4)}
                      for c in pre_m["per_class"]},
        "consistent": consistent, "min_acc_gain": min_acc_gain,
    }

    print("\n[reeval] held-out verdict:")
    print(f"  accuracy {verdict['accuracy_pre']} -> {verdict['accuracy_post']} (gain {verdict['accuracy_gain']})")
    print(f"  macro_f1 {verdict['macro_f1_pre']} -> {verdict['macro_f1_post']}")
    print(f"  McNemar b={g['b']} c={g['c']} p={g['p_value']:.4g} -> consistent={consistent}")
    for c, d in verdict["per_class"].items():
        print(f"    {c:<22} recall {d['recall_pre']:.2f} -> {d['recall_post']:.2f}")

    if consistent and persist_if_consistent:
        merged_dir = os.path.join(FINETUNED_DIR, f"{model_key}-merged-{tag}")
        m2, t2, _ = load_merged(model_key, adapter)
        m2.save_pretrained(merged_dir)
        t2.save_pretrained(merged_dir)
        del m2
        gc.collect(); torch.cuda.empty_cache()
        verdict["merged_model_path"] = merged_dir
        print(f"\n[reeval] CONSISTENT -> merged model persisted to {merged_dir}")
    else:
        print(f"\n[reeval] {'consistent but persist disabled' if consistent else 'NOT consistent — adapter kept, no merge'}")

    with open(os.path.join(FINETUNED_DIR, f"{model_key}-{tag}-heldout_reeval.json"), "w") as f:
        json.dump(verdict, f, indent=2)
    return verdict


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="llama")
    parser.add_argument("--tag", default="fallback")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-merge", action="store_true", help="evaluate only; never persist merge")
    args = parser.parse_args()
    reeval(model_key=args.model, tag=args.tag, limit=args.limit,
           persist_if_consistent=not args.no_merge)
