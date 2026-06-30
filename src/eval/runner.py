"""Cache-first orchestration.

For each model, only experiments with uncached samples trigger a model load —
a fully-cached model is skipped entirely (no GPU). Inference runs only on the
missing sample_ids, and results are written to the Parquet cache. All metrics
and statistics are computed elsewhere by reading the cache.
"""
import gc

import pandas as pd
import torch

from src.config import PRIMARY_DATASET_VERSION
from src.eval.cache import (build_row, cached_prediction_ids, capture_versions,
                            make_prediction_id, prompt_hash, write_predictions)
from src.eval.data import to_hf_dataset
from src.eval.experiments import get_experiment
from src.eval.inference import run_inference
from src.eval.models import get_spec, load_model

# The six primary prompt configurations (Phase 2).
PRIMARY_PROMPTS = ["zeroshot_v1", "zeroshot_v2", "zeroshot_v3", "zeroshot_v4", "fewshot", "hc"]

GEN_PARAMS = {"do_sample": False, "decoding": "greedy"}


def _free(model):
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _missing_for_experiment(df, model_name, exp, dataset_version):
    """Return (prompt_hash, dataframe-of-missing-samples) for one experiment."""
    p_hash = prompt_hash(exp.canonical_prompt())
    have = cached_prediction_ids(model_name, p_hash, dataset_version)
    pred_ids = df["SampleId"].apply(
        lambda sid: make_prediction_id(sid, model_name, p_hash, dataset_version)
    )
    missing = df[~pred_ids.isin(have)]
    return p_hash, missing


def run_experiments(model_keys, experiment_names, df, dataset_version=PRIMARY_DATASET_VERSION):
    """Populate the cache for (model x experiment) over df. Idempotent."""
    label_map = dict(zip(df["SampleId"], df["BroadCategory"]))

    for key in model_keys:
        spec = get_spec(key)

        # Decide upfront which experiments need inference for this model.
        plan = []
        for name in experiment_names:
            exp = get_experiment(name)
            p_hash, missing = _missing_for_experiment(df, key, exp, dataset_version)
            if len(missing):
                plan.append((exp, p_hash, missing))
            else:
                print(f"  [cache hit] {key}/{name}: all {len(df)} samples cached")

        if not plan:
            print(f"=== {key}: fully cached, skipping model load ===")
            continue

        import os
        if not os.path.exists(spec.path):
            print(f"  [SKIP {key}] model path not found: {spec.path}")
            continue

        print(f"=== Loading {key} ({spec.path}) for {len(plan)} experiment(s) ===")
        model, tokenizer = load_model(spec)
        versions = capture_versions(model, tokenizer)
        try:
            for exp, p_hash, missing in plan:
                gen_params = {**GEN_PARAMS, "max_new_tokens": exp.max_new_tokens}
                preds = run_inference(model, tokenizer, to_hf_dataset(missing), exp, spec)
                rows = [
                    build_row(
                        sample_id=p["SampleId"], true_label=label_map[p["SampleId"]],
                        raw_output=p["raw"], parsed=p["prediction"], model_name=key,
                        versions=versions, prompt_name=exp.name, p_hash=p_hash,
                        dataset_version=dataset_version, generation_parameters=gen_params,
                    )
                    for p in preds
                ]
                written = write_predictions(rows)
                print(f"  [{key}/{exp.name}] inferred {len(missing)} | cached {written} new rows")
        finally:
            _free(model)


def run_primary(df, model_keys=("llama",), experiment_names=PRIMARY_PROMPTS,
                dataset_version=PRIMARY_DATASET_VERSION):
    run_experiments(list(model_keys), list(experiment_names), df, dataset_version)
