"""Phase drivers (2-8). Inference-producing phases populate the cache first;
everything else reads cached predictions and writes a CSV under data/.
"""
import os

import numpy as np
import pandas as pd

from src.config import (DATA_DIR, LABELS, MASTER_DATASET_VERSION,
                        PRIMARY_DATASET_VERSION)
from src.eval import stats
from src.eval.analysis import (compute_metrics, confusion_frames, config_frame,
                               metrics_row)
from src.eval.data import load_primary, stratified_resamples
from src.eval.failure_modes import (confusion_routes, failure_routes_for_configs,
                                     route_consistency)
from src.eval.runner import PRIMARY_PROMPTS, run_experiments

# Friendly prompt aliases used in the spec.
PROMPT_V2, PROMPT_V3, PROMPT_FEWSHOT, PROMPT_HC = "zeroshot_v2", "zeroshot_v3", "fewshot", "hc"
CRITICAL_CLASSES = ["Observational Studies", "Experimental Studies", "Meta-analysis"]


def _out(name):
    os.makedirs(DATA_DIR, exist_ok=True)
    return os.path.join(DATA_DIR, name)


# ------------------ Phase 2 ------------------ #
def phase2_primary(df=None, model="llama", prompts=PRIMARY_PROMPTS,
                   dataset_version=PRIMARY_DATASET_VERSION):
    df = load_primary() if df is None else df
    run_experiments([model], prompts, df, dataset_version)  # cache-first

    rows = [metrics_row(model, p, dataset_version) for p in prompts]
    pd.DataFrame(rows).to_csv(_out("primary_results.csv"), index=False)

    conf_dir = os.path.join(DATA_DIR, "confusion")
    os.makedirs(conf_dir, exist_ok=True)
    for p in prompts:
        counts, norm = confusion_frames(config_frame(model, p, dataset_version))
        counts.to_csv(os.path.join(conf_dir, f"{model}__{p}__counts.csv"))
        norm.to_csv(os.path.join(conf_dir, f"{model}__{p}__normalized.csv"))
    print(f"[P2] wrote {_out('primary_results.csv')} (+ confusion/)")
    return pd.DataFrame(rows)


# ------------------ Phase 3 ------------------ #
def phase3_bootstrap(model="llama", prompts=PRIMARY_PROMPTS,
                     dataset_version=PRIMARY_DATASET_VERSION, n_iter=500):
    frames = []
    for p in prompts:
        pred_df = config_frame(model, p, dataset_version)
        ci = stats.bootstrap_metrics(pred_df["true_label"].values,
                                     pred_df["parsed_prediction"].values, n_iter=n_iter)
        ci.insert(0, "prompt", p)
        ci.insert(0, "model", model)
        frames.append(ci)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(_out("bootstrap_results.csv"), index=False)
    print(f"[P3] wrote {_out('bootstrap_results.csv')} ({n_iter} iters)")
    return out


# ------------------ Phase 4 ------------------ #
def phase4_mcnemar(model="llama", dataset_version=PRIMARY_DATASET_VERSION):
    comparisons = [("V2_vs_V3", PROMPT_V2, PROMPT_V3),
                   ("V3_vs_Fewshot", PROMPT_V3, PROMPT_FEWSHOT),
                   ("V3_vs_Hierarchical", PROMPT_V3, PROMPT_HC)]
    rows = []
    for label, a_name, b_name in comparisons:
        a = config_frame(model, a_name, dataset_version)
        b = config_frame(model, b_name, dataset_version)
        g = stats.mcnemar_global(a, b)
        g.update({"comparison": label, "prompt_a": a_name, "prompt_b": b_name})
        rows.append(g)
        for cls in CRITICAL_CLASSES:
            pc = stats.mcnemar_per_class(a, b, cls)
            pc.update({"comparison": label, "prompt_a": a_name, "prompt_b": b_name})
            rows.append(pc)

    out = pd.DataFrame(rows)
    out["p_adjusted_bh"] = stats.benjamini_hochberg(out["p_value"].values)
    out["significant_bh_0.05"] = out["p_adjusted_bh"] < 0.05
    cols = ["comparison", "scope", "prompt_a", "prompt_b", "n", "b", "c",
            "n_discordant", "statistic", "method", "p_value", "p_adjusted_bh",
            "significant_bh_0.05"]
    out = out[[c for c in cols if c in out.columns]]
    out.to_csv(_out("mcnemar_results.csv"), index=False)
    print(f"[P4] wrote {_out('mcnemar_results.csv')}")
    return out


# ------------------ Phase 5 ------------------ #
def phase5_failure_modes(model="llama", prompts=PRIMARY_PROMPTS,
                         dataset_version=PRIMARY_DATASET_VERSION, top_k=3):
    configs = [(model, p) for p in prompts]
    out = failure_routes_for_configs(configs, dataset_version, top_k=top_k)
    out.to_csv(_out("failure_modes.csv"), index=False)
    print(f"[P5] wrote {_out('failure_modes.csv')}")
    return out


# ------------------ Phase 6 ------------------ #
def phase6_sensitivity(model="llama", prompt=PROMPT_V3,
                       dataset_version=MASTER_DATASET_VERSION, n_datasets=30,
                       per_class=380):
    master_preds = config_frame(model, prompt, dataset_version)
    if master_preds.empty:
        raise RuntimeError(
            f"No cached {model}/{prompt} predictions for '{dataset_version}'. "
            "Run the master-corpus pull + Phase-2 inference on it first.")

    pred_by_id = dict(zip(master_preds["sample_id"], master_preds["parsed_prediction"]))
    true_by_id = dict(zip(master_preds["sample_id"], master_preds["true_label"]))

    per_dataset = []
    for di, ids in stratified_resamples(master_preds, n_datasets=n_datasets,
                                        per_class=per_class, labels=LABELS):
        sub = pd.DataFrame({"true_label": [true_by_id[i] for i in ids],
                            "parsed_prediction": [pred_by_id[i] for i in ids]})
        m = compute_metrics(sub)
        row = {"dataset_index": di, "n": m["n"], "accuracy": m["accuracy"],
               "macro_f1": m["macro_f1"]}
        for cls in LABELS:
            row[f"recall::{cls}"] = m["per_class"][cls]["recall"]
        # dominant confusion route for this resample
        routes = confusion_routes(sub, top_k=1)
        row["top_route"] = (f"{routes.iloc[0]['true_label']}->{routes.iloc[0]['predicted_label']}"
                            if len(routes) else None)
        per_dataset.append(row)

    per_df = pd.DataFrame(per_dataset)
    metric_cols = ["accuracy", "macro_f1"] + [f"recall::{c}" for c in LABELS]
    agg = per_df[metric_cols].agg(["mean", "std", "min", "max"]).T
    agg["emp_lower_2.5"] = per_df[metric_cols].quantile(0.025).values
    agg["emp_upper_97.5"] = per_df[metric_cols].quantile(0.975).values
    agg = agg.reset_index().rename(columns={"index": "metric"})

    per_df.to_csv(_out("dataset_sensitivity_per_dataset.csv"), index=False)
    agg.to_csv(_out("dataset_sensitivity.csv"), index=False)
    print(f"[P6] wrote {_out('dataset_sensitivity.csv')} ({n_datasets} datasets)")
    return agg


# ------------------ Phase 7 ------------------ #
def phase7_cross_model(models=("llama", "qwen", "gemma"), prompt=PROMPT_V3,
                       df=None, dataset_version=PRIMARY_DATASET_VERSION):
    df = load_primary() if df is None else df
    run_experiments(list(models), [prompt], df, dataset_version)  # cache-first

    rows, conf_dir = [], os.path.join(DATA_DIR, "confusion")
    os.makedirs(conf_dir, exist_ok=True)
    for m in models:
        frame = config_frame(m, prompt, dataset_version)
        if frame.empty:
            print(f"  [P7] no cached predictions for {m}; skipping")
            continue
        rows.append(metrics_row(m, prompt, dataset_version))
        counts, norm = confusion_frames(frame)
        counts.to_csv(os.path.join(conf_dir, f"{m}__{prompt}__counts.csv"))
        norm.to_csv(os.path.join(conf_dir, f"{m}__{prompt}__normalized.csv"))
    out = pd.DataFrame(rows)
    out.to_csv(_out("cross_model_results.csv"), index=False)
    print(f"[P7] wrote {_out('cross_model_results.csv')}")
    return out


# ------------------ Phase 8 ------------------ #
def phase8_consistency(models=("llama", "qwen", "gemma"), prompt=PROMPT_V3,
                       dataset_version=PRIMARY_DATASET_VERSION):
    pairs = [(m, prompt) for m in models
             if not config_frame(m, prompt, dataset_version).empty]
    out = route_consistency(pairs, dataset_version)
    out.to_csv(_out("failure_mode_consistency.csv"), index=False)
    print(f"[P8] wrote {_out('failure_mode_consistency.csv')}")
    return out
