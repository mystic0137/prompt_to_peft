"""Shared analysis helpers operating on cached predictions.

Pulls a (model, prompt, dataset) prediction frame from the cache and computes the
standard metric set. No inference.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from src.config import LABELS, PRIMARY_DATASET_VERSION
from src.eval.cache import get_predictions


def config_frame(model_name, prompt_name, dataset_version=PRIMARY_DATASET_VERSION):
    """Cached predictions for one configuration: sample_id, true_label, parsed_prediction."""
    df = get_predictions(model_name=model_name, prompt_name=prompt_name,
                         dataset_version=dataset_version)
    return df[["sample_id", "true_label", "parsed_prediction"]].copy()


def compute_metrics(pred_df, labels=LABELS):
    """Accuracy, macro-F1, per-class P/R/F1 from a standardized prediction frame."""
    y_true = pred_df["true_label"].values
    y_pred = pred_df["parsed_prediction"].values

    acc = float(np.mean(y_true == y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)

    per_class = {
        cls: {"precision": float(p[i]), "recall": float(r[i]),
              "f1": float(f1[i]), "support": int(support[i])}
        for i, cls in enumerate(labels)
    }
    return {"accuracy": acc, "macro_f1": macro_f1, "n": int(len(pred_df)),
            "per_class": per_class}


def confusion_frames(pred_df, labels=LABELS):
    """Raw and row-normalized confusion matrices as DataFrames."""
    cm = confusion_matrix(pred_df["true_label"], pred_df["parsed_prediction"], labels=labels)
    counts = pd.DataFrame(cm, index=labels, columns=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    norm = np.divide(
        cm.astype(float),
        row_sums,
        out=np.zeros_like(cm, dtype=float),
        where=row_sums != 0,
    )
    norm = pd.DataFrame(np.round(np.nan_to_num(norm), 4), index=labels, columns=labels)
    return counts, norm


def metrics_row(model_name, prompt_name, dataset_version=PRIMARY_DATASET_VERSION, labels=LABELS):
    """Flat dict row (for a results CSV) of the metric set for one config."""
    pred_df = config_frame(model_name, prompt_name, dataset_version)
    m = compute_metrics(pred_df, labels)
    row = {"model": model_name, "prompt": prompt_name, "dataset_version": dataset_version,
           "n": m["n"], "accuracy": round(m["accuracy"], 4), "macro_f1": round(m["macro_f1"], 4)}
    for cls, v in m["per_class"].items():
        row[f"precision::{cls}"] = round(v["precision"], 4)
        row[f"recall::{cls}"] = round(v["recall"], 4)
        row[f"f1::{cls}"] = round(v["f1"], 4)
    return row
