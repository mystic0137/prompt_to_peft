"""Metrics and per-run summaries.

Consolidates the notebook's reporting helpers (classification report, confusion
matrices, keyword slices, error sampling) and adds summarize_run(), which returns
the compact dict the cross-model comparison and PEFT target selection consume.
"""
import re

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from src.config import LABELS

LABEL_COL = "BroadCategory"
PRED_COL = "prediction"


# ------------------ Confusion / per-class ------------------ #
def compute_confusion_matrices(df, labels=LABELS, label_col=LABEL_COL, pred_col=PRED_COL):
    cm = confusion_matrix(df[label_col], df[pred_col], labels=labels)
    cm_counts = pd.DataFrame(cm, index=labels, columns=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(float), row_sums, where=row_sums != 0)
    cm_norm = np.nan_to_num(cm_norm)
    cm_norm = pd.DataFrame(np.round(cm_norm, 2), index=labels, columns=labels)
    return cm_counts, cm_norm


def compute_per_class_summary(df, labels=LABELS, label_col=LABEL_COL, pred_col=PRED_COL):
    report = classification_report(
        df[label_col], df[pred_col], labels=labels, output_dict=True, zero_division=0
    )
    cm_df = pd.DataFrame(
        confusion_matrix(df[label_col], df[pred_col], labels=labels),
        index=labels, columns=labels,
    )
    rows = []
    for cls in labels:
        r = report[cls]
        off_diag = cm_df.loc[cls].drop(cls)
        most_confused = off_diag.idxmax() if len(off_diag) and off_diag.max() > 0 else None
        rows.append({
            "Class": cls,
            "Precision": round(r["precision"], 2),
            "Recall": round(r["recall"], 2),
            "F1": round(r["f1-score"], 2),
            "Support": int(r["support"]),
            "Most Confused With": most_confused,
            "Confusion Count": int(off_diag.max()) if len(off_diag) else 0,
        })
    return pd.DataFrame(rows)


# ------------------ Keyword slices ------------------ #
_SLICE_PATTERNS = {
    "slice_pooling": r"\b(meta-analysis|pooled|random effects|fixed effects|forest plot)\b",
    "slice_intervention": r"\b(randomized|assigned|treated|trial|intervention)\b",
    "slice_case": r"\b(case report|a case of|single patient)\b",
    "slice_review": r"\b(review|literature review|systematic review|scoping review)\b",
}


def define_slices(df):
    df = df.copy()
    df["text"] = (df["ArticleTitle"].astype(str) + " " + df["Abstract"].astype(str)).str.lower()
    for name, pattern in _SLICE_PATTERNS.items():
        df[name] = df["text"].apply(lambda x, p=pattern: bool(re.search(p, x)))
    return df


def slice_accuracy(df, slice_col, label_col=LABEL_COL, pred_col=PRED_COL):
    subset = df[df[slice_col]]
    if len(subset) == 0:
        return {"samples": 0, "accuracy": None}
    return {
        "samples": int(len(subset)),
        "accuracy": round((subset[label_col] == subset[pred_col]).mean(), 4),
    }


# ------------------ Run summary ------------------ #
def summarize_run(df, scored_labels=None, label_col=LABEL_COL, pred_col=PRED_COL):
    """Compact summary for one (model, experiment) run.

    `scored_labels` restricts metrics to the live classes in a class-ablation run.
    """
    labels = scored_labels or LABELS
    scored = df[df[label_col].isin(labels)]

    accuracy = float((scored[label_col] == scored[pred_col]).mean())
    report = classification_report(
        scored[label_col], scored[pred_col], labels=labels, output_dict=True, zero_division=0
    )

    pred_counts = df[pred_col].value_counts()
    dominant_class = str(pred_counts.idxmax())
    dominant_share = round(float(pred_counts.max()) / len(df), 4)

    per_class = {
        cls: {
            "precision": round(report[cls]["precision"], 4),
            "recall": round(report[cls]["recall"], 4),
            "f1": round(report[cls]["f1-score"], 4),
            "support": int(report[cls]["support"]),
        }
        for cls in labels
    }
    dead_classes = [cls for cls in labels if per_class[cls]["recall"] == 0.0]

    # Error-sink: how often each non-target true class is misrouted to the
    # dominant predicted class (the "most common fallback" signal for PEFT).
    errors = scored[scored[label_col] != scored[pred_col]]
    fallback_destination = (
        str(errors[pred_col].value_counts().idxmax()) if len(errors) else None
    )

    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(report["macro avg"]["f1-score"], 4),
        "n": int(len(df)),
        "n_scored": int(len(scored)),
        "scored_labels": labels,
        "dominant_class": dominant_class,
        "dominant_share": dominant_share,
        "fallback_destination": fallback_destination,
        "dead_classes": dead_classes,
        "per_class": per_class,
        "prediction_counts": {str(k): int(v) for k, v in pred_counts.items()},
    }
