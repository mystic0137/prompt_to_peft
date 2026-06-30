"""Phases 3-4 — bootstrap confidence intervals and McNemar testing.

All functions operate on cached predictions (vectors of true/predicted labels).
No inference happens here.
"""
import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2
from sklearn.metrics import f1_score, precision_recall_fscore_support, recall_score

from src.config import LABELS

RNG_SEED = 42


# ------------------ Phase 3: Bootstrap CIs ------------------ #
def _metrics_for_sample(y_true, y_pred, labels):
    acc = float(np.mean(y_true == y_pred))
    macro_f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    out = {"accuracy": acc, "macro_f1": macro_f1}
    for i, cls in enumerate(labels):
        out[f"recall::{cls}"] = rec[i]
        out[f"f1::{cls}"] = f1[i]
    return out


def bootstrap_metrics(y_true, y_pred, labels=LABELS, n_iter=500, seed=RNG_SEED):
    """Resample WITH replacement at full dataset size; return per-metric CI table.

    Returns a DataFrame indexed by metric with mean/median/std/ci_lower/ci_upper.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    rng = np.random.default_rng(seed)

    samples = {}
    for _ in range(n_iter):
        idx = rng.integers(0, n, size=n)  # with replacement, size = original
        m = _metrics_for_sample(y_true[idx], y_pred[idx], labels)
        for k, v in m.items():
            samples.setdefault(k, []).append(v)

    rows = []
    for metric, vals in samples.items():
        arr = np.asarray(vals)
        rows.append({
            "metric": metric,
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "std": float(np.std(arr, ddof=1)),
            "ci_lower": float(np.percentile(arr, 2.5)),
            "ci_upper": float(np.percentile(arr, 97.5)),
        })
    return pd.DataFrame(rows)


# ------------------ Phase 4: McNemar ------------------ #
def mcnemar(correct_a, correct_b):
    """McNemar on two paired boolean correctness vectors.

    b = A correct & B incorrect; c = A incorrect & B correct (discordant pairs).
    Exact binomial test when discordants (b+c) < 25, else chi-square with
    continuity correction.
    """
    correct_a = np.asarray(correct_a, dtype=bool)
    correct_b = np.asarray(correct_b, dtype=bool)
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    n = b + c

    if n == 0:
        return {"b": b, "c": c, "n_discordant": 0, "statistic": np.nan,
                "p_value": 1.0, "method": "no_discordant_pairs"}

    if n < 25:
        p = binomtest(min(b, c), n=n, p=0.5, alternative="two-sided").pvalue
        return {"b": b, "c": c, "n_discordant": n, "statistic": float(min(b, c)),
                "p_value": float(p), "method": "exact_binomial"}

    stat = (abs(b - c) - 1) ** 2 / n  # continuity-corrected chi-square
    p = float(chi2.sf(stat, df=1))
    return {"b": b, "c": c, "n_discordant": n, "statistic": float(stat),
            "p_value": p, "method": "chi2_continuity"}


def mcnemar_global(df_a, df_b):
    """Paired global McNemar between two configs (aligned on sample_id)."""
    merged = _align(df_a, df_b)
    ca = (merged["true_label"] == merged["pred_a"]).values
    cb = (merged["true_label"] == merged["pred_b"]).values
    res = mcnemar(ca, cb)
    res["scope"] = "global"
    res["n"] = len(merged)
    return res


def mcnemar_per_class(df_a, df_b, cls):
    """McNemar restricted to samples whose true label is `cls` (recall-style):
    did each prompt correctly assign `cls`?"""
    merged = _align(df_a, df_b)
    subset = merged[merged["true_label"] == cls]
    ca = (subset["pred_a"] == cls).values
    cb = (subset["pred_b"] == cls).values
    res = mcnemar(ca, cb)
    res["scope"] = cls
    res["n"] = len(subset)
    return res


def _align(df_a, df_b):
    a = df_a[["sample_id", "true_label", "parsed_prediction"]].rename(
        columns={"parsed_prediction": "pred_a"})
    b = df_b[["sample_id", "parsed_prediction"]].rename(
        columns={"parsed_prediction": "pred_b"})
    return a.merge(b, on="sample_id")


# ------------------ Benjamini-Hochberg FDR ------------------ #
def benjamini_hochberg(p_values):
    """Return BH-adjusted p-values (q-values) preserving input order."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adj = ranked * n / (np.arange(1, n + 1))
    # enforce monotonicity from the largest p downward
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    out = np.empty(n)
    out[order] = adj
    return out
