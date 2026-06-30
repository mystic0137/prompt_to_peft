"""Phase 9 — visualizations. Reads data/*.csv and writes PNGs to figures/.

Each plotter is defensive: if its input CSV is missing it is skipped, so the
figure set reflects whichever phases have been run.
"""
import os

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import DATA_DIR, FIGURES_DIR, LABELS  # noqa: E402


def _fig_path(name):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    return os.path.join(FIGURES_DIR, name)


def _read(name):
    path = os.path.join(DATA_DIR, name)
    return pd.read_csv(path) if os.path.exists(path) else None


def plot_bootstrap_ci(metric="accuracy"):
    df = _read("bootstrap_results.csv")
    if df is None:
        return
    sub = df[df["metric"] == metric]
    if sub.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(sub))
    lower = sub["mean"] - sub["ci_lower"]
    upper = sub["ci_upper"] - sub["mean"]
    ax.errorbar(x, sub["mean"], yerr=[lower, upper], fmt="o", capsize=5, color="steelblue")
    ax.set_xticks(x)
    ax.set_xticklabels(sub["prompt"], rotation=30, ha="right")
    ax.set_ylabel(metric)
    ax.set_title(f"Bootstrap 95% CI — {metric}")
    fig.tight_layout()
    fig.savefig(_fig_path(f"bootstrap_ci_{metric}.png"), dpi=130)
    plt.close(fig)


def plot_dataset_sensitivity():
    df = _read("dataset_sensitivity_per_dataset.csv")
    if df is None:
        return
    cols = ["accuracy", "macro_f1"] + [f"recall::{c}" for c in LABELS]
    cols = [c for c in cols if c in df.columns]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot([df[c] for c in cols], labels=[c.replace("recall::", "R:") for c in cols])
    ax.set_title("Dataset Construction Sensitivity (30 resampled datasets)")
    ax.set_ylabel("metric value")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(_fig_path("dataset_sensitivity.png"), dpi=130)
    plt.close(fig)


def plot_confusion(model, prompt):
    path = os.path.join(DATA_DIR, "confusion", f"{model}__{prompt}__normalized.csv")
    if not os.path.exists(path):
        return
    cm = pd.read_csv(path, index_col=0)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cm.columns)))
    ax.set_yticks(range(len(cm.index)))
    ax.set_xticklabels(cm.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(cm.index, fontsize=8)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm.values[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm.values[i, j] > 0.5 else "black", fontsize=7)
    ax.set_title(f"Normalized confusion — {model}/{prompt}")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(_fig_path(f"confusion_{model}__{prompt}.png"), dpi=130)
    plt.close(fig)


def plot_cross_model():
    df = _read("cross_model_results.csv")
    if df is None or df.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(df))
    w = 0.35
    ax.bar(x - w / 2, df["accuracy"], w, label="accuracy", color="steelblue")
    ax.bar(x + w / 2, df["macro_f1"], w, label="macro_f1", color="indianred")
    ax.set_xticks(x)
    ax.set_xticklabels(df["model"])
    ax.set_title("Cross-model V3 — accuracy & macro-F1")
    ax.legend()
    fig.tight_layout()
    fig.savefig(_fig_path("cross_model_comparison.png"), dpi=130)
    plt.close(fig)


def plot_observational_recall():
    df = _read("cross_model_results.csv")
    col = "recall::Observational Studies"
    if df is None or col not in df.columns:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(df["model"], df[col], color="seagreen")
    ax.set_ylabel("recall")
    ax.set_title("Observational Studies recall (V3) across models")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(_fig_path("observational_recall_cross_model.png"), dpi=130)
    plt.close(fig)


def plot_failure_routes(model="llama"):
    df = _read("failure_modes.csv")
    if df is None or df.empty:
        return
    sub = df[df["model"] == model].copy()
    if sub.empty:
        return
    sub["route"] = sub["true_label"].str[:4] + "->" + sub["predicted_label"].str[:4]
    sub = sub.sort_values("count", ascending=True)
    fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * len(sub))))
    ax.barh(sub["route"] + " (" + sub["prompt"] + ")", sub["count"], color="slategray")
    ax.set_title(f"Top failure routes — {model}")
    ax.set_xlabel("count")
    fig.tight_layout()
    fig.savefig(_fig_path(f"failure_routes_{model}.png"), dpi=130)
    plt.close(fig)


def generate_all(model="llama", prompts=None, cross_models=("llama", "qwen", "gemma")):
    prompts = prompts or ["zeroshot_v1", "zeroshot_v2", "zeroshot_v3", "zeroshot_v4", "fewshot", "hc"]
    for metric in ["accuracy", "macro_f1"]:
        plot_bootstrap_ci(metric)
    plot_dataset_sensitivity()
    for p in prompts:
        plot_confusion(model, p)
    for m in cross_models:
        plot_confusion(m, "zeroshot_v3")
    plot_cross_model()
    plot_observational_recall()
    plot_failure_routes(model)
    print(f"[P9] figures written to {FIGURES_DIR}")
