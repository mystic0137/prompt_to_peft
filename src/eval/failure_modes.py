"""Phases 5 & 8 — failure-mode analysis and cross-model consistency.

A "confusion route" is an off-diagonal (true_label -> parsed_prediction) cell.
For each route we record the count and its share of the true class, so identical
failure routes can be tracked across prompt variants and model families.
"""
import pandas as pd

from src.config import LABELS
from src.eval.analysis import config_frame


def confusion_routes(pred_df, labels=LABELS, top_k=None):
    """Off-diagonal routes with count and percentage of the true class."""
    rows = []
    for cls in labels:
        sub = pred_df[pred_df["true_label"] == cls]
        total = len(sub)
        if total == 0:
            continue
        counts = sub["parsed_prediction"].value_counts()
        for dest, cnt in counts.items():
            if dest == cls:
                continue
            rows.append({
                "true_label": cls, "predicted_label": dest,
                "count": int(cnt), "pct_of_true_class": round(cnt / total, 4),
            })
    routes = pd.DataFrame(rows).sort_values(["true_label", "count"], ascending=[True, False])
    if top_k is not None:
        routes = routes.groupby("true_label", group_keys=False).head(top_k)
    return routes.reset_index(drop=True)


def failure_routes_for_configs(configs, dataset_version, top_k=3):
    """Build the Phase-5 table: top routes per (model, prompt) configuration."""
    frames = []
    for model_name, prompt_name in configs:
        pred_df = config_frame(model_name, prompt_name, dataset_version)
        routes = confusion_routes(pred_df, top_k=top_k)
        routes.insert(0, "prompt", prompt_name)
        routes.insert(0, "model", model_name)
        frames.append(routes)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def route_consistency(model_prompt_pairs, dataset_version, labels=LABELS):
    """Phase 8 — for each true class, the dominant error destination per model and
    whether it is shared across models (evidence relevant to prior-sensitivity)."""
    per_model = {}
    recall = {}
    for model_name, prompt_name in model_prompt_pairs:
        pred_df = config_frame(model_name, prompt_name, dataset_version)
        routes = confusion_routes(pred_df)
        per_model[model_name] = routes
        recall[model_name] = {
            cls: round((pred_df[pred_df["true_label"] == cls]["parsed_prediction"] == cls).mean(), 4)
            if (pred_df["true_label"] == cls).any() else None
            for cls in labels
        }

    rows = []
    for cls in labels:
        dest_by_model = {}
        for model_name, routes in per_model.items():
            cls_routes = routes[routes["true_label"] == cls]
            dest_by_model[model_name] = (
                cls_routes.iloc[0]["predicted_label"] if len(cls_routes) else None)
        shared = len(set(d for d in dest_by_model.values() if d)) == 1 and all(dest_by_model.values())
        row = {"true_label": cls,
               "dominant_destination_shared": bool(shared)}
        for model_name in per_model:
            row[f"dest::{model_name}"] = dest_by_model[model_name]
            row[f"recall::{model_name}"] = recall[model_name][cls]
        rows.append(row)
    return pd.DataFrame(rows)
