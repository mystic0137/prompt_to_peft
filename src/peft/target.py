"""Select the PEFT target class from the cached analysis outputs.

Strategies:
  - "fallback" (default): the class that errors most often collapse onto — the
    dominant error destination across confusion routes (data/failure_modes.csv).
  - "recall": the class with the lowest recall under V3 (data/primary_results.csv
    or cross_model_results.csv).

Data-driven: reads the Phase-5/2 result CSVs rather than hardcoding a class.
"""
import os
from collections import Counter

import pandas as pd

from src.config import DATA_DIR


def _read(name):
    path = os.path.join(DATA_DIR, name)
    if not os.path.exists(path):
        raise RuntimeError(f"{path} not found. Run the relevant phase first.")
    return pd.read_csv(path)


def top_confusion_partner(model="llama", target_class=None, prompt="zeroshot_v3",
                          dataset_version=None):
    """The true class most often mispredicted AS target_class (its biggest victim).

    For an over-prediction failure (e.g. Meta-analysis), oversampling this class as
    correct-labelled contrast teaches the boundary the model is collapsing.
    """
    from src.config import PRIMARY_DATASET_VERSION
    from src.eval.analysis import config_frame

    dv = dataset_version or PRIMARY_DATASET_VERSION
    d = config_frame(model, prompt, dv)
    absorbed = d[(d["parsed_prediction"] == target_class) & (d["true_label"] != target_class)]
    if absorbed.empty:
        return None
    return absorbed["true_label"].value_counts().idxmax()


def select_target_class(model="llama", strategy="fallback", prompt="zeroshot_v3",
                        dataset_version=None):
    if strategy == "fallback":
        # Dominant ERROR destination for THIS prompt, read directly from the cache
        # (not failure_modes.csv, which aggregates across all prompt variants).
        from src.config import PRIMARY_DATASET_VERSION
        from src.eval.analysis import config_frame

        dv = dataset_version or PRIMARY_DATASET_VERSION
        d = config_frame(model, prompt, dv)
        err = d[d["true_label"] != d["parsed_prediction"]]
        sink_counts = err["parsed_prediction"].value_counts()
        sink_counts = sink_counts[sink_counts.index != "Unknown"]  # can't target a parse-failure
        if sink_counts.empty:
            raise RuntimeError(f"No errors for {model}/{prompt} in '{dv}'.")
        target = str(sink_counts.idxmax())
        return target, {"strategy": strategy, "model": model, "prompt": prompt,
                        "error_sink_counts": {str(k): int(v) for k, v in sink_counts.items()}}

    if strategy == "recall":
        pr = _read("primary_results.csv")
        row = pr[pr["prompt"] == prompt]
        if row.empty:
            raise RuntimeError(f"No {prompt} row in primary_results.csv")
        rec_cols = {c: row.iloc[0][c] for c in row.columns if c.startswith("recall::")}
        target = min(rec_cols, key=rec_cols.get).replace("recall::", "")
        return target, {"strategy": strategy, "model": model, "recalls": rec_cols}

    raise ValueError(f"Unknown strategy: {strategy}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="llama")
    parser.add_argument("--strategy", default="fallback", choices=["fallback", "recall"])
    args = parser.parse_args()
    target, rationale = select_target_class(args.model, args.strategy)
    print(f"Target class: {target}")
    print(f"Rationale: {rationale}")
