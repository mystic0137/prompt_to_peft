"""Build metadata/experiment_manifest.json from the prediction cache.

Records exactly what is needed to reproduce all statistical analyses without
rerunning inference: model/tokenizer versions, prompt hashes, dataset versions,
generation parameters, and timestamp ranges.
"""
import json
import os
import platform
from datetime import datetime, timezone

from src.config import METADATA_DIR
from src.eval.cache import load_cache


def _library_versions():
    out = {"python": platform.python_version()}
    for lib in ["torch", "transformers", "datasets", "scikit-learn", "scipy",
                "numpy", "pandas", "peft", "trl"]:
        try:
            mod = __import__(lib.replace("-", "_").replace("scikit_learn", "sklearn"))
            out[lib] = getattr(mod, "__version__", "unknown")
        except Exception:  # noqa: BLE001
            out[lib] = "not installed"
    return out


def build_manifest(out_dir=METADATA_DIR):
    df = load_cache()
    os.makedirs(out_dir, exist_ok=True)

    configs = []
    if not df.empty:
        grouped = df.groupby(["model_name", "prompt_name", "dataset_version"])
        for (model, prompt, dataset_version), g in grouped:
            configs.append({
                "model_name": model,
                "prompt_name": prompt,
                "dataset_version": dataset_version,
                "model_version": sorted(g["model_version"].unique().tolist()),
                "tokenizer_version": sorted(g["tokenizer_version"].unique().tolist()),
                "prompt_hash": sorted(g["prompt_hash"].unique().tolist()),
                "generation_parameters": sorted(g["generation_parameters"].unique().tolist()),
                "n_predictions": int(len(g)),
                "parser_success_rate": round(float(g["parser_success"].mean()), 4),
                "timestamp_min": g["timestamp"].min(),
                "timestamp_max": g["timestamp"].max(),
            })

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "library_versions": _library_versions(),
        "n_cached_predictions": int(len(df)),
        "configurations": configs,
    }
    path = os.path.join(out_dir, "experiment_manifest.json")
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[P11] wrote {path}")
    return manifest
