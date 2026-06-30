"""Phase 1 — Parquet-based prediction cache.

The cache is the single source of truth for every model output. All downstream
statistical analysis reads from here and never reruns inference. Writes are
idempotent: a prediction is keyed by a deterministic prediction_id, so re-running
a configuration appends nothing new.

prediction_id = SHA256(JSON(sample_id, model_name, prompt_hash, dataset_version))
prompt_hash   = SHA256(normalized_prompt)
"""
import hashlib
import json
import os
import re
import unicodedata
from datetime import datetime, timezone

import pandas as pd

from src.config import PREDICTIONS_PARQUET

SCHEMA_COLUMNS = [
    "prediction_id", "sample_id", "model_name", "model_version", "tokenizer_version",
    "prompt_name", "prompt_hash", "dataset_version", "true_label", "raw_model_output",
    "parsed_prediction", "parser_success", "parser_error", "generation_parameters",
    "timestamp",
]


# ------------------ Normalization + hashing ------------------ #
def normalize_prompt(text: str) -> str:
    """Canonicalize a prompt before hashing so cosmetically-identical prompts
    map to the same hash: NFC unicode, CRLF->LF, collapse 3+ blank lines, strip
    trailing whitespace per line and overall."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prompt_hash(prompt_text: str) -> str:
    return sha256(normalize_prompt(prompt_text))


def make_prediction_id(sample_id, model_name: str, p_hash: str, dataset_version: str) -> str:
    payload = json.dumps(
        {"sample_id": int(sample_id), "model_name": model_name,
         "prompt_hash": p_hash, "dataset_version": dataset_version},
        sort_keys=True,
    )
    return sha256(payload)


# ------------------ Version capture ------------------ #
def capture_versions(model, tokenizer) -> dict:
    import transformers

    tv = transformers.__version__
    name = getattr(getattr(model, "config", None), "_name_or_path", "") or ""
    return {
        "model_version": f"{os.path.basename(name.rstrip('/'))}@transformers-{tv}",
        "tokenizer_version": f"{tokenizer.__class__.__name__}@transformers-{tv}",
    }


# ------------------ Read / query ------------------ #
def load_cache(path: str = PREDICTIONS_PARQUET) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame(columns=SCHEMA_COLUMNS)
    return pd.read_parquet(path)


def cached_prediction_ids(model_name, p_hash, dataset_version, path=PREDICTIONS_PARQUET) -> set:
    """prediction_ids already present for a (model, prompt, dataset) configuration."""
    df = load_cache(path)
    if df.empty:
        return set()
    mask = (
        (df["model_name"] == model_name)
        & (df["prompt_hash"] == p_hash)
        & (df["dataset_version"] == dataset_version)
    )
    return set(df.loc[mask, "prediction_id"])


def get_predictions(model_name=None, prompt_name=None, dataset_version=None,
                    path=PREDICTIONS_PARQUET) -> pd.DataFrame:
    """Query cached predictions for analysis (no inference)."""
    df = load_cache(path)
    if df.empty:
        return df
    if model_name is not None:
        df = df[df["model_name"] == model_name]
    if prompt_name is not None:
        df = df[df["prompt_name"] == prompt_name]
    if dataset_version is not None:
        df = df[df["dataset_version"] == dataset_version]
    return df.reset_index(drop=True)


# ------------------ Idempotent write ------------------ #
def write_predictions(rows: list[dict], path: str = PREDICTIONS_PARQUET) -> int:
    """Append rows whose prediction_id is not already cached. Returns # written."""
    if not rows:
        return 0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new_df = pd.DataFrame(rows, columns=SCHEMA_COLUMNS)

    existing = load_cache(path)
    if not existing.empty:
        existing_ids = set(existing["prediction_id"])
        new_df = new_df[~new_df["prediction_id"].isin(existing_ids)]
        if new_df.empty:
            return 0
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df

    combined.to_parquet(path, index=False)
    return len(new_df)


def build_row(sample_id, true_label, raw_output, parsed, model_name, versions,
              prompt_name, p_hash, dataset_version, generation_parameters,
              parser_error=None) -> dict:
    success = parsed not in (None, "Unknown") and parser_error is None
    return {
        "prediction_id": make_prediction_id(sample_id, model_name, p_hash, dataset_version),
        "sample_id": int(sample_id),
        "model_name": model_name,
        "model_version": versions["model_version"],
        "tokenizer_version": versions["tokenizer_version"],
        "prompt_name": prompt_name,
        "prompt_hash": p_hash,
        "dataset_version": dataset_version,
        "true_label": true_label,
        "raw_model_output": raw_output,
        "parsed_prediction": parsed,
        "parser_success": bool(success),
        "parser_error": parser_error,
        "generation_parameters": json.dumps(generation_parameters, sort_keys=True),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
