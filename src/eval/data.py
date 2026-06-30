"""Dataset loading for the eval harness."""
import numpy as np
import pandas as pd
from datasets import Dataset

from src.config import CSV_FILE_PATH, MASTER_CORPUS_PATH

COLS = ["SampleId", "ArticleTitle", "Abstract", "BroadCategory"]


def load_dataframe(csv_path: str = CSV_FILE_PATH, limit: int | None = None) -> pd.DataFrame:
    """Load and dedup the PubMed dataset, assigning a stable SampleId.

    SampleId is assigned on the post-dedup, original row order so it is stable
    across runs (used as the cache key).
    """
    df = pd.read_csv(csv_path)
    df = df.drop_duplicates(subset=["ArticleTitle", "Abstract"]).reset_index(drop=True)
    df["SampleId"] = range(len(df))
    if limit is not None:
        # Stratified-ish small sample: take the first `limit` rows per class so a
        # smoke test still touches every class.
        per = max(1, limit // df["BroadCategory"].nunique())
        df = df.groupby("BroadCategory", group_keys=False).head(per).reset_index(drop=True)
    return df


def load_primary(limit: int | None = None) -> pd.DataFrame:
    """The ~1909 representative evaluation dataset (Phases 2-5, 7)."""
    return load_dataframe(CSV_FILE_PATH, limit=limit)


def load_master(limit: int | None = None) -> pd.DataFrame:
    """The ~10k master corpus (Phase 6). Duplicates may exist by design; SampleId
    is assigned per-row so each occurrence is independently addressable."""
    df = pd.read_csv(MASTER_CORPUS_PATH).reset_index(drop=True)
    df["SampleId"] = range(len(df))
    if limit is not None:
        per = max(1, limit // df["BroadCategory"].nunique())
        df = df.groupby("BroadCategory", group_keys=False).head(per).reset_index(drop=True)
    return df


def stratified_resamples(pred_df, n_datasets=30, per_class=380, seed=42, labels=None):
    """Yield (dataset_index, sample_id_list) for Phase 6.

    Each resample draws `per_class` sample_ids per class (overlap across resamples
    allowed) from a cached prediction frame (columns: sample_id, true_label).
    With-replacement only if a class has fewer than `per_class` available.
    """
    rng = np.random.default_rng(seed)
    labels = labels or sorted(pred_df["true_label"].unique())
    by_class = {cls: pred_df.loc[pred_df["true_label"] == cls, "sample_id"].to_numpy()
                for cls in labels}
    for di in range(n_datasets):
        ids = []
        for cls in labels:
            pool = by_class[cls]
            replace = len(pool) < per_class
            ids.extend(rng.choice(pool, size=per_class, replace=replace).tolist())
        yield di, ids


def to_hf_dataset(df: pd.DataFrame) -> Dataset:
    return Dataset.from_pandas(df[COLS], preserve_index=False)
