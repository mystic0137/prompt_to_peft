"""Build a QLoRA SFT chat dataset from the PubMed corpus.

Each example is a chat: system = V3 prompt, user = title/abstract,
assistant = "Answer: <letter>". When a target class is given, the training set is
rebalanced to emphasize the target class and its top confusion partner so the
adapter learns the boundary the prompt could not. Splits are deterministic.
"""
import json
import os

import pandas as pd

from src.config import CSV_FILE_PATH, DATASET_DIR, LABEL_MAP
from src.eval.prompts import SYSTEM_V3

NAME_TO_LETTER = {v: k for k, v in LABEL_MAP.items()}
SEED = 42


def _to_chat(row) -> dict:
    letter = NAME_TO_LETTER[row["BroadCategory"]]
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_V3.strip()},
            {"role": "user", "content": f"Title: {row['ArticleTitle']}\nAbstract: {row['Abstract']}"},
            {"role": "assistant", "content": f"Answer: {letter}"},
        ]
    }


def build(target_class: str | None = None, confusion_partner: str | None = None,
          oversample: int = 2, val_frac: float = 0.1, limit: int | None = None,
          out_dir: str = DATASET_DIR):
    df = pd.read_csv(CSV_FILE_PATH).drop_duplicates(subset=["ArticleTitle", "Abstract"])
    df = df[df["BroadCategory"].isin(LABEL_MAP.values())].reset_index(drop=True)
    if limit is not None:
        df = df.groupby("BroadCategory", group_keys=False).head(max(1, limit // 5)).reset_index(drop=True)

    # Deterministic shuffle + per-class val split (keeps val balanced).
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    val = df.groupby("BroadCategory", group_keys=False).sample(frac=val_frac, random_state=SEED)
    train = df.drop(val.index)

    # Rebalance: duplicate target-class (and its confusion partner) train rows.
    if target_class:
        boost_classes = [c for c in [target_class, confusion_partner] if c]
        boost = train[train["BroadCategory"].isin(boost_classes)]
        train = pd.concat([train] + [boost] * (oversample - 1), ignore_index=True)
        train = train.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for split_name, split_df in [("train", train), ("val", val)]:
        path = os.path.join(out_dir, f"sft_{split_name}.jsonl")
        with open(path, "w") as f:
            for _, row in split_df.iterrows():
                f.write(json.dumps(_to_chat(row)) + "\n")
        paths[split_name] = path
        print(f"[{split_name}] {len(split_df)} examples -> {path}")
        print(split_df["BroadCategory"].value_counts().to_string())

    return paths


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-class", default=None)
    parser.add_argument("--confusion-partner", default=None)
    parser.add_argument("--oversample", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    build(target_class=args.target_class, confusion_partner=args.confusion_partner,
          oversample=args.oversample, limit=args.limit)
