"""Phase 6 collection — build the ~10k master corpus.

Pulls N variations (default 5), each ~400 papers/class, from different result
offsets so variations draw largely different papers (overlap tolerated). Uses an
NCBI API key (PUBMED_API_KEY) for the 10 req/s limit plus a small delay to avoid
throttling. Duplicates are acceptable; a soft floor requires >=370 UNIQUE papers
per class after cleaning, otherwise the class is flagged.

    python -m src.data.collection_master                 # full ~10k pull
    python -m src.data.collection_master --variations 1 --per-cat 10   # tiny smoke
"""
import argparse
import logging
import math
import time

import pandas as pd
from Bio import Entrez
from tqdm import tqdm

from src.config import (EMAIL, MASTER_CORPUS_PATH, PUBMED_API_KEY,
                        TARGET_PER_CAT)
from src.data.cleaning import clean_records

logger = logging.getLogger(__name__)

STUDY_TYPE_MAP = {
    "Experimental Studies": ["Randomized Controlled Trial", "Clinical Trial Protocol", "Comparative Study", "Multicenter Study"],
    "Observational Studies": ["Observational Study", "Evaluation Study"],
    "Reviews": ["Review", "Systematic Review", "Scoping Review"],
    "Meta-analysis": ["Meta-Analysis"],
    "Case Reports": ["Case Reports"],
}
SORT_ORDER = "pub_date"
DATE_RANGE = '("0001/01/01"[Date - Publication] : "2023/12/01"[Date - Publication])'
UNIQUE_FLOOR = 370  # min unique-per-class after cleaning before we flag a shortfall


def _configure_entrez():
    Entrez.email = EMAIL
    if PUBMED_API_KEY:
        Entrez.api_key = PUBMED_API_KEY
    # 10 req/s with key, 3 without; keep a margin to avoid 429s.
    return 0.12 if PUBMED_API_KEY else 0.34


def _fetch_subtype(subtype, target, start_offset, delay):
    """Fetch up to `target` cleaned records for one publication subtype."""
    records, retstart, count = [], start_offset, 0
    query = f'"{subtype}"[Publication Type] AND English[Language] AND {DATE_RANGE}'
    while count < target:
        search = Entrez.read(Entrez.esearch(
            db="pubmed", term=query, retmax=100, retstart=retstart, sort=SORT_ORDER))
        ids = search["IdList"]
        if not ids:
            break
        papers = Entrez.read(Entrez.efetch(
            db="pubmed", id=",".join(ids), rettype="medline", retmode="xml"))
        for article in papers.get("PubmedArticle", []):
            if count >= target:
                break
            body = article["MedlineCitation"]["Article"]
            title = clean_records(body.get("ArticleTitle"))
            abstract = clean_records(" ".join(
                str(at) for at in body.get("Abstract", {}).get("AbstractText", [])))
            if not (title and abstract):
                continue
            pub = body["Journal"]["JournalIssue"]["PubDate"]
            records.append({
                "ArticleTitle": title,
                "ArticleDate": pub.get("Year") or pub.get("MedlineDate", "N/A"),
                "Abstract": abstract,
                "PublicationTypeList": "; ".join(str(pt) for pt in body.get("PublicationTypeList", [])),
                "Subtype": subtype,
            })
            count += 1
        retstart += 100
        time.sleep(delay)
    return records


def fetch_master(n_variations=5, target_per_cat=TARGET_PER_CAT, stride=2000,
                 out_path=MASTER_CORPUS_PATH):
    delay = _configure_entrez()
    all_records = []

    for v in range(n_variations):
        base = v * stride  # different offset window per variation
        for broad_cat, subtypes in tqdm(STUDY_TYPE_MAP.items(), desc=f"variation {v}"):
            quota = math.ceil(target_per_cat / len(subtypes))
            cat_records = []
            for subtype in subtypes:
                remaining = target_per_cat - len(cat_records)
                if remaining <= 0:
                    break
                try:
                    recs = _fetch_subtype(subtype, min(quota, remaining), base, delay)
                except Exception:  # noqa: BLE001 - log and continue with what we have
                    logger.exception("fetch failed: %s (variation %d)", subtype, v)
                    recs = []
                cat_records.extend(recs)
            for r in cat_records[:target_per_cat]:
                all_records.append({**r, "BroadCategory": broad_cat, "Variation": v})

    if not all_records:
        logger.error("No records collected.")
        return None

    df = pd.DataFrame(all_records)
    df = df.sort_values(["BroadCategory", "ArticleTitle", "ArticleDate"]).reset_index(drop=True)
    df.to_csv(out_path, index=False)

    # Report totals and the unique-per-class floor check.
    print(f"\nSaved {len(df)} rows -> {out_path}")
    print("Totals per class:\n" + df["BroadCategory"].value_counts().to_string())
    uniq = df.drop_duplicates(["ArticleTitle", "Abstract"])["BroadCategory"].value_counts()
    print("\nUnique per class (post-clean):\n" + uniq.to_string())
    short = uniq[uniq < UNIQUE_FLOOR]
    if len(short):
        print(f"\n[WARN] classes below unique floor ({UNIQUE_FLOOR}): {short.to_dict()}")
    else:
        print(f"\n[OK] all classes >= {UNIQUE_FLOOR} unique papers")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variations", type=int, default=5)
    parser.add_argument("--per-cat", type=int, default=TARGET_PER_CAT)
    parser.add_argument("--stride", type=int, default=2000)
    args = parser.parse_args()
    fetch_master(n_variations=args.variations, target_per_cat=args.per_cat, stride=args.stride)
