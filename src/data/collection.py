import pandas as pd
import numpy as np
import random
import os
import math
import time
import logging
from Bio import Entrez
from tqdm import tqdm

from src.config import EMAIL, CSV_FILE_PATH, TARGET_PER_CAT, MODE
from src.validation.validate_distribution import validate_category_distribution
from src.data.cleaning import clean_records

os.environ['DISPLAY'] = ''

# ------------------ Config ------------------ #
Entrez.email = EMAIL
SORT_ORDER = 'pub_date'
MODE = os.getenv("MODE")

SEED = 42

STUDY_TYPE_MAP = {
    "Experimental Studies": ["Randomized Controlled Trial", "Clinical Trial Protocol", "Comparative Study", "Multicenter Study"],
    "Observational Studies": ["Observational Study", "Evaluation Study"],
    "Reviews": ["Review", "Systematic Review", "Scoping Review"],
    "Meta-analysis": ["Meta-Analysis"],
    "Case Reports": ["Case Reports"]
}

# ------------------ Logging Setup ------------------ #
def setup_logging(mode="FAST"):
    if mode == "DEV":
        logging.basicConfig(
            level=logging.INFO,
            format="%(levelname)s - %(message)s"
        )
    else:
        logging.basicConfig(level=logging.ERROR)

setup_logging(MODE)
logger = logging.getLogger(__name__)

# ------------------ Core ------------------ #
def fetch_and_process():
    np.random.seed(SEED)
    random.seed(SEED)

    all_records = []

    for broad_cat, subtypes in tqdm(STUDY_TYPE_MAP.items(), desc="▶ Categories"):
        cat_records = []
        quota_per_subtype = math.ceil(TARGET_PER_CAT / len(subtypes))

        for subtype in tqdm(subtypes, desc=f"  ▸ {broad_cat}", leave=False):
            total_remaining = TARGET_PER_CAT - len(cat_records)
            if total_remaining <= 0:
                break

            subtype_target = min(quota_per_subtype, total_remaining)
            subtype_count = 0
            retstart = SEED

            pbar = tqdm(total=subtype_target, desc=f"    • {subtype}", leave=False)

            try:
                while subtype_count < subtype_target:
                    # UPDATED: Query logic remains same, but we add 'sort' to the search below
                    query = f'"{subtype}"[Publication Type] AND English[Language] AND ("0001/01/01"[Date - Publication] : "2023/12/01"[Date - Publication])'

                    # REPRODUCIBILITY UPDATE: Added sort=SORT_ORDER
                    search_results = Entrez.read(
                        Entrez.esearch(db="pubmed", term=query, retmax=100, retstart=retstart, sort=SORT_ORDER)
                    )
                    ids = search_results["IdList"]

                    if not ids:
                        break

                    papers = Entrez.read(
                        Entrez.efetch(db="pubmed", id=",".join(ids), rettype="medline", retmode="xml")
                    )

                    for article in papers.get('PubmedArticle', []):
                        if subtype_count >= subtype_target:
                            break

                        citation = article['MedlineCitation']
                        article_body = citation['Article']

                        # Cleaning handled by your external module
                        title = clean_records(article_body.get('ArticleTitle'))
                        abstract_text = " ".join(
                            [str(at) for at in article_body.get('Abstract', {}).get('AbstractText', [])]
                        )
                        abstract = clean_records(abstract_text)

                        pub_date = article_body['Journal']['JournalIssue']['PubDate']
                        date = pub_date.get('Year') or pub_date.get('MedlineDate', 'N/A')

                        if title and abstract:
                            cat_records.append({
                                "ArticleTitle": title,
                                "ArticleDate": date,
                                "Abstract": abstract,
                                "PublicationTypeList": "; ".join(
                                    [str(pt) for pt in article_body.get('PublicationTypeList', [])]
                                ),
                                "BroadCategory": broad_cat,
                                "Subtype": subtype
                            })
                            subtype_count += 1
                            pbar.update(1)

                    retstart += 100
                    time.sleep(0.3)

            except Exception:
                logger.exception("Error fetching %s at offset %d", subtype, retstart)

            finally:
                pbar.close()

        all_records.extend(cat_records[:TARGET_PER_CAT])

    # ------------------ Save ------------------ #
    if all_records:
        df = pd.DataFrame(all_records)
        
        # REPRODUCIBILITY UPDATE: Sort by title and date before saving
        # This prevents minor network-induced order changes from affecting the CSV hash
        df = df.sort_values(by=["ArticleTitle", "ArticleDate"]).reset_index(drop=True)
        
        df.to_csv(CSV_FILE_PATH, index=False)

        print("\n✅ Extraction Complete")
        print(f"Saved to: {CSV_FILE_PATH}")

        if validate_category_distribution(
            df,
            expected_categories=list(STUDY_TYPE_MAP.keys())
        ):
            print("✅ Validation passed")

    else:
        logger.error("No records collected.")

# ------------------ Run ------------------ #
if __name__ == "__main__":
    start_time = time.perf_counter()
    fetch_and_process()
    end_time = time.perf_counter()

    print(f"\nTime taken: {end_time - start_time:.2f} seconds")