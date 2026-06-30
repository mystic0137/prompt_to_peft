import os

# ------------------ Repo paths ------------------ #
# Anchor everything to the repo root so paths resolve regardless of CWD
# (notebooks run from notebooks/experiments, CLI runs from repo root).
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load repo-root .env (PUBMED_API_KEY, optionally EMAIL/HF_TOKEN) if present.
try:
    from dotenv import load_dotenv

    load_dotenv(os.path.join(REPO_ROOT, ".env"))
except Exception:  # noqa: BLE001 - dotenv is optional
    pass

# ------------------ Data collection ------------------ #
MODE = "FAST"
EMAIL = os.getenv("EMAIL", "research@example.com")
PUBMED_API_KEY = os.getenv("PUBMED_API_KEY")  # NCBI key raises rate limit to 10 req/s
TARGET_PER_CAT = 400
FILE_NAME = "pubmed_cleaned_diverse.csv"

# Dataset lives under csv_files/dataset/ (collection writes here, eval reads here).
DATASET_DIR = os.path.join(REPO_ROOT, "csv_files", "dataset")
CSV_FILE_PATH = os.path.join(DATASET_DIR, FILE_NAME)

# Master corpus (~10k papers) for dataset-construction sensitivity (Phase 6).
MASTER_CORPUS_PATH = os.path.join(DATASET_DIR, "pubmed_master_10k.csv")

# Dataset version identifiers (recorded in the prediction cache for reproducibility).
PRIMARY_DATASET_VERSION = "pubmed_cleaned_diverse_v1"   # the ~1909 representative set
MASTER_DATASET_VERSION = "pubmed_master_10k_v1"         # the ~10k sensitivity corpus

# ------------------ Models ------------------ #
MODELS_DIR = os.path.join(REPO_ROOT, "models")
DOWNLOADED_DIR = os.path.join(MODELS_DIR, "downloaded")
FINETUNED_DIR = os.path.join(MODELS_DIR, "finetuned")

# ------------------ Eval outputs ------------------ #
RESULTS_DIR = os.path.join(REPO_ROOT, "csv_files", "results")

# ------------------ Research artifact tree (Phases 1-11) ------------------ #
DATA_DIR = os.path.join(REPO_ROOT, "data")           # CSVs + prediction cache
FIGURES_DIR = os.path.join(REPO_ROOT, "figures")     # Phase 9 plots
REPORTS_DIR = os.path.join(REPO_ROOT, "reports")     # Phase 10 report
METADATA_DIR = os.path.join(REPO_ROOT, "metadata")   # manifest
LOGS_DIR = os.path.join(REPO_ROOT, "logs")
RESEARCH_DIR = os.path.join(REPO_ROOT, "research")   # Phase 11 packaged bundle

PREDICTIONS_PARQUET = os.path.join(DATA_DIR, "predictions.parquet")

# ------------------ Classification schema ------------------ #
# Letter -> canonical class name. The dataset's BroadCategory column uses the
# class names; prompts and extractors use the letters.
LABEL_MAP = {
    "A": "Experimental Studies",
    "B": "Observational Studies",
    "C": "Reviews",
    "D": "Meta-analysis",
    "E": "Case Reports",
}
LABELS = list(LABEL_MAP.values())
