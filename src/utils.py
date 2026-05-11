"""
Utility functions for the Causal Forest diploma project.
Shared constants, paths, and helper functions used across all modules.
"""

from pathlib import Path

import pandas as pd
import numpy as np


# === Project Paths ===
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "top_regions_12_02.csv"
PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_DATA_PATH = PROCESSED_DIR / "processed_dataset.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"


# === Constants ===
RANDOM_STATE = 42
TEST_SIZE = 0.3

# Treatment column name
TREATMENT_COL = "asp_received"

# Modeling target: composite social-need targeting score (higher = more need)
OUTCOME_COL = "targeting_score"

# Vulnerability level mapping (handles both Latin and Cyrillic first letters)
VULNERABILITY_MAP = {
    "A": 1, "А": 1,  # Latin A / Cyrillic А
    "B": 2, "В": 2,  # Latin B / Cyrillic В
    "C": 3, "С": 3,  # Latin C / Cyrillic С
    "D": 4, "Д": 4, "D": 4,
    "E": 5, "Е": 5,  # Latin E / Cyrillic Е
}

# Covariates for the Causal Forest model
COVARIATE_COLS = [
    "FAMILY_CNT",
    "HEAD_AGE",
    "HEAD_INCOME",
    "IS_ABLE",
    "IS_WORKING",
    "min_living_price",
    "DEBT_PASTDUE_VALUE",
    "vulnerability_level",
    "region_code",
    "points",
    "score_filtr1",
    "score_filtr2",
    "score_filtr3",
    "score_filtr4",
    "score_filtr5",
    "score_filtr6",
    "score_filtr7",
    "score_filtr8",
]

# Columns to exclude from covariates (treatment, outcome, IDs, leakage)
LEAKAGE_COLS = [
    "FAMILY_ID",
    "ASP_AMOUNT",
    "DATE_ASP",
    "HISTORY_DATE",
    "OBLAST",
    "FAMILY_CATEGORY",
    TREATMENT_COL,
    OUTCOME_COL,
    "outcome_proxy",
]


def ensure_dirs():
    """Create all output directories if they don't exist."""
    for d in [PROCESSED_DIR, FIGURES_DIR, TABLES_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def load_raw_data() -> pd.DataFrame:
    """Load the raw dataset with correct encoding."""
    return pd.read_csv(RAW_DATA_PATH, encoding="cp1251", sep=";")


def load_processed_data() -> pd.DataFrame:
    """Load the processed dataset."""
    return pd.read_csv(PROCESSED_DATA_PATH)


def save_figure(fig, filename: str, dpi: int = 150):
    """Save a matplotlib figure to the figures directory."""
    ensure_dirs()
    fig.savefig(FIGURES_DIR / filename, dpi=dpi, bbox_inches="tight")
    print(f"  Saved figure: {FIGURES_DIR / filename}")


def save_table(df: pd.DataFrame, filename: str):
    """Save a dataframe to the tables directory as CSV."""
    ensure_dirs()
    df.to_csv(TABLES_DIR / filename, index=True, encoding="utf-8-sig")
    print(f"  Saved table: {TABLES_DIR / filename}")
