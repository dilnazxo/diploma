"""
Preprocessing module for Causal Forest diploma project.

This script:
1. Loads the raw dataset (top_regions_12_02.csv).
2. Creates treatment variable (asp_received).
3. Encodes FAMILY_CATEGORY into vulnerability_level (A=1..E=5).
4. Encodes OBLAST into region_code.
5. Constructs a composite TARGETING_SCORE reflecting social need.
6. Converts numeric columns safely, handles missing values.
7. Removes leakage/irrelevant columns.
8. Saves processed dataset and preprocessing summary.

MODELING OBJECTIVE:
The targeting score is designed so that households with HIGHER social need
(lower income, higher vulnerability, higher debt, larger family, lower
employment stability) receive HIGHER scores. This aligns the model's
priority scores with the real ASP policy goal of supporting vulnerable
households.
"""

import pandas as pd
import numpy as np

from utils import (
    PROJECT_ROOT,
    RAW_DATA_PATH,
    PROCESSED_DIR,
    PROCESSED_DATA_PATH,
    TABLES_DIR,
    TREATMENT_COL,
    OUTCOME_COL,
    VULNERABILITY_MAP,
    COVARIATE_COLS,
    RANDOM_STATE,
    ensure_dirs,
    load_raw_data,
    save_table,
)


def create_treatment_variable(df: pd.DataFrame) -> pd.Series:
    """
    Create binary treatment variable.
    asp_received = 1 if ASP_AMOUNT is not missing and > 0, else 0.
    """
    asp_amount = pd.to_numeric(df["ASP_AMOUNT"], errors="coerce")
    treatment = ((asp_amount.notna()) & (asp_amount > 0)).astype(int)
    return treatment


def encode_vulnerability_level(series: pd.Series) -> pd.Series:
    """
    Encode FAMILY_CATEGORY into numeric vulnerability level.
    A=1 (lowest vulnerability), B=2, C=3, D=4, E=5 (highest vulnerability).
    Handles both Latin and Cyrillic first letters.
    """
    first_letter = series.astype(str).str.strip().str[0].str.upper()
    return first_letter.map(VULNERABILITY_MAP)


def encode_region(series: pd.Series) -> pd.Series:
    """Encode OBLAST as integer codes."""
    return pd.Categorical(series).codes


def create_proxy_outcome(df: pd.DataFrame) -> pd.Series:
    """
    Create proxy outcome variable (kept for backward compatibility).
    AVG_INCOME_OPV as raw income per capita.
    """
    outcome = pd.to_numeric(df["AVG_INCOME_OPV"], errors="coerce").fillna(0)
    return outcome


def create_targeting_score(df: pd.DataFrame) -> pd.Series:
    """
    Create a composite TARGETING SCORE reflecting household social need.

    Higher score = higher social need = should be prioritised for ASP.

    Components (each normalised to [0, 1] using rank-based percentile scaling):
      1. Income need     — lower AVG_INCOME_OPV  → higher score  (inverted)
      2. Vulnerability   — higher vulnerability_level → higher score
      3. Debt burden     — higher DEBT_PASTDUE_VALUE  → higher score
      4. Family size     — larger FAMILY_CNT          → higher score
      5. Employment need — fewer IS_WORKING members   → higher score (inverted)
      6. Ability need    — fewer IS_ABLE members      → higher score (inverted)
      7. Scoring points  — lower points               → higher score (inverted)
         (higher points in the scoring system correlate with lower need)

    Weights reflect policy relevance:
      income_need  : 0.25  (central poverty indicator)
      vulnerability: 0.25  (official ASP categorisation)
      debt_burden  : 0.15
      family_size  : 0.10
      employ_need  : 0.10
      ability_need : 0.05
      points_need  : 0.10

    The final score is scaled to [0, 100] for interpretability.
    """
    def _rank_pct(s):
        """Rank-based percentile normalisation to [0, 1]."""
        return s.rank(method="average", pct=True)

    # --- Components ---
    income = pd.to_numeric(df["AVG_INCOME_OPV"], errors="coerce").fillna(0)
    income_need = 1.0 - _rank_pct(income)  # lower income → higher need

    vuln = df["vulnerability_level"] if "vulnerability_level" in df.columns else pd.Series(3, index=df.index)
    vuln_need = _rank_pct(vuln)

    debt = pd.to_numeric(df.get("DEBT_PASTDUE_VALUE", 0), errors="coerce").fillna(0)
    debt_need = _rank_pct(debt)

    family = pd.to_numeric(df.get("FAMILY_CNT", 1), errors="coerce").fillna(1)
    family_need = _rank_pct(family)

    working = pd.to_numeric(df.get("IS_WORKING", 0), errors="coerce").fillna(0)
    employ_need = 1.0 - _rank_pct(working)  # fewer working → higher need

    able = pd.to_numeric(df.get("IS_ABLE", 0), errors="coerce").fillna(0)
    ability_need = 1.0 - _rank_pct(able)  # fewer able → higher need

    pts = pd.to_numeric(df.get("points", 0), errors="coerce").fillna(0)
    points_need = 1.0 - _rank_pct(pts)  # lower points → higher need

    # --- Weighted composite ---
    score = (
        0.25 * income_need
        + 0.25 * vuln_need
        + 0.15 * debt_need
        + 0.10 * family_need
        + 0.10 * employ_need
        + 0.05 * ability_need
        + 0.10 * points_need
    )

    # Scale to [0, 100]
    score = score * 100.0

    return score


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full preprocessing pipeline.

    Returns a clean dataframe ready for Causal Forest modeling.
    """
    processed = df.copy()

    # --- Step 1: Create treatment variable ---
    processed[TREATMENT_COL] = create_treatment_variable(processed)

    # --- Step 2: Encode vulnerability level ---
    processed["vulnerability_level"] = encode_vulnerability_level(
        processed["FAMILY_CATEGORY"]
    )

    # --- Step 3: Encode region ---
    processed["region_code"] = encode_region(processed["OBLAST"])

    # --- Step 4: Create outcome variables ---
    processed["outcome_proxy"] = create_proxy_outcome(processed)
    processed[OUTCOME_COL] = create_targeting_score(processed)

    # --- Step 5: Convert numeric columns safely ---
    numeric_candidates = [
        "FAMILY_CNT", "HEAD_AGE", "HEAD_INCOME", "AVG_INCOME_OPV",
        "DEBT_PASTDUE_VALUE", "IS_ABLE", "IS_WORKING", "ASP_AMOUNT",
        "min_price", "min_living_price", "points",
        "score_filtr1", "score_filtr2", "score_filtr3", "score_filtr4",
        "score_filtr5", "score_filtr6", "score_filtr7", "score_filtr8",
    ]
    for col in numeric_candidates:
        if col in processed.columns:
            processed[col] = pd.to_numeric(processed[col], errors="coerce")

    # --- Step 6: Select relevant columns ---
    keep_cols = (
        ["FAMILY_ID", TREATMENT_COL, OUTCOME_COL, "outcome_proxy",
         "ASP_AMOUNT", "OBLAST"]
        + COVARIATE_COLS
    )
    # Only keep columns that exist
    keep_cols = [c for c in keep_cols if c in processed.columns]
    clean_df = processed[keep_cols].copy()

    # --- Step 7: Handle missing values ---
    # HEAD_AGE: fill with median
    if "HEAD_AGE" in clean_df.columns:
        clean_df["HEAD_AGE"] = clean_df["HEAD_AGE"].fillna(
            clean_df["HEAD_AGE"].median()
        )

    # DEBT_PASTDUE_VALUE: fill with 0 (no debt assumed if missing)
    if "DEBT_PASTDUE_VALUE" in clean_df.columns:
        clean_df["DEBT_PASTDUE_VALUE"] = clean_df["DEBT_PASTDUE_VALUE"].fillna(0)

    # vulnerability_level: fill with mode
    if "vulnerability_level" in clean_df.columns:
        mode_val = clean_df["vulnerability_level"].mode()
        if len(mode_val) > 0:
            clean_df["vulnerability_level"] = clean_df["vulnerability_level"].fillna(
                mode_val.iloc[0]
            )

    # Remaining numeric columns: fill with 0
    numeric_cols = clean_df.select_dtypes(include=[np.number]).columns
    clean_df[numeric_cols] = clean_df[numeric_cols].fillna(0)

    return clean_df


def generate_preprocessing_summary(raw_df: pd.DataFrame, processed_df: pd.DataFrame) -> pd.DataFrame:
    """Generate a summary table comparing raw and processed data."""
    summary = pd.DataFrame({
        "Metric": [
            "Raw rows",
            "Raw columns",
            "Processed rows",
            "Processed columns",
            "Treatment = 1 (ASP received)",
            "Treatment = 0 (no ASP)",
            "Treatment share (%)",
            "Missing values in processed (total)",
            "Targeting score mean",
            "Targeting score std",
        ],
        "Value": [
            raw_df.shape[0],
            raw_df.shape[1],
            processed_df.shape[0],
            processed_df.shape[1],
            processed_df[TREATMENT_COL].sum(),
            (processed_df[TREATMENT_COL] == 0).sum(),
            round(processed_df[TREATMENT_COL].mean() * 100, 2),
            processed_df.isna().sum().sum(),
            round(processed_df[OUTCOME_COL].mean(), 2),
            round(processed_df[OUTCOME_COL].std(), 2),
        ],
    })
    return summary


def main():
    """Run the full preprocessing pipeline."""
    ensure_dirs()

    print("=" * 60)
    print("PREPROCESSING PIPELINE")
    print("=" * 60)

    # Load raw data
    print("\n[1/4] Loading raw dataset...")
    raw_df = load_raw_data()
    print(f"  Raw dataset shape: {raw_df.shape}")

    # Preprocess
    print("\n[2/4] Preprocessing...")
    processed_df = preprocess(raw_df)
    print(f"  Processed dataset shape: {processed_df.shape}")
    print(f"  Columns: {list(processed_df.columns)}")
    print(f"  Targeting score mean: {processed_df[OUTCOME_COL].mean():.2f}")
    print(f"  Targeting score std:  {processed_df[OUTCOME_COL].std():.2f}")

    # Treatment distribution
    print(f"\n[3/4] Treatment distribution:")
    print(f"  Treated (ASP received): {processed_df[TREATMENT_COL].sum()}")
    print(f"  Untreated: {(processed_df[TREATMENT_COL] == 0).sum()}")
    print(f"  Treatment rate: {processed_df[TREATMENT_COL].mean()*100:.2f}%")

    # Save
    print("\n[4/4] Saving outputs...")
    processed_df.to_csv(PROCESSED_DATA_PATH, index=False, encoding="utf-8-sig")
    print(f"  Saved processed dataset: {PROCESSED_DATA_PATH}")

    summary = generate_preprocessing_summary(raw_df, processed_df)
    save_table(summary.set_index("Metric"), "preprocessing_summary.csv")

    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
