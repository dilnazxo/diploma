"""
DR-Learner (Double Robust Learner) — Comparison Method.

This script implements the DR-Learner as a second causal ML method for comparison
with the Causal Forest (CausalForestDML) main method.

It uses the SAME treatment, outcome, and X features as Causal Forest to ensure
a fair comparison.

Stabilization applied (the dataset has only 0.87% treated):
- Y is winsorized at 1st and 99th percentiles to remove extreme outliers.
- X is standardized (zero mean, unit variance) to improve model numerics.
- Propensity scores are clipped via min_propensity to avoid division by ~0.

Method: econml.dr.DRLearner
Treatment: asp_received (binary)
Outcome: targeting_score (composite social-need score, higher = more need)
X features: 18 covariates (see results/tables/model_features.csv)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils import (
    PROCESSED_DATA_PATH,
    TABLES_DIR,
    FIGURES_DIR,
    TREATMENT_COL,
    OUTCOME_COL,
    RANDOM_STATE,
    ensure_dirs,
    save_figure,
    save_table,
)

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from scipy.stats import mstats
from econml.dr import DRLearner

# ---- Stabilization constants ----
WINSOR_LOWER = 0.01   # 1st percentile
WINSOR_UPPER = 0.99   # 99th percentile
MIN_PROPENSITY = 0.01 # clip propensity scores away from 0 and 1


def load_data():
    """Load processed dataset and feature list."""
    print("[1/6] Loading data...")
    df = pd.read_csv(PROCESSED_DATA_PATH)
    print(f"  Dataset shape: {df.shape}")

    # Load feature list (same as Causal Forest)
    features_df = pd.read_csv(TABLES_DIR / "model_features.csv")
    feature_names = features_df["feature_name"].tolist()

    # Safety check: remove leakage columns
    leakage = {"ASP_AMOUNT", "DATE_ASP", TREATMENT_COL, OUTCOME_COL, "FAMILY_ID", "OBLAST"}
    feature_names = [f for f in feature_names if f not in leakage]

    print(f"  Features ({len(feature_names)}): {feature_names}")
    print(f"  Treatment: {TREATMENT_COL}")
    print(f"  Outcome: {OUTCOME_COL}")
    print(f"  Confirm ASP_AMOUNT NOT in features: {'ASP_AMOUNT' not in feature_names}")
    print(f"  Confirm DATE_ASP NOT in features:   {'DATE_ASP' not in feature_names}")

    return df, feature_names


def prepare_data(df, feature_names):
    """Prepare Y, T, X arrays — same observations as Causal Forest."""
    print("\n[2/6] Preparing data...")

    # Select needed columns
    model_cols = [TREATMENT_COL, OUTCOME_COL] + feature_names
    group_cols = ["vulnerability_level", "region_code", "IS_WORKING"]
    extra_cols = [c for c in group_cols if c in df.columns and c not in model_cols]
    keep_cols = model_cols + extra_cols
    if "FAMILY_ID" in df.columns:
        keep_cols = ["FAMILY_ID"] + keep_cols

    df_model = df[keep_cols].dropna(subset=model_cols).copy()

    Y_raw = df_model[OUTCOME_COL].values.copy()
    T = df_model[TREATMENT_COL].values.astype(int)
    X_raw = df_model[feature_names].values.copy()

    print(f"  Observations: {len(df_model)}")
    print(f"  Treated: {T.sum()} ({T.mean()*100:.2f}%)")
    print(f"  Control: {(T == 0).sum()}")

    # ---- Diagnostics on raw Y ----
    print(f"\n  --- Raw Y diagnostics ---")
    print(f"  min:    {Y_raw.min():,.2f}")
    print(f"  max:    {Y_raw.max():,.2f}")
    print(f"  mean:   {Y_raw.mean():,.2f}")
    print(f"  median: {np.median(Y_raw):,.2f}")
    print(f"  std:    {Y_raw.std():,.2f}")
    print(f"  p1:     {np.percentile(Y_raw, 1):,.2f}")
    print(f"  p99:    {np.percentile(Y_raw, 99):,.2f}")

    # ---- Winsorize Y ----
    p1 = np.percentile(Y_raw, WINSOR_LOWER * 100)
    p99 = np.percentile(Y_raw, WINSOR_UPPER * 100)
    Y = np.clip(Y_raw, p1, p99)
    print(f"\n  --- Winsorized Y (clipped to [{p1:,.0f}, {p99:,.0f}]) ---")
    print(f"  min:    {Y.min():,.2f}")
    print(f"  max:    {Y.max():,.2f}")
    print(f"  mean:   {Y.mean():,.2f}")
    print(f"  std:    {Y.std():,.2f}")

    # ---- Standardize X ----
    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)
    print(f"\n  X standardized: mean~0, std~1")
    print(f"  X min: {X.min():.2f}, X max: {X.max():.2f}")

    return Y, Y_raw, T, X, X_raw, df_model, feature_names, scaler


def fit_dr_learner(Y, T, X):
    """
    Fit DR-Learner (Double Robust Learner) using EconML.

    DRLearner is a meta-learner that uses:
    - model_regression: predicts outcome Y from (X, T) — outcome nuisance
    - model_propensity: predicts treatment T from X — propensity score
    - model_final: estimates CATE from X using doubly-robust scores

    Stabilization: min_propensity clips propensity scores away from 0 and 1
    to prevent the inverse-propensity weights from exploding.
    """
    print("\n[3/6] Fitting DR-Learner...")
    print("  - model_regression: RandomForestRegressor (n_estimators=200)")
    print("  - model_propensity: RandomForestClassifier (n_estimators=200)")
    print("  - model_final: RandomForestRegressor (n_estimators=100)")
    print(f"  - min_propensity: {MIN_PROPENSITY} (propensity score clipping)")
    print("  - cv=5 (cross-fitting)")

    dr_learner = DRLearner(
        model_regression=RandomForestRegressor(
            n_estimators=200,
            max_depth=None,
            min_samples_leaf=10,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        model_propensity=RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_leaf=10,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        model_final=RandomForestRegressor(
            n_estimators=100,
            max_depth=None,
            min_samples_leaf=20,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        min_propensity=MIN_PROPENSITY,
        cv=5,
        random_state=RANDOM_STATE,
    )

    print("  Fitting... (this may take a few minutes)")
    dr_learner.fit(Y=Y, T=T, X=X)
    print("  DR-Learner fitted successfully.")

    return dr_learner


def estimate_effects(dr_learner, X, df_model, feature_names):
    """Estimate individual priority scores from DR-Learner."""
    print("\n[4/6] Estimating priority scores...")

    # Individual CATE
    cate = dr_learner.effect(X)
    if cate.ndim > 1:
        cate = cate.flatten()

    ate = cate.mean()

    # Confidence interval for ATE
    try:
        ate_inf = dr_learner.ate_inference(X=X)
        ate_ci_lower = ate_inf.conf_int()[0][0]
        ate_ci_upper = ate_inf.conf_int()[1][0]
        ate_stderr = ate_inf.stderr[0]
    except Exception:
        ate_stderr = cate.std() / np.sqrt(len(cate))
        ate_ci_lower = ate - 1.96 * ate_stderr
        ate_ci_upper = ate + 1.96 * ate_stderr

    print(f"\n  === DR-LEARNER RESULTS (stabilized) ===")
    print(f"  ATE: {ate:,.2f}")
    print(f"  ATE 95% CI: [{ate_ci_lower:,.2f}, {ate_ci_upper:,.2f}]")
    print(f"  CATE mean:   {cate.mean():,.2f}")
    print(f"  CATE median: {np.median(cate):,.2f}")
    print(f"  CATE std:    {cate.std():,.2f}")
    print(f"  CATE range:  [{cate.min():,.2f}, {cate.max():,.2f}]")
    print(f"  CATE p1:     {np.percentile(cate, 1):,.2f}")
    print(f"  CATE p99:    {np.percentile(cate, 99):,.2f}")
    print(f"  Positive CATE: {(cate > 0).sum()} ({(cate > 0).mean()*100:.1f}%)")
    print(f"  Negative CATE: {(cate < 0).sum()} ({(cate < 0).mean()*100:.1f}%)")

    # Add CATE to dataframe
    df_model = df_model.copy()
    df_model["dr_priority_score"] = cate

    # Summary dict
    summary = {
        "method": "DR-Learner",
        "ATE": ate,
        "ATE_CI_lower": ate_ci_lower,
        "ATE_CI_upper": ate_ci_upper,
        "ATE_stderr": ate_stderr,
        "mean_score": cate.mean(),
        "median_score": np.median(cate),
        "min_score": cate.min(),
        "max_score": cate.max(),
        "std_score": cate.std(),
        "N_positive_score": int((cate > 0).sum()),
        "positive_score_share_pct": (cate > 0).mean() * 100,
        "N_negative_score": int((cate < 0).sum()),
        "N_observations": len(cate),
        "N_treated": int(df_model[TREATMENT_COL].sum()),
        "N_control": int((df_model[TREATMENT_COL] == 0).sum()),
    }

    return df_model, cate, summary


def save_debug_report(Y_raw, Y, T, X_raw, X, cate, feature_names):
    """Save a debug report with diagnostics."""
    rows = [
        ("Y_raw_min", Y_raw.min()),
        ("Y_raw_max", Y_raw.max()),
        ("Y_raw_mean", Y_raw.mean()),
        ("Y_raw_median", np.median(Y_raw)),
        ("Y_raw_std", Y_raw.std()),
        ("Y_raw_p1", np.percentile(Y_raw, 1)),
        ("Y_raw_p99", np.percentile(Y_raw, 99)),
        ("Y_winsorized_min", Y.min()),
        ("Y_winsorized_max", Y.max()),
        ("Y_winsorized_mean", Y.mean()),
        ("Y_winsorized_std", Y.std()),
        ("X_raw_min", X_raw.min()),
        ("X_raw_max", X_raw.max()),
        ("X_standardized_min", X.min()),
        ("X_standardized_max", X.max()),
        ("treatment_rate_pct", T.mean() * 100),
        ("min_propensity_clip", MIN_PROPENSITY),
        ("winsor_lower_pct", WINSOR_LOWER * 100),
        ("winsor_upper_pct", WINSOR_UPPER * 100),
        ("CATE_min", cate.min()),
        ("CATE_max", cate.max()),
        ("CATE_mean", cate.mean()),
        ("CATE_median", np.median(cate)),
        ("CATE_std", cate.std()),
        ("CATE_p1", np.percentile(cate, 1)),
        ("CATE_p99", np.percentile(cate, 99)),
        ("N_positive_CATE", int((cate > 0).sum())),
        ("N_negative_CATE", int((cate < 0).sum())),
        ("N_features", len(feature_names)),
        ("features", "; ".join(feature_names)),
        ("ASP_AMOUNT_in_features", "ASP_AMOUNT" in feature_names),
        ("DATE_ASP_in_features", "DATE_ASP" in feature_names),
    ]
    debug_df = pd.DataFrame(rows, columns=["Metric", "Value"])
    debug_df.to_csv(TABLES_DIR / "dr_learner_debug_report.csv",
                    index=False, encoding="utf-8-sig")
    print(f"  Saved: {TABLES_DIR / 'dr_learner_debug_report.csv'}")


def save_results(df_model, cate, summary, feature_names):
    """Save all DR-Learner results."""
    print("\n[6/6] Saving results...")
    ensure_dirs()

    # 1. Full results
    results_cols = [TREATMENT_COL, OUTCOME_COL, "dr_priority_score"]
    if "FAMILY_ID" in df_model.columns:
        results_cols = ["FAMILY_ID"] + results_cols
    for gc in ["vulnerability_level", "region_code", "IS_WORKING"]:
        if gc in df_model.columns:
            results_cols.append(gc)
    df_results = df_model[results_cols].copy()
    df_results.to_csv(TABLES_DIR / "dr_learner_results.csv", index=False, encoding="utf-8-sig")
    print(f"  Saved: {TABLES_DIR / 'dr_learner_results.csv'}")

    # 2. Summary table
    summary_df = pd.DataFrame([summary])
    summary_df.to_csv(TABLES_DIR / "dr_learner_summary.csv", index=False, encoding="utf-8-sig")
    print(f"  Saved: {TABLES_DIR / 'dr_learner_summary.csv'}")

    # 3. Subgroup tables
    if "region_code" in df_model.columns:
        by_region = df_model.groupby("region_code")["dr_priority_score"].agg(
            ["mean", "std", "count"]
        ).round(2)
        by_region.columns = ["mean_score", "std_score", "count"]
        by_region.to_csv(TABLES_DIR / "dr_learner_by_region.csv", encoding="utf-8-sig")
        print(f"  Saved: {TABLES_DIR / 'dr_learner_by_region.csv'}")

    if "vulnerability_level" in df_model.columns:
        by_vuln = df_model.groupby("vulnerability_level")["dr_priority_score"].agg(
            ["mean", "std", "count"]
        ).round(2)
        by_vuln.columns = ["mean_score", "std_score", "count"]
        by_vuln.to_csv(TABLES_DIR / "dr_learner_by_vulnerability.csv", encoding="utf-8-sig")
        print(f"  Saved: {TABLES_DIR / 'dr_learner_by_vulnerability.csv'}")

    # 4. Plots
    generate_plots(df_model, cate, summary)


def generate_plots(df_model, cate, summary):
    """Generate DR-Learner visualizations."""
    ate = summary["ATE"]

    # Plot 1: CATE distribution
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(cate, bins=60, color="#fc8d62", edgecolor="black", linewidth=0.3, alpha=0.8)
    ax.axvline(ate, color="red", linestyle="--", linewidth=2.5,
               label=f"Mean score = {ate:,.0f}")
    ax.axvline(0, color="black", linestyle="-", linewidth=1, alpha=0.5)
    ax.set_title("DR-Learner: Distribution of Priority Scores", fontsize=14, fontweight="bold")
    ax.set_xlabel("DR Priority Score (tenge)")
    ax.set_ylabel("Frequency")
    ax.legend(fontsize=12)
    plt.tight_layout()
    save_figure(fig, "dr_cate_distribution.png")
    plt.close(fig)

    # Plot 2: CATE by region
    if "region_code" in df_model.columns:
        fig, ax = plt.subplots(figsize=(10, 6))
        by_region = df_model.groupby("region_code")["dr_priority_score"].mean().sort_values()
        colors = np.where(by_region.values > 0, "#66c2a5", "#fc8d62")
        ax.barh([f"Region {int(r)}" for r in by_region.index], by_region.values,
                color=colors, edgecolor="black", linewidth=0.5)
        ax.axvline(0, color="black", linestyle="-", linewidth=0.8)
        ax.set_title("DR-Learner: Average Priority Score by Region", fontsize=14, fontweight="bold")
        ax.set_xlabel("Mean Priority Score (tenge)")
        plt.tight_layout()
        save_figure(fig, "dr_cate_by_region.png")
        plt.close(fig)

    # Plot 3: CATE by vulnerability level
    if "vulnerability_level" in df_model.columns:
        fig, ax = plt.subplots(figsize=(10, 6))
        by_vuln = df_model.groupby("vulnerability_level")["dr_priority_score"].mean()
        x = by_vuln.index.astype(int)
        colors_vuln = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]
        ax.bar(x, by_vuln.values, color=colors_vuln[:len(x)],
               edgecolor="black", linewidth=0.5)
        ax.axhline(0, color="black", linestyle="-", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"Level {v}\n({'ABCDE'[v-1]})" for v in x])
        ax.set_title("DR-Learner: Average Priority Score by Vulnerability Level",
                     fontsize=14, fontweight="bold")
        ax.set_ylabel("Mean Priority Score (tenge)")
        plt.tight_layout()
        save_figure(fig, "dr_cate_by_vulnerability.png")
        plt.close(fig)


def main():
    print("=" * 60)
    print("DR-LEARNER (DOUBLE ROBUST LEARNER) — COMPARISON METHOD")
    print("=" * 60)
    print(f"\nMethod: DRLearner (EconML)")
    print(f"Treatment: {TREATMENT_COL}")
    print(f"Outcome: {OUTCOME_COL} (proxy — not true post-treatment outcome)")
    print(f"Random state: {RANDOM_STATE}")
    print(f"Stabilization: Y winsorized [{WINSOR_LOWER*100:.0f}%, {WINSOR_UPPER*100:.0f}%], "
          f"X standardized, min_propensity={MIN_PROPENSITY}")
    print(f"Note: ASP_AMOUNT and DATE_ASP excluded from X (leakage prevention)")

    df, feature_names = load_data()
    Y, Y_raw, T, X, X_raw, df_model, feature_names, scaler = prepare_data(df, feature_names)
    dr_learner = fit_dr_learner(Y, T, X)
    df_model, cate, summary = estimate_effects(dr_learner, X, df_model, feature_names)

    print("\n[5/6] Saving debug report...")
    ensure_dirs()
    save_debug_report(Y_raw, Y, T, X_raw, X, cate, feature_names)

    save_results(df_model, cate, summary, feature_names)

    print("\n" + "=" * 60)
    print("DR-LEARNER COMPLETE (stabilized)")
    print(f"Results: {TABLES_DIR}")
    print(f"Figures: {FIGURES_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
