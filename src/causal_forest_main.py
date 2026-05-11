"""
Causal Forest / Modified Causal Forest-inspired implementation.

Main method for the diploma project:
"Causal Machine Learning-Based Targeting and Optimization of Social Assistance
Allocation in Kazakhstan"

This module implements:
1. CausalForestDML from EconML (inspired by Modified Causal Forest logic from UNICEF report).
2. Estimation of priority scores for ASP targeting.
3. Estimation of household-level heterogeneous priority scores.
4. Group-level analysis of priority scores.
5. Visualization of results.

NOTE ON INTERPRETATION:
Because the dataset lacks a clearly separated before/after income outcome,
the model outputs are interpreted as PRIORITY SCORES for household targeting,
not as estimates of the true causal effect of ASP on future income.

METHODOLOGY NOTE:
- The UNICEF report uses Modified Causal Forest (MCF) to estimate heterogeneous
  effects of TSA/ASP on child-related outcomes.
- Our implementation uses CausalForestDML from EconML, which implements a similar
  doubly-robust causal forest approach with cross-fitting.
- Key difference: we do not have a true post-treatment outcome, so outputs are
  used as priority scores for targeting analysis.

IMPORTANT LIMITATION:
The proxy outcome (AVG_INCOME_OPV) is NOT a true post-treatment variable.
Outputs are priority scores for household ranking and targeting, not credible
causal estimates of income change.
When a real post-treatment outcome is provided, replace OUTCOME_COL in utils.py.
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from econml.dml import CausalForestDML

from utils import (
    PROCESSED_DATA_PATH,
    FIGURES_DIR,
    TABLES_DIR,
    TREATMENT_COL,
    OUTCOME_COL,
    COVARIATE_COLS,
    RANDOM_STATE,
    TEST_SIZE,
    ensure_dirs,
    load_processed_data,
    save_figure,
    save_table,
)

# Plot settings
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("Set2")


def prepare_causal_forest_data(df: pd.DataFrame):
    """
    Prepare data for Causal Forest estimation.

    Returns:
        Y: outcome array
        T: treatment array
        X: covariate matrix
        df_model: dataframe used for modeling (with valid rows only)
    """
    # Select covariates that exist in the dataframe
    available_covariates = [c for c in COVARIATE_COLS if c in df.columns]

    # Safety check: remove any leakage columns that may have slipped in
    leakage = {"ASP_AMOUNT", "DATE_ASP", TREATMENT_COL, OUTCOME_COL, "FAMILY_ID", "OBLAST"}
    available_covariates = [c for c in available_covariates if c not in leakage]

    # Create model dataframe with only needed columns
    model_cols = [TREATMENT_COL, OUTCOME_COL] + available_covariates
    df_model = df[model_cols].copy()

    # Drop rows with any NaN in model columns
    df_model = df_model.dropna()

    print(f"  Available covariates: {len(available_covariates)}")
    print(f"  Rows after dropping NaN: {len(df_model)}")
    print(f"  Treatment rate: {df_model[TREATMENT_COL].mean()*100:.2f}%")

    Y = df_model[OUTCOME_COL].values
    T = df_model[TREATMENT_COL].values
    X = df_model[available_covariates].values

    # Save feature list for documentation
    feature_df = pd.DataFrame({
        "feature_index": range(len(available_covariates)),
        "feature_name": available_covariates,
    })
    feature_df.to_csv(TABLES_DIR / "model_features.csv", index=False, encoding="utf-8-sig")
    print(f"  Feature list saved to: {TABLES_DIR / 'model_features.csv'}")

    return Y, T, X, df_model, available_covariates


def fit_causal_forest(Y, T, X, feature_names):
    """
    Fit CausalForestDML model.

    The CausalForestDML uses:
    - A first-stage outcome model (RandomForestRegressor) to predict Y from X.
    - A first-stage treatment model (RandomForestClassifier) to predict T from X.
    - A second-stage causal forest to produce heterogeneous priority scores.

    This is a doubly-robust approach: consistent if either the outcome model
    or the treatment model is correctly specified.
    """
    print("\n  Configuring CausalForestDML...")
    print("  - Outcome model: RandomForestRegressor (n_estimators=200)")
    print("  - Treatment model: auto (LogisticRegressionCV, discrete_treatment=True)")
    print("  - Causal Forest: n_estimators=500, min_samples_leaf=20")

    # First-stage outcome model
    outcome_model = RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=10,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )

    # CausalForestDML with cross-fitting and discrete treatment
    # When discrete_treatment=True, EconML uses a classifier for the treatment
    # model internally. We set model_t="auto" which selects LogisticRegressionCV.
    causal_forest = CausalForestDML(
        model_y=outcome_model,
        model_t="auto",
        discrete_treatment=True,
        n_estimators=500,
        min_samples_leaf=20,
        max_depth=None,
        random_state=RANDOM_STATE,
        cv=5,  # 5-fold cross-fitting
    )

    print("\n  Fitting CausalForestDML (this may take a few minutes)...")
    causal_forest.fit(Y=Y, T=T, X=X)
    print("  Model fitted successfully.")

    return causal_forest


def estimate_effects(causal_forest, X, df_model, feature_names):
    """
    Estimate individual priority scores and summary statistics.

    Returns:
        results_df: dataframe with individual priority scores
        ate: mean priority score
        ate_ci: confidence interval for mean score
    """
    print("\n  Estimating priority scores...")

    # Individual CATE predictions
    cate = causal_forest.effect(X)

    # ATE (average of individual effects)
    ate = cate.mean()

    # Confidence interval for ATE using model inference
    try:
        ate_inference = causal_forest.ate_inference(X=X)
        ate_ci_lower = ate_inference.conf_int()[0][0]
        ate_ci_upper = ate_inference.conf_int()[1][0]
        ate_stderr = ate_inference.stderr[0]
    except Exception:
        ate_stderr = cate.std() / np.sqrt(len(cate))
        ate_ci_lower = ate - 1.96 * ate_stderr
        ate_ci_upper = ate + 1.96 * ate_stderr

    print(f"\n  === RESULTS ===")
    print(f"  Mean Priority Score (ATE): {ate:,.2f}")
    print(f"  ATE 95% CI: [{ate_ci_lower:,.2f}, {ate_ci_upper:,.2f}]")
    print(f"  ATE Std Error: {ate_stderr:,.2f}")
    print(f"  CATE range: [{cate.min():,.2f}, {cate.max():,.2f}]")
    print(f"  CATE std: {cate.std():,.2f}")
    print(f"  Positive CATE: {(cate > 0).sum()} ({(cate > 0).mean()*100:.1f}%)")
    print(f"  Negative CATE: {(cate < 0).sum()} ({(cate < 0).mean()*100:.1f}%)")

    # Add CATE to dataframe
    results_df = df_model.copy()
    results_df["cf_priority_score"] = cate

    # Summary metrics
    summary = pd.DataFrame({
        "Metric": [
            "ATE",
            "ATE_CI_lower",
            "ATE_CI_upper",
            "ATE_stderr",
            "score_mean",
            "score_std",
            "score_min",
            "score_max",
            "score_median",
            "N_positive_score",
            "N_negative_score",
            "Pct_positive_score",
            "N_observations",
            "N_treated",
            "N_untreated",
        ],
        "Value": [
            ate,
            ate_ci_lower,
            ate_ci_upper,
            ate_stderr,
            cate.mean(),
            cate.std(),
            cate.min(),
            cate.max(),
            np.median(cate),
            (cate > 0).sum(),
            (cate < 0).sum(),
            (cate > 0).mean() * 100,
            len(cate),
            (df_model[TREATMENT_COL] == 1).sum(),
            (df_model[TREATMENT_COL] == 0).sum(),
        ],
    })

    return results_df, ate, (ate_ci_lower, ate_ci_upper), summary


def group_level_effects(results_df: pd.DataFrame):
    """
    Compute average predicted CATE by subgroups.
    """
    print("\n  --- Subgroup Average Priority Scores ---")
    group_tables = {}

    # By vulnerability level
    if "vulnerability_level" in results_df.columns:
        by_vuln = results_df.groupby("vulnerability_level").agg(
            mean_score=("cf_priority_score", "mean"),
            std_score=("cf_priority_score", "std"),
            count=("cf_priority_score", "count"),
        ).round(2)
        print("\n  Average priority score by vulnerability level:")
        print(by_vuln.to_string())
        group_tables["cate_by_vulnerability"] = by_vuln

    # By region
    if "region_code" in results_df.columns:
        by_region = results_df.groupby("region_code").agg(
            mean_score=("cf_priority_score", "mean"),
            std_score=("cf_priority_score", "std"),
            count=("cf_priority_score", "count"),
        ).round(2)
        print("\n  Average priority score by region:")
        print(by_region.to_string())
        group_tables["cate_by_region"] = by_region

    # By employment status
    if "IS_WORKING" in results_df.columns:
        by_work = results_df.groupby("IS_WORKING").agg(
            mean_score=("cf_priority_score", "mean"),
            std_score=("cf_priority_score", "std"),
            count=("cf_priority_score", "count"),
        ).round(2)
        # Show only the main categories
        by_work_main = by_work.head(5)
        print("\n  Average priority score by employment (IS_WORKING, top 5 groups):")
        print(by_work_main.to_string())
        group_tables["cate_by_employment"] = by_work

    # By family size bins
    if "FAMILY_CNT" in results_df.columns:
        results_df["family_size_bin"] = pd.cut(
            results_df["FAMILY_CNT"], bins=[0, 2, 4, 6, 100],
            labels=["1-2", "3-4", "5-6", "7+"]
        )
        by_family = results_df.groupby("family_size_bin", observed=True).agg(
            mean_score=("cf_priority_score", "mean"),
            std_score=("cf_priority_score", "std"),
            count=("cf_priority_score", "count"),
        ).round(2)
        print("\n  Average priority score by family size:")
        print(by_family.to_string())
        group_tables["cate_by_family_size"] = by_family
        results_df.drop(columns=["family_size_bin"], inplace=True)

    return group_tables


def plot_cate_distribution(results_df: pd.DataFrame, ate: float):
    """Plot 1: Distribution of predicted CATE with ATE line."""
    scores = results_df["cf_priority_score"]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(scores, bins=60, color="#8da0cb", edgecolor="black", linewidth=0.3, alpha=0.8)
    ax.axvline(ate, color="red", linestyle="--", linewidth=2.5,
               label=f"Mean score = {ate:,.0f}")
    ax.axvline(0, color="black", linestyle="-", linewidth=1, alpha=0.5)
    ax.set_title("Causal Forest: Distribution of Priority Scores",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("CF Priority Score (tenge)")
    ax.set_ylabel("Frequency")
    ax.legend(fontsize=12)
    plt.tight_layout()
    save_figure(fig, "06_cate_distribution.png")
    plt.close(fig)


def plot_cate_by_region(results_df: pd.DataFrame):
    """Plot 2: Average CATE by region."""
    if "region_code" not in results_df.columns:
        return

    by_region = results_df.groupby("region_code")["cf_priority_score"].mean().sort_values()

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(
        [f"Region {int(r)}" for r in by_region.index],
        by_region.values,
        color=np.where(by_region.values > 0, "#66c2a5", "#fc8d62"),
        edgecolor="black", linewidth=0.5,
    )
    ax.axvline(0, color="black", linestyle="-", linewidth=0.8)
    ax.set_title("Causal Forest: Average Priority Score by Region",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Mean Priority Score (tenge)")
    plt.tight_layout()
    save_figure(fig, "07_cate_by_region.png")
    plt.close(fig)


def plot_cate_by_vulnerability(results_df: pd.DataFrame):
    """Plot 3: Average CATE by vulnerability level."""
    if "vulnerability_level" not in results_df.columns:
        return

    by_vuln = results_df.groupby("vulnerability_level")["cf_priority_score"].agg(["mean", "std"])

    fig, ax = plt.subplots(figsize=(9, 6))
    x = by_vuln.index.astype(int)
    ax.bar(x, by_vuln["mean"], yerr=by_vuln["std"] / 10, capsize=4,
           color=["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"][:len(x)],
           edgecolor="black", linewidth=0.5)
    ax.axhline(0, color="black", linestyle="-", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Level {v}\n({'ABCDE'[v-1]})" for v in x])
    ax.set_title("Causal Forest: Average Priority Score by Vulnerability Level",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Vulnerability Level")
    ax.set_ylabel("Mean Priority Score (tenge)")
    plt.tight_layout()
    save_figure(fig, "08_cate_by_vulnerability.png")
    plt.close(fig)


def plot_top_priority_households(results_df: pd.DataFrame, top_n: int = 30):
    """Plot 4: Top priority households by predicted CATE."""
    top = results_df.nlargest(top_n, "cf_priority_score")

    fig, ax = plt.subplots(figsize=(10, 8))
    y_pos = range(len(top))
    ax.barh(y_pos, top["cf_priority_score"].values,
            color="#fc8d62", edgecolor="black", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"HH #{i+1}" for i in range(len(top))], fontsize=9)
    ax.set_title(f"Top {top_n} Priority Households by CF Priority Score",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("CF Priority Score (tenge)")
    ax.invert_yaxis()
    plt.tight_layout()
    save_figure(fig, "09_top_priority_households.png")
    plt.close(fig)


def plot_covariate_comparison(results_df: pd.DataFrame):
    """Plot 5: Comparison of key covariates between treated and untreated."""
    compare_cols = ["HEAD_INCOME", "FAMILY_CNT", "IS_WORKING", "vulnerability_level"]
    available = [c for c in compare_cols if c in results_df.columns]

    if not available:
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for i, col in enumerate(available):
        if i >= 4:
            break
        treated = results_df.loc[results_df[TREATMENT_COL] == 1, col]
        untreated = results_df.loc[results_df[TREATMENT_COL] == 0, col]

        axes[i].hist(untreated, bins=30, alpha=0.6, label="Untreated",
                     color="#66c2a5", edgecolor="black", linewidth=0.3, density=True)
        axes[i].hist(treated, bins=30, alpha=0.7, label="Treated",
                     color="#fc8d62", edgecolor="black", linewidth=0.3, density=True)
        axes[i].set_title(f"{col} by Treatment Group", fontsize=11, fontweight="bold")
        axes[i].legend()

    # Hide unused subplots
    for j in range(len(available), 4):
        axes[j].set_visible(False)

    plt.suptitle("Covariate Distributions: Treated vs Untreated", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_figure(fig, "10_covariate_comparison.png")
    plt.close(fig)


def main():
    """Run the full Causal Forest pipeline."""
    ensure_dirs()

    print("=" * 60)
    print("CAUSAL FOREST / MODIFIED CAUSAL FOREST PIPELINE")
    print("=" * 60)
    print("\nMethodology: CausalForestDML (EconML)")
    print("Inspired by: UNICEF Modified Causal Forest approach")
    print("Limitation: Proxy outcome used (no true post-treatment variable)")

    # Load data
    print("\n[1/6] Loading processed data...")
    df = load_processed_data()
    print(f"  Dataset shape: {df.shape}")

    # Prepare data
    print("\n[2/6] Preparing data for Causal Forest...")
    Y, T, X, df_model, feature_names = prepare_causal_forest_data(df)

    # Fit model
    print("\n[3/6] Fitting Causal Forest model...")
    causal_forest = fit_causal_forest(Y, T, X, feature_names)

    # Estimate priority scores
    print("\n[4/6] Estimating priority scores...")
    results_df, ate, ate_ci, summary = estimate_effects(
        causal_forest, X, df_model, feature_names
    )

    # Group-level analysis
    print("\n[5/6] Group-level analysis...")
    group_tables = group_level_effects(results_df)

    # Save results
    print("\n[6/6] Saving results and generating plots...")

    # Save main results
    save_table(summary.set_index("Metric"), "causal_forest_summary.csv")
    results_df.to_csv(
        TABLES_DIR / "causal_forest_results.csv", index=False, encoding="utf-8-sig"
    )
    print(f"  Saved full results: {TABLES_DIR / 'causal_forest_results.csv'}")

    # Save group tables
    for name, table in group_tables.items():
        save_table(table, f"{name}.csv")

    # Save top priority households
    top_households = results_df.nlargest(100, "cf_priority_score")
    save_table(top_households.reset_index(drop=True), "top_100_priority_households.csv")

    # Generate plots
    print("\n  Generating visualizations...")
    plot_cate_distribution(results_df, ate)
    plot_cate_by_region(results_df)
    plot_cate_by_vulnerability(results_df)
    plot_top_priority_households(results_df)
    plot_covariate_comparison(results_df)

    print("\n" + "=" * 60)
    print("CAUSAL FOREST PIPELINE COMPLETE")
    print(f"Results saved to: {TABLES_DIR}")
    print(f"Figures saved to: {FIGURES_DIR}")
    print("=" * 60)

    return results_df, causal_forest


if __name__ == "__main__":
    main()
