"""
Exploratory Data Analysis module for Causal Forest diploma project.

Generates:
- Summary statistics tables
- Treatment distribution analysis
- Visualizations saved to results/figures/

Run after preprocessing.py has generated the processed dataset.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from utils import (
    PROCESSED_DATA_PATH,
    FIGURES_DIR,
    TABLES_DIR,
    TREATMENT_COL,
    OUTCOME_COL,
    ensure_dirs,
    load_processed_data,
    save_figure,
    save_table,
)

# Set plot style
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("Set2")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["font.size"] = 11


def eda_summary_tables(df: pd.DataFrame):
    """Generate and save summary statistics tables."""
    print("\n--- Summary Statistics ---")
    print(f"  Rows: {df.shape[0]}, Columns: {df.shape[1]}")

    # Treatment counts
    treat_counts = df[TREATMENT_COL].value_counts().rename(
        index={0: "Untreated (no ASP)", 1: "Treated (ASP received)"}
    )
    treat_pct = df[TREATMENT_COL].value_counts(normalize=True).rename(
        index={0: "Untreated (no ASP)", 1: "Treated (ASP received)"}
    ) * 100

    treatment_summary = pd.DataFrame({
        "Count": treat_counts,
        "Percentage": treat_pct.round(2),
    })
    print("\n  Treatment distribution:")
    print(treatment_summary.to_string())
    save_table(treatment_summary, "treatment_distribution.csv")

    # Numeric summary
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    numeric_summary = df[numeric_cols].describe().T
    save_table(numeric_summary, "numeric_summary.csv")

    # Missing values
    missing = df.isna().sum().sort_values(ascending=False)
    missing_df = pd.DataFrame({
        "missing_count": missing,
        "missing_pct": (missing / len(df) * 100).round(2),
    })
    missing_df = missing_df[missing_df["missing_count"] > 0]
    save_table(missing_df, "missing_values.csv")

    # Mean outcome by treatment group
    group_means = df.groupby(TREATMENT_COL).agg({
        OUTCOME_COL: "mean",
        "HEAD_INCOME": "mean",
        "FAMILY_CNT": "mean",
        "vulnerability_level": "mean",
        "IS_WORKING": "mean",
    }).round(2)
    group_means.index = ["Untreated", "Treated"]
    print("\n  Mean values by treatment group:")
    print(group_means.to_string())
    save_table(group_means, "mean_by_treatment_group.csv")

    return treatment_summary


def plot_treatment_distribution(df: pd.DataFrame):
    """Plot 1: Treatment distribution (bar chart)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    counts = df[TREATMENT_COL].value_counts().sort_index()
    bars = ax.bar(
        ["Untreated\n(No ASP)", "Treated\n(ASP received)"],
        counts.values,
        color=["#66c2a5", "#fc8d62"],
        edgecolor="black",
        linewidth=0.8,
    )
    for bar, count in zip(bars, counts.values):
        pct = count / len(df) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 500,
            f"{count:,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=12
        )
    ax.set_title("Treatment Distribution: ASP Receipt", fontsize=14, fontweight="bold")
    ax.set_ylabel("Number of Households")
    ax.set_ylim(0, counts.max() * 1.15)
    plt.tight_layout()
    save_figure(fig, "01_treatment_distribution.png")
    plt.close(fig)


def plot_region_distribution(df: pd.DataFrame):
    """Plot 2: Distribution of households by region."""
    fig, ax = plt.subplots(figsize=(10, 6))
    if "OBLAST" in df.columns:
        region_col = "OBLAST"
    else:
        region_col = "region_code"

    region_counts = df[region_col].value_counts()
    region_counts.plot(kind="barh", ax=ax, color="#8da0cb", edgecolor="black", linewidth=0.5)
    ax.set_title("Distribution of Households by Region", fontsize=14, fontweight="bold")
    ax.set_xlabel("Number of Households")
    ax.set_ylabel("Region")
    for i, (val, name) in enumerate(zip(region_counts.values, region_counts.index)):
        ax.text(val + 100, i, f"{val:,}", va="center", fontsize=10)
    plt.tight_layout()
    save_figure(fig, "02_region_distribution.png")
    plt.close(fig)


def plot_vulnerability_distribution(df: pd.DataFrame):
    """Plot 3: Distribution of vulnerability categories."""
    fig, ax = plt.subplots(figsize=(8, 5))
    vuln_counts = df["vulnerability_level"].value_counts().sort_index()
    labels = [f"Level {int(k)}" for k in vuln_counts.index]
    colors = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]
    bars = ax.bar(labels, vuln_counts.values, color=colors[:len(labels)], edgecolor="black", linewidth=0.5)
    for bar, count in zip(bars, vuln_counts.values):
        pct = count / len(df) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 200,
            f"{count:,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=10
        )
    ax.set_title("Distribution by Vulnerability Level (FAMILY_CATEGORY)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Vulnerability Level (A=1 lowest ... E=5 highest)")
    ax.set_ylabel("Number of Households")
    ax.set_ylim(0, vuln_counts.max() * 1.2)
    plt.tight_layout()
    save_figure(fig, "03_vulnerability_distribution.png")
    plt.close(fig)


def plot_income_by_treatment(df: pd.DataFrame):
    """Plot 4: Income distribution by treatment group."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Box plot
    treat_labels = df[TREATMENT_COL].map({0: "Untreated", 1: "Treated"})
    plot_df = pd.DataFrame({
        "Treatment": treat_labels,
        "AVG Income (OPV)": df[OUTCOME_COL],
    })
    # Cap outliers for visualization
    cap_val = plot_df["AVG Income (OPV)"].quantile(0.95)
    plot_df_capped = plot_df[plot_df["AVG Income (OPV)"] <= cap_val]

    sns.boxplot(data=plot_df_capped, x="Treatment", y="AVG Income (OPV)", ax=axes[0],
                palette=["#66c2a5", "#fc8d62"])
    axes[0].set_title("Income Distribution by Treatment\n(capped at 95th percentile)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("AVG_INCOME_OPV (tenge)")

    # Histogram overlay
    untreated = df.loc[df[TREATMENT_COL] == 0, OUTCOME_COL]
    treated = df.loc[df[TREATMENT_COL] == 1, OUTCOME_COL]
    axes[1].hist(untreated[untreated <= cap_val], bins=50, alpha=0.6,
                 label=f"Untreated (n={len(untreated):,})", color="#66c2a5", edgecolor="black", linewidth=0.3)
    axes[1].hist(treated[treated <= cap_val], bins=50, alpha=0.7,
                 label=f"Treated (n={len(treated):,})", color="#fc8d62", edgecolor="black", linewidth=0.3)
    axes[1].set_title("Income Histogram by Treatment Group", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("AVG_INCOME_OPV (tenge)")
    axes[1].set_ylabel("Frequency")
    axes[1].legend()

    plt.tight_layout()
    save_figure(fig, "04_income_by_treatment.png")
    plt.close(fig)


def plot_asp_amount_distribution(df: pd.DataFrame):
    """Plot 5: Distribution of ASP_AMOUNT among treated households."""
    treated = df.loc[df[TREATMENT_COL] == 1]
    if "ASP_AMOUNT" not in treated.columns or treated["ASP_AMOUNT"].isna().all():
        return

    asp_vals = treated["ASP_AMOUNT"].dropna()
    if len(asp_vals) == 0:
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(asp_vals, bins=30, color="#fc8d62", edgecolor="black", linewidth=0.5)
    ax.axvline(asp_vals.mean(), color="red", linestyle="--", linewidth=2,
               label=f"Mean: {asp_vals.mean():,.0f} tenge")
    ax.axvline(asp_vals.median(), color="blue", linestyle="--", linewidth=2,
               label=f"Median: {asp_vals.median():,.0f} tenge")
    ax.set_title("Distribution of ASP Amount (Treated Households Only)", fontsize=14, fontweight="bold")
    ax.set_xlabel("ASP Amount (tenge)")
    ax.set_ylabel("Frequency")
    ax.legend(fontsize=11)
    plt.tight_layout()
    save_figure(fig, "05_asp_amount_distribution.png")
    plt.close(fig)


def main():
    """Run full exploratory data analysis."""
    ensure_dirs()

    print("=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    # Load processed data
    print("\nLoading processed dataset...")
    df = load_processed_data()
    print(f"  Shape: {df.shape}")

    # Summary tables
    eda_summary_tables(df)

    # Plots
    print("\nGenerating plots...")
    plot_treatment_distribution(df)
    plot_region_distribution(df)
    plot_vulnerability_distribution(df)
    plot_income_by_treatment(df)
    plot_asp_amount_distribution(df)

    print("\n" + "=" * 60)
    print("EDA COMPLETE")
    print(f"Figures saved to: {FIGURES_DIR}")
    print(f"Tables saved to: {TABLES_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
