"""
Compare Causal Forest and DR-Learner results.

Reads results from both methods and generates:
- method_comparison_summary.csv
- cate_distribution_comparison.png
- ate_comparison.png
- positive_cate_share_comparison.png
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils import (
    TABLES_DIR,
    FIGURES_DIR,
    ensure_dirs,
    save_figure,
    save_table,
)


def load_summaries():
    """Load summary tables from both methods."""
    cf_summary = pd.read_csv(TABLES_DIR / "causal_forest_summary.csv")
    dr_summary = pd.read_csv(TABLES_DIR / "dr_learner_summary.csv")
    return cf_summary, dr_summary


def load_results():
    """Load full result tables from both methods."""
    cf_results = pd.read_csv(TABLES_DIR / "causal_forest_results.csv")
    dr_results = pd.read_csv(TABLES_DIR / "dr_learner_results.csv")
    return cf_results, dr_results


def create_comparison_summary(cf_summary, dr_summary):
    """Create a unified comparison summary."""
    # Parse Causal Forest summary (stored as Metric/Value pairs)
    cf_dict = dict(zip(cf_summary["Metric"], cf_summary["Value"]))

    # DR-Learner summary is stored as a single row
    dr_dict = dr_summary.iloc[0].to_dict()

    comparison = pd.DataFrame({
        "Metric": [
            "Method",
            "ATE (mean priority score)",
            "ATE lower 95% CI",
            "ATE upper 95% CI",
            "Mean priority score",
            "Median priority score",
            "Min priority score",
            "Max priority score",
            "Std priority score",
            "Positive score households",
            "Positive score share (%)",
            "Negative score households",
            "N observations",
        ],
        "Causal Forest": [
            "CausalForestDML",
            round(cf_dict["ATE"], 2),
            round(cf_dict["ATE_CI_lower"], 2),
            round(cf_dict["ATE_CI_upper"], 2),
            round(cf_dict["score_mean"], 2),
            round(cf_dict["score_median"], 2),
            round(cf_dict["score_min"], 2),
            round(cf_dict["score_max"], 2),
            round(cf_dict["score_std"], 2),
            int(cf_dict["N_positive_score"]),
            round(cf_dict["Pct_positive_score"], 2),
            int(cf_dict["N_negative_score"]),
            int(cf_dict["N_observations"]),
        ],
        "DR-Learner": [
            "DRLearner",
            round(dr_dict["ATE"], 2),
            round(dr_dict["ATE_CI_lower"], 2),
            round(dr_dict["ATE_CI_upper"], 2),
            round(dr_dict["mean_score"], 2),
            round(dr_dict["median_score"], 2),
            round(dr_dict["min_score"], 2),
            round(dr_dict["max_score"], 2),
            round(dr_dict["std_score"], 2),
            int(dr_dict["N_positive_score"]),
            round(dr_dict["positive_score_share_pct"], 2),
            int(dr_dict["N_negative_score"]),
            int(dr_dict["N_observations"]),
        ],
    })

    return comparison


def plot_cate_distribution_comparison(cf_results, dr_results):
    """Compare CATE distributions from both methods."""
    cf_cate = cf_results["cf_priority_score"].values
    dr_cate = dr_results["dr_priority_score"].values

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Side-by-side histograms
    axes[0].hist(cf_cate, bins=60, color="#8da0cb", edgecolor="black",
                 linewidth=0.3, alpha=0.8)
    axes[0].axvline(cf_cate.mean(), color="red", linestyle="--", linewidth=2,
                    label=f"ATE = {cf_cate.mean():,.0f}")
    axes[0].axvline(0, color="black", linestyle="-", linewidth=0.8, alpha=0.5)
    axes[0].set_title("Causal Forest Priority Score", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Priority Score (tenge)")
    axes[0].set_ylabel("Frequency")
    axes[0].legend(fontsize=11)

    axes[1].hist(dr_cate, bins=60, color="#fc8d62", edgecolor="black",
                 linewidth=0.3, alpha=0.8)
    axes[1].axvline(dr_cate.mean(), color="red", linestyle="--", linewidth=2,
                    label=f"ATE = {dr_cate.mean():,.0f}")
    axes[1].axvline(0, color="black", linestyle="-", linewidth=0.8, alpha=0.5)
    axes[1].set_title("DR-Learner Priority Score", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Priority Score (tenge)")
    axes[1].set_ylabel("Frequency")
    axes[1].legend(fontsize=11)

    plt.suptitle("Priority Score Distribution: Causal Forest vs DR-Learner",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure(fig, "cate_distribution_comparison.png")
    plt.close(fig)


def plot_ate_comparison(cf_summary, dr_summary):
    """Compare ATE estimates with confidence intervals."""
    cf_dict = dict(zip(cf_summary["Metric"], cf_summary["Value"]))
    dr_dict = dr_summary.iloc[0].to_dict()

    methods = ["Causal Forest", "DR-Learner"]
    ates = [cf_dict["ATE"], dr_dict["ATE"]]
    ci_lower = [cf_dict["ATE_CI_lower"], dr_dict["ATE_CI_lower"]]
    ci_upper = [cf_dict["ATE_CI_upper"], dr_dict["ATE_CI_upper"]]
    errors_lower = [ates[i] - ci_lower[i] for i in range(2)]
    errors_upper = [ci_upper[i] - ates[i] for i in range(2)]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#8da0cb", "#fc8d62"]
    x = range(len(methods))
    bars = ax.bar(x, ates, color=colors, edgecolor="black", linewidth=0.8, width=0.5)
    ax.errorbar(x, ates, yerr=[errors_lower, errors_upper], fmt="none",
                ecolor="black", capsize=8, linewidth=1.5)

    for i, (bar, ate_val) in enumerate(zip(bars, ates)):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 0.5,
                f"{ate_val:,.0f}", ha="center", va="center", fontsize=12, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=12)
    ax.axhline(0, color="black", linestyle="-", linewidth=0.8)
    ax.set_ylabel("Mean Priority Score (tenge)", fontsize=12)
    ax.set_title("Mean Priority Score Comparison: CF vs DR-Learner\n(with 95% confidence intervals)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_figure(fig, "ate_comparison.png")
    plt.close(fig)


def plot_positive_cate_share(cf_summary, dr_summary):
    """Compare share of households with positive CATE."""
    cf_dict = dict(zip(cf_summary["Metric"], cf_summary["Value"]))
    dr_dict = dr_summary.iloc[0].to_dict()

    methods = ["Causal Forest", "DR-Learner"]
    shares = [cf_dict["Pct_positive_score"], dr_dict["positive_score_share_pct"]]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#8da0cb", "#fc8d62"]
    bars = ax.bar(methods, shares, color=colors, edgecolor="black", linewidth=0.8, width=0.5)

    for bar, share in zip(bars, shares):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{share:.1f}%", ha="center", va="bottom", fontsize=13, fontweight="bold")

    ax.set_ylabel("Share of households (%)", fontsize=12)
    ax.set_title("Households with Positive Priority Score",
                 fontsize=13, fontweight="bold")
    ax.set_ylim(0, max(shares) * 1.2)
    plt.tight_layout()
    save_figure(fig, "positive_cate_share_comparison.png")
    plt.close(fig)


def main():
    ensure_dirs()
    print("=" * 60)
    print("METHOD COMPARISON: CAUSAL FOREST vs DR-LEARNER")
    print("=" * 60)

    print("\n[1/4] Loading summaries...")
    cf_summary, dr_summary = load_summaries()

    print("\n[2/4] Creating comparison summary...")
    comparison = create_comparison_summary(cf_summary, dr_summary)
    comparison.to_csv(TABLES_DIR / "method_comparison_summary.csv",
                      index=False, encoding="utf-8-sig")
    print(f"  Saved: {TABLES_DIR / 'method_comparison_summary.csv'}")
    print("\n  Comparison:")
    print(comparison.to_string(index=False))

    print("\n[3/4] Loading full results for plots...")
    cf_results, dr_results = load_results()

    print("\n[4/4] Generating comparison plots...")
    plot_cate_distribution_comparison(cf_results, dr_results)
    plot_ate_comparison(cf_summary, dr_summary)
    plot_positive_cate_share(cf_summary, dr_summary)

    print("\n" + "=" * 60)
    print("METHOD COMPARISON COMPLETE")
    print(f"Summary: {TABLES_DIR / 'method_comparison_summary.csv'}")
    print(f"Figures: {FIGURES_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
