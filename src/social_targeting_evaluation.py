"""
Social Targeting Evaluation.

Evaluates how well model-based allocations align with the real ASP policy goal
of prioritising vulnerable, low-income, high-debt households.

Produces:
  - results/tables/social_targeting_summary.csv
  - results/figures/social_targeting_vulnerability.png
  - results/figures/social_targeting_income.png
  - results/figures/social_targeting_debt.png
  - results/figures/social_targeting_overlap.png
  - results/figures/social_targeting_family_size.png
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils import (
    PROCESSED_DATA_PATH,
    TABLES_DIR,
    FIGURES_DIR,
    TREATMENT_COL,
    OUTCOME_COL,
    RANDOM_STATE,
    ensure_dirs,
    save_table,
    save_figure,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

STRATEGY_NAMES = [
    "Current ASP allocation",
    "Causal Forest allocation",
    "DR-Learner allocation",
    "Random allocation",
]

COLORS = {
    "Current ASP allocation": "#66c2a5",
    "Causal Forest allocation": "#fc8d62",
    "DR-Learner allocation": "#8da0cb",
    "Random allocation": "#e78ac3",
}


# ---------------------------------------------------------------------------
# A. Data loading & merging
# ---------------------------------------------------------------------------

def load_data():
    """Load processed dataset and model results, merge by index."""
    print("[1/6] Loading data...")
    df = pd.read_csv(PROCESSED_DATA_PATH)

    cf_path = TABLES_DIR / "causal_forest_results.csv"
    dr_path = TABLES_DIR / "dr_learner_results.csv"

    cf = pd.read_csv(cf_path)
    dr = pd.read_csv(dr_path)

    assert len(cf) == len(df), "Row count mismatch (CF)"
    assert len(dr) == len(df), "Row count mismatch (DR)"

    if "cf_priority_score" in cf.columns:
        df["cf_priority_score"] = cf["cf_priority_score"].values
    if "dr_priority_score" in dr.columns:
        df["dr_priority_score"] = dr["dr_priority_score"].values

    N = int(df[TREATMENT_COL].sum())
    print(f"  Households: {len(df)}, ASP recipients: {N}")
    return df, N


# ---------------------------------------------------------------------------
# B. Define allocations
# ---------------------------------------------------------------------------

def define_allocations(df, N):
    """Define the four allocation groups."""
    print(f"\n[2/6] Defining allocation groups (N = {N} each)...")

    current = set(df.index[df[TREATMENT_COL] == 1])

    cf_top = set(df.nlargest(N, "cf_priority_score").index)
    dr_top = set(df.nlargest(N, "dr_priority_score").index)

    np.random.seed(RANDOM_STATE)
    random_idx = set(np.random.choice(df.index, size=N, replace=False))

    allocations = {
        "Current ASP allocation": current,
        "Causal Forest allocation": cf_top,
        "DR-Learner allocation": dr_top,
        "Random allocation": random_idx,
    }
    return allocations


# ---------------------------------------------------------------------------
# C. Social targeting summary
# ---------------------------------------------------------------------------

def compute_social_summary(df, allocations, N):
    """Compute social targeting metrics for each strategy."""
    print("\n[3/6] Computing social targeting summary...")

    rows = []
    current = allocations["Current ASP allocation"]

    for name in STRATEGY_NAMES:
        idx = list(allocations[name])
        sub = df.loc[idx]

        overlap = len(set(idx) & current)
        overlap_pct = round(overlap / N * 100, 1) if name != "Current ASP allocation" else 100.0

        row = {
            "allocation_strategy": name,
            "N": len(sub),
            "mean_vulnerability_level": round(sub["vulnerability_level"].mean(), 2)
                if "vulnerability_level" in sub.columns else np.nan,
            "share_vulnerability_4_5_pct": round(
                (sub["vulnerability_level"].isin([4, 5])).mean() * 100, 1)
                if "vulnerability_level" in sub.columns else np.nan,
            "mean_AVG_INCOME_OPV": round(sub["outcome_proxy"].mean(), 0)
                if "outcome_proxy" in sub.columns else np.nan,
            "mean_DEBT_PASTDUE_VALUE": round(sub["DEBT_PASTDUE_VALUE"].mean(), 2)
                if "DEBT_PASTDUE_VALUE" in sub.columns else np.nan,
            "share_has_debt_pct": round(
                (sub["DEBT_PASTDUE_VALUE"] > 0).mean() * 100, 1)
                if "DEBT_PASTDUE_VALUE" in sub.columns else np.nan,
            "mean_FAMILY_CNT": round(sub["FAMILY_CNT"].mean(), 2)
                if "FAMILY_CNT" in sub.columns else np.nan,
            "share_unemployed_pct": round(
                (sub["IS_WORKING"] == 0).mean() * 100, 1)
                if "IS_WORKING" in sub.columns else np.nan,
            "mean_targeting_score": round(sub[OUTCOME_COL].mean(), 2)
                if OUTCOME_COL in sub.columns else np.nan,
            "mean_cf_priority_score": round(sub["cf_priority_score"].mean(), 2)
                if "cf_priority_score" in sub.columns else np.nan,
            "mean_dr_priority_score": round(sub["dr_priority_score"].mean(), 2)
                if "dr_priority_score" in sub.columns else np.nan,
            "overlap_with_current_ASP": overlap,
            "overlap_with_current_ASP_pct": overlap_pct,
        }
        rows.append(row)

    summary = pd.DataFrame(rows)
    save_table(summary, "social_targeting_summary.csv")
    return summary


# ---------------------------------------------------------------------------
# D. Visualizations
# ---------------------------------------------------------------------------

def _bar_chart(names, values, ylabel, title, filename, fmt="{:.2f}", palette=None):
    """Helper for grouped bar charts."""
    colors = [COLORS.get(n, "#999999") for n in names] if palette is None else palette
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(range(len(names)), values, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=15, ha="right", fontsize=9)
    for bar, v in zip(bars, values):
        label = fmt.format(v)
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(values) * 0.01,
                label, ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_figure(fig, filename)
    plt.close(fig)


def generate_plots(summary):
    """Generate the five social-targeting visualisations."""
    print("\n[4/6] Generating social targeting visualizations...")

    names = summary["allocation_strategy"].tolist()

    # 1. Vulnerability
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = [COLORS[n] for n in names]

    axes[0].bar(range(len(names)), summary["mean_vulnerability_level"], color=colors,
                edgecolor="black", linewidth=0.5)
    axes[0].set_xticks(range(len(names)))
    axes[0].set_xticklabels(names, rotation=15, ha="right", fontsize=8)
    axes[0].set_ylabel("Mean Vulnerability Level")
    axes[0].set_title("Mean Vulnerability Level")
    for i, v in enumerate(summary["mean_vulnerability_level"]):
        axes[0].text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=10, fontweight="bold")

    axes[1].bar(range(len(names)), summary["share_vulnerability_4_5_pct"], color=colors,
                edgecolor="black", linewidth=0.5)
    axes[1].set_xticks(range(len(names)))
    axes[1].set_xticklabels(names, rotation=15, ha="right", fontsize=8)
    axes[1].set_ylabel("Share (%)")
    axes[1].set_title("Share of Vulnerability Levels 4–5")
    for i, v in enumerate(summary["share_vulnerability_4_5_pct"]):
        axes[1].text(i, v + 0.3, f"{v:.1f}%", ha="center", fontsize=10, fontweight="bold")

    fig.suptitle("Social Targeting: Vulnerability Comparison", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_figure(fig, "social_targeting_vulnerability.png")
    plt.close(fig)
    print(f"  Saved: social_targeting_vulnerability.png")

    # 2. Income
    _bar_chart(names, summary["mean_AVG_INCOME_OPV"].values,
               "Mean AVG_INCOME_OPV (tenge)", "Social Targeting: Mean Income Proxy",
               "social_targeting_income.png", fmt="{:,.0f}")
    print(f"  Saved: social_targeting_income.png")

    # 3. Debt
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(range(len(names)), summary["mean_DEBT_PASTDUE_VALUE"], color=colors,
                edgecolor="black", linewidth=0.5)
    axes[0].set_xticks(range(len(names)))
    axes[0].set_xticklabels(names, rotation=15, ha="right", fontsize=8)
    axes[0].set_ylabel("Mean Debt (tenge)")
    axes[0].set_title("Mean Overdue Debt")
    for i, v in enumerate(summary["mean_DEBT_PASTDUE_VALUE"]):
        axes[0].text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=10, fontweight="bold")

    axes[1].bar(range(len(names)), summary["share_has_debt_pct"], color=colors,
                edgecolor="black", linewidth=0.5)
    axes[1].set_xticks(range(len(names)))
    axes[1].set_xticklabels(names, rotation=15, ha="right", fontsize=8)
    axes[1].set_ylabel("Share (%)")
    axes[1].set_title("Share with Any Overdue Debt")
    for i, v in enumerate(summary["share_has_debt_pct"]):
        axes[1].text(i, v + 0.3, f"{v:.1f}%", ha="center", fontsize=10, fontweight="bold")

    fig.suptitle("Social Targeting: Debt Comparison", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_figure(fig, "social_targeting_debt.png")
    plt.close(fig)
    print(f"  Saved: social_targeting_debt.png")

    # 4. Overlap with current ASP
    non_current = summary[summary["allocation_strategy"] != "Current ASP allocation"]
    ov_names = non_current["allocation_strategy"].tolist()
    ov_vals = non_current["overlap_with_current_ASP_pct"].values
    ov_colors = [COLORS[n] for n in ov_names]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(range(len(ov_names)), ov_vals, color=ov_colors,
                  edgecolor="black", linewidth=0.5)
    ax.set_xticks(range(len(ov_names)))
    ax.set_xticklabels(ov_names, rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Overlap with Current ASP (%)", fontsize=12)
    ax.set_title("Social Targeting: Overlap with Current ASP Recipients",
                 fontsize=14, fontweight="bold")
    ax.set_ylim(0, max(ov_vals) * 1.3)
    for bar, v in zip(bars, ov_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{v:.1f}%", ha="center", fontsize=11, fontweight="bold")
    plt.tight_layout()
    save_figure(fig, "social_targeting_overlap.png")
    plt.close(fig)
    print(f"  Saved: social_targeting_overlap.png")

    # 5. Family size
    _bar_chart(names, summary["mean_FAMILY_CNT"].values,
               "Mean Family Size", "Social Targeting: Mean Family Size",
               "social_targeting_family_size.png", fmt="{:.2f}")
    print(f"  Saved: social_targeting_family_size.png")


# ---------------------------------------------------------------------------
# E. Console summary
# ---------------------------------------------------------------------------

def print_summary(summary, N):
    """Print a concise console summary."""
    print("\n" + "=" * 60)
    print("SOCIAL TARGETING EVALUATION RESULTS")
    print("=" * 60)

    print(f"\n  Households per strategy: {N}")

    for _, row in summary.iterrows():
        name = row["allocation_strategy"]
        print(f"\n  --- {name} ---")
        print(f"    Mean vulnerability:      {row['mean_vulnerability_level']:.2f}")
        print(f"    Share vuln 4-5:          {row['share_vulnerability_4_5_pct']:.1f}%")
        print(f"    Mean income (proxy):     {row['mean_AVG_INCOME_OPV']:,.0f} tenge")
        print(f"    Mean debt:               {row['mean_DEBT_PASTDUE_VALUE']:.2f}")
        print(f"    Share with debt:         {row['share_has_debt_pct']:.1f}%")
        print(f"    Mean family size:        {row['mean_FAMILY_CNT']:.2f}")
        print(f"    Share unemployed:        {row['share_unemployed_pct']:.1f}%")
        print(f"    Mean targeting score:    {row['mean_targeting_score']:.2f}")
        if name != "Current ASP allocation":
            print(f"    Overlap with current:    {row['overlap_with_current_ASP']} "
                  f"({row['overlap_with_current_ASP_pct']:.1f}%)")

    # Alignment verdict
    current = summary[summary["allocation_strategy"] == "Current ASP allocation"].iloc[0]
    cf = summary[summary["allocation_strategy"] == "Causal Forest allocation"].iloc[0]
    dr = summary[summary["allocation_strategy"] == "DR-Learner allocation"].iloc[0]
    rnd = summary[summary["allocation_strategy"] == "Random allocation"].iloc[0]

    print("\n" + "-" * 60)
    print("ALIGNMENT WITH ASP POLICY GOAL")
    print("-" * 60)

    for model_name, model in [("Causal Forest", cf), ("DR-Learner", dr)]:
        checks = []
        checks.append(("Higher vulnerability",
                        model["mean_vulnerability_level"] > rnd["mean_vulnerability_level"]))
        checks.append(("Lower income",
                        model["mean_AVG_INCOME_OPV"] < rnd["mean_AVG_INCOME_OPV"]))
        checks.append(("Higher targeting score",
                        model["mean_targeting_score"] > rnd["mean_targeting_score"]))
        checks.append(("More overlap with current ASP",
                        model["overlap_with_current_ASP"] > rnd["overlap_with_current_ASP"]))

        passed = sum(1 for _, v in checks if v)
        print(f"\n  {model_name}: {passed}/{len(checks)} alignment checks passed")
        for label, val in checks:
            print(f"    {'PASS' if val else 'FAIL'}: {label}")

    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ensure_dirs()

    print("=" * 60)
    print("SOCIAL TARGETING EVALUATION")
    print("=" * 60)

    df, N = load_data()
    allocations = define_allocations(df, N)
    summary = compute_social_summary(df, allocations, N)
    generate_plots(summary)
    print_summary(summary, N)

    print("=" * 60)
    print("SOCIAL TARGETING EVALUATION COMPLETE")
    print(f"  Summary: {TABLES_DIR / 'social_targeting_summary.csv'}")
    print(f"  Figures: {FIGURES_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
