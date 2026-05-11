"""
Policy Optimization Comparison: Causal Forest vs DR-Learner.

Compares targeting strategies based on predicted CATE from both methods
under the same budget constraint.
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
    TREATMENT_COL,
    OUTCOME_COL,
    RANDOM_STATE,
    ensure_dirs,
    save_figure,
    load_processed_data,
)


def ranking_targeting(cate_values, costs, budget):
    """
    Rank-based targeting: select households with highest positive CATE
    until budget is exhausted.
    """
    order = np.argsort(-cate_values)  # descending
    selected = np.zeros(len(cate_values), dtype=int)
    cum_cost = 0.0
    for idx in order:
        if cate_values[idx] <= 0:
            break
        if cum_cost + costs[idx] <= budget:
            selected[idx] = 1
            cum_cost += costs[idx]
    return selected


def random_targeting(n, costs, budget, seed):
    """Random targeting within budget."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    selected = np.zeros(n, dtype=int)
    cum_cost = 0.0
    for idx in order:
        if cum_cost + costs[idx] <= budget:
            selected[idx] = 1
            cum_cost += costs[idx]
    return selected


def main():
    ensure_dirs()
    print("=" * 60)
    print("POLICY OPTIMIZATION COMPARISON")
    print("=" * 60)

    # Load both results
    print("\n[1/3] Loading results...")
    cf_results = pd.read_csv(TABLES_DIR / "causal_forest_results.csv")
    dr_results = pd.read_csv(TABLES_DIR / "dr_learner_results.csv")

    # Merge on index (both are ordered the same way from processed_dataset)
    # Use Causal Forest CATE and DR-Learner CATE
    cf_cate = cf_results["cate_predicted"].values
    dr_cate = dr_results["dr_cate"].values

    n = len(cf_cate)
    print(f"  Households: {n}")

    # Estimate costs: use uniform average cost (same budget as original optimization)
    df = load_processed_data()
    if "ASP_AMOUNT" in df.columns:
        treated_mask = df[TREATMENT_COL] == 1
        avg_cost = df.loc[treated_mask & (df["ASP_AMOUNT"] > 0), "ASP_AMOUNT"].mean()
    else:
        avg_cost = 1_000_000
    costs = np.full(n, avg_cost)

    # Budget = total spending on currently treated
    n_treated = int(df[TREATMENT_COL].sum())
    budget = n_treated * avg_cost
    print(f"  Budget: {budget:,.0f} tenge")
    print(f"  Average cost: {avg_cost:,.0f} tenge/household")

    # Targeting strategies
    print("\n[2/3] Computing targeting strategies...")

    cf_selected = ranking_targeting(cf_cate, costs, budget)
    dr_selected = ranking_targeting(dr_cate, costs, budget)
    random_sel = random_targeting(n, costs, budget, seed=RANDOM_STATE)
    current_sel = cf_results[TREATMENT_COL].values if TREATMENT_COL in cf_results.columns else np.zeros(n)

    # Evaluate each strategy using BOTH CATE estimates
    strategies = {
        "CF-optimized": cf_selected,
        "DR-optimized": dr_selected,
        "Random": random_sel,
        "Current ASP": current_sel,
    }

    rows = []
    for name, sel in strategies.items():
        row = {
            "Strategy": name,
            "N_selected": int(sel.sum()),
            "Budget_used": sel.sum() * avg_cost,
            "CF_welfare": (cf_cate * sel).sum(),
            "DR_welfare": (dr_cate * sel).sum(),
            "Mean_CF_CATE_selected": cf_cate[sel == 1].mean() if sel.sum() > 0 else 0,
            "Mean_DR_CATE_selected": dr_cate[sel == 1].mean() if sel.sum() > 0 else 0,
        }
        rows.append(row)

    comparison = pd.DataFrame(rows)
    comparison.to_csv(TABLES_DIR / "policy_method_comparison.csv",
                      index=False, encoding="utf-8-sig")
    print(f"  Saved: {TABLES_DIR / 'policy_method_comparison.csv'}")
    print("\n  Strategy comparison:")
    print(comparison.to_string(index=False))

    # Plot
    print("\n[3/3] Generating plot...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    x = range(len(comparison))
    labels = comparison["Strategy"].tolist()
    colors = ["#8da0cb", "#fc8d62", "#b3b3b3", "#66c2a5"]

    # CF welfare
    axes[0].bar(x, comparison["CF_welfare"], color=colors, edgecolor="black", linewidth=0.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15, fontsize=10)
    axes[0].set_title("Total Welfare (CF-CATE)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Sum of CATE (tenge)")
    axes[0].axhline(0, color="black", linewidth=0.8)

    # DR welfare
    axes[1].bar(x, comparison["DR_welfare"], color=colors, edgecolor="black", linewidth=0.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=15, fontsize=10)
    axes[1].set_title("Total Welfare (DR-CATE)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Sum of CATE (tenge)")
    axes[1].axhline(0, color="black", linewidth=0.8)

    plt.suptitle("Policy Targeting Comparison: CF vs DR-Learner",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure(fig, "policy_method_comparison.png")
    plt.close(fig)

    print("\n" + "=" * 60)
    print("POLICY COMPARISON COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
