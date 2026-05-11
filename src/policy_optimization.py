"""
Policy Optimization module for Causal Forest diploma project.

Implements budget-constrained welfare targeting using predicted household
priority scores from the Causal Forest model.

Two targeting strategies:
1. Ranking-based targeting: select households with highest positive priority score
   until budget is exhausted.
2. Comparison with random targeting and current ASP targeting.

Mathematical formulation:
    maximize sum(score_i * assign_i)
    subject to sum(cost_i * assign_i) <= Budget
    assign_i in {0, 1}

This demonstrates how Causal Forest priority scores can inform optimal
social assistance allocation.
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from utils import (
    TABLES_DIR,
    FIGURES_DIR,
    TREATMENT_COL,
    OUTCOME_COL,
    ensure_dirs,
    save_figure,
    save_table,
)

plt.style.use("seaborn-v0_8-whitegrid")


def load_cate_results() -> pd.DataFrame:
    """Load the Causal Forest results with predicted CATE."""
    path = TABLES_DIR / "causal_forest_results.csv"
    df = pd.read_csv(path)
    if "cf_priority_score" not in df.columns:
        raise ValueError("cf_priority_score column not found. Run causal_forest_main.py first.")
    return df


def estimate_household_cost(df: pd.DataFrame) -> pd.Series:
    """
    Estimate the cost of providing ASP to each household.

    Logic:
    - If ASP_AMOUNT is available and > 0, use it as actual cost.
    - For untreated households (no ASP_AMOUNT), estimate cost using
      the average ASP_AMOUNT of treated households.

    This is a simplified cost model. In practice, ASP amounts depend on
    household size, income gap, and other factors.
    """
    if "ASP_AMOUNT" in df.columns:
        # Average cost among treated households
        treated_mask = (df[TREATMENT_COL] == 1) & (df["ASP_AMOUNT"] > 0)
        avg_cost = df.loc[treated_mask, "ASP_AMOUNT"].mean()

        # Use actual amount if available, else estimated average
        cost = df["ASP_AMOUNT"].copy()
        cost = cost.fillna(avg_cost)
        cost = cost.replace(0, avg_cost)
    else:
        # Fallback: use a fixed estimated cost
        avg_cost = 1_000_000  # ~1M tenge average from data
        cost = pd.Series(avg_cost, index=df.index)

    # Ensure no zero costs (would break cost-efficiency ratio)
    cost = cost.clip(lower=1000)

    return cost


def ranking_based_targeting(df: pd.DataFrame, budget: float) -> pd.DataFrame:
    """
    Simple ranking-based targeting strategy.

    Algorithm:
    1. Rank households by predicted CATE (descending).
    2. Only consider households with positive CATE (expected benefit).
    3. Select households from top until budget is exhausted.

    Returns dataframe with targeting decisions.
    """
    results = df.copy()
    results["estimated_cost"] = estimate_household_cost(results)

    # Sort by priority score descending
    results = results.sort_values("cf_priority_score", ascending=False).reset_index(drop=True)

    # Only consider positive-score households
    results["eligible"] = (results["cf_priority_score"] > 0).astype(int)

    # Greedy selection
    results["optimized_assign"] = 0
    cumulative_cost = 0.0

    for idx in results.index:
        if results.loc[idx, "eligible"] == 0:
            break
        household_cost = results.loc[idx, "estimated_cost"]
        if cumulative_cost + household_cost <= budget:
            results.loc[idx, "optimized_assign"] = 1
            cumulative_cost += household_cost
        # If this single household exceeds remaining budget, skip and continue
        elif household_cost > budget - cumulative_cost:
            continue

    return results


def random_targeting(df: pd.DataFrame, budget: float, seed: int = 42) -> pd.Series:
    """
    Random targeting strategy (baseline comparison).
    Randomly assigns households until budget is exhausted.
    """
    np.random.seed(seed)
    results = df.copy()
    results["estimated_cost"] = estimate_household_cost(results)

    # Shuffle randomly
    shuffled_idx = np.random.permutation(results.index)
    results["random_assign"] = 0
    cumulative_cost = 0.0

    for idx in shuffled_idx:
        household_cost = results.loc[idx, "estimated_cost"]
        if cumulative_cost + household_cost <= budget:
            results.loc[idx, "random_assign"] = 1
            cumulative_cost += household_cost

    return results["random_assign"]


def current_targeting(df: pd.DataFrame) -> pd.Series:
    """
    Current ASP targeting strategy (actual treatment assignment).
    """
    return df[TREATMENT_COL].copy()


def compute_expected_welfare(df: pd.DataFrame, assignment_col: str) -> dict:
    """
    Compute expected welfare metrics for a given targeting assignment.

    Expected total welfare = sum(CATE_i * assign_i)
    This represents the total predicted benefit from treating selected households.
    """
    selected = df[df[assignment_col] == 1]
    total_welfare = (selected["cf_priority_score"]).sum()
    mean_welfare = selected["cf_priority_score"].mean() if len(selected) > 0 else 0
    n_selected = len(selected)
    total_cost = selected["estimated_cost"].sum() if "estimated_cost" in selected.columns else 0

    return {
        "strategy": assignment_col,
        "n_selected": n_selected,
        "total_expected_welfare": total_welfare,
        "mean_expected_welfare": mean_welfare,
        "total_cost": total_cost,
        "cost_efficiency": total_welfare / total_cost if total_cost > 0 else 0,
    }


def compare_strategies(df: pd.DataFrame, budget: float):
    """
    Compare optimized, random, and current targeting strategies.
    """
    print("\n  --- Strategy Comparison ---")
    print(f"  Budget: {budget:,.0f} tenge")

    # Optimized targeting
    optimized_df = ranking_based_targeting(df, budget)

    # Random targeting
    optimized_df["random_assign"] = random_targeting(df, budget)

    # Current targeting
    optimized_df["current_assign"] = current_targeting(df)

    # Compute welfare for each strategy
    results = []
    for strategy in ["optimized_assign", "random_assign", "current_assign"]:
        metrics = compute_expected_welfare(optimized_df, strategy)
        results.append(metrics)
        print(f"\n  {strategy}:")
        print(f"    Households selected: {metrics['n_selected']:,}")
        print(f"    Total expected welfare: {metrics['total_expected_welfare']:,.0f}")
        print(f"    Mean expected welfare: {metrics['mean_expected_welfare']:,.0f}")
        print(f"    Total cost: {metrics['total_cost']:,.0f}")

    comparison_df = pd.DataFrame(results)
    comparison_df["strategy"] = ["Optimized (CATE-based)", "Random", "Current ASP"]
    comparison_df = comparison_df.set_index("strategy")

    return optimized_df, comparison_df


def plot_strategy_comparison(comparison_df: pd.DataFrame):
    """Plot: Comparison of targeting strategies."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Households selected
    axes[0].bar(
        comparison_df.index, comparison_df["n_selected"],
        color=["#66c2a5", "#8da0cb", "#fc8d62"], edgecolor="black", linewidth=0.5
    )
    axes[0].set_title("Households Selected", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Count")
    axes[0].tick_params(axis="x", rotation=15)

    # Total expected welfare
    axes[1].bar(
        comparison_df.index, comparison_df["total_expected_welfare"],
        color=["#66c2a5", "#8da0cb", "#fc8d62"], edgecolor="black", linewidth=0.5
    )
    axes[1].set_title("Total Expected Welfare", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Sum of Priority Scores (tenge)")
    axes[1].tick_params(axis="x", rotation=15)

    # Cost efficiency
    axes[2].bar(
        comparison_df.index, comparison_df["cost_efficiency"],
        color=["#66c2a5", "#8da0cb", "#fc8d62"], edgecolor="black", linewidth=0.5
    )
    axes[2].set_title("Cost Efficiency\n(Welfare per tenge spent)", fontsize=12, fontweight="bold")
    axes[2].set_ylabel("Score / Cost")
    axes[2].tick_params(axis="x", rotation=15)

    plt.suptitle("Targeting Strategy Comparison", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure(fig, "11_strategy_comparison.png")
    plt.close(fig)


def plot_budget_sensitivity(df: pd.DataFrame):
    """Plot: How total welfare changes with different budget levels."""
    # Test different budget levels (10% to 100% of full budget)
    full_cost = estimate_household_cost(df).sum()
    budget_fractions = np.linspace(0.01, 0.15, 20)  # 1% to 15% of full potential cost
    budgets = budget_fractions * full_cost

    optimized_welfare = []
    random_welfare = []
    n_selected_opt = []

    for b in budgets:
        opt_df = ranking_based_targeting(df, b)
        opt_metrics = compute_expected_welfare(opt_df, "optimized_assign")
        optimized_welfare.append(opt_metrics["total_expected_welfare"])
        n_selected_opt.append(opt_metrics["n_selected"])

        opt_df["random_assign"] = random_targeting(df, b)
        rand_metrics = compute_expected_welfare(opt_df, "random_assign")
        random_welfare.append(rand_metrics["total_expected_welfare"])

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(budget_fractions * 100, optimized_welfare, "o-", color="#66c2a5",
             linewidth=2, markersize=5, label="Optimized (CATE-based)")
    ax1.plot(budget_fractions * 100, random_welfare, "s--", color="#fc8d62",
             linewidth=2, markersize=5, label="Random")
    ax1.set_xlabel("Budget (% of full potential cost)", fontsize=12)
    ax1.set_ylabel("Total Expected Welfare (sum scores)", fontsize=12)
    ax1.set_title("Budget Sensitivity: Optimized vs Random Targeting",
                  fontsize=14, fontweight="bold")
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    plt.tight_layout()
    save_figure(fig, "12_budget_sensitivity.png")
    plt.close(fig)


def plot_cate_rank_curve(df: pd.DataFrame):
    """Plot: Cumulative welfare as more households are targeted (ranked by CATE)."""
    sorted_df = df.sort_values("cf_priority_score", ascending=False).reset_index(drop=True)
    cumulative_welfare = sorted_df["cf_priority_score"].cumsum()
    n = len(sorted_df)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(range(1, n + 1), cumulative_welfare.values, color="#7570b3", linewidth=1.5)
    # Mark the optimal cutoff (where cumulative welfare is maximized)
    optimal_idx = cumulative_welfare.idxmax()
    ax.axvline(optimal_idx, color="red", linestyle="--", linewidth=1.5,
               label=f"Optimal cutoff: {optimal_idx:,} households")
    ax.axhline(cumulative_welfare.max(), color="green", linestyle=":", linewidth=1,
               label=f"Max welfare: {cumulative_welfare.max():,.0f}")
    ax.set_xlabel("Number of Households Targeted (ranked by priority score)", fontsize=12)
    ax.set_ylabel("Cumulative Expected Welfare", fontsize=12)
    ax.set_title("Cumulative Welfare Curve (Targeting by Priority Score Rank)",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_figure(fig, "13_cumulative_welfare_curve.png")
    plt.close(fig)


def main():
    """Run the full policy optimization pipeline."""
    ensure_dirs()

    print("=" * 60)
    print("POLICY OPTIMIZATION / TARGETING")
    print("=" * 60)

    # Load CATE results
    print("\n[1/5] Loading Causal Forest results...")
    df = load_cate_results()
    print(f"  Loaded {len(df)} households with priority scores")
    print(f"  Score range: [{df['cf_priority_score'].min():,.0f}, {df['cf_priority_score'].max():,.0f}]")

    # Estimate costs
    print("\n[2/5] Estimating household costs...")
    df["estimated_cost"] = estimate_household_cost(df)
    total_potential_cost = df["estimated_cost"].sum()
    print(f"  Average estimated cost per household: {df['estimated_cost'].mean():,.0f} tenge")
    print(f"  Total potential cost (all households): {total_potential_cost:,.0f} tenge")

    # Define budget (use realistic fraction — e.g., enough for ~5% of households)
    # Based on data: 680 treated out of 77,744 -> ~0.87%, so let's use similar scale
    budget = df.loc[df[TREATMENT_COL] == 1, "estimated_cost"].sum()
    if budget == 0:
        budget = total_potential_cost * 0.01  # 1% of total as fallback
    print(f"  Budget for optimization: {budget:,.0f} tenge")
    print(f"  (Based on actual total ASP spending in the dataset)")

    # Compare strategies
    print("\n[3/5] Comparing targeting strategies...")
    optimized_df, comparison_df = compare_strategies(df, budget)

    # Save results
    print("\n[4/5] Saving results...")
    save_table(comparison_df, "policy_comparison.csv")

    # Save selected households
    selected = optimized_df[optimized_df["optimized_assign"] == 1].copy()
    selected_summary = selected[[
        "cf_priority_score", "estimated_cost", "vulnerability_level",
        "region_code", "FAMILY_CNT", "HEAD_INCOME"
    ]].describe().T
    save_table(selected_summary, "optimized_selection_summary.csv")
    save_table(
        selected.head(50).reset_index(drop=True),
        "optimized_top50_households.csv"
    )

    # Improvement over random
    opt_welfare = comparison_df.loc["Optimized (CATE-based)", "total_expected_welfare"]
    rand_welfare = comparison_df.loc["Random", "total_expected_welfare"]
    if rand_welfare != 0:
        improvement = (opt_welfare - rand_welfare) / abs(rand_welfare) * 100
    else:
        improvement = float("inf")
    print(f"\n  Improvement of optimized over random: {improvement:+.1f}%")

    # Plots
    print("\n[5/5] Generating policy visualizations...")
    plot_strategy_comparison(comparison_df)
    plot_budget_sensitivity(df)
    plot_cate_rank_curve(df)

    print("\n" + "=" * 60)
    print("POLICY OPTIMIZATION COMPLETE")
    print(f"Results saved to: {TABLES_DIR}")
    print(f"Figures saved to: {FIGURES_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
