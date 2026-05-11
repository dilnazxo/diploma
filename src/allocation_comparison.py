"""
Allocation Comparison: Current ASP vs Model-Based Targeting.

Compares four allocation strategies (keeping N = actual ASP recipients):
1. Current allocation: households with asp_received = 1
2. Causal Forest model allocation: top N by cf_priority_score
3. DR-Learner model allocation: top N by dr_priority_score
4. Random allocation: N randomly selected households

Outputs:
- allocation_overlap.csv
- allocation_group_summary.csv
- allocation_by_region.csv
- allocation_by_vulnerability.csv
- allocation_comparison_report.md
- 6 PNG visualizations

NOTE: This is a targeting comparison based on available household
characteristics and priority scores. It does NOT prove that model-based
allocation would increase future income — the dataset does not contain
a before-after outcome.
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

plt.style.use("seaborn-v0_8-whitegrid")

STRATEGY_NAMES = [
    "Current ASP allocation",
    "Causal Forest priority allocation",
    "DR-Learner priority allocation",
    "Random allocation",
]
STRATEGY_COLORS = ["#fc8d62", "#8da0cb", "#66c2a5", "#e78ac3"]


# ---------------------------------------------------------------------------
# A. Load & merge data
# ---------------------------------------------------------------------------

def load_data() -> pd.DataFrame:
    """Load processed dataset and merge with CF / DR priority scores."""
    print("[1/8] Loading data...")

    proc = pd.read_csv(PROCESSED_DATA_PATH)
    cf = pd.read_csv(TABLES_DIR / "causal_forest_results.csv")
    dr = pd.read_csv(TABLES_DIR / "dr_learner_results.csv")

    assert len(proc) == len(cf) == len(dr), (
        f"Row count mismatch: proc={len(proc)}, cf={len(cf)}, dr={len(dr)}"
    )
    assert "cf_priority_score" in cf.columns, "cf_priority_score not found in CF results"
    assert "dr_priority_score" in dr.columns, "dr_priority_score not found in DR results"

    # CF results have no FAMILY_ID — merge by index (row order identical)
    df = proc.copy()
    df["cf_priority_score"] = cf["cf_priority_score"].values
    df["dr_priority_score"] = dr["dr_priority_score"].values

    n_treated = int(df[TREATMENT_COL].sum())
    print(f"  Loaded {len(df)} households, {n_treated} actual ASP recipients")
    print(f"  cf_priority_score range: [{df['cf_priority_score'].min():,.0f}, "
          f"{df['cf_priority_score'].max():,.0f}]")
    print(f"  dr_priority_score range: [{df['dr_priority_score'].min():,.0f}, "
          f"{df['dr_priority_score'].max():,.0f}]")

    return df


# ---------------------------------------------------------------------------
# B. Define allocation groups
# ---------------------------------------------------------------------------

def define_allocations(df: pd.DataFrame) -> dict:
    """Return dict mapping strategy name → set of integer indices."""
    N = int(df[TREATMENT_COL].sum())
    print(f"\n[2/8] Defining allocation groups (N = {N} each)...")

    current_idx = set(df.index[df[TREATMENT_COL] == 1])
    cf_idx = set(df.nlargest(N, "cf_priority_score").index)
    dr_idx = set(df.nlargest(N, "dr_priority_score").index)

    np.random.seed(RANDOM_STATE)
    random_idx = set(np.random.choice(df.index, size=N, replace=False))

    allocations = {
        "Current ASP allocation": current_idx,
        "Causal Forest priority allocation": cf_idx,
        "DR-Learner priority allocation": dr_idx,
        "Random allocation": random_idx,
    }

    for name, idx in allocations.items():
        print(f"  {name}: {len(idx)} households")

    return allocations


# ---------------------------------------------------------------------------
# C. Overlap metrics
# ---------------------------------------------------------------------------

def compute_overlap(allocations: dict) -> pd.DataFrame:
    """Compute pairwise overlap between allocation strategies."""
    print("\n[3/8] Computing overlap metrics...")

    pairs = [
        ("Current ASP allocation", "Causal Forest priority allocation"),
        ("Current ASP allocation", "DR-Learner priority allocation"),
        ("Causal Forest priority allocation", "DR-Learner priority allocation"),
        ("Current ASP allocation", "Random allocation"),
    ]

    rows = []
    for a, b in pairs:
        overlap = allocations[a] & allocations[b]
        rows.append({
            "allocation_pair": f"{a}  vs  {b}",
            "overlap_count": len(overlap),
            "size_A": len(allocations[a]),
            "size_B": len(allocations[b]),
            "overlap_share_of_A": round(len(overlap) / len(allocations[a]) * 100, 2),
            "overlap_share_of_B": round(len(overlap) / len(allocations[b]) * 100, 2),
        })
        print(f"  {a[:20]:20s} vs {b[:20]:20s}: "
              f"{len(overlap)} overlap ({len(overlap)/len(allocations[a])*100:.1f}%)")

    overlap_df = pd.DataFrame(rows)
    return overlap_df


# ---------------------------------------------------------------------------
# D. Summary characteristics per group
# ---------------------------------------------------------------------------

def compute_group_summary(df: pd.DataFrame, allocations: dict) -> pd.DataFrame:
    """Compute summary statistics for each allocation group."""
    print("\n[4/8] Computing group summary characteristics...")

    rows = []
    for name in STRATEGY_NAMES:
        idx = list(allocations[name])
        sub = df.loc[idx]

        row = {"allocation_strategy": name}
        row["selected_households"] = len(sub)

        # Income (from outcome_proxy = AVG_INCOME_OPV)
        if "outcome_proxy" in sub.columns:
            row["mean_AVG_INCOME_OPV"] = round(sub["outcome_proxy"].mean(), 2)
            row["median_AVG_INCOME_OPV"] = round(sub["outcome_proxy"].median(), 2)

        # Targeting score (composite social need)
        if OUTCOME_COL in sub.columns:
            row["mean_targeting_score"] = round(sub[OUTCOME_COL].mean(), 2)
            row["median_targeting_score"] = round(sub[OUTCOME_COL].median(), 2)
        if "HEAD_INCOME" in sub.columns:
            row["mean_HEAD_INCOME"] = round(sub["HEAD_INCOME"].mean(), 2)
            row["median_HEAD_INCOME"] = round(sub["HEAD_INCOME"].median(), 2)

        # Vulnerability
        if "vulnerability_level" in sub.columns:
            row["mean_vulnerability_level"] = round(sub["vulnerability_level"].mean(), 2)
            row["share_vulnerability_4_5"] = round(
                (sub["vulnerability_level"].isin([4, 5])).mean() * 100, 2)

        # Debt
        if "DEBT_PASTDUE_VALUE" in sub.columns:
            row["mean_DEBT_PASTDUE_VALUE"] = round(sub["DEBT_PASTDUE_VALUE"].mean(), 2)
            row["share_has_debt"] = round(
                (sub["DEBT_PASTDUE_VALUE"] > 0).mean() * 100, 2)

        # Demographics
        if "FAMILY_CNT" in sub.columns:
            row["mean_FAMILY_CNT"] = round(sub["FAMILY_CNT"].mean(), 2)
        if "HEAD_AGE" in sub.columns:
            row["mean_HEAD_AGE"] = round(sub["HEAD_AGE"].mean(), 2)
        if "IS_WORKING" in sub.columns:
            row["share_working"] = round((sub["IS_WORKING"] > 0).mean() * 100, 2)

        # Points
        if "points" in sub.columns:
            row["mean_points"] = round(sub["points"].mean(), 2)

        # Priority scores
        if "cf_priority_score" in sub.columns:
            row["mean_cf_priority_score"] = round(sub["cf_priority_score"].mean(), 2)
            row["total_cf_priority_score"] = round(sub["cf_priority_score"].sum(), 2)
        if "dr_priority_score" in sub.columns:
            row["mean_dr_priority_score"] = round(sub["dr_priority_score"].mean(), 2)
            row["total_dr_priority_score"] = round(sub["dr_priority_score"].sum(), 2)

        # Cost
        if "ASP_AMOUNT" in sub.columns:
            treated_sub = sub[sub["ASP_AMOUNT"] > 0]
            if len(treated_sub) > 0:
                row["mean_ASP_AMOUNT_if_available"] = round(treated_sub["ASP_AMOUNT"].mean(), 2)
                row["total_estimated_cost_if_available"] = round(treated_sub["ASP_AMOUNT"].sum(), 2)
            else:
                row["mean_ASP_AMOUNT_if_available"] = np.nan
                row["total_estimated_cost_if_available"] = np.nan

        rows.append(row)

    summary_df = pd.DataFrame(rows).set_index("allocation_strategy")
    return summary_df


# ---------------------------------------------------------------------------
# E. Regional distribution
# ---------------------------------------------------------------------------

def compute_by_region(df: pd.DataFrame, allocations: dict) -> pd.DataFrame:
    """Compute regional breakdown for each allocation strategy."""
    print("\n[5/8] Computing regional distribution...")

    if "region_code" not in df.columns:
        print("  region_code not found, skipping.")
        return pd.DataFrame()

    rows = []
    for name in STRATEGY_NAMES:
        idx = list(allocations[name])
        sub = df.loc[idx]
        total = len(sub)
        for rc in sorted(df["region_code"].unique()):
            region_sub = sub[sub["region_code"] == rc]
            rows.append({
                "allocation_strategy": name,
                "region_code": int(rc),
                "selected_households": len(region_sub),
                "share_within_strategy": round(len(region_sub) / total * 100, 2) if total > 0 else 0,
                "mean_vulnerability_level": round(region_sub["vulnerability_level"].mean(), 2) if "vulnerability_level" in region_sub.columns and len(region_sub) > 0 else np.nan,
                "mean_AVG_INCOME_OPV": round(region_sub["outcome_proxy"].mean(), 2) if "outcome_proxy" in region_sub.columns and len(region_sub) > 0 else np.nan,
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# F. Vulnerability distribution
# ---------------------------------------------------------------------------

def compute_by_vulnerability(df: pd.DataFrame, allocations: dict) -> pd.DataFrame:
    """Compute vulnerability breakdown for each allocation strategy."""
    print("\n[6/8] Computing vulnerability distribution...")

    if "vulnerability_level" not in df.columns:
        print("  vulnerability_level not found, skipping.")
        return pd.DataFrame()

    rows = []
    for name in STRATEGY_NAMES:
        idx = list(allocations[name])
        sub = df.loc[idx]
        total = len(sub)
        for vl in sorted(df["vulnerability_level"].unique()):
            v_sub = sub[sub["vulnerability_level"] == vl]
            rows.append({
                "allocation_strategy": name,
                "vulnerability_level": int(vl),
                "selected_households": len(v_sub),
                "share_within_strategy": round(len(v_sub) / total * 100, 2) if total > 0 else 0,
                "mean_AVG_INCOME_OPV": round(v_sub["outcome_proxy"].mean(), 2) if "outcome_proxy" in v_sub.columns and len(v_sub) > 0 else np.nan,
                "mean_DEBT_PASTDUE_VALUE": round(v_sub["DEBT_PASTDUE_VALUE"].mean(), 2) if "DEBT_PASTDUE_VALUE" in v_sub.columns and len(v_sub) > 0 else np.nan,
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# G. Visualizations
# ---------------------------------------------------------------------------

def plot_overlap(overlap_df: pd.DataFrame):
    """G1: Bar chart of overlap between Current and each other strategy."""
    # Filter rows with Current
    current_rows = overlap_df[overlap_df["allocation_pair"].str.startswith("Current")].copy()
    labels = [p.split("  vs  ")[1] for p in current_rows["allocation_pair"]]
    counts = current_rows["overlap_count"].values
    shares = current_rows["overlap_share_of_A"].values

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(labels, counts, color=STRATEGY_COLORS[1:4],
                  edgecolor="black", linewidth=0.5)
    for bar, share in zip(bars, shares):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                f"{share:.1f}%", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_ylabel("Overlapping households", fontsize=12)
    ax.set_title("Overlap with Current ASP Allocation",
                 fontsize=14, fontweight="bold")
    ax.tick_params(axis="x", rotation=10)
    plt.tight_layout()
    save_figure(fig, "allocation_overlap_current_vs_models.png")
    plt.close(fig)


def plot_vulnerability_comparison(summary_df: pd.DataFrame):
    """G2: Mean vulnerability and share of vuln 4-5."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    names = summary_df.index.tolist()

    # Mean vulnerability
    vals = summary_df["mean_vulnerability_level"].values
    axes[0].bar(names, vals, color=STRATEGY_COLORS, edgecolor="black", linewidth=0.5)
    for i, v in enumerate(vals):
        axes[0].text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Mean vulnerability level")
    axes[0].set_title("Mean Vulnerability Level", fontsize=12, fontweight="bold")
    axes[0].tick_params(axis="x", rotation=15, labelsize=9)

    # Share vulnerability 4-5
    vals2 = summary_df["share_vulnerability_4_5"].values
    axes[1].bar(names, vals2, color=STRATEGY_COLORS, edgecolor="black", linewidth=0.5)
    for i, v in enumerate(vals2):
        axes[1].text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Share (%)")
    axes[1].set_title("Share of Vulnerability Levels 4–5", fontsize=12, fontweight="bold")
    axes[1].tick_params(axis="x", rotation=15, labelsize=9)

    plt.suptitle("Vulnerability Comparison Across Allocation Strategies",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_figure(fig, "allocation_vulnerability_comparison.png")
    plt.close(fig)


def plot_income_comparison(summary_df: pd.DataFrame):
    """G3: Mean AVG_INCOME_OPV."""
    names = summary_df.index.tolist()
    vals = summary_df["mean_AVG_INCOME_OPV"].values

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(names, vals, color=STRATEGY_COLORS, edgecolor="black", linewidth=0.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 0.5,
                f"{v:,.0f}", ha="center", va="center", fontsize=11, fontweight="bold")
    ax.set_ylabel("Mean AVG_INCOME_OPV (tenge)", fontsize=12)
    ax.set_title("Mean Income Proxy by Allocation Strategy",
                 fontsize=14, fontweight="bold")
    ax.tick_params(axis="x", rotation=15, labelsize=9)
    plt.tight_layout()
    save_figure(fig, "allocation_income_comparison.png")
    plt.close(fig)


def plot_debt_comparison(summary_df: pd.DataFrame):
    """G4: Mean DEBT_PASTDUE_VALUE."""
    if "mean_DEBT_PASTDUE_VALUE" not in summary_df.columns:
        return
    names = summary_df.index.tolist()
    vals = summary_df["mean_DEBT_PASTDUE_VALUE"].values

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(names, vals, color=STRATEGY_COLORS, edgecolor="black", linewidth=0.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 0.5,
                f"{v:,.0f}", ha="center", va="center", fontsize=11, fontweight="bold")
    ax.set_ylabel("Mean overdue debt (tenge)", fontsize=12)
    ax.set_title("Mean Debt by Allocation Strategy",
                 fontsize=14, fontweight="bold")
    ax.tick_params(axis="x", rotation=15, labelsize=9)
    plt.tight_layout()
    save_figure(fig, "allocation_debt_comparison.png")
    plt.close(fig)


def plot_priority_score_comparison(summary_df: pd.DataFrame):
    """G5: Mean CF and DR priority scores."""
    names = summary_df.index.tolist()
    cf_vals = summary_df["mean_cf_priority_score"].values
    dr_vals = summary_df["mean_dr_priority_score"].values

    x = np.arange(len(names))
    w = 0.35

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - w / 2, cf_vals, width=w, label="CF priority score",
           color="#8da0cb", edgecolor="black", linewidth=0.5)
    ax.bar(x + w / 2, dr_vals, width=w, label="DR priority score",
           color="#fc8d62", edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9, rotation=15)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylabel("Mean priority score (tenge)", fontsize=12)
    ax.set_title("Mean Priority Scores by Allocation Strategy",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    plt.tight_layout()
    save_figure(fig, "allocation_priority_score_comparison.png")
    plt.close(fig)


def plot_region_distribution(region_df: pd.DataFrame):
    """G6: Grouped bar chart of selected households by region."""
    if region_df.empty:
        return

    regions = sorted(region_df["region_code"].unique())
    fig, ax = plt.subplots(figsize=(14, 6))
    n_strategies = len(STRATEGY_NAMES)
    w = 0.8 / n_strategies
    x = np.arange(len(regions))

    for i, name in enumerate(STRATEGY_NAMES):
        sub = region_df[region_df["allocation_strategy"] == name]
        vals = [sub.loc[sub["region_code"] == r, "selected_households"].values[0]
                if r in sub["region_code"].values else 0 for r in regions]
        ax.bar(x + i * w, vals, width=w, label=name,
               color=STRATEGY_COLORS[i], edgecolor="black", linewidth=0.3)

    ax.set_xticks(x + w * (n_strategies - 1) / 2)
    ax.set_xticklabels([f"Region {int(r)}" for r in regions], fontsize=10)
    ax.set_ylabel("Selected households", fontsize=12)
    ax.set_title("Regional Distribution of Selected Households",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=9, loc="upper right")
    plt.tight_layout()
    save_figure(fig, "allocation_region_distribution.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# H. Markdown report
# ---------------------------------------------------------------------------

def write_report(overlap_df, summary_df, N):
    """Write allocation_comparison_report.md."""
    print("\n[8/8] Writing markdown report...")
    lines = [
        "# Allocation Comparison: Current ASP vs Model-Based Targeting",
        "",
        "## What Was Compared",
        "",
        f"We compare **four allocation strategies**, each selecting **N = {N}** "
        "households (equal to the number of actual ASP recipients):",
        "",
        "| Strategy | Selection rule |",
        "|----------|---------------|",
        "| Current ASP allocation | Households that actually received ASP (`asp_received = 1`) |",
        "| Causal Forest priority allocation | Top N households by `cf_priority_score` |",
        "| DR-Learner priority allocation | Top N households by `dr_priority_score` |",
        "| Random allocation | N randomly selected households (seed = 42) |",
        "",
        "## Overlap Analysis",
        "",
        "Overlap measures how many households are selected by **both** strategies "
        "in a given pair. A high overlap means the two strategies agree on who "
        "should receive ASP; a low overlap means they target different households.",
        "",
    ]

    # Overlap table
    lines.append("| Pair | Overlap | Share of A | Share of B |")
    lines.append("|------|---------|-----------|-----------|")
    for _, row in overlap_df.iterrows():
        lines.append(
            f"| {row['allocation_pair']} | {row['overlap_count']} | "
            f"{row['overlap_share_of_A']:.1f}% | {row['overlap_share_of_B']:.1f}% |"
        )
    lines.append("")

    # Summary
    lines.append("## Group Characteristics Summary")
    lines.append("")
    lines.append("See `allocation_group_summary.csv` for full details. Key metrics "
                 "include mean income, vulnerability, debt, family size, and priority scores "
                 "for each allocation group.")
    lines.append("")

    # Interpretation guidance
    lines.append("## How to Interpret")
    lines.append("")
    lines.append("- **Low overlap between Current and Model allocations** means the "
                 "model-based ranking selects a largely different set of households "
                 "than the current ASP programme.")
    lines.append("- **Higher mean vulnerability** in model-selected groups suggests "
                 "the model prioritises more vulnerable households.")
    lines.append("- **Higher total priority score** indicates greater aggregate "
                 "predicted benefit under the model's ranking.")
    lines.append("")

    # Limitation
    lines.append("## Important Limitation")
    lines.append("")
    lines.append("This comparison **does not prove** that model-based allocation "
                 "would increase future income. The current dataset does not contain "
                 "a clearly separated before-after income outcome. The analysis "
                 "compares targeting patterns and priority rankings based on "
                 "available household characteristics and model-derived scores.")
    lines.append("")

    report_path = TABLES_DIR / "allocation_comparison_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  Saved: {report_path}")


# ---------------------------------------------------------------------------
# I. Console summary
# ---------------------------------------------------------------------------

def print_console_summary(overlap_df, summary_df):
    """Print key results to console."""
    print("\n" + "=" * 60)
    print("KEY RESULTS")
    print("=" * 60)

    N = int(summary_df.loc[STRATEGY_NAMES[0], "selected_households"])
    print(f"\n  N actual ASP recipients: {N}")

    # Overlap
    for _, row in overlap_df.iterrows():
        print(f"  Overlap {row['allocation_pair']}: "
              f"{row['overlap_count']} ({row['overlap_share_of_A']:.1f}%)")

    # Vulnerability
    print("\n  Mean vulnerability level:")
    for name in STRATEGY_NAMES:
        v = summary_df.loc[name, "mean_vulnerability_level"]
        print(f"    {name}: {v:.2f}")

    # Income
    print("\n  Mean AVG_INCOME_OPV:")
    for name in STRATEGY_NAMES:
        v = summary_df.loc[name, "mean_AVG_INCOME_OPV"]
        print(f"    {name}: {v:,.0f}")

    # Priority scores
    print("\n  Mean CF priority score:")
    for name in STRATEGY_NAMES:
        v = summary_df.loc[name, "mean_cf_priority_score"]
        print(f"    {name}: {v:,.0f}")

    print("\n  Mean DR priority score:")
    for name in STRATEGY_NAMES:
        v = summary_df.loc[name, "mean_dr_priority_score"]
        print(f"    {name}: {v:,.0f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ensure_dirs()

    print("=" * 60)
    print("ALLOCATION COMPARISON: CURRENT ASP vs MODEL-BASED TARGETING")
    print("=" * 60)

    # A. Load data
    df = load_data()

    # B. Define allocations
    allocations = define_allocations(df)
    N = len(allocations["Current ASP allocation"])

    # C. Overlap
    overlap_df = compute_overlap(allocations)
    save_table(overlap_df.set_index("allocation_pair"), "allocation_overlap.csv")

    # D. Group summary
    summary_df = compute_group_summary(df, allocations)
    save_table(summary_df, "allocation_group_summary.csv")

    # E. Regional distribution
    region_df = compute_by_region(df, allocations)
    if not region_df.empty:
        region_df.to_csv(TABLES_DIR / "allocation_by_region.csv",
                         index=False, encoding="utf-8-sig")
        print(f"  Saved: {TABLES_DIR / 'allocation_by_region.csv'}")

    # F. Vulnerability distribution
    vuln_df = compute_by_vulnerability(df, allocations)
    if not vuln_df.empty:
        vuln_df.to_csv(TABLES_DIR / "allocation_by_vulnerability.csv",
                       index=False, encoding="utf-8-sig")
        print(f"  Saved: {TABLES_DIR / 'allocation_by_vulnerability.csv'}")

    # G. Plots
    print("\n[7/8] Generating visualizations...")
    plot_overlap(overlap_df)
    plot_vulnerability_comparison(summary_df)
    plot_income_comparison(summary_df)
    plot_debt_comparison(summary_df)
    plot_priority_score_comparison(summary_df)
    plot_region_distribution(region_df)

    # H. Report
    write_report(overlap_df, summary_df, N)

    # I. Console summary
    print_console_summary(overlap_df, summary_df)

    print("\n" + "=" * 60)
    print("ALLOCATION COMPARISON COMPLETE")
    print(f"Tables: {TABLES_DIR}")
    print(f"Figures: {FIGURES_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
