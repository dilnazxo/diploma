"""
Generate final clean tables for diploma thesis.

Reads existing result files and produces:
- final_table_1_dataset_summary.csv
- final_table_2_causal_forest_summary.csv
- final_table_3_policy_optimization.csv
- final_tables.md (all three tables in markdown, ready to copy into thesis)
"""

import pandas as pd
import numpy as np

from utils import (
    TABLES_DIR,
    TREATMENT_COL,
    OUTCOME_COL,
    ensure_dirs,
    load_processed_data,
)


def generate_table_1():
    """Dataset summary table."""
    df = load_processed_data()
    treated = df[df[TREATMENT_COL] == 1]
    control = df[df[TREATMENT_COL] == 0]

    table = pd.DataFrame({
        "Metric": [
            "Total households",
            "Treated households (ASP received)",
            "Control households (no ASP)",
            "Treatment rate (%)",
            "Average proxy outcome (AVG_INCOME_OPV, tenge)",
            "Average vulnerability level",
            "Average ASP amount among treated (tenge)",
        ],
        "Value": [
            len(df),
            len(treated),
            len(control),
            round(len(treated) / len(df) * 100, 2),
            round(df[OUTCOME_COL].mean(), 2),
            round(df["vulnerability_level"].mean(), 2),
            round(treated["ASP_AMOUNT"].mean(), 2) if "ASP_AMOUNT" in treated.columns else "N/A",
        ],
    })
    return table


def generate_table_2():
    """Causal Forest summary table."""
    summary = pd.read_csv(TABLES_DIR / "causal_forest_summary.csv")
    vals = dict(zip(summary["Metric"], summary["Value"]))

    table = pd.DataFrame({
        "Metric": [
            "Mean priority score (ATE)",
            "ATE lower 95% CI",
            "ATE upper 95% CI",
            "Mean priority score",
            "Min priority score",
            "Max priority score",
            "Median priority score",
            "Std priority score",
            "Households with positive score",
            "Positive score share (%)",
            "Households with negative score",
        ],
        "Value": [
            round(vals["ATE"], 2),
            round(vals["ATE_CI_lower"], 2),
            round(vals["ATE_CI_upper"], 2),
            round(vals["CATE_mean"], 2),
            round(vals["CATE_min"], 2),
            round(vals["CATE_max"], 2),
            round(vals["CATE_median"], 2),
            round(vals["CATE_std"], 2),
            int(vals["N_positive_CATE"]),
            round(vals["Pct_positive_CATE"], 2),
            int(vals["N_negative_CATE"]),
        ],
    })
    return table


def generate_table_3():
    """Policy optimization comparison table."""
    policy = pd.read_csv(TABLES_DIR / "policy_comparison.csv")

    # Compute improvement over random
    opt_row = policy[policy["strategy"] == "Optimized (CATE-based)"].iloc[0]
    rand_row = policy[policy["strategy"] == "Random"].iloc[0]
    curr_row = policy[policy["strategy"] == "Current ASP"].iloc[0]

    rand_welfare = rand_row["total_expected_welfare"]

    def improvement_over_random(welfare):
        if rand_welfare != 0:
            return round((welfare - rand_welfare) / abs(rand_welfare) * 100, 1)
        return "N/A"

    table = pd.DataFrame({
        "Strategy": [
            "Optimized (CATE-based)",
            "Random",
            "Current ASP",
        ],
        "Selected households": [
            int(opt_row["n_selected"]),
            int(rand_row["n_selected"]),
            int(curr_row["n_selected"]),
        ],
        "Budget used (tenge)": [
            round(opt_row["total_cost"], 0),
            round(rand_row["total_cost"], 0),
            round(curr_row["total_cost"], 0),
        ],
        "Total expected welfare (tenge)": [
            round(opt_row["total_expected_welfare"], 0),
            round(rand_row["total_expected_welfare"], 0),
            round(curr_row["total_expected_welfare"], 0),
        ],
        "Improvement over random (%)": [
            improvement_over_random(opt_row["total_expected_welfare"]),
            "baseline",
            improvement_over_random(curr_row["total_expected_welfare"]),
        ],
    })
    return table


def generate_markdown(t1, t2, t3):
    """Generate all three tables in markdown format."""
    lines = []
    lines.append("# Final Tables for Diploma Thesis")
    lines.append("")
    lines.append("## Table 1: Dataset Summary")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")
    for _, row in t1.iterrows():
        lines.append(f"| {row['Metric']} | {row['Value']} |")

    lines.append("")
    lines.append("## Table 2: Causal Forest Results")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")
    for _, row in t2.iterrows():
        val = row["Value"]
        if isinstance(val, float):
            val = f"{val:,.2f}"
        lines.append(f"| {row['Metric']} | {val} |")

    lines.append("")
    lines.append("## Table 3: Policy Optimization Comparison")
    lines.append("")
    cols = t3.columns.tolist()
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
    for _, row in t3.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                vals.append(f"{v:,.0f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("**Note:** The outcome variable (`outcome_proxy` = `AVG_INCOME_OPV`) is a proxy and NOT a true post-treatment outcome. "
                 "Results demonstrate the causal machine learning methodology and policy targeting pipeline. "
                 "When a true post-treatment outcome is available, update `OUTCOME_COL` in `src/utils.py` and re-run the pipeline.")
    lines.append("")
    lines.append("**Note:** `ASP_AMOUNT` and `DATE_ASP` are excluded from model covariates (X) to prevent data leakage.")
    lines.append("")

    return "\n".join(lines)


def main():
    ensure_dirs()

    print("=" * 60)
    print("GENERATING FINAL TABLES FOR DIPLOMA")
    print("=" * 60)

    print("\n[1/4] Table 1: Dataset summary...")
    t1 = generate_table_1()
    t1.to_csv(TABLES_DIR / "final_table_1_dataset_summary.csv", index=False, encoding="utf-8-sig")
    print(f"  Saved: {TABLES_DIR / 'final_table_1_dataset_summary.csv'}")

    print("\n[2/4] Table 2: Causal Forest summary...")
    t2 = generate_table_2()
    t2.to_csv(TABLES_DIR / "final_table_2_causal_forest_summary.csv", index=False, encoding="utf-8-sig")
    print(f"  Saved: {TABLES_DIR / 'final_table_2_causal_forest_summary.csv'}")

    print("\n[3/4] Table 3: Policy optimization comparison...")
    t3 = generate_table_3()
    t3.to_csv(TABLES_DIR / "final_table_3_policy_optimization.csv", index=False, encoding="utf-8-sig")
    print(f"  Saved: {TABLES_DIR / 'final_table_3_policy_optimization.csv'}")

    print("\n[4/4] Markdown summary...")
    md = generate_markdown(t1, t2, t3)
    md_path = TABLES_DIR / "final_tables.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"  Saved: {md_path}")

    print("\n" + "=" * 60)
    print("FINAL TABLES COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
