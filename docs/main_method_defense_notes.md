# Main Method: Defense Notes

Short explanation of the Causal Forest part of the diploma project, written in simple language for the defense presentation.

---

## What problem does this project solve?

Kazakhstan's Targeted Social Assistance program (ASP/TSA) provides cash transfers to low-income households. The government has a limited budget, so it cannot help everyone. The question is: **which households should receive ASP to maximize overall welfare?**

Currently, ASP is assigned based on income thresholds and categorical eligibility. This means every eligible household gets the same treatment regardless of how much they would actually benefit. Our project proposes a **data-driven approach**: use machine learning to predict which households benefit the most, and prioritize them.

---

## What does "treatment" mean?

In our project, **treatment = receiving ASP (Targeted Social Assistance)**.

We define:
- `asp_received = 1` if the household received an ASP payment (`ASP_AMOUNT > 0`).
- `asp_received = 0` otherwise.

Out of 77,744 households in the dataset, only 680 (0.87%) received ASP.

---

## What does "outcome" mean?

The outcome is what we want to measure the effect of ASP on. Ideally, this would be **household income measured after receiving ASP** (a post-treatment outcome).

**Our dataset limitation:** We do not have a true post-treatment outcome. The income variable `AVG_INCOME_OPV` is measured at the same point in time as treatment status, not after treatment. Therefore, we use it as a **proxy outcome** for methodological demonstration.

This means: our estimated treatment effects show what the pipeline *would* produce, but they should not be cited as final causal evidence of ASP impact.

---

## What does Causal Forest do?

Causal Forest is a machine learning method that estimates **how the effect of treatment varies across individuals**.

Traditional methods estimate one number: the Average Treatment Effect (ATE) — "on average, ASP changes income by X tenge." But this average hides variation. Some households benefit a lot, others benefit little or not at all.

Causal Forest estimates a **Conditional Average Treatment Effect (CATE)** for each household — a personalized predicted effect based on that household's characteristics (family size, age, income, region, etc.).

---

## What is ATE?

**Average Treatment Effect (ATE)** = the average predicted effect of ASP across all households.

In our results, the ATE is approximately **-50,663 tenge**. The negative sign reflects that treated households are poorer (they qualified for ASP *because* they have low income) — this is selection bias, not a harmful effect of ASP. With a true post-treatment outcome, we would expect the ATE to be positive.

---

## What is CATE?

**Conditional Average Treatment Effect (CATE)** = the predicted effect of ASP for a *specific* household, given its characteristics.

For example:
- Household with CATE = +200,000 → predicted to benefit significantly from ASP.
- Household with CATE = -50,000 → predicted to have lower outcome if treated (likely reflects selection patterns in the proxy outcome, not real harm).

The distribution of CATE shows **heterogeneity**: not all households respond equally to ASP.

---

## Why is CATE useful for policy targeting?

If we know each household's predicted CATE, we can **prioritize** households with the highest expected benefit.

Given a limited budget, instead of treating random households or using simple income cutoffs, we select those with the largest positive CATE. This is called **CATE-based targeting** and it maximizes total expected welfare:

$$\max \sum_{i} \hat{\tau}_i \cdot a_i \quad \text{subject to} \quad \sum_i c_i \cdot a_i \leq B$$

Where $\hat{\tau}_i$ is the predicted CATE, $c_i$ is the cost, $a_i \in \{0,1\}$ is the assignment decision, and $B$ is the budget.

---

## What does policy optimization do?

The policy optimization module compares three targeting strategies:

1. **Optimized (CATE-based):** Rank households by predicted CATE and select from the top until the budget is exhausted. This maximizes expected welfare.
2. **Random:** Select households randomly within the same budget. This is the baseline.
3. **Current ASP:** Use the actual treatment assignments from the dataset.

Our results show that CATE-based targeting produces **significantly higher expected welfare** than both random and current targeting under the same budget.

---

## Why are ASP_AMOUNT and DATE_ASP excluded from model features?

- **ASP_AMOUNT** directly determines the treatment variable (`asp_received = 1 if ASP_AMOUNT > 0`). Including it as a feature would mean the model could trivially distinguish treated from untreated households — this is **data leakage** and would invalidate the causal estimates.
- **DATE_ASP** is only available for treated households (it is missing for all untreated households). Including it would also leak treatment status into the model.

Both variables are excluded from the covariate matrix X. This is documented in `results/tables/model_features.csv` and `results/tables/shared_model_specification.csv`.

---

## What is the dataset limitation?

The current dataset (`top_regions_12_02.csv`) does not contain a clearly separated post-treatment income outcome. The income variables (`AVG_INCOME_OPV`, `HEAD_INCOME`) are measured concurrently with treatment status, not after ASP receipt.

This means:
- The estimated ATE and CATE reflect **associations** in the data, not pure causal effects.
- The negative ATE is driven by **selection bias** (poor households are selected for ASP).
- The results should be presented as a **methodological demonstration** of the causal ML pipeline, not as final policy evidence.

Despite this limitation, the project successfully demonstrates:
1. How to estimate heterogeneous treatment effects using Causal Forest.
2. How to use CATE for budget-constrained policy targeting.
3. How to compare targeting strategies.

---

## What can be improved when the larger dataset is provided?

The supervisor may provide a larger dataset with the same structure or with a true post-treatment outcome. When that happens:

1. **Replace the data file** in `data/` and update `RAW_DATA_PATH` in `src/utils.py`.
2. **Replace the outcome column** by updating `OUTCOME_COL` in `src/utils.py` to the new post-treatment variable name.
3. **Re-run the full pipeline:** `preprocessing.py` → `data_exploration.py` → `causal_forest_main.py` → `policy_optimization.py` → `generate_final_tables.py`.

All scripts are modular and reusable. No code changes are needed beyond updating the configuration constants in `src/utils.py`.

With a true post-treatment outcome:
- The ATE would reflect the genuine average effect of ASP.
- The CATE distribution would show real heterogeneity in treatment response.
- The policy optimization results would have direct policy relevance.
