# Final Tables for Diploma Thesis

## Table 1: Dataset Summary

| Metric | Value |
|--------|-------|
| Total households | 77,744 |
| Treated households (ASP received) | 680 |
| Control households (no ASP) | 77,064 |
| Treatment rate (%) | 0.87 |
| Average proxy outcome (AVG_INCOME_OPV, tenge) | 192,025.31 |
| Average vulnerability level | 2.7 |
| Average ASP amount among treated (tenge) | 1,185,952.93 |

## Table 2: Causal Forest Results

| Metric | Value |
|--------|-------|
| Average Treatment Effect (ATE) | -50,663.03 |
| ATE lower 95% CI | -51,581.32 |
| ATE upper 95% CI | -49,744.75 |
| Mean CATE | -50,663.03 |
| Min CATE | -3,013,103.23 |
| Max CATE | 2,456,350.34 |
| Median CATE | -18,862.50 |
| Std CATE | 130,633.41 |
| Households with positive CATE | 10,511 |
| Positive CATE share (%) | 13.52 |
| Households with negative CATE | 67,233 |

## Table 3: Policy Optimization Comparison

| Strategy | Selected households | Budget used (tenge) | Total expected welfare (tenge) | Improvement over random (%) |
| --- | --- | --- | --- | --- |
| Optimized (CATE-based) | 680 | 680,000,000 | 334,926,447 | +987% |
| Random | 680 | 680,000,000 | -37,764,678 | baseline |
| Current ASP | 680 | 680,000,000 | -39,860,778 | -6% |

---

**Note:** The outcome variable (`outcome_proxy` = `AVG_INCOME_OPV`) is a proxy and NOT a true post-treatment outcome. Results demonstrate the causal machine learning methodology and policy targeting pipeline. When a true post-treatment outcome is available, update `OUTCOME_COL` in `src/utils.py` and re-run the pipeline.

**Note:** `ASP_AMOUNT` and `DATE_ASP` are excluded from model covariates (X) to prevent data leakage.
