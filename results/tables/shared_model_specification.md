# Shared Model Specification

This document defines the shared treatment, outcome, and covariate specification for both the **Causal Forest** (main method) and the **DR-Learner** (comparison method).

Both methods must use the same T, Y, and X to ensure a valid comparison.

---

## Treatment Variable

| Parameter | Value |
|-----------|-------|
| Column name | `asp_received` |
| Definition | `asp_received = 1` if `ASP_AMOUNT > 0` and not missing, else `0` |
| Treated households | 680 |
| Control households | 77,064 |
| Treatment rate | 0.87% |

---

## Outcome Variable

| Parameter | Value |
|-----------|-------|
| Column name | `outcome_proxy` |
| Source | `AVG_INCOME_OPV` (average income per capita) |
| Type | **Proxy outcome** — NOT a true post-treatment variable |

**Important:** The dataset does not contain a clearly separated post-treatment income outcome. The estimated ATE and CATE should not be interpreted as final causal evidence of ASP impact. When a true post-treatment outcome becomes available, update `OUTCOME_COL` in `src/utils.py` and re-run all scripts.

---

## Covariate Matrix (X) — 18 features

| Index | Feature Name | Description |
|-------|-------------|-------------|
| 0 | `FAMILY_CNT` | Family size |
| 1 | `HEAD_AGE` | Age of household head |
| 2 | `HEAD_INCOME` | Income of household head |
| 3 | `IS_ABLE` | Number of able-bodied family members |
| 4 | `IS_WORKING` | Number of working family members |
| 5 | `min_living_price` | Subsistence minimum for the household |
| 6 | `DEBT_PASTDUE_VALUE` | Overdue debt value |
| 7 | `vulnerability_level` | Encoded FAMILY_CATEGORY (A=1, B=2, C=3, D=4, E=5) |
| 8 | `region_code` | Encoded OBLAST (integer code) |
| 9 | `points` | Scoring points |
| 10 | `score_filtr1` | Filter score 1 |
| 11 | `score_filtr2` | Filter score 2 |
| 12 | `score_filtr3` | Filter score 3 |
| 13 | `score_filtr4` | Filter score 4 |
| 14 | `score_filtr5` | Filter score 5 |
| 15 | `score_filtr6` | Filter score 6 |
| 16 | `score_filtr7` | Filter score 7 |
| 17 | `score_filtr8` | Filter score 8 |

---

## Excluded from X (leakage prevention)

The following columns are **excluded** from the covariate matrix X:

- `ASP_AMOUNT` — directly determines the treatment variable; including it would cause data leakage.
- `DATE_ASP` — treatment timing variable; only available for treated households, would leak treatment status.
- `FAMILY_ID` — identifier, not a feature.
- `OBLAST` — replaced by encoded `region_code`.
- `FAMILY_CATEGORY` — replaced by encoded `vulnerability_level`.

---

## Model Parameters

| Parameter | Value |
|-----------|-------|
| Number of observations | 77,744 |
| Number of features | 18 |
| `random_state` | 42 |
| Cross-validation folds | 5 |
| Processed data file | `data/processed/processed_dataset.csv` |

---

## For Teammate (DR-Learner)

To implement DR-Learner with the same specification:

1. Load `data/processed/processed_dataset.csv`.
2. Use `asp_received` as treatment T.
3. Use `outcome_proxy` as outcome Y.
4. Use the 18 features listed above as covariate matrix X.
5. Do NOT include `ASP_AMOUNT`, `DATE_ASP`, `FAMILY_ID`, or `OBLAST` in X.
6. Use `random_state=42` for reproducibility.
