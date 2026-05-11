# Causal Machine Learning-Based Targeting and Optimization of Social Assistance Allocation in Kazakhstan

## Diploma Project

**Author:** Дильназ  
**Method:** Causal Forest (Modified Causal Forest-inspired approach)  
**Framework:** EconML CausalForestDML  

---

## Project Goal

This project applies Causal Machine Learning methods to optimize the allocation of Targeted Social Assistance (ASP/TSA) in Kazakhstan. Using a Causal Forest approach, we estimate **heterogeneous treatment effects** — i.e., how the effect of receiving ASP varies across different households — and use these estimates to propose an **optimized targeting policy** that maximizes social welfare under budget constraints.

## Inspiration

This work is inspired by the UNICEF report:  
*"Using Causal Machine Learning to Optimize Social Welfare Policies in Kazakhstan: A Case Study on Cash Transfers and Child-Related Outcomes"*

**Key differences from the UNICEF report:**
1. We use **CausalForestDML** (EconML) rather than the exact MCF package used in the UNICEF study.
2. Our dataset does not contain true post-treatment outcomes, so we use a proxy outcome for methodological demonstration.
3. We focus on income-related outcomes rather than child-specific outcomes.
4. Our implementation is independent and not a reproduction of the UNICEF code.

---

## Dataset

- **File:** `data/top_regions_12_02.csv`
- **Encoding:** cp1251, separator `;`
- **Rows:** 77,744 households
- **Regions:** 6 oblasts of Kazakhstan
- **Treatment:** ASP receipt (680 households, 0.87%)

### Treatment Variable
```
asp_received = 1 if ASP_AMOUNT > 0 (not missing), else 0
```

### Outcome / Proxy Outcome

**IMPORTANT LIMITATION:** The dataset does NOT contain a true post-treatment outcome variable. `AVG_INCOME_OPV` (average income per capita) is used as a **proxy outcome** for methodological demonstration only.

When a dataset with true post-treatment outcomes is provided, simply change `OUTCOME_COL` in `src/utils.py`.

### Key Covariates
- `FAMILY_CNT` — family size
- `HEAD_AGE` — age of household head
- `HEAD_INCOME` — income of household head
- `IS_ABLE` — number of able-bodied members
- `IS_WORKING` — number of working members
- `min_living_price` — subsistence minimum
- `DEBT_PASTDUE_VALUE` — overdue debt
- `vulnerability_level` — encoded from FAMILY_CATEGORY (A=1..E=5)
- `region_code` — encoded from OBLAST
- `points` — scoring points
- `score_filtr1-8` — filter scores

---

## Project Structure

```
diploma/
├── data/
│   ├── raw/
│   ├── processed/
│   │   └── processed_dataset.csv
│   └── top_regions_12_02.csv
│
├── src/
│   ├── utils.py                   # Shared constants, paths, helpers
│   ├── preprocessing.py           # Data cleaning and feature engineering
│   ├── data_exploration.py        # EDA and visualizations
│   ├── causal_forest_main.py      # Main Causal Forest model
│   └── policy_optimization.py     # Budget-constrained targeting
│
├── results/
│   ├── figures/                   # All plots (PNG)
│   └── tables/                    # All summary tables (CSV)
│
├── notebooks/
│   └── 01_main_causal_forest_pipeline.ipynb
│
├── requirements.txt
└── README.md
```

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the pipeline step by step

```bash
cd src

# Step 1: Preprocessing
python preprocessing.py

# Step 2: Exploratory Data Analysis
python data_exploration.py

# Step 3: Causal Forest estimation
python causal_forest_main.py

# Step 4: Policy optimization
python policy_optimization.py
```

### 3. Or use the Jupyter notebook
```bash
jupyter notebook notebooks/01_main_causal_forest_pipeline.ipynb
```

---

## Main Method: Causal Forest (CausalForestDML)

### What is Causal Forest?

Causal Forest is a machine learning method that estimates **Conditional Average Treatment Effects (CATE)** — the expected effect of treatment for each individual, conditional on their characteristics.

Unlike traditional methods that estimate a single Average Treatment Effect (ATE), Causal Forest reveals **heterogeneity**: some households may benefit more from ASP than others.

### Our Implementation

We use `CausalForestDML` from the EconML library, which:
1. Fits a **first-stage outcome model** (Random Forest) to predict Y from X.
2. Fits a **first-stage treatment model** (Random Forest) to predict T from X.
3. Uses **residualization** (doubly-robust approach) to remove confounding.
4. Fits a **causal forest** on the residuals to estimate heterogeneous effects.
5. Uses **cross-fitting** (5-fold) to avoid overfitting.

This is consistent with the Modified Causal Forest logic from the UNICEF report, adapted to the EconML framework.

---

## Policy Optimization

Given predicted CATE for each household, we solve:

```
maximize    Σ (CATE_i × assign_i)
subject to  Σ (cost_i × assign_i) ≤ Budget
            assign_i ∈ {0, 1}
```

We compare three strategies:
1. **Optimized (CATE-based):** Select households with highest positive predicted effect.
2. **Random:** Randomly assign within budget.
3. **Current:** Actual ASP targeting in the dataset.

---

## Dataset Limitation and Interpretation of Results

The current dataset does not contain a clearly separated post-treatment income outcome. Therefore, the estimated ATE and CATE **should not be interpreted as final causal evidence of ASP impact**. The current implementation demonstrates the causal machine learning pipeline, heterogeneous effect estimation, and policy targeting optimization on the supervisor-provided dataset.

The pipeline is **reusable**. When a larger dataset with the same structure or a true post-treatment outcome becomes available, the outcome column can be replaced in `src/utils.py` (`OUTCOME_COL`) and all scripts can be re-run without any other code changes.

### Leakage Prevention

`ASP_AMOUNT` and `DATE_ASP` are **excluded** from model covariates (X) to avoid data leakage:
- `ASP_AMOUNT` directly determines the treatment variable.
- `DATE_ASP` is only available for treated households.

The full list of 18 features used by the model is documented in `results/tables/model_features.csv` and `results/tables/shared_model_specification.csv`.

---

## Limitations

1. **No true post-treatment outcome.** Results are a methodological demonstration, not credible causal estimates.
2. **Severe treatment imbalance.** Only 0.87% of households received ASP, which limits statistical power.
3. **No randomization.** ASP assignment is not random — selection bias may affect estimates.
4. **Cross-sectional data.** We cannot observe changes over time.
5. **Proxy outcome limitation.** AVG_INCOME_OPV is a concurrent measure, not a future outcome.

### How to update when new data arrives

When a larger dataset with the same structure (or with a true post-treatment outcome) is provided:
1. Place the new CSV in `data/`.
2. Update `RAW_DATA_PATH` in `src/utils.py`.
3. If a true outcome column exists, update `OUTCOME_COL` in `src/utils.py`.
4. Re-run the pipeline: `preprocessing.py` → `data_exploration.py` → `causal_forest_main.py` → `policy_optimization.py`.

---

## Results

All outputs are saved to:
- **Figures:** `results/figures/` (PNG plots)
- **Tables:** `results/tables/` (CSV summaries)

Key outputs:
- `causal_forest_summary.csv` — ATE, CATE statistics (Causal Forest)
- `causal_forest_results.csv` — Full dataset with predicted CATE (Causal Forest)
- `dr_learner_summary.csv` — ATE, CATE statistics (DR-Learner)
- `dr_learner_results.csv` — Full dataset with predicted CATE (DR-Learner)
- `method_comparison_summary.csv` — Side-by-side comparison of both methods
- `policy_comparison.csv` — Strategy comparison table
- `policy_method_comparison.csv` — Policy targeting comparison using both CATE estimates
- `top_100_priority_households.csv` — Highest-priority households for targeting

---

## Comparison Method: DR-Learner

DR-Learner (Double Robust Learner) is implemented as the **second causal ML method** for comparison with Causal Forest.

- **Implementation:** `econml.dr.DRLearner`
- **Script:** `src/dr_learner_comparison.py`
- **Same T, Y, X:** Uses the same treatment (`asp_received`), outcome (`outcome_proxy`), and 18 covariates as Causal Forest for a fair comparison.
- **Comparison script:** `src/compare_methods.py` generates ATE comparison, CATE distribution comparison, and positive CATE share comparison.
- **Policy comparison:** `src/compare_policy_optimization.py` compares targeting strategies based on CATE from both methods.

Results are compared using:
- ATE estimates and confidence intervals
- CATE distribution shape and spread
- Subgroup effects (by region, vulnerability level)
- Positive CATE share
- Policy targeting welfare under budget constraints

See `docs/dr_learner_methodology.md` for a detailed explanation.

### DR-Learner Stabilization

Initial DR-Learner estimates were unstable (ATE ≈ −3.7M, CATE std ≈ 103M) due to extreme outcome outliers, severe treatment imbalance (0.87% treated), and unscaled covariates. Three stabilization steps were applied:

1. **Winsorize Y** at the 1st and 99th percentiles to remove extreme outliers.
2. **Clip propensity scores** via `min_propensity=0.01` to prevent inverse-propensity weights from exploding.
3. **Standardize X** using `StandardScaler` (zero mean, unit variance).

After stabilization, DR-Learner produced reasonable estimates: **ATE = −7,125 KZT**, CATE std = 29,832, CATE range = [−1.0M, +367K].

Both methods produce negative ATE estimates (Causal Forest: −50,663 KZT; DR-Learner: −7,125 KZT). These negative values **do not indicate ASP is harmful** — they reflect selection bias (the poorest households are selected for ASP) and the fact that the proxy outcome is measured concurrently with treatment, not after ASP receipt. With a true post-treatment outcome, the ATE is expected to be positive.

### How to run

```bash
cd src

# Step 5: DR-Learner estimation
python dr_learner_comparison.py

# Step 6: Method comparison
python compare_methods.py

# Step 7: Policy comparison
python compare_policy_optimization.py
```
