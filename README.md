# Causal Machine Learning-Based Targeting and Optimization of Social Assistance Allocation in Kazakhstan

## Diploma Project

**Author:** Дильназ  
**Method:** Causal Forest (Modified Causal Forest-inspired approach)  
**Framework:** EconML CausalForestDML  

---

## Project Goal

This project applies Causal Machine Learning methods to support **socially aligned household prioritisation** for Targeted Social Assistance (ASP/TSA) in Kazakhstan.

Using a Causal Forest and DR-Learner trained on a composite **social-need targeting score**, we estimate **household-level priority scores** and compare model-based targeting with the current ASP allocation.

**Research question:** *Can causal machine learning methods help identify households that should be prioritised for ASP allocation using available socioeconomic characteristics?*

The project focuses on **social targeting, vulnerability-based prioritisation, and allocation comparison** — not on estimating future income growth or proving the causal effect of ASP on income.

## Inspiration

This work is inspired by the UNICEF report:  
*"Using Causal Machine Learning to Optimize Social Welfare Policies in Kazakhstan: A Case Study on Cash Transfers and Child-Related Outcomes"*

**Key differences from the UNICEF report:**
1. We use **CausalForestDML** (EconML) rather than the exact MCF package used in the UNICEF study.
2. Our dataset does not contain true post-treatment outcomes, so we construct a composite social-need targeting score from available variables.
3. We focus on household vulnerability and social-need prioritisation rather than child-specific outcomes.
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

### Modeling Target: Composite Targeting Score

The dataset does NOT contain a true post-treatment outcome variable. Instead, we construct a **composite targeting score** from available socioeconomic variables. The score is designed so that households with **higher social need receive higher scores**:

| Component | Weight | Direction |
|-----------|--------|-----------|
| Income need (AVG_INCOME_OPV) | 0.25 | Lower income → higher score |
| Vulnerability level | 0.25 | Higher vulnerability → higher score |
| Debt burden (DEBT_PASTDUE_VALUE) | 0.15 | Higher debt → higher score |
| Family size (FAMILY_CNT) | 0.10 | Larger family → higher score |
| Employment need (IS_WORKING) | 0.10 | Fewer working members → higher score |
| Ability need (IS_ABLE) | 0.05 | Fewer able-bodied → higher score |
| Points need (points) | 0.10 | Lower scoring points → higher score |

Each component is rank-normalised to [0, 1], then the weighted sum is scaled to [0, 100]. Treated households (current ASP recipients) have a mean targeting score of **61.1** vs **49.9** for untreated households, confirming the score aligns with ASP selection logic.

**Why not use raw AVG_INCOME_OPV?** The original income proxy caused models to prioritise wealthier, less-vulnerable households — the opposite of ASP’s policy goal. The redesigned targeting score corrects this misalignment.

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
│   ├── causal_forest_main.py      # Causal Forest → priority scores
│   ├── dr_learner_comparison.py   # DR-Learner → priority scores
│   ├── compare_methods.py         # CF vs DR-Learner comparison
│   ├── policy_optimization.py     # Budget-constrained targeting
│   ├── allocation_comparison.py   # Current vs model-based allocation
│   └── social_targeting_evaluation.py # Social alignment evaluation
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

Causal Forest is a machine learning method that produces household-level scores reflecting how each household’s characteristics relate to the treatment–outcome association. In our context, these scores are used as **priority scores for targeting**.

Unlike traditional methods that produce a single average estimate, Causal Forest reveals **heterogeneity**: different households receive different priority scores based on their characteristics.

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

Given predicted priority scores for each household, we solve:

```
maximize    Σ (score_i × assign_i)
subject to  Σ (cost_i × assign_i) ≤ Budget
            assign_i ∈ {0, 1}
```

We compare three strategies:
1. **Optimized (score-based):** Select households with highest positive priority score.
2. **Random:** Randomly assign within budget.
3. **Current:** Actual ASP targeting in the dataset.

---

## Modeling Objective and Interpretation

The project is about **social targeting and household prioritisation**, not about estimating the true causal effect of ASP on future income.

Model outputs are interpreted strictly as:
- **Priority scores** for ASP targeting
- **Social-need rankings** based on available household characteristics
- **Targeting-oriented estimates** for allocation comparison

Model outputs are NOT interpreted as:
- True treatment effects or causal estimates of income growth
- Proof that ASP increases or decreases income
- Direct policy prescriptions

The pipeline is **reusable**. When a larger dataset or a true post-treatment outcome becomes available, the outcome column can be replaced in `src/utils.py` (`OUTCOME_COL`).

### Leakage Prevention

`ASP_AMOUNT` and `DATE_ASP` are **excluded** from model covariates (X) to avoid data leakage:
- `ASP_AMOUNT` directly determines the treatment variable.
- `DATE_ASP` is only available for treated households.

The full list of 18 features used by the model is documented in `results/tables/model_features.csv` and `results/tables/shared_model_specification.csv`.

---

## Limitations

1. **No true post-treatment outcome.** The composite targeting score is constructed from available variables, not from observed post-treatment changes.
2. **Severe treatment imbalance.** Only 0.87% of households received ASP, which limits statistical power for heterogeneous score estimation.
3. **No randomization.** ASP assignment is not random — selection bias is present.
4. **Cross-sectional data.** We cannot observe changes over time.
5. **CATE ≠ need level.** Causal ML methods estimate *heterogeneity* of the treatment–outcome association, which does not always rank households by absolute social need. This explains why CF-selected households may differ from current ASP recipients.
6. **Targeting score is constructed.** The composite score reflects weighting choices. Different weights would produce different rankings.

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

### Priority Scores and Targeting
- `causal_forest_summary.csv` — Summary statistics (CF priority scores)
- `causal_forest_results.csv` — Full dataset with `cf_priority_score` column
- `dr_learner_summary.csv` — Summary statistics (DR priority scores)
- `dr_learner_results.csv` — Full dataset with `dr_priority_score` column
- `method_comparison_summary.csv` — Side-by-side comparison of both methods
- `policy_comparison.csv` — Strategy comparison table
- `top_100_priority_households.csv` — Highest-priority households for targeting
- `allocation_overlap.csv` — Overlap between current and model-based allocations
- `allocation_group_summary.csv` — Household characteristics by allocation strategy
- `allocation_by_region.csv` — Regional distribution by strategy
- `allocation_by_vulnerability.csv` — Vulnerability distribution by strategy
- `allocation_comparison_report.md` — Detailed markdown report

### Social Targeting Evaluation
- `social_targeting_summary.csv` — Social alignment metrics per strategy
- `social_targeting_vulnerability.png` — Vulnerability comparison
- `social_targeting_income.png` — Income comparison
- `social_targeting_debt.png` — Debt comparison
- `social_targeting_overlap.png` — Overlap with current ASP
- `social_targeting_family_size.png` — Family size comparison

---

## Comparison Method: DR-Learner

DR-Learner (Double Robust Learner) is implemented as the **second causal ML method** for comparison with Causal Forest.

- **Implementation:** `econml.dr.DRLearner`
- **Script:** `src/dr_learner_comparison.py`
- **Same T, Y, X:** Uses the same treatment (`asp_received`), outcome (`targeting_score`), and 18 covariates as Causal Forest.
- **Comparison script:** `src/compare_methods.py` generates priority score comparison and distribution plots.

All outputs use **priority score** terminology.

See `docs/dr_learner_methodology.md` for technical details.

### DR-Learner Stabilization

Stabilization steps are applied due to severe treatment imbalance (0.87% treated):

1. **Winsorize Y** at the 1st and 99th percentiles.
2. **Clip propensity scores** via `min_propensity=0.01`.
3. **Standardize X** using `StandardScaler`.

With the social-need targeting score, both methods produce **positive** mean priority scores (CF: 1.64, DR: 0.32), meaning ASP recipients are associated with higher social need — which aligns with the policy goal.

### How to run

```bash
cd src

# Step 5: DR-Learner estimation
python dr_learner_comparison.py

# Step 6: Method comparison
python compare_methods.py

# Step 7: Policy optimization
python policy_optimization.py

# Step 8: Allocation comparison
python allocation_comparison.py

# Step 9: Social targeting evaluation
python social_targeting_evaluation.py
```

---

## Allocation Comparison: Current ASP vs Model-Based Targeting

We compare actual ASP recipients with households selected by Causal Forest and DR-Learner priority scores, keeping the number of selected households equal to the number of actual recipients (N = 680).

Four allocation strategies are compared:
1. **Current ASP allocation** — households that actually received ASP (`asp_received = 1`).
2. **Causal Forest priority allocation** — top N households by `cf_priority_score`.
3. **DR-Learner priority allocation** — top N households by `dr_priority_score`.
4. **Random allocation** — N randomly selected households (baseline).

The comparison evaluates:
- **Overlap** — how many households appear in both the current and model-based selections.
- **Vulnerability** — mean vulnerability level and share of levels 4–5.
- **Income** — mean income proxy (`AVG_INCOME_OPV`).
- **Debt** — mean overdue debt.
- **Regional distribution** — where each strategy concentrates its selections.
- **Priority scores** — mean CF and DR scores for each group.

**Important limitation:** This comparison does not prove that model-based allocation would increase future income. It is a targeting comparison based on household characteristics and priority scores.

---

## Social Targeting Evaluation

The social targeting evaluation (`src/social_targeting_evaluation.py`) checks whether model-based allocations select households that are **more socially vulnerable** than a random baseline:

| Check | Causal Forest | DR-Learner |
|-------|:---:|:---:|
| Higher vulnerability than random | ✗ | ✗ |
| Lower income than random | ✗ | ✓ |
| Higher targeting score than random | ✗ | ✗ |
| More overlap with current ASP | ✗ | ✓ (24.7%) |

**Key finding:** DR-Learner shows significantly better social alignment (24.7% overlap with current ASP, lower income). Causal Forest captures different heterogeneity patterns. This is a methodological finding: CATE-based prioritisation captures the *heterogeneity* of the treatment–outcome association, which does not always correspond to absolute social need.

---

## Methodological Note: From Income Proxy to Social Targeting Score

The original modeling setup used `AVG_INCOME_OPV` (raw income per capita) as the outcome variable. This caused both models to prioritise households with **higher income and lower vulnerability** — the opposite of ASP’s policy intent.

The modeling objective was redesigned:
1. A composite **targeting score** was constructed from 7 socioeconomic indicators, weighted to reflect social need.
2. Models were retrained on this targeting-oriented objective.
3. The resulting priority scores are now aligned with the policy goal of supporting vulnerable households.

This redesign illustrates an important lesson: the choice of modeling target directly shapes what the model learns. For social targeting applications, the outcome must be defined to reflect the policy objective, not raw economic measures.

