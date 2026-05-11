# DR-Learner (Double Robust Learner) — Methodology Explanation

## 1. What Is DR-Learner?

DR-Learner (Double Robust Learner) is a meta-learner for estimating heterogeneous treatment effects (CATE). It is implemented in Microsoft's EconML library (`econml.dr.DRLearner`).

The "double robust" property means the CATE estimates are consistent if **either** the outcome model or the propensity score model is correctly specified. This provides an extra layer of robustness compared to methods that rely on only one model being correct.

### How DR-Learner works:

1. **Propensity model:** A classifier predicts the probability of treatment given covariates: $\hat{e}(X) = P(T=1 \mid X)$. This is the propensity score.

2. **Outcome model:** A regression model predicts the outcome given covariates and treatment: $\hat{\mu}(X, T) = E[Y \mid X, T]$.

3. **Doubly-robust score:** For each observation, a doubly-robust pseudo-outcome is computed:

$$\tilde{Y}_i^{DR} = \hat{\mu}(X_i, 1) - \hat{\mu}(X_i, 0) + \frac{T_i (Y_i - \hat{\mu}(X_i, 1))}{\hat{e}(X_i)} - \frac{(1 - T_i)(Y_i - \hat{\mu}(X_i, 0))}{1 - \hat{e}(X_i)}$$

4. **Final model:** A regression model (the "final stage") estimates $\tau(X) = E[\tilde{Y}^{DR} \mid X]$ — the CATE as a function of covariates.

5. **Cross-fitting:** The nuisance models (propensity and outcome) are trained on separate folds to prevent overfitting.

---

## 2. Why Is DR-Learner Used as a Comparison Method?

Our diploma project uses **two** causal ML methods:

| | **Causal Forest (Main)** | **DR-Learner (Comparison)** |
|--|---|---|
| Package | `econml.dml.CausalForestDML` | `econml.dr.DRLearner` |
| Type | Forest-based estimator | Meta-learner |
| First stage | Residualization (DML) | Propensity + outcome models |
| Second stage | Causal forest on residuals | Regression on DR pseudo-outcomes |
| Double robust | Yes | Yes |
| CATE estimation | Tree-based partitioning | Flexible final model |

Using two methods allows us to:
- **Cross-validate findings:** If both methods agree on the direction and heterogeneity of effects, the results are more credible.
- **Compare strengths:** Causal Forest naturally captures non-linear interactions; DR-Learner is more flexible in its final stage specification.
- **Demonstrate methodological breadth** in the diploma.

---

## 3. How Does DR-Learner Differ from Causal Forest?

### Causal Forest (CausalForestDML):
- Uses **Double Machine Learning (DML)**: residualizes both Y and T, then fits a causal forest on the residuals.
- The causal forest splits to maximize heterogeneity in treatment effects.
- Naturally handles non-linear effects and interactions.
- Produces forest-based confidence intervals.

### DR-Learner:
- Computes **doubly-robust pseudo-outcomes** using both a propensity model and an outcome model.
- Fits a **final-stage model** (e.g., Random Forest) to predict CATE from these pseudo-outcomes.
- More modular: any regression model can be used as the final stage.
- Does not require residualization — works directly with the DR score.

**Key similarity:** Both are doubly robust. Both estimate individual-level CATE. Both use cross-fitting.

**Key difference:** The way they construct the target for the CATE model differs. CausalForestDML uses residualized outcomes in a specialized forest; DRLearner uses DR pseudo-outcomes in a generic regression model.

---

## 4. Why Must DR-Learner Use the Same T, Y, X as Causal Forest?

For a **fair comparison**, both methods must use:
- The **same treatment variable:** `asp_received`
- The **same outcome variable:** `outcome_proxy` (AVG_INCOME_OPV)
- The **same 18 covariates** (listed in `results/tables/model_features.csv`)
- The **same random state:** 42

If the inputs differ, we cannot attribute differences in results to the methods themselves — they could be caused by different data or features.

The shared specification is documented in `results/tables/shared_model_specification.csv`.

---

## 5. How Are Outputs Interpreted?

### ATE (Average Treatment Effect)
The average predicted effect of ASP across all households. Both methods estimate ATE as the mean of individual CATE predictions.

### CATE Distribution
The distribution of individual predicted treatment effects. If both methods show similar CATE distributions, this suggests the heterogeneity patterns are robust.

### Subgroup Effects
Average CATE by region, vulnerability level, and employment status. These show which groups are predicted to benefit most (or least) from ASP.

### Positive CATE Share
The percentage of households with positive predicted treatment effects. A higher share suggests more households are predicted to benefit.

### Method Agreement
If Causal Forest and DR-Learner produce similar ATE estimates, similar CATE distributions, and similar subgroup rankings, the findings are more robust. If they disagree, this highlights model sensitivity and the need for caution.

---

## 6. Dataset Limitation

The current dataset (`top_regions_12_02.csv`) is a pilot subset provided by the supervisor. It has the same structure as the future full dataset but contains only 77,744 households across 6 regions.

**Critical limitation:** The outcome variable (`AVG_INCOME_OPV`) is **not a clearly separated post-treatment outcome**. It is measured concurrently with treatment status, not after ASP receipt.

Therefore:
- The estimated ATE and CATE from both methods should be interpreted as **preliminary methodological estimates and targeting analysis**, not final causal proof of ASP impact.
- The negative ATE reflects selection bias (poorer households are selected for ASP), not a harmful effect.
- When a true post-treatment outcome or a larger dataset becomes available, the pipeline can be re-run by updating `OUTCOME_COL` in `src/utils.py`.

---

## 7. DR-Learner Stabilization

Initial (unstabilized) DR-Learner estimates were severely inflated:
- ATE ≈ −3,727,493 KZT
- CATE std ≈ 102,928,597
- CATE range: [−8.6 billion, +609 million]

These values are not credible. The instability was caused by three factors:

1. **Extreme outcome outliers.** The raw outcome variable (`outcome_proxy` = `AVG_INCOME_OPV`) has a maximum of ~20.7 million KZT while the median is only ~79K KZT. A handful of extreme values dominated the DR pseudo-outcomes.

2. **Severe treatment imbalance.** Only 0.87% of households received ASP. The DR-Learner constructs pseudo-outcomes that divide by the propensity score $\hat{e}(X)$. When $\hat{e}(X) \approx 0$, these inverse-propensity weights explode, amplifying any noise or outlier in Y.

3. **Unscaled covariates.** Raw X values ranged from −1,100 to 20.7 million, which can degrade the numerical stability of the nuisance models.

### Stabilization steps applied

| Step | Detail |
|------|--------|
| **Winsorize Y** | Clipped outcome at the 1st and 99th percentiles: [0, 1,550,367 KZT]. This removes extreme outliers while preserving >98% of the distribution. |
| **Clip propensity scores** | Set `min_propensity=0.01` in the DRLearner constructor. This ensures $\hat{e}(X)$ is clipped to $[0.01, 0.99]$, preventing inverse-propensity weights from exceeding 100. |
| **Standardize X** | Applied `StandardScaler` (zero mean, unit variance) to all 18 covariates before fitting. This improves numerical conditioning of the Random Forest nuisance models. |

### Results after stabilization

| Metric | Before | After |
|--------|--------|-------|
| ATE | −3,727,493 KZT | **−7,125 KZT** |
| CATE std | 102,928,597 | **29,832** |
| CATE range | [−8.6B, +609M] | **[−1.0M, +367K]** |
| CATE p1–p99 | extreme | **[−106K, +49K]** |

The stabilized DR-Learner results are used for all comparisons with Causal Forest.

### Interpretation of negative ATE

Both methods produce negative ATE estimates:
- **Causal Forest ATE:** −50,663 KZT
- **DR-Learner ATE:** −7,125 KZT

These negative values **do not mean ASP is harmful**. They reflect:
- **Selection bias:** Households that receive ASP are selected precisely because they are the poorest. Their income (the proxy outcome) is lower by definition.
- **Proxy outcome limitation:** The outcome variable `AVG_INCOME_OPV` is measured concurrently with treatment status, not after ASP receipt. It cannot capture the causal effect of ASP on future income.

When a true post-treatment outcome becomes available, the ATE is expected to be positive (ASP increases income). The current negative ATE is a consequence of the data structure, not of the program's effectiveness.

The difference in magnitude between the two methods (−50,663 vs −7,125) reflects their different sensitivity to the treatment imbalance and the specific way each constructs its causal estimates. Both are consistent with the same qualitative finding: severe selection into treatment dominates the signal in this proxy-outcome dataset.

---

## 8. Our DR-Learner Configuration

```python
DRLearner(
    model_regression=RandomForestRegressor(n_estimators=200, min_samples_leaf=10),
    model_propensity=RandomForestClassifier(n_estimators=200, min_samples_leaf=10),
    model_final=RandomForestRegressor(n_estimators=100, min_samples_leaf=20),
    min_propensity=0.01,
    cv=5,
    random_state=42,
)
```

- **model_regression:** Predicts Y from (X, T) — Random Forest with 200 trees.
- **model_propensity:** Predicts T from X — Random Forest classifier with 200 trees.
- **model_final:** Estimates CATE from X using DR pseudo-outcomes — Random Forest with 100 trees.
- **min_propensity=0.01:** Clips propensity scores to [0.01, 0.99] for numerical stability.
- **cv=5:** 5-fold cross-fitting for nuisance models.
- **random_state=42:** Same seed as Causal Forest for reproducibility.

Additionally, before fitting:
- **Y** is winsorized at [1%, 99%] to remove extreme outliers.
- **X** is standardized via `StandardScaler` (zero mean, unit variance).
