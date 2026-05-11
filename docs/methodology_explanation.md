# Methodology Explanation for Diploma Defense

## 1. What Problem Do We Solve?

Kazakhstan's Targeted Social Assistance (ASP/TSA) program provides cash transfers to low-income households. The key policy question is: **which households benefit the most from ASP?**

Traditional approaches assign ASP based on income thresholds or categorical eligibility. But not all households respond equally to receiving assistance. Some may use the transfer to significantly improve their welfare, while others may see little change.

Our project uses **Causal Machine Learning** to:
1. Estimate the **individual-level effect** of ASP for each household.
2. Use these estimates to **optimize targeting** — allocating limited budgets to households where the expected benefit is greatest.

---

## 2. Why Is the Average Treatment Effect (ATE) Not Enough?

The Average Treatment Effect tells us: "On average, how much does ASP change outcomes?"

**Problem:** The average hides important variation.

Example:
- Household A (large family, unemployed head) might benefit +300,000 tenge from ASP.
- Household B (small family, employed head) might benefit only +10,000 tenge.
- The ATE would show +155,000 tenge — which is misleading for both.

If we have a limited budget, we should prioritize Household A. But the ATE cannot tell us this. We need **heterogeneous treatment effects**.

---

## 3. What Is Causal Forest?

Causal Forest is a machine learning method that estimates **Conditional Average Treatment Effects (CATE):**

$$\tau(x) = E[Y(1) - Y(0) \mid X = x]$$

Where:
- $Y(1)$ = outcome if the household receives ASP
- $Y(0)$ = outcome if the household does not receive ASP
- $X$ = household characteristics (family size, income, region, etc.)
- $\tau(x)$ = the expected effect of ASP **for a household with characteristics x**

### How does it work?

Causal Forest is an extension of Random Forest to causal inference:

1. **Splitting criterion:** Instead of minimizing prediction error (like standard Random Forest), Causal Forest splits to maximize **heterogeneity in treatment effects** between groups.

2. **Honesty:** The tree uses separate subsamples for (a) determining where to split and (b) estimating effects. This prevents overfitting.

3. **Forest aggregation:** Many trees are grown, and their CATE estimates are averaged.

### Our implementation: CausalForestDML

We use `CausalForestDML` from Microsoft's EconML library. "DML" stands for **Double Machine Learning**, which means:

1. **First stage — Outcome model:** A Random Forest predicts the outcome $Y$ from covariates $X$. The residuals $\tilde{Y} = Y - \hat{Y}(X)$ remove the effect of confounders.

2. **First stage — Treatment model:** A Random Forest predicts treatment $T$ from covariates $X$. The residuals $\tilde{T} = T - \hat{T}(X)$ remove selection bias (the propensity score).

3. **Second stage — Causal Forest:** The causal forest estimates CATE from the relationship between residualized outcome $\tilde{Y}$ and residualized treatment $\tilde{T}$, conditional on $X$.

4. **Cross-fitting:** The first-stage models are trained on one fold and predictions are made on another fold. This prevents overfitting and ensures valid inference.

This approach is **doubly robust**: the CATE estimates are consistent if **either** the outcome model or the treatment model is correctly specified.

---

## 4. What Does CATE Mean in Our Context?

$$\hat{\tau}_i = \text{predicted effect of ASP on household } i\text{'s income}$$

If $\hat{\tau}_i = 50{,}000$, it means:
> "We predict that household $i$ would have 50,000 tenge higher income if it receives ASP, compared to not receiving ASP."

If $\hat{\tau}_i = -10{,}000$, it means:
> "We predict that ASP would be associated with 10,000 tenge *lower* income for this household."

(Negative effects could indicate that some households are already well-off or that the model captures selection patterns rather than true effects — see Limitations.)

---

## 5. How Is CATE Used for Policy Optimization?

Given:
- Each household has a predicted CATE: $\hat{\tau}_i$
- Each household has an estimated cost of providing ASP: $c_i$
- The government has a total budget: $B$

We solve:

$$\max \sum_{i=1}^{N} \hat{\tau}_i \cdot a_i$$

subject to:

$$\sum_{i=1}^{N} c_i \cdot a_i \leq B, \quad a_i \in \{0, 1\}$$

In simple terms: **select the households with the highest expected benefit, until the budget runs out.**

We compare this optimized targeting with:
- **Random targeting** (baseline — equally likely selection)
- **Current targeting** (actual ASP assignments in the data)

---

## 6. How Does Our Implementation Differ from UNICEF?

| Aspect | UNICEF Report | Our Project |
|--------|---------------|-------------|
| Method | Modified Causal Forest (MCF package) | CausalForestDML (EconML) |
| Outcome | Child-related outcomes (school, health) | Income proxy (AVG_INCOME_OPV) |
| Dataset | Longitudinal panel with pre/post data | Cross-sectional snapshot |
| True outcome | Post-treatment outcomes available | No post-treatment outcome |
| Purpose | Policy evaluation with credible causal estimates | Methodological demonstration + targeting pipeline |
| Code | UNICEF's own repository | Independent implementation |

Our implementation is **inspired by** the UNICEF approach but is **not a copy**. We independently implement the core idea (estimating heterogeneous effects with Causal Forest and using them for targeting) using a different package and adapted to our available data.

---

## 7. Dataset Limitation and Interpretation of Results

The current dataset does not contain a clearly separated post-treatment income outcome. Therefore, the estimated ATE and CATE **should not be interpreted as final causal evidence of ASP impact**. The current implementation demonstrates the causal machine learning pipeline, heterogeneous effect estimation, and policy targeting optimization on the supervisor-provided dataset.

The pipeline is **reusable**. When a larger dataset with the same structure or a true post-treatment outcome becomes available, the outcome column can be replaced in `src/utils.py` (`OUTCOME_COL`) and all scripts can be re-run without any other code changes.

### Leakage Prevention

`ASP_AMOUNT` and `DATE_ASP` are **excluded** from model covariates (X) to avoid data leakage:
- `ASP_AMOUNT` directly determines the treatment variable (`asp_received = 1 if ASP_AMOUNT > 0`). Including it would let the model trivially separate treated from untreated.
- `DATE_ASP` is only populated for treated households, so it would also leak treatment status.

The full list of 18 features is documented in `results/tables/model_features.csv`.

---

## 8. What Limitations Exist?

### Data Limitations
1. **No post-treatment outcome.** AVG_INCOME_OPV is a concurrent/baseline measure, not a future outcome measured after ASP receipt. Model outputs are interpreted as priority scores for targeting, not as causal estimates of income change.

2. **Severe treatment imbalance.** Only 680 out of 77,744 households (0.87%) received ASP. This limits the model's ability to produce precise priority score estimates.

3. **No randomization.** ASP assignment is based on eligibility criteria, not random. Selection bias is present, and while the doubly-robust approach mitigates it, it cannot eliminate it without stronger assumptions.

4. **Cross-sectional data.** We observe households at one point in time and cannot track changes before/after ASP receipt.

### Methodological Limitations
5. **Proxy outcome interpretation.** The estimated priority scores reflect associations in the data rather than causal effects. The direction and magnitude may change with a real post-treatment outcome.

6. **Overlap assumption.** For causal inference, we need households at all covariate values to have a non-trivial probability of both receiving and not receiving ASP (positivity). With 0.87% treatment rate, this is borderline.

---

## 9. How Can the Project Be Updated?

When a larger dataset with the same structure is provided:
1. Place the new CSV file in `data/`.
2. Update `RAW_DATA_PATH` in `src/utils.py` to point to the new file.
3. Re-run the full pipeline.

When a true post-treatment outcome variable is available:
1. Update `OUTCOME_COL` in `src/utils.py` to the new column name.
2. Update `create_proxy_outcome()` in `src/preprocessing.py` (or remove the proxy logic).
3. Re-run the pipeline — all downstream code will automatically use the new outcome.

The code is **modular and reusable**: each step (preprocessing, EDA, model, optimization) is independent and can be run separately.
