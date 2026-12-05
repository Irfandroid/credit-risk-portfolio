# Research Notes

This document records the reasoning behind the notebook and app: dataset choice, cleaning, leakage controls, metric selection, policy design, score scaling, fairness screening, deployment, and the limits of the evidence.

---

## 1. Problem framing

**Decision:** predict the probability that a loan application defaults, then use that PD to support an approval policy.

**Why PD rather than a binary label:** a probability can be thresholded at different risk appetites, priced, used for provisioning, and monitored after deployment. A hard 0/1 classifier hides the uncertainty that credit risk needs.

**Unit of analysis:** one loan application. Features are income, employment length, home ownership, loan purpose, lender grade, loan amount, loan-to-income ratio, prior default, and credit history length. The target is `loan_status` (1 = default, 0 = non-default).

**Non-goals:** production deployment, reject inference, income/bureau verification, pricing/LGD/EAD, multi-period lifetime value, causal impact, legal compliance, and ongoing monitoring.

---

## 2. Dataset selection

| Candidate | Size | Why it was or was not chosen |
|---|---|---|
| German Credit (UCI 144) | 1,000 rows, 20 features | Classic, but too small for stable CV, calibration curves, and a meaningful test set. |
| Default of Credit Card Clients (UCI 350) | 30,000 rows, 23 features | Strong behavioural dataset, but monthly credit-card behaviour rather than loan applications. |
| Credit Risk Dataset (Kaggle, laotse) | 32,581 rows, 12 features | **Chosen.** Loan-application features, public, CC0, no auth, manageable in Colab, and the lender grade gives a strong interpretable signal. |
| Give Me Some Credit (Kaggle) | 150,000 rows, 11 features | Good alternative, but requires Kaggle competition acceptance. |
| Home Credit Default Risk (Kaggle) | 307,000 applications, multi-table | Richer, but authentication, joins, and compute make it a poor fit for a one-file notebook. |
| Lending Club | Large loan-level dataset | Requires registration, different product, and substantial selection/period effects. |

**Trade-off accepted:** the Kaggle dataset is a public benchmark with simulated/bureau-style columns, not a real lender portfolio. It is excellent for demonstrating the workflow, not for claiming external validity.

**Source and license:** Kaggle `laotse/credit-risk-dataset`, CC0: Public Domain. The notebook downloads it through `kagglehub`; no Kaggle API key is required.

---

## 3. Data cleaning

Raw data: 32,581 rows, 12 columns, 21.8% default.

- **165 exact duplicates dropped.** Keeping them lets random splits leak the same application into train and test.
- **5 rows with age outside 18–100 dropped.** Age 123/144 is a data-entry artefact.
- **1,629 impossible employment lengths set to missing.** Employment length cannot exceed `age − 16`; `emp_length_missing` preserves the missingness signal. This is 5.0% of the cleaned rows.
- **`loan_int_rate` excluded from the model.** It is missing for 9.6% of rows, is set after risk assessment/pricing, and added less than 0.001 test AUC in development comparisons. It remains in the raw table for data-quality reporting.
- **`person_age` audit-only.** It is excluded from model features and used for the age-band fairness screen.
- **Log-transform income and loan amount.** Both are heavily right-skewed (income max $6M).
- **Keep `loan_percent_income`.** It is the affordability ratio a lender would use.

Final modelling table: **32,411 rows**, 21.9% default.

---

## 4. Leakage controls

Leakage is the most common way a credit notebook produces a beautiful but meaningless AUC. The project uses four controls:

1. **Split before EDA.** Train 60%, validation 20%, test 20%, stratified and seeded. EDA uses train only.
2. **Pipeline inside cross-validation.** Imputation, scaling, and one-hot encoding are fitted inside each fold. Validation and test data never influence preprocessing.
3. **No target encoding.** All engineered features are row-wise and available at application time.
4. **Test set reserved for final evaluation.** Model selection and threshold selection use training CV and validation; no model or threshold choice depends on test performance. Test is used only for the final metrics, calibration, reason-code examples, and fairness audit.

The notebook checks that train/validation/test indices do not overlap and that split default rates are within one percentage point of the full-sample rate.

---

## 5. Feature choices

The raw columns are age, income, home ownership, employment length, loan intent, loan grade, loan amount, interest rate, target, loan-to-income ratio, prior default, and credit history length.

### 5.1 Lender grade

`loan_grade` A–G is the strongest single feature. It is the lender's own risk summary at application time, so it is legitimate to use. The logistic model gives grades D–G large positive coefficients; the EDA shows a monotonic rise from A to G.

### 5.2 Affordability

- `loan_percent_income` = loan amount / income.
- `loan_amnt_log` = `log1p(loan_amnt)`.
- `person_income_log` = `log1p(income)`.

**Rationale:** affordability is a core consumer-credit signal. The ratio is more informative than raw loan amount alone, and the log transforms reduce the influence of extreme incomes and loan sizes.

### 5.3 Stability and credit history

- `person_emp_length_clean` = employment years, invalid values set missing.
- `emp_length_missing` = 1 if employment length is missing/invalid.
- `cb_person_cred_hist_length` = credit history length.
- `prior_default` = 1 if `cb_person_default_on_file == Y`.

**Rationale:** employment stability and prior delinquency are standard application signals. The missingness flag lets the model learn whether an absent employment history is itself informative.

### 5.4 Categorical segments

- `home_ownership`: RENT / OWN / MORTGAGE / OTHER.
- `loan_intent`: EDUCATION / MEDICAL / VENTURE / PERSONAL / DEBT_CONSOLIDATION / HOME_IMPROVEMENT.

**Rationale:** collateral/tenure and loan purpose are stable, interpretable segments. They are not treated as causal drivers.

### 5.5 Excluded characteristics

- `person_age` is excluded and retained only for the fairness audit.
- `loan_int_rate` is excluded because it is post-risk pricing, heavily missing, and adds less than 0.001 test AUC.

This is a governance choice for this project. It is not a claim that age or interest rate is legally prohibited in every jurisdiction.

---

## 6. Model comparison

| Model | Role | Why |
|---|---|---|
| Logistic (application) | Champion | Calibrated, additive, stable, and supports per-applicant reason codes. |
| Calibrated histogram gradient boosting | Challenger | Captures nonlinearities and interactions; quantifies the cost of transparency. |

The challenger uses Platt (sigmoid) calibration inside a pipeline. The champion is selected for interpretability, not because it has the highest AUC. The notebook reports the challenger's AUC lift honestly (+0.060 on test) and explains why it is not automatically deployed.

Hyperparameters are sensible defaults, not an exhaustive search. The goal is a reproducible, defensible workflow, not a Kaggle leaderboard.

---

## 7. Metrics

| Metric | What it answers | Why it is included |
|---|---|---|
| ROC AUC | How well does the model rank a random defaulter above a random non-defaulter? | Threshold-independent discrimination; standard in credit risk. |
| KS | Maximum separation between cumulative bad and good score distributions. | Common credit-scorecard statistic. |
| PR AUC | How well does the model find the minority bad class? | More sensitive than ROC AUC when the bad rate is low. |
| Brier score | Are predicted probabilities close to observed frequencies? | A PD model must be calibrated, not just well ranked. |
| Log loss | Sharpness and calibration of probabilistic predictions. | Penalizes confident wrong probabilities. |
| Calibration curve | Does a predicted 10% mean about 10%? | Visual check by predicted-PD decile. |
| Approval rate / bad rate / defaults avoided | What happens to the book at a chosen policy? | Connects model quality to a business decision. |

**Accuracy is deliberately absent.** With a 21.9% default rate, approving everyone is 78.1% accurate and useless for risk selection.

---

## 8. Decision policy

The business target is **80% approval capacity** — a volume constraint, not a claim that 80% is universally optimal. The threshold is the 80th percentile of validation PD; the test set estimates what that policy would have delivered.

Why not choose the threshold by pure cost minimization? Because the result is extremely sensitive to assumptions about revenue, loss given default, exposure, and lifetime value. The notebook instead:

1. anchors the primary policy on a transparent capacity target;
2. reports a sensitivity table for 70%–90% approval;
3. adds a simple 5:1 cost view as a sanity check, clearly labelled illustrative.

**Cost view:** approving a defaulter costs 5 units; rejecting a good customer costs 1 unit. At the chosen policy, cost per applicant is 0.449, versus 1.094 for approve-all and 0.781 for reject-all. The model beats both naive policies under those assumptions, but the assumptions are not estimated from the data.

**What a production policy would add:** revenue per good loan, exposure at default, loss given default, recovery, lifetime value, and capacity/funding constraints.

---

## 9. Score scaling and grades

The PD is mapped to a scorecard-style score:

```
factor = PDO / ln(2)
offset = base_score - factor * ln(base_odds_good_bad)
score  = offset + factor * ln((1 - PD) / PD)
```

Settings: base score 600 at 20:1 good-to-bad odds, PDO = 20, clipped to 300–850. Higher score = lower risk. This is a monotonic presentation layer; it does not change ranking or calibration.

Reference: Siddiqi, N. (2006). *Credit Risk Scorecards: Developing and Implementing Intelligent Credit Scoring.* Wiley. DOI: 10.1002/9781119201731.

Risk grades A–E are equal-frequency bins fitted on **training** PD and applied unchanged to test. The grade default rate is monotonic (rank correlation 1.00). Equal-frequency grades keep every grade populated for monitoring; a production scorecard might use fixed PD bands.

---

## 10. Explainability

### Global

- Logistic coefficients are log-odds; `exp(coefficient)` is an odds ratio.
- Numeric odds ratios are per one-standard-deviation change; one-hot odds ratios are relative to the dropped baseline category.
- The challenger is explained with permutation importance on test ROC AUC.

### Local

For each declined applicant:

```
contribution_j = transformed_feature_j * coefficient_j
logit = intercept + sum(contribution_j)
```

The top positive contributions above 0.05 are the reason codes. The decomposition is checked against the model's own logit, so the reasons are arithmetic rather than a post-hoc narrative.

**Caution:** a reason code is a model attribution, not a causal explanation. Adverse-action wording would need legal and compliance review.

---

## 11. Fairness screening

The dataset has no gender or race field. `person_age` is excluded from the model but audited by age band. Exclusion does not guarantee equal outcomes: income, employment, home ownership, and credit history can correlate with age, and the approval policy can still produce different approval rates.

The notebook reports approval rate, bad rate among approved, and mean PD by age band. It uses the **four-fifths rule** (EEOC Uniform Guidelines, 29 CFR 1607.4(D)) only as a heuristic: a disparate-impact ratio below 0.80 is a flag for review. It is not a fair-lending test.

Results: age DI 0.961; no flag. The 55+ band has only 28 test applicants, so its rate is noisy. The dataset lacks race, ethnicity, gender, income verification, and rejected-applicant outcomes, so this is a screen, not a compliance assessment.

---

## 12. Deployment

The app is live on **Streamlit Community Cloud**:

```text
https://credit-risk-portfolio-ues2zbjnmvxszc9vzjjtzg.streamlit.app/
```

- `app.py` loads `models/scoring_parameters.json` and `models/metadata.json`; it does not download the dataset at runtime.
- The JSON scorer exports imputer medians, scaler statistics, one-hot categories, logistic coefficients, and the intercept. The notebook asserts that JSON scoring matches the fitted sklearn pipeline to within `1e-6` on 200 test rows.
- This avoids scikit-learn pickle incompatibility: Streamlit Cloud used Python 3.14 and a newer scikit-learn build, and the original HGB/SimpleImputer pickles did not unpickle cleanly. The app now depends only on pandas, NumPy, Streamlit, and Altair for scoring.
- `app_utils.py` builds the same feature contract and generates reason codes.
- `tests/test_app_utils.py` checks the model/feature contract, JSON-vs-pipeline parity, score monotonicity, grade assignment, invalid inputs, and reason codes.

The app is a scoring demo, not a production credit engine. A real deployment needs authentication, audit logging, model monitoring, human override, and a customer dispute process.

---

## 13. Reproducibility and engineering conventions

- Fixed `random_state=42` for splits, CV, and the challenger.
- Deterministic logistic regression; calibrated HGB with fixed seeds.
- Notebook executed top-to-bottom on a fresh runtime.
- Data contract assertions: raw shape, columns, binary target, cleaned row count, expected default-rate range.
- Score monotonicity assertion.
- Reason-code arithmetic assertion.
- Joblib artifact reload and prediction-equality assertion.
- Tested environment: Python 3.12.10, pandas 2.3.3, NumPy 2.3.4, scikit-learn 1.7.2. Colab may use different versions; the notebook relies on stable scikit-learn APIs.

---

## 14. Limitations and validation plan

**Limitations**

- One public benchmark, simulated/bureau-style columns.
- Loan-level target, not a monthly PD with a known horizon.
- No reject inference; only observed loans.
- No income verification or bureau pull.
- Interest rate dropped; age excluded but audited.
- Illustrative cost ratio and capacity target.
- Champion is not the highest-AUC model; transparency is a deliberate trade-off.
- Score is a monotonic PD transform, not a binned points scorecard.

**Validation plan**

1. Out-of-time test and vintage analysis.
2. Reject inference and selection-bias analysis.
3. WOE binning with monotonicity constraints.
4. Calibration drift and PSI monitoring.
5. Fair-lending testing with richer protected attributes.
6. Model risk review, adverse-action templates, and human override policy.
7. Economic model with EAD, LGD, revenue, and lifetime value.

---

## References

1. Kaggle. *Credit Risk Dataset* by Lao Tse. https://www.kaggle.com/datasets/laotse/credit-risk-dataset (CC0).
2. scikit-learn developers. *Metrics and scoring.* https://scikit-learn.org/stable/modules/model_evaluation.html
3. scikit-learn developers. *Probability calibration.* https://scikit-learn.org/stable/modules/calibration.html
4. Siddiqi, N. (2006). *Credit Risk Scorecards: Developing and Implementing Intelligent Credit Scoring.* Wiley. https://doi.org/10.1002/9781119201731
5. U.S. Equal Employment Opportunity Commission. *Uniform Guidelines on Employee Selection Procedures*, 29 CFR 1607.4(D) (four-fifths rule). https://www.ecfr.gov/current/title-29/subtitle-B/chapter-XIV/part-1607
6. Streamlit. *Deploy your app.* https://docs.streamlit.io/deploy/streamlit-community-cloud
7. KaggleHub. *Download Kaggle datasets.* https://github.com/kagglehub/kagglehub
