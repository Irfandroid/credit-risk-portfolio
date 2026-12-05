# Credit Risk Scorecard — Loan Default + Streamlit

**From a Kaggle loan dataset to a calibrated probability of default, an 80% approval policy, explainable reason codes, a fairness audit, and a deployable Streamlit app.**

[GitHub](https://github.com/Irfandroid/credit-risk-portfolio) · [Notebook](credit_risk_portfolio.ipynb) · [Streamlit app](app.py) · [Research notes](docs/research_notes.md) · [Metrics](reports/metrics.json)

> **Status:** notebook and Streamlit app verified locally; the GitHub repository is live. The public Streamlit URL is pending a Streamlit Community Cloud sign-in; deployment steps are below.

![Streamlit app preview](reports/figures/app_preview.png)

---

## Results at a glance

| Item | Result |
|---|---|
| Data | 32,411 loan applications after cleaning; 21.9% default |
| Champion | Logistic regression on application features |
| Test ROC AUC | **0.8819** (95% CI 0.8717–0.8934) |
| Test KS | **0.6263** (95% CI 0.6069–0.6535) |
| Test Brier / log loss | 0.0984 / 0.3280 |
| Challenger | Calibrated histogram gradient boosting: AUC **0.9419**, KS **0.7287**, Brier **0.0575** |
| Approval policy | 80% capacity → **81.0% approved**, **9.8% bad rate** (vs 21.9% base) |
| Defaults avoided | **1,391 per 10,000 applicants** (~64% of all defaults) |
| Illustrative cost | **0.449 per applicant** vs 1.094 approve-all and 0.781 reject-all |
| Risk grades | A→E default rates **2.1% → 5.2% → 9.0% → 21.5% → 71.9%** (rank correlation 1.00) |
| Fairness screen | Age excluded from the model; age-band approval DI **0.961**; no four-fifths flag |

The notebook produces these values; checked-in copies live in `reports/`.

---

## Why this is more than a model-fitting exercise

- **Leakage-safe pipeline.** Split first; imputation, scaling, and one-hot encoding are fitted inside cross-validation; the test set is reserved for final evaluation.
- **Credit-specific features.** Lender grade, loan-to-income burden, log loan amount, log income, employment stability, credit history, prior default, home ownership, and loan purpose.
- **Calibration, not only ranking.** AUC and KS are reported alongside Brier score, log loss, and a reliability curve.
- **A decision policy.** The threshold comes from an 80% approval-capacity target on validation data, not from tuning on test.
- **Explainability.** Global odds ratios and additive per-applicant reason codes. The challenger gets permutation importance.
- **A fairness screen.** Age is excluded from the model but audited by age band; the dataset has no gender or race field.
- **A model card and explicit limitations.** The project states what the evidence does *not* support.
- **An app.** The Streamlit demo scores a single application, shows PD/score/grade/decision, and explains the top drivers.

The champion is deliberately the **logistic** model, not the highest-AUC model. The gradient-boosting challenger is +0.060 AUC better, but it gives up additive individual reason codes. That trade-off is reported instead of hidden.

---

## Key figures

| ROC curves | Approval policy |
|---|---|
| ![ROC curves](reports/figures/03_roc_curves.png) | ![Approval trade-off](reports/figures/05_policy_tradeoff.png) |

| Risk grades | Global drivers |
|---|---|
| ![Default rate by grade](reports/figures/07_risk_grades.png) | ![Logistic coefficients](reports/figures/08_odds_ratios.png) |

Additional figures: [grade EDA](reports/figures/01_eda_default_by_loan_grade.png), [affordability EDA](reports/figures/02_eda_loan_percent_income.png), [calibration](reports/figures/04_calibration.png), [score distribution](reports/figures/06_score_distribution.png), [challenger importance](reports/figures/09_permutation_importance.png), [fairness](reports/figures/10_fairness_by_age.png).

---

## Project structure

```text
credit-risk-portfolio/
├── app.py                         # Streamlit scoring demo
├── app_utils.py                   # feature builder, score, grade, reason codes
├── credit_risk_portfolio.ipynb    # self-contained Colab notebook (executed)
├── models/
│   ├── champion_logistic_pipeline.joblib
│   ├── challenger_hgb_pipeline.joblib
│   └── metadata.json              # feature contract, threshold, grade edges, metrics
├── reports/
│   ├── metrics.json
│   ├── model_comparison.csv
│   ├── policy_sensitivity.csv
│   ├── risk_grades.csv
│   ├── scorecard_coefficients.csv
│   ├── fairness_by_age.csv
│   ├── data_quality.csv
│   └── figures/                   # 11 PNG figures including the app preview
├── tests/
│   └── test_app_utils.py          # unittest checks for app/model contract
├── docs/
│   └── research_notes.md
├── data/                          # downloaded at runtime (gitignored)
├── requirements.txt
├── runtime.txt
├── .streamlit/config.toml
└── README.md
```

---

## Run the notebook in Colab

1. Upload `credit_risk_portfolio.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Run all**.
3. No API keys are needed. The notebook downloads the public Kaggle dataset through `kagglehub`.

On a fresh runtime it takes about a minute on CPU. Outputs go to `reports/` and `models/`.

---

## Run the app locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

The app loads the committed `models/` artifacts; it does not need the dataset at runtime.

### Tests

```bash
python -m unittest discover -s tests -v
```

The tests check the feature contract, score monotonicity, grade assignment, invalid-input handling, artifact loading, and reason-code generation.

---

## Deploy to Streamlit Community Cloud

1. Create a GitHub repository and push this folder (models and reports are small enough to commit).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and connect GitHub.
3. Choose **New app** → repository → branch `main` → main file `app.py`.
4. Deploy. No secrets are required; the app reads local model artifacts.

```bash
git init
git add .
git commit -m "Credit risk scorecard with Streamlit app"
git branch -M main
git remote add origin https://github.com/<your-user>/<repo>.git
git push -u origin main
```

After deployment, replace this line in the README with the live URL:

```text
Live demo: <your-streamlit-url>
```

---

## Model card (summary)

| Field | Detail |
|---|---|
| Intended use | Rank loan applications and support an 80% approval-capacity policy |
| Not intended for | Automated adverse action, pricing, provisioning, or production use without validation and governance |
| Target | `loan_status` (1 = default, 0 = non-default) |
| Data | Kaggle Credit Risk Dataset (CC0), 32,411 loans after cleaning |
| Features | Lender grade, loan-to-income, log loan amount, log income, employment length + missing flag, credit history, prior default, home ownership, loan intent |
| Excluded | `person_age` (audit only), `loan_int_rate` (post-risk pricing; 9.6% missing), raw income/loan amount |
| Champion | Logistic regression with leakage-safe preprocessing |
| Challenger | Calibrated histogram gradient boosting |
| Discrimination | AUC 0.8819 / KS 0.6263 on test |
| Calibration | Brier 0.0984, log loss 0.3280 |
| Business policy | 80% approval capacity, threshold from validation PD quantile |
| Explainability | Global odds ratios, local log-odds reason codes, challenger permutation importance |
| Fairness | Age excluded; age-band audit; four-fifths heuristic |
| Monitoring (future) | PSI, calibration drift, approval/bad-rate tracking, vintage analysis |

The full model card is in section 11 of the notebook.

---

## Engineering notes

- Small, testable helpers in `app_utils.py`: feature builder, score mapping, grade assignment, reason codes.
- Saved artifacts include the feature contract; `tests/test_app_utils.py` checks that the app and model agree.
- The notebook uses fixed seeds, a documented data contract, and assertions for score monotonicity and reason-code arithmetic.
- No secrets, no API keys, no personal data.
- The app is a scoring demo, not a production credit engine.

---

## Honest limitations

- **Public benchmark, not a lender portfolio.** The Kaggle page describes the columns as simulating credit-bureau data. Results are a workflow demonstration, not external validation.
- **Loan-level target.** `loan_status` is a loan outcome, not a monthly PD with a known horizon.
- **No reject inference.** The data contains only observed loans, not applications the lender declined.
- **No income verification or bureau pull.** Income and prior default are self-reported/simulated fields.
- **Dropped interest rate.** It is post-risk pricing, missing for 9.6% of rows, and added less than 0.001 test AUC.
- **Age excluded but audited.** The 55+ band has only 28 test applicants; the audit is noisy.
- **Illustrative economics.** The 5:1 cost ratio and 80% capacity target are scenarios, not estimated business parameters.
- **Champion trade-off.** The challenger has materially better AUC but no additive individual reason codes.
- **Score presentation.** The score is a monotonic PD transform, not a fully binned points scorecard.

---

## Next steps

1. Out-of-time validation and vintage-level calibration.
2. Reject inference and selection-bias review.
3. WOE binning + a fully auditable points scorecard.
4. Monotonic constraints and SHAP analysis before promoting the challenger.
5. Economic model: EAD, LGD, revenue, lifetime value, and recovery.
6. Monitoring: PSI, calibration drift, approval/bad-rate dashboards.
7. Governance: model risk review, fair-lending testing, adverse-action templates, human override policy.

---

## Data citation

Kaggle. *Credit Risk Dataset* by Lao Tse. https://www.kaggle.com/datasets/laotse/credit-risk-dataset. Licensed CC0: Public Domain.

The notebook uses `kagglehub` to download the public dataset; no Kaggle API key is required.

---

Built by **Muhamad Irfan Afriyansyah** as an end-to-end credit-risk portfolio project.
