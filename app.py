"""Streamlit app for the credit-risk portfolio project."""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from app_utils import (
    assign_grade,
    build_features,
    format_currency,
    pd_to_score,
    top_contributions,
)

ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "models"
NAVY = "#1f3a5f"
RED = "#c0392b"
TEAL = "#2a9d8f"
GRAY = "#6b7280"

st.set_page_config(
    page_title="Credit Risk Scorecard",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_assets():
    metadata_path = MODEL_DIR / "metadata.json"
    champion_path = MODEL_DIR / "champion_logistic_pipeline.joblib"
    challenger_path = MODEL_DIR / "challenger_hgb_pipeline.joblib"
    if not metadata_path.exists() or not champion_path.exists():
        return None, None, None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    champion = joblib.load(champion_path)
    # The challenger is optional: HGB pickles are sensitive to the exact
    # scikit-learn build on the host. The champion is the decision model.
    try:
        challenger = joblib.load(challenger_path) if challenger_path.exists() else None
    except Exception:
        challenger = None
    return metadata, champion, challenger


metadata, champion, challenger = load_assets()

st.title("Credit Risk Scorecard")
st.caption(
    "Loan-default probability · logistic champion with additive reason codes · "
    "80% approval-capacity policy"
)

if metadata is None:
    st.error(
        "Model artifacts are missing. Run `credit_risk_portfolio.ipynb` first; "
        "it writes `models/champion_logistic_pipeline.joblib`, "
        "`models/challenger_hgb_pipeline.joblib`, and `models/metadata.json`."
    )
    st.stop()

options = metadata["category_options"]
threshold = metadata["approval_threshold"]
target_approval = metadata["target_approval_rate"]
base_rate = metadata["default_rate"]
policy = metadata.get("policy", {})
champion_metrics = metadata["metrics"]["champion_test"]
challenger_metrics = metadata["metrics"]["challenger_test"]

st.markdown(
    f"""
This demo scores a **single loan application**. The model estimates the probability
that the loan defaults, maps it to a 300–850 score and an A–E risk grade, and applies
the policy cutoff learned from a **{target_approval:.0%} approval-capacity** target.
The base default rate in the modelling data is **{base_rate:.1%}**.
"""
)

with st.sidebar:
    st.header("Loan application")
    with st.form("application"):
        person_income = st.number_input(
            "Annual income (USD)",
            min_value=1_000,
            max_value=10_000_000,
            value=55_000,
            step=1_000,
            help="Gross annual income used for the loan-to-income ratio.",
        )
        loan_amnt = st.number_input(
            "Loan amount (USD)",
            min_value=500,
            max_value=100_000,
            value=8_000,
            step=500,
        )
        loan_percent_income = loan_amnt / person_income
        st.caption(f"Loan-to-income ratio: **{loan_percent_income:.1%}**")

        person_emp_length = st.number_input(
            "Employment length (years)",
            min_value=0.0,
            max_value=50.0,
            value=4.0,
            step=0.5,
        )
        cb_person_cred_hist_length = st.number_input(
            "Credit history length (years)",
            min_value=1,
            max_value=50,
            value=4,
            step=1,
        )
        prior_default_label = st.radio(
            "Prior default on file",
            options=["N", "Y"],
            horizontal=True,
            help="Y means the credit file already contains a default.",
        )
        home_ownership = st.selectbox(
            "Home ownership",
            options=options["home_ownership"],
            index=options["home_ownership"].index("RENT")
            if "RENT" in options["home_ownership"]
            else 0,
        )
        loan_intent = st.selectbox(
            "Loan purpose",
            options=options["loan_intent"],
            index=options["loan_intent"].index("PERSONAL")
            if "PERSONAL" in options["loan_intent"]
            else 0,
        )
        loan_grade = st.selectbox(
            "Lender grade",
            options=options["loan_grade"],
            index=options["loan_grade"].index("B")
            if "B" in options["loan_grade"]
            else 0,
            help="A = lowest risk, G = highest risk.",
        )
        st.form_submit_button("Score application", type="primary")

features = build_features(
    person_income=person_income,
    loan_amnt=loan_amnt,
    person_emp_length=person_emp_length,
    cb_person_cred_hist_length=cb_person_cred_hist_length,
    prior_default=1 if prior_default_label == "Y" else 0,
    home_ownership=home_ownership,
    loan_intent=loan_intent,
    loan_grade=loan_grade,
)

champion_pd = float(champion.predict_proba(features)[0, 1])
challenger_pd = (
    float(challenger.predict_proba(features)[0, 1]) if challenger is not None else None
)
score = float(pd_to_score([champion_pd])[0])
grade = assign_grade(champion_pd, metadata["grade_edges"], metadata["grade_labels"])
approved = champion_pd < threshold

if loan_percent_income > 0.83:
    st.warning(
        "This loan-to-income ratio is above the training range (max ≈ 0.83). "
        "Treat the score as an extrapolation outside the observed data."
    )

metric_columns = st.columns(4)
metric_columns[0].metric("Probability of default", f"{champion_pd:.1%}")
metric_columns[1].metric("Risk score", f"{score:.0f}", help="300–850; higher is safer")
metric_columns[2].metric("Risk grade", grade)
metric_columns[3].metric("Policy decision", "Approve" if approved else "Decline")

st.progress(min(max(champion_pd, 0.0), 1.0))
st.caption(
    f"Policy cutoff: PD < **{threshold:.3f}** for an 80% approval target. "
    f"Your PD is **{champion_pd:.3f}**."
)

if approved:
    st.success(
        f"Approve. The estimated PD of {champion_pd:.1%} is below the policy cutoff "
        f"of {threshold:.1%}; score {score:.0f} (grade {grade})."
    )
else:
    st.error(
        f"Decline. The estimated PD of {champion_pd:.1%} is at or above the policy cutoff "
        f"of {threshold:.1%}; score {score:.0f} (grade {grade})."
    )

left, right = st.columns([1.35, 1])

with left:
    st.subheader("Why this score")
    reasons = top_contributions(champion, features, k=5)
    if reasons:
        reasons_frame = pd.DataFrame(reasons)
        reasons_frame["direction"] = reasons_frame["contribution"].map(
            lambda value: "Increases risk" if value > 0 else "Reduces risk"
        )
        chart = (
            alt.Chart(reasons_frame)
            .mark_bar()
            .encode(
                x=alt.X("contribution:Q", title="Log-odds contribution"),
                y=alt.Y("label:N", sort="-x", title=None),
                color=alt.Color(
                    "direction:N",
                    scale=alt.Scale(
                        domain=["Increases risk", "Reduces risk"],
                        range=[RED, TEAL],
                    ),
                    legend=None,
                ),
                tooltip=[
                    alt.Tooltip("label:N", title="Driver"),
                    alt.Tooltip("contribution:Q", title="Log-odds", format=".2f"),
                ],
            )
            .properties(height=260)
        )
        st.altair_chart(chart, width="stretch")
        st.caption(
            "Contributions are additive log-odds effects. Positive bars push PD up; "
            "negative bars pull it down. They are model attributions, not causal claims."
        )
    else:
        st.info("No material feature contribution crossed the display threshold.")

with right:
    st.subheader("Policy context")
    policy_bad_rate = policy.get("bad_rate_approved")
    approve_all_rate = policy.get("approve_all_default_rate", base_rate)
    policy_bad_rate_text = f"{policy_bad_rate:.1%}" if policy_bad_rate is not None else "—"
    st.write(
        f"- Approval target: **{target_approval:.0%}** of applications\n"
        f"- Validation threshold: **{threshold:.3f}**\n"
        f"- Test bad rate at this policy: **{policy_bad_rate_text}** vs "
        f"**{approve_all_rate:.1%}** approve-all\n"
        f"- Test AUC: **{champion_metrics['roc_auc']:.3f}** (champion)"
    )
    st.write(
        "The decision uses the logistic champion because it provides additive "
        "reason codes. The gradient-boosting challenger is a benchmark, not the policy model."
    )

    with st.expander("Challenger model — benchmark only"):
        if challenger_pd is not None:
            st.metric("Challenger PD", f"{challenger_pd:.1%}")
        else:
            st.info(
                "Live challenger scoring is unavailable in this environment "
                "(the HGB pickle is sensitive to the host scikit-learn build). "
                "The offline benchmark is still reported below."
            )
        st.caption(
            f"Challenger AUC {challenger_metrics['roc_auc']:.3f} vs "
            f"{champion_metrics['roc_auc']:.3f}. It has no additive individual "
            "reason codes, so it does not drive the decision."
        )

with st.expander("Model card and limitations"):
    st.markdown(
        f"""
**Data.** Kaggle *Credit Risk Dataset* (`laotse/credit-risk-dataset`), CC0.
32,411 loans after cleaning; {base_rate:.1%} default rate. The Kaggle page describes
the columns as simulating credit-bureau data, so this is a benchmark, not a real portfolio.

**Champion.** Logistic regression with median/most-frequent imputation, scaling, and
one-hot encoding. Test AUC **{champion_metrics['roc_auc']:.3f}**, KS
**{champion_metrics['ks']:.3f}**, Brier **{champion_metrics['brier']:.3f}**.

**Challenger.** Calibrated histogram gradient boosting. Test AUC
**{challenger_metrics['roc_auc']:.3f}**, Brier **{challenger_metrics['brier']:.3f}**.

**Excluded.** `person_age` is audit-only; `loan_int_rate` is post-risk pricing with
9.6% missingness. No gender, race, income verification, or reject inference.

**Not for production.** This is an educational scoring demo. A real credit decision
needs legal review, fair-lending testing, model risk management, human oversight,
and a customer dispute process.
"""
    )

st.divider()
st.caption(
    "Built by Muhamad Irfan Afriyansyah · "
    "Dataset: Kaggle laotse/credit-risk-dataset (CC0) · "
    "Scores are for demonstration only."
)
