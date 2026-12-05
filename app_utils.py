"""Shared scoring helpers for the Streamlit credit-risk app.

The app receives raw application fields, builds the same engineered columns
used by the notebook, and applies the saved logistic + HGB pipelines.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "person_emp_length_clean",
    "emp_length_missing",
    "person_income_log",
    "loan_amnt_log",
    "loan_percent_income",
    "cb_person_cred_hist_length",
    "prior_default",
]
CATEGORICAL_FEATURES = ["home_ownership", "loan_intent", "loan_grade"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

SCORE_BASE = 600.0
SCORE_BASE_ODDS = 20.0
SCORE_PDO = 20.0

FEATURE_LABELS = {
    "person_emp_length_clean": "Employment length",
    "emp_length_missing": "Employment missing",
    "person_income_log": "Income",
    "loan_amnt_log": "Loan amount",
    "loan_percent_income": "Loan-to-income",
    "cb_person_cred_hist_length": "Credit history",
    "prior_default": "Prior default",
    "home_ownership_RENT": "Renting",
    "home_ownership_OWN": "Home owner",
    "home_ownership_MORTGAGE": "Mortgage",
    "home_ownership_OTHER": "Other home",
    "loan_intent_DEBTCONSOLIDATION": "Debt consolidation",
    "loan_intent_EDUCATION": "Education",
    "loan_intent_HOMEIMPROVEMENT": "Home improvement",
    "loan_intent_MEDICAL": "Medical",
    "loan_intent_PERSONAL": "Personal",
    "loan_intent_VENTURE": "Venture",
}
for _grade in "ABCDEFG":
    FEATURE_LABELS[f"loan_grade_{_grade}"] = f"Loan grade {_grade}"


def build_features(
    *,
    person_income: float,
    loan_amnt: float,
    person_emp_length: float,
    cb_person_cred_hist_length: float,
    prior_default: int,
    home_ownership: str,
    loan_intent: str,
    loan_grade: str,
) -> pd.DataFrame:
    """Build one app row in the same feature contract as the notebook."""
    if person_income <= 0:
        raise ValueError("Annual income must be positive")
    if loan_amnt <= 0:
        raise ValueError("Loan amount must be positive")

    employment = float(person_emp_length)
    employment_clean = employment if 0 <= employment <= 50 else np.nan

    row = {
        "person_emp_length_clean": employment_clean,
        "emp_length_missing": int(pd.isna(employment_clean)),
        "person_income_log": float(np.log1p(person_income)),
        "loan_amnt_log": float(np.log1p(loan_amnt)),
        "loan_percent_income": float(loan_amnt / person_income),
        "cb_person_cred_hist_length": float(cb_person_cred_hist_length),
        "prior_default": int(prior_default),
        "home_ownership": str(home_ownership),
        "loan_intent": str(loan_intent),
        "loan_grade": str(loan_grade),
    }
    return pd.DataFrame([row], columns=MODEL_FEATURES)


def pd_to_score(pd_values, base_score: float = SCORE_BASE, base_odds: float = SCORE_BASE_ODDS, pdo: float = SCORE_PDO):
    """Map PD to a monotonic score; higher score means lower risk."""
    factor = pdo / math.log(2)
    offset = base_score - factor * math.log(base_odds)
    values = np.clip(np.asarray(pd_values, dtype=float), 1e-6, 1 - 1e-6)
    scores = offset + factor * np.log((1 - values) / values)
    return np.clip(scores, 300, 850)


def assign_grade(pd_value: float, edges: list[float], labels: list[str]) -> str:
    """Assign A–E using the grade edges saved by the notebook."""
    if pd.isna(pd_value):
        return "—"
    grade = pd.cut([pd_value], bins=edges, labels=labels, include_lowest=True)[0]
    return str(grade)


def load_scoring_parameters(path: str | Path) -> dict:
    """Load the version-independent logistic scorer exported by the notebook."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _feature_vector(parameters: dict, features: pd.DataFrame) -> np.ndarray:
    """Mirror the notebook's imputation, scaling, and one-hot column order."""
    row = features.iloc[0]
    vector: list[float] = []

    for feature, median, mean, scale in zip(
        parameters["numeric_features"],
        parameters["numeric_medians"],
        parameters["numeric_means"],
        parameters["numeric_scales"],
    ):
        value = row[feature]
        value = median if pd.isna(value) else float(value)
        vector.append((value - mean) / scale)

    for feature, fill, categories, drop_index in zip(
        parameters["categorical_features"],
        parameters["categorical_fill_values"],
        parameters["categories"],
        parameters["drop_indices"],
    ):
        value = row[feature]
        value = fill if pd.isna(value) else str(value)
        for index, category in enumerate(categories):
            if drop_index is not None and index == drop_index:
                continue
            vector.append(1.0 if value == category else 0.0)

    values = np.asarray(vector, dtype=float)
    if len(values) != len(parameters["feature_names"]):
        raise ValueError("Feature vector does not match the exported scorer")
    return values


def score_pd(parameters: dict, features: pd.DataFrame) -> float:
    """Score one applicant with the exported logistic parameters."""
    vector = _feature_vector(parameters, features)
    logit = parameters["intercept"] + float(
        np.dot(vector, np.asarray(parameters["coefficients"], dtype=float))
    )
    probability = 1.0 / (1.0 + np.exp(-np.clip(logit, -40, 40)))
    return float(probability)


def top_contributions(
    parameters: dict,
    features: pd.DataFrame,
    k: int = 5,
) -> list[dict[str, Any]]:
    """Return the largest signed log-odds contributions for one applicant."""
    vector = _feature_vector(parameters, features)
    contributions = vector * np.asarray(parameters["coefficients"], dtype=float)
    names = parameters["feature_names"]

    rows = [
        {
            "feature": str(name),
            "label": FEATURE_LABELS.get(str(name), str(name).replace("_", " ").title()),
            "contribution": float(value),
        }
        for name, value in zip(names, contributions)
        if abs(float(value)) >= 0.03
    ]
    rows.sort(key=lambda item: abs(item["contribution"]), reverse=True)
    return rows[:k]


def format_currency(value: float) -> str:
    return f"${value:,.0f}"
