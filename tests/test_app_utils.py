from __future__ import annotations

import json
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app_utils import (
    MODEL_FEATURES,
    assign_grade,
    build_features,
    load_scoring_parameters,
    pd_to_score,
    score_pd,
    top_contributions,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"


def make_application(**overrides):
    payload = {
        "person_income": 55_000,
        "loan_amnt": 8_000,
        "person_emp_length": 4.0,
        "cb_person_cred_hist_length": 4,
        "prior_default": 0,
        "home_ownership": "RENT",
        "loan_intent": "PERSONAL",
        "loan_grade": "B",
    }
    payload.update(overrides)
    return build_features(**payload)


class TestAppUtils(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metadata = json.loads((MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
        cls.parameters = load_scoring_parameters(MODEL_DIR / "scoring_parameters.json")
        cls.champion = joblib.load(MODEL_DIR / "champion_logistic_pipeline.joblib")

    def test_feature_contract(self):
        features = make_application()
        self.assertEqual(list(features.columns), self.metadata["model_features"])
        self.assertEqual(list(features.columns), MODEL_FEATURES)
        self.assertEqual(float(features.loc[0, "loan_percent_income"]), 8_000 / 55_000)

    def test_invalid_employment_becomes_missing(self):
        features = make_application(person_emp_length=999)
        self.assertTrue(pd.isna(features.loc[0, "person_emp_length_clean"]))
        self.assertEqual(int(features.loc[0, "emp_length_missing"]), 1)

    def test_negative_income_rejected(self):
        with self.assertRaises(ValueError):
            make_application(person_income=0)

    def test_score_is_monotonic(self):
        scores = pd_to_score(np.linspace(0.01, 0.99, 50))
        self.assertTrue(np.all(np.diff(scores) < 0))
        self.assertGreaterEqual(scores.min(), 300)
        self.assertLessEqual(scores.max(), 850)

    def test_grade_assignment(self):
        edges = self.metadata["grade_edges"]
        labels = self.metadata["grade_labels"]
        self.assertEqual(assign_grade(0.001, edges, labels), "A")
        self.assertEqual(assign_grade(0.99, edges, labels), "E")
        self.assertEqual(assign_grade(float("nan"), edges, labels), "—")

    def test_json_scorer_matches_pipeline(self):
        features = make_application()
        json_probability = score_pd(self.parameters, features)
        pipeline_probability = float(self.champion.predict_proba(features)[0, 1])
        self.assertAlmostEqual(json_probability, pipeline_probability, places=6)

    def test_scorer_predicts_and_explains(self):
        features = make_application()
        probability = score_pd(self.parameters, features)
        self.assertGreaterEqual(probability, 0.0)
        self.assertLessEqual(probability, 1.0)
        reasons = top_contributions(self.parameters, features, k=3)
        self.assertIsInstance(reasons, list)
        for reason in reasons:
            self.assertIn("label", reason)
            self.assertIn("contribution", reason)


if __name__ == "__main__":
    unittest.main()
