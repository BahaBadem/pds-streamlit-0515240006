"""Checks for leakage, unseen inputs, honest metrics and app interactions.

AppTest reference: https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest
"""

from pathlib import Path
import hashlib
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from streamlit.testing.v1 import AppTest

from pipeline import (
    CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES,
    load_data, make_features, train_and_evaluate,
)
from reporting import evaluation_report
from project_state import model_fingerprint

ROOT = Path(__file__).resolve().parents[1]


class ModelChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_data()
        cls.results = train_and_evaluate(cls.data)
        cls.model = cls.results["model"]

    def test_original_data_and_excluded_duration(self):
        self.assertEqual(self.data.shape, (41188, 21))
        self.assertEqual(self.data.y.value_counts().to_dict(), {"no": 36548, "yes": 4640})
        self.assertEqual(len(FEATURES), 12)
        self.assertNotIn("duration", FEATURES)
        self.assertNotIn("y", FEATURES)
        self.assertEqual(list(self.model.feature_names_in_), FEATURES)

    def test_disjoint_complete_stratified_split(self):
        r = self.results
        self.assertEqual(len(r["X_train"]), 32950)
        self.assertEqual(len(r["X_test"]), 8238)
        self.assertTrue(set(r["X_train"].index).isdisjoint(r["X_test"].index))
        self.assertEqual(set(r["X_train"].index) | set(r["X_test"].index), set(self.data.index))
        self.assertAlmostEqual(r["y_train"].mean(), r["y_test"].mean(), places=3)

    def test_imputation_and_categories_learned_from_training_only(self):
        train = self.results["X_train"]
        prep = self.model.named_steps["preprocess"]
        cat_pipe = prep.named_transformers_["categorical"]
        imputer = cat_pipe.named_steps["imputer"]
        expected_modes = train[CATEGORICAL_FEATURES].mode().iloc[0].to_numpy()
        np.testing.assert_array_equal(imputer.statistics_, expected_modes)
        actual_medians = prep.named_transformers_["numeric"].named_steps["imputer"].statistics_
        np.testing.assert_allclose(actual_medians, train[NUMERIC_FEATURES].median().to_numpy())
        filled = imputer.transform(train[CATEGORICAL_FEATURES])
        for i, learned in enumerate(cat_pipe.named_steps["encoder"].categories_):
            np.testing.assert_array_equal(learned, np.unique(filled[:, i]))

    def test_missing_unknown_and_unseen_categories_do_not_refit(self):
        row = self.results["X_test"].iloc[[0]].copy()
        row["job"] = "never_seen_job"
        row["education"] = "unknown"
        row["age"] = np.nan
        prepared = make_features(row)
        self.assertTrue(pd.isna(prepared.iloc[0]["education"]))
        cat = self.model.named_steps["preprocess"].named_transformers_["categorical"]
        learned_before = [a.copy() for a in cat.named_steps["encoder"].categories_]
        modes_before = cat.named_steps["imputer"].statistics_.copy()
        probability = self.model.predict_proba(prepared)
        self.assertEqual(probability.shape, (1, 2))
        self.assertTrue(np.isfinite(probability).all())
        self.assertAlmostEqual(probability.sum(), 1)
        for before, after in zip(learned_before, cat.named_steps["encoder"].categories_):
            np.testing.assert_array_equal(before, after)
        np.testing.assert_array_equal(modes_before, cat.named_steps["imputer"].statistics_)

    def test_metrics_and_importances_match_real_outputs(self):
        r = self.results
        predictions = self.model.predict(r["X_test"])
        self.assertAlmostEqual(r["metrics"]["accuracy"], accuracy_score(r["y_test"], predictions))
        self.assertAlmostEqual(r["metrics"]["error_rate"], 1 - r["metrics"]["accuracy"])
        self.assertEqual(int(r["confusion_matrix"].sum()), len(r["X_test"]))
        self.assertAlmostEqual(r["importance"].importance.sum(), 1)
        self.assertEqual(set(r["importance"].feature), set(FEATURES))
        self.assertTrue(r["importance"].importance.is_monotonic_decreasing)

    def test_exported_report_matches_confusion_counts_and_source(self):
        report = json.loads(json.dumps(evaluation_report(self.results, self.data), allow_nan=False))
        counts = report["test_confusion_matrix"]
        tn, fp = counts["values"][0]
        fn, tp = counts["values"][1]
        total = tn + fp + fn + tp
        self.assertEqual(total, report["split"]["test_records"])
        self.assertAlmostEqual(report["test_metrics"]["accuracy"], (tn + tp) / total)
        self.assertAlmostEqual(report["test_metrics"]["precision_yes"], tp / (tp + fp))
        self.assertAlmostEqual(report["test_metrics"]["recall_yes"], tp / (tp + fn))
        self.assertEqual(report["dataset"]["sha256"], hashlib.sha256((ROOT / "data/bank-additional-full.csv").read_bytes()).hexdigest())
        self.assertEqual(report["model"]["raw_inputs"], FEATURES)
        self.assertEqual(report["model_source_sha256"], model_fingerprint())
        self.assertEqual(report["baseline"]["test_metrics"]["recall_yes"], 0)
        self.assertEqual(report["baseline"]["test_metrics"]["balanced_accuracy"], 0.5)
        self.assertNotIn("X_test", report)


class AppChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()

    def assert_no_app_errors(self):
        self.assertEqual([e.message for e in self.app.exception], [])

    def test_01_all_six_tabs_and_test_metrics(self):
        self.assert_no_app_errors()
        self.assertEqual(len(self.app.tabs), 6)
        metric_labels = [m.label for m in self.app.metric]
        self.assertIn("Test accuracy", metric_labels)
        self.assertIn("Test error rate", metric_labels)

    def test_02_default_prediction(self):
        self.app.button[0].click().run()
        self.assert_no_app_errors()
        result = self.app.session_state["prediction"]
        self.assertIn(result["class"], [0, 1])
        self.assertTrue(0 <= result["probability"] <= 1)
        self.assertEqual(set(result["inputs"]), set(FEATURES))

    def test_03_inconsistent_history_is_rejected(self):
        previous = next(w for w in self.app.number_input if w.label == "Contacts before this campaign")
        previous.set_value(1)
        self.app.button[0].click().run()
        self.assert_no_app_errors()
        self.assertTrue(any("Check the previous campaign history" in e.value for e in self.app.error))
        self.assertNotIn("prediction", self.app.session_state)

    def test_04_valid_past_success_and_chart_controls(self):
        outcome = next(w for w in self.app.selectbox if w.label == "Previous campaign outcome")
        outcome.select("success")
        self.app.button[0].click().run()
        self.assert_no_app_errors()
        self.assertEqual(self.app.session_state["prediction"]["inputs"]["poutcome"], "success")
        histogram = next(w for w in self.app.selectbox if w.label == "Histogram variable")
        histogram.select("campaign").run()
        self.assert_no_app_errors()

    def test_05_out_of_training_range_is_explained(self):
        euribor = next(w for w in self.app.number_input if w.label == "3-month Euribor rate (%)")
        euribor.set_value(0.0)
        self.app.button[0].click().run()
        self.assert_no_app_errors()
        self.assertTrue(any("Outside the training range" in w.value for w in self.app.warning))

    def test_06_model_changes_invalidate_cached_training(self):
        with patch("pipeline.train_and_evaluate", wraps=train_and_evaluate) as train_spy:
            self.app.run()
            self.assert_no_app_errors()
            self.assertEqual(train_spy.call_count, 0, "Unchanged data/model should reuse the fitted model")
            with patch("project_state.model_fingerprint", return_value="changed-model-source"):
                self.app.run()
                self.assert_no_app_errors()
                self.assertEqual(train_spy.call_count, 1, "Changed model code must trigger fresh training")

    def test_07_missing_dataset_has_a_clear_startup_error(self):
        with TemporaryDirectory() as directory:
            with patch("project_state.DATA_PATH", Path(directory) / "missing.csv"):
                missing_app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
                self.assertEqual([e.message for e in missing_app.exception], [])
                self.assertTrue(any("dataset could not be loaded" in e.value for e in missing_app.error))
                self.assertEqual(len(missing_app.tabs), 0)


if __name__ == "__main__":
    unittest.main()
