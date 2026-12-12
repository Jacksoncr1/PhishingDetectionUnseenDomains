import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.evaluate_inspection import BUDGETS, budget_mask, combine_predictions, score_order
from src.evaluate_learned_inspection import remove_https, selection_diagnostics
from src.learned_benefit import (
    benefit_targets, fit_selector, generate_oof, load_cached_oof, oof_fingerprint, predict_benefit, save_oof,
    selector_inputs, selector_weights, training_folds,
)


class CrossFitTests(unittest.TestCase):
    def setUp(self):
        self.features = {"url": ["length", "IsHTTPS"], "full": ["length", "IsHTTPS", "images"]}
        self.data = pd.DataFrame({
            "length": np.arange(30), "IsHTTPS": np.tile([0, 1], 15), "images": np.arange(30) % 3,
            "is_phishing": np.tile([0, 0, 1, 1, 0, 1], 5),
            "registered_domain": np.repeat([f"domain_{index}" for index in range(15)], 2),
        }, index=pd.Index(np.arange(30) * 2 + 100, name="row_id"))

    def test_oof_fit_never_sees_its_own_rows_or_domains(self):
        training = self.data
        calls = []

        class RecordingModel:
            classes_ = np.array([0, 1])

            def fit(self, x, y):
                pd.testing.assert_index_equal(x.index, y.index)
                self.fit_ids = x.index
                return self

            def predict_proba(self, x):
                calls.append((self.fit_ids, x.index, x.columns.tolist()))
                return np.tile([0.75, 0.25], (len(x), 1))

        with patch("src.learned_benefit.create_model", side_effect=lambda _: RecordingModel()) as factory:
            oof = generate_oof(training, self.features, "domain", 3)

        self.assertEqual(factory.call_count, 6)
        pd.testing.assert_index_equal(oof.index, training.index)
        self.assertEqual(sorted(oof["fold"].unique()), [1, 2, 3])
        for i, (fit_ids, holdout_ids, columns) in enumerate(calls):
            self.assertTrue(fit_ids.intersection(holdout_ids).empty)
            domains = training["registered_domain"]
            self.assertTrue(set(domains.loc[fit_ids]).isdisjoint(domains.loc[holdout_ids]))
            self.assertEqual(columns, self.features["url" if i % 2 == 0 else "full"])
            np.testing.assert_array_equal(oof.loc[holdout_ids, "fold"], i // 2 + 1)
        self.assertTrue(oof["benefit"].eq(0).all())
        with TemporaryDirectory() as temporary:
            cache = Path(temporary) / "oof.csv"
            key = oof_fingerprint(training, self.features, "domain", 3)
            self.assertNotEqual(key, oof_fingerprint(training, remove_https(self.features), "domain", 3))
            save_oof(oof, cache, key)
            loaded = load_cached_oof(cache, key, training, "domain", 3)
            pd.testing.assert_frame_equal(oof, loaded, check_dtype=False, check_exact=True)
            self.assertIsNone(load_cached_oof(cache, "stale fingerprint", training, "domain", 3))
            wrong_folds = oof.assign(fold=oof["fold"].replace({1: 2, 2: 1}))
            save_oof(wrong_folds, cache, key)
            self.assertIsNone(load_cached_oof(cache, key, training, "domain", 3))

    def test_random_folds_are_stratified_and_deterministic(self):
        y = self.data["is_phishing"].to_numpy()
        first, second = training_folds(y, None, 5), training_folds(y, None, 5)
        for (fit, holdout), (_, repeated) in zip(first, second):
            self.assertEqual(y[holdout].sum(), 3)
            self.assertFalse(np.intersect1d(fit, holdout).size)
            np.testing.assert_array_equal(holdout, repeated)


class SelectorTests(unittest.TestCase):
    def test_benefit_target_sign_for_all_correctness_combinations(self):
        pair = pd.DataFrame({"is_phishing": [1, 0, 0, 1], "stage1_pred": [0, 0, 1, 1],
                             "stage2_pred": [1, 1, 1, 1]})
        self.assertListEqual(benefit_targets(pair).tolist(), [1, -1, 0, 0])

    def test_selector_uses_url_and_stage1_only_and_rejects_misalignment(self):
        data = pd.DataFrame({"length": [10, 20], "images": [1, 3], "registered_domain": ["a", "b"],
                             "is_phishing": [1, 0], "stage2_prob": [0.93, 0.15]}, index=[17, 9])
        stage1 = pd.Series([0.45, 0.8], index=data.index)
        selected = selector_inputs(data, stage1, ["length"])
        self.assertEqual(selected.columns.tolist(), ["length", "stage1_prob_phishing", "stage1_uncertainty"])
        np.testing.assert_allclose(selected["stage1_uncertainty"], [0.45, 0.2])
        with self.assertRaisesRegex(ValueError, "row_id"):
            selector_inputs(data, stage1.iloc[::-1], ["length"])

    def test_weighting_is_moderate_normalized_and_reproducible(self):
        labels = pd.Series([-1, 1, 1, 1, *([0] * 20)])
        weights = selector_weights(labels)
        self.assertGreater(weights[-1], weights[1])
        self.assertGreater(weights[1], weights[0])
        self.assertAlmostEqual(labels.map(weights).mean(), 1)
        self.assertAlmostEqual(weights[1] / weights[0], np.sqrt(20 / 3))
        features = pd.DataFrame({"length": np.arange(len(labels))})
        first = predict_benefit(fit_selector(features, labels, weights), features)
        second = predict_benefit(fit_selector(features, labels, weights), features)
        pd.testing.assert_frame_equal(first, second, check_exact=True)
        np.testing.assert_allclose(first[["prob_harm", "prob_neutral", "prob_correctable"]].sum(axis=1), 1)
        np.testing.assert_array_equal(first["expected_benefit"], first["prob_correctable"] - first["prob_harm"])

    def test_learned_budget_endpoints_and_complementary_high_confidence_corrections(self):
        pair = pd.DataFrame({"is_phishing": [1, 1] + [0] * 8, "stage1_prob": [0.01, 0.49] + [0.0] * 8,
                             "stage1_pred": [0] * 10, "stage2_prob": [0.9, 0.9] + [0.0] * 8,
                             "stage2_pred": [1, 1] + [0] * 8})
        learned = score_order(pair.index, [1.0, 0.9] + [0.0] * 8)
        uncertainty = score_order(pair.index, [0.01, 0.49] + [0.0] * 8)
        for budget in BUDGETS:
            selected = budget_mask(learned, budget)
            self.assertEqual(selected.sum(), 10 * budget // 100)
            if budget in (0, 100):
                stage = "stage1" if budget == 0 else "stage2"
                prob, pred = combine_predictions(pair, selected)
                np.testing.assert_array_equal(prob, pair[f"{stage}_prob"])
                np.testing.assert_array_equal(pred, pair[f"{stage}_pred"])
        diag = selection_diagnostics(pair, learned, uncertainty).set_index("budget_pct")
        self.assertEqual(diag.loc[10, "high_confidence_correctable_found_only_by_learned"], 1)
        self.assertEqual(diag.loc[10, "missed_correctable"], 1)
        self.assertEqual(diag.loc[10, "correctable_found_only_by_uncertainty"], 1)

    def test_ablation_excludes_only_https_and_preserves_manifest_order(self):
        original = {"url": ["IsHTTPS", "length"], "full": ["images", "IsHTTPS", "length"]}
        self.assertEqual(remove_https(original), {"url": ["length"], "full": ["images", "length"]})
        self.assertIn("IsHTTPS", original["url"])


if __name__ == "__main__":
    unittest.main()
