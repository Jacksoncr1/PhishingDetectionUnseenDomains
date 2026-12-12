import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.benchmark_inspection import (
    InferenceInputs, measure_batch, protected_phase5, publish_directory, repeatability, summarize_measurements,
    verify_batch,
)
from src.evaluate_inspection import BUDGETS
from src.inspection_costs import DIRECT, LEARNED, UNCERTAINTY, cost_tables


class FrozenInferenceTests(unittest.TestCase):
    def setUp(self):
        index = pd.Index([10, 20, 30, 40, 50, 60, 70], name="row_id")
        self.url = pd.DataFrame({"length": index}, index=index)
        self.full = self.url.assign(images=1)
        self.p1 = pd.Series([0.2, 0.9, 0.45, 0.25, 0.8, 0.5, 0.65], index=index)
        self.p2 = pd.Series([0.9, 0.8, 0.4, 0.2, 0.1, 0.5, 0.7], index=index)
        self.stage1 = Mock()
        self.stage2 = Mock()
        self.selector = Mock()
        self.stage1.predict_proba.side_effect = lambda features: self.probabilities(self.p1, features)
        self.stage2.predict_proba.side_effect = lambda features: self.probabilities(self.p2, features)
        for model in (self.stage1, self.stage2, self.selector):
            model.classes_ = np.array([0, 1])
            model.fit.side_effect = AssertionError("Unexpected model refit")
        self.inputs = InferenceInputs(self.url, self.full, self.stage1, self.stage2, self.selector)

    @staticmethod
    def probabilities(probs, features):
        probability = probs.loc[features.index].to_numpy()
        return np.column_stack([1 - probability, probability])

    def test_direct_only_runs_stage2(self):
        actual = measure_batch(self.inputs, DIRECT, 100)
        self.stage1.predict_proba.assert_not_called()
        self.selector.predict_proba.assert_not_called()
        self.stage2.predict_proba.assert_called_once()
        np.testing.assert_array_equal(actual.probabilities, self.p2)
        np.testing.assert_array_equal(actual.predictions, self.p2 >= 0.5)
        self.assertEqual(set(actual.seconds), {"total", "stage2"})
        self.assertEqual(actual.seconds["total"], actual.seconds["stage2"])

    def test_exact_frozen_selection_and_mixed_predictions_at_all_budgets(self):
        ascending_uncertainty_order = np.array([5, 2, 6, 3, 0, 4, 1])
        for budget in BUDGETS:
            with self.subTest(budget=budget):
                self.stage2.reset_mock()
                actual = measure_batch(self.inputs, UNCERTAINTY, budget)
                n_inspected = len(self.url) * budget // 100
                expected_mask = np.zeros(len(self.url), dtype=bool)
                expected_mask[ascending_uncertainty_order[:n_inspected]] = True
                expected_probability = np.where(expected_mask, self.p2, self.p1)
                np.testing.assert_array_equal(actual.inspected, expected_mask)
                np.testing.assert_array_equal(actual.probabilities, expected_probability)
                np.testing.assert_array_equal(actual.predictions, expected_probability >= 0.5)
                verify_batch(measure_batch(self.inputs, UNCERTAINTY, budget), actual, UNCERTAINTY, budget)
                if budget == 0:
                    self.stage2.predict_proba.assert_not_called()
                    self.assertEqual(set(actual.seconds), {"total", "stage1"})
                else:
                    if n_inspected:
                        self.assertEqual(len(self.stage2.predict_proba.call_args.args[0]), n_inspected)
                    else:
                        self.stage2.predict_proba.assert_not_called()
                    self.assertIn("score", actual.seconds)
                    self.assertIn("stage1", actual.seconds)
        self.stage1.fit.assert_not_called()
        self.stage2.fit.assert_not_called()
        self.selector.fit.assert_not_called()

    def test_learned_uses_selector_and_retains_overhead_at_full_inspection(self):
        scores = np.array([0.1, 0.9, 0.3, 0.5, 0.8, 0.6, 0.0])
        frame = pd.DataFrame({"expected_benefit": scores}, index=self.url.index)
        with patch("src.benchmark_inspection.predict_benefit", return_value=frame) as scorer:
            actual = measure_batch(self.inputs, LEARNED, 100)
        scorer.assert_called_once()
        design = scorer.call_args.args[1]
        self.assertEqual(list(design.columns), ["length", "stage1_prob_phishing", "stage1_uncertainty"])
        self.assertEqual(set(actual.seconds), {"total", "stage1", "score", "rank_and_select", "stage2", "combine"})
        np.testing.assert_array_equal(actual.probabilities, self.p2)
        with self.assertRaisesRegex(ValueError, "order differs"):
            verify_batch(actual, measure_batch(self.inputs, UNCERTAINTY, 100), LEARNED, 100)


class CostAndRepeatabilityTests(unittest.TestCase):
    def test_work_and_crossover_use_complete_ml_path_once(self):
        systems = pd.DataFrame({
            "system": [DIRECT, LEARNED, LEARNED, UNCERTAINTY], "budget_pct": [100, 25, 100, 0],
            "n_urls": 4, "n_inspected": [4, 1, 4, 0], "measured_ml_seconds_median": [2.0, 3.0, 4.0, 1.0],
        })
        costs, crossover = cost_tables(systems, [1000])
        costs = costs.set_index(["system", "budget_pct"])
        row = costs.loc[LEARNED, 25]
        self.assertEqual(costs.loc[(DIRECT, 100), "estimated_total_serial_work_seconds"], 6)
        self.assertEqual(row["estimated_total_serial_work_seconds"], 4)
        self.assertEqual(row["estimated_work_saved_seconds"], 2)
        self.assertAlmostEqual(row["estimated_work_reduction_pct"], 100 / 3)
        self.assertEqual(row["equivalent_sequential_urls_per_second"], 1)
        crossover = crossover.set_index(["system", "budget_pct"])
        self.assertAlmostEqual(crossover.loc[(LEARNED, 25), "break_even_ms_per_page"], 1000 / 3)
        self.assertTrue(np.isnan(crossover.loc[(LEARNED, 100), "break_even_ms_per_page"]))
        self.assertEqual(crossover.loc[(UNCERTAINTY, 0), "break_even_ms_per_page"], 0)

    def test_repeatability_reports_observed_median_change(self):
        raw = pd.DataFrame({"mode": ["batch", "batch", "single_row", "single_row"], "system": DIRECT,
                            "budget_pct": [100, 100, None, None], "component": "stage2",
                            "urls_per_measurement": [4, 4, 1, 1], "seconds": [1, 3, 0.1, 0.3]})
        first = summarize_measurements(raw)
        second = summarize_measurements(raw.assign(seconds=raw["seconds"] * 1.1))
        compare = repeatability(first, second)
        np.testing.assert_allclose(compare["median_change_pct"], 10)
        self.assertTrue(compare["within_25_pct_review_band"].all())
        self.assertAlmostEqual(first.loc[first["mode"].eq("batch"), "urls_per_second_at_median"].iloc[0], 2)

    def test_existing_results_are_preserved(self):
        with TemporaryDirectory() as temp:
            phase_dir = Path(temp)
            output = phase_dir / "time_analysis"
            final = phase_dir / "final"
            final.mkdir()
            (final / "primary.csv").write_text("earlier\n", encoding="utf-8")
            (phase_dir / "manifest.json").write_text("{}\n", encoding="utf-8")
            before = protected_phase5(phase_dir)
            publish_directory(phase_dir, output, lambda p: (p / "bench.csv").write_text("first\n", encoding="utf-8"))
            writer = Mock()
            with self.assertRaisesRegex(FileExistsError, "already exist"):
                publish_directory(phase_dir, output, writer)
            writer.assert_not_called()
            self.assertEqual((output / "bench.csv").read_text(encoding="utf-8"), "first\n")
            self.assertEqual((final / "primary.csv").read_text(encoding="utf-8"), "earlier\n")
            self.assertEqual(protected_phase5(phase_dir), before)


if __name__ == "__main__":
    unittest.main()
