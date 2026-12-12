import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.evaluate_inspection import (
    BUDGETS,
    align_predictions,
    budget_mask,
    combine_predictions,
    evaluate_order,
    fit_novelty,
    load_inputs,
    oracle_order,
    policy_orders,
    score_order,
    summarize_runs,
)
from src.inspection_diagnostics import disagreement_analysis


class InspectionTests(unittest.TestCase):
    def setUp(self):
        self.ids = pd.Index([10, 20, 30, 40], name="row_id")
        self.stage1 = pd.DataFrame({
            "row_id": self.ids, "is_phishing": [0, 1, 0, 1],
            "prob_phishing": [0.1, 0.2, 0.4, 0.3], "prediction": [0, 0, 0, 0],
        })
        self.stage2 = self.stage1.assign(prob_phishing=[0.2, 0.8, 0.6, 0.4], prediction=[0, 1, 1, 0])
        self.pair = align_predictions(self.stage1, self.stage2, self.ids)

    def test_alignment_uses_ids_instead_of_file_order(self):
        aligned = align_predictions(self.stage1.iloc[::-1], self.stage2.iloc[[3, 0, 2, 1]], self.ids)
        pd.testing.assert_frame_equal(self.pair, aligned)
        self.assertEqual(aligned.loc[20, "stage2_prob"], 0.8)

    def test_rejects_wrong_duplicate_and_mislabeled_ids(self):
        with self.assertRaisesRegex(ValueError, "differ from the validation assignment"):
            align_predictions(self.stage1, self.stage2.assign(row_id=[10, 20, 30, 99]), self.ids)
        with self.assertRaisesRegex(ValueError, "duplicate row_id"):
            align_predictions(self.stage1, self.stage2.assign(row_id=[10, 20, 30, 30]), self.ids)
        with self.assertRaisesRegex(ValueError, "labels disagree"):
            align_predictions(self.stage1, self.stage2.assign(is_phishing=[0, 0, 0, 1]), self.ids)

    def test_budget_endpoints_restore_both_saved_baselines(self):
        order = np.array([1, 3, 0, 2])
        for budget, stage in ((0, "stage1"), (100, "stage2")):
            probability, prediction = combine_predictions(self.pair, budget_mask(order, budget))
            np.testing.assert_array_equal(probability, self.pair[f"{stage}_prob"])
            np.testing.assert_array_equal(prediction, self.pair[f"{stage}_pred"])
        run = evaluate_order(self.pair, order)
        self.assertEqual((run[0]["fp"], run[0]["fn"]), (0, 2))
        self.assertEqual((run[-1]["fp"], run[-1]["fn"]), (1, 1))

    def test_budget_counts_are_exact_and_nested_for_all_policies(self):
        ids = np.arange(11)
        for policy, seed, order in policy_orders(ids, ids, -ids):
            with self.subTest(policy=policy, seed=seed):
                previous = np.zeros(len(ids), dtype=bool)
                for budget, expected in zip(BUDGETS, [0, 1, 2, 5, 11]):
                    selected = budget_mask(order, budget)
                    self.assertEqual(selected.sum(), expected)
                    self.assertTrue(np.all(selected[previous]))
                    previous = selected

    def test_scored_ties_use_row_id_and_seeded_orders_are_reproducible(self):
        ids = np.array([30, 10, 20, 40])
        scores = np.array([0.7, 0.7, 0.4, 0.6])
        np.testing.assert_array_equal(ids[score_order(ids, scores)], [10, 30, 40, 20])
        shuffled = np.array([3, 1, 0, 2])
        initial = [ids[order] for _, _, order in policy_orders(ids, scores, scores, seeds=[42, 43])]
        repeated = [ids[shuffled][order] for _, _, order in
                    policy_orders(ids[shuffled], scores[shuffled], scores[shuffled], seeds=[42, 43])]
        np.testing.assert_array_equal(initial, repeated)

    def test_oracle_corrects_first_and_harms_last(self):
        diagnostics, summary, distributions = disagreement_analysis(self.pair, np.array([0.1, 0.2, 0.4, 0.3]))
        order = oracle_order(self.ids, diagnostics["stage1_wrong"], diagnostics["stage2_wrong"])
        np.testing.assert_array_equal(self.ids[order], [20, 10, 40, 30])
        results = {row["budget_pct"]: row for row in evaluate_order(self.pair, order)}
        self.assertEqual((results[25]["corrected"], results[25]["harmed"], results[25]["errors"]), (1, 0, 1))
        self.assertEqual((results[100]["corrected"], results[100]["harmed"], results[100]["errors"]), (1, 1, 2))
        self.assertEqual(summary.loc[0, "net_error_reduction"], 0)
        self.assertEqual(distributions["count"].tolist(), [1, 1, 1, 1])

    def test_random_summary_uses_sample_standard_deviation(self):
        data = pd.DataFrame({
            "split": ["domain"] * 3, "policy": ["random", "random", "novelty"],
            "budget_pct": [10] * 3, "seed": [42, 43, None], "errors": [12, 16, 9],
        })
        summary = summarize_runs(data).set_index("policy")
        self.assertEqual(summary.loc["random", "n_runs"], 2)
        self.assertAlmostEqual(summary.loc["random", "errors_mean"], 14)
        self.assertAlmostEqual(summary.loc["random", "errors_std"], np.sqrt(8))
        self.assertEqual(summary.loc["novelty", "errors_std"], 0)


class NoveltyInputTests(unittest.TestCase):
    def test_loads_only_url_features_and_fits_only_training_rows(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            manifest = {"url_only": ["length"], "webpage": ["images"],
                        "full": ["length", "images"], "excluded": ["leak"]}
            (path / "features.json").write_text(json.dumps(manifest), encoding="utf-8")
            train_count = 300
            parts = ["train"] * train_count + ["val", "val", "test"]
            ids = list(range(len(parts)))
            pd.DataFrame({
                "row_id": ids, "registered_domain": parts,
                "length": list(range(train_count)) + [1_000, 2_000, 3_000],
                "images": 1, "is_phishing": "unread",
            }).to_csv(path / "cleaned.csv", index=False)
            for split in ("random", "domain"):
                pd.DataFrame({"row_id": ids, "split": parts}).to_csv(path / f"split_{split}.csv", index=False)
            with patch("src.evaluate_inspection.pd.read_csv", wraps=pd.read_csv) as reader:
                data, feature_groups, assignments = load_inputs(path)
            self.assertEqual(reader.call_args_list[0].kwargs["usecols"], ["row_id", "registered_domain", "length"])
            self.assertEqual(list(data.columns), ["length"])
            self.assertEqual(feature_groups["url"], ["length"])
            self.assertEqual(len(reader.call_args_list), 3)

        train = data.loc[assignments["domain"]["train"]]
        validation = data.loc[assignments["domain"]["val"]]
        model = fit_novelty(train)
        self.assertEqual(list(model.feature_names_in_), ["length"])
        np.testing.assert_array_equal(model["imputer"].statistics_, [149.5])
        self.assertEqual(len(model.score_samples(validation)), 2)
        refit = fit_novelty(train)
        np.testing.assert_array_equal(model.score_samples(validation), refit.score_samples(validation))


if __name__ == "__main__":
    unittest.main()
