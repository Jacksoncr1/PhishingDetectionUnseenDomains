import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.evaluate_final import attach_labels, run, score_case, verify_domain_partitions, verify_prediction_endpoints, verify_test_ids
from src.evaluate_inspection import BUDGETS, RANDOM_SEEDS, budget_mask
from src.final_comparison import cluster_bootstrap, primary_comparison
from src.final_experiment import BOOTSTRAP, PRIMARY, freeze, load_frozen, sha256, version_record
from src.learned_benefit import fit_selector, selector_inputs, selector_weights


class FreezeTests(unittest.TestCase):
    def test_run_refuses_test_scoring_before_freeze_and_preserves_completed_results(self):
        with TemporaryDirectory() as temp, patch("src.evaluate_final.evaluate_frozen") as evaluate:
            root = Path(temp)
            phase = root / "phase5"
            with self.assertRaisesRegex(ValueError, "Freeze the experiment"):
                run(root, phase)
            final = phase / "final"
            final.mkdir(parents=True)
            (final / "primary.csv").write_text("original\n", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "already exists"):
                run(root, phase)
            self.assertEqual((final / "primary.csv").read_text(encoding="utf-8"), "original\n")
            evaluate.assert_not_called()

    def test_freeze_seals_manifest_and_split_checksums(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            assignment = root / "assignments.csv"
            assignment.write_text("row_id,split\n1,test\n", encoding="utf-8")
            phase = root / "phase5"
            primary = {"primary": PRIMARY, "primary_bootstrap": BOOTSTRAP, "versions": version_record(),
                       "artifact_checksums": {"assignments.csv": sha256(assignment)}, "inspection": {
                           "budgets_pct": list(BUDGETS), "random_seeds": list(RANDOM_SEEDS), "threshold_inclusive": 0.5,
                       }}
            with patch("src.final_experiment.prepare_manifest",
                       return_value=(primary, pd.DataFrame({"split": ["domain"], "row_id": [1]}))):
                freeze(root, phase)
                with self.assertRaises(FileExistsError):
                    freeze(root, phase)
            manifest, seal = load_frozen(root, phase)
            self.assertEqual(manifest["primary"], PRIMARY)
            self.assertEqual(seal, sha256(phase / "frozen_manifest.json"))
            assignment.write_text("row_id,split\n1,val\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Frozen checksum mismatch"):
                load_frozen(root, phase)


class InferenceTests(unittest.TestCase):
    def test_frozen_assignment_and_domain_verification(self):
        ids = pd.Index([2, 4, 6, 8], name="row_id")
        assignment = pd.Series(["train", "val", "test", "test"], index=ids)
        valid = pd.Series(["a.example", "b.example", "c.example", "c.example"], index=ids)
        verify_test_ids(ids, assignment, ids[2:])
        verify_domain_partitions(valid, assignment)
        with self.assertRaisesRegex(ValueError, "frozen test IDs"):
            verify_test_ids(ids, assignment, ids[:2])
        with self.assertRaisesRegex(ValueError, "registered domain crosses"):
            verify_domain_partitions(valid.replace("c.example", "a.example"), assignment)
        with self.assertRaisesRegex(ValueError, "Test labels must align"):
            attach_labels(pd.DataFrame(index=ids), pd.Series([0, 1, 0, 1], index=ids[::-1]))

    def test_scoring_uses_only_fitted_models_and_url_available_selector_inputs(self):
        n = 30
        train = pd.DataFrame({"length": np.arange(n), "images": np.arange(n) % 7})
        labels = pd.Series(np.arange(n) % 2)
        available = {"url": ["length"], "full": ["length", "images"]}
        models = {}
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for name, group in (("stage1", "url"), ("stage2", "full")):
                pipeline = Pipeline([("median", SimpleImputer(strategy="median")),
                                     ("forest", RandomForestClassifier(n_estimators=3, random_state=42))])
                model = pipeline.fit(train[available[group]], labels)
                models[name] = {"path": f"{name}.joblib", "feature_names": available[group]}
                joblib.dump(model, root / models[name]["path"])

            probabilities = pd.Series(np.arange(n) / n, index=train.index)
            design = selector_inputs(train, probabilities, available["url"])
            targets = pd.Series(np.tile([-1, 0, 1], 10))
            weighted = fit_selector(design, targets, selector_weights(targets))
            joblib.dump(weighted, root / "selector.joblib")
            models["learned_benefit"] = {"path": "selector.joblib", "feature_names": list(design.columns)}
            novelty = IsolationForest(n_estimators=3, max_samples=12, random_state=42).fit(train[["length"]])
            joblib.dump(novelty, root / "novelty.joblib")
            models["novelty"] = {"path": "novelty.joblib", "feature_names": ["length"]}

            test = train.copy().set_axis(pd.Index(np.arange(100, 130), name="row_id"))
            with patch.object(Pipeline, "fit", side_effect=AssertionError("No test refitting")), \
                 patch.object(RandomForestClassifier, "fit", side_effect=AssertionError("No test refitting")), \
                 patch.object(IsolationForest, "fit", side_effect=AssertionError("No test refitting")):
                stage, ranks, orders = score_case(root, test, available, models, [42, 43])
                _, repeated_ranks, _ = score_case(root, test, available, models, [42, 43])
                with self.assertRaisesRegex(ValueError, "Test labels must be absent"):
                    score_case(root, test.assign(is_phishing=0), available, models, [42])

        pd.testing.assert_frame_equal(ranks, repeated_ranks, check_exact=True)
        aligned = attach_labels(stage, labels.set_axis(stage.index))
        for order in orders.values():
            verify_prediction_endpoints(aligned, order)
            for pct in BUDGETS:
                self.assertEqual(int(budget_mask(order, pct).sum()), n * pct // 100)


class PairedAnalysisTests(unittest.TestCase):
    def test_cluster_bootstrap_is_paired_seeded_and_url_weighted(self):
        domains = ["a", "a", "a", "b"]
        differences = [1, 1, 0, -1]
        result = cluster_bootstrap(domains, differences, 1000, 2026, 0.95)
        self.assertEqual(result, cluster_bootstrap(domains, differences, 1000, 2026, 0.95))
        self.assertEqual(result["error_rate_difference"], 0.25)
        self.assertEqual(result["n_domains"], 2)
        self.assertEqual(result["ci_lower"], -1.0)
        self.assertAlmostEqual(result["ci_upper"], 2 / 3)

    def test_primary_comparison_uses_the_same_rows_and_the_frozen_budget(self):
        pair = pd.DataFrame({"is_phishing": [1, 0, 1, 0, 0, 1, 0, 1],
                             "stage1_pred": [0, 0, 0, 0, 0, 1, 0, 1],
                             "stage2_pred": [1, 1, 1, 0, 0, 1, 0, 1]})
        for stage in ("stage1", "stage2"):
            pair[f"{stage}_prob"] = pair[f"{stage}_pred"] * 0.8 + 0.1
        orders = {("uncertainty", None): np.array([1, 2, 0, 3, 4, 5, 6, 7]),
                  ("learned_benefit", None): np.array([0, 2, 1, 3, 4, 5, 6, 7])}
        domains = pd.Series(["a", "a", "b", "b", "c", "c", "d", "d"], index=pair.index)
        summary, table, interval, predictions = primary_comparison(pair, orders, domains, PRIMARY, BOOTSTRAP)
        self.assertEqual(summary.loc[0, "n_inspected_each"], 2)
        self.assertEqual(summary.loc[0, "uncertainty_errors"], 2)
        self.assertEqual(summary.loc[0, "learned_errors"], 0)
        self.assertEqual(table.set_index("outcome").loc["only_learned_correct", "count"], 2)
        self.assertEqual(interval.loc[0, "error_rate_difference"], 0.25)
        self.assertEqual(len(predictions), len(pair))


if __name__ == "__main__":
    unittest.main()
