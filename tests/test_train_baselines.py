import unittest

import pandas as pd

from src.train_baselines import (
    FORBIDDEN_FEATURES,
    evaluate_model,
    validate_features,
    validate_split_integrity,
)


class MetricTests(unittest.TestCase):
    def test_phishing_metrics_and_inclusive_threshold(self):
        metrics, predictions = evaluate_model([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.5])

        self.assertEqual(predictions.tolist(), [0, 1, 0, 1])
        for name in ("accuracy", "precision", "recall", "f1", "fpr", "roc_auc"):
            self.assertAlmostEqual(metrics[name], 0.5)
        self.assertAlmostEqual(metrics["brier"], 0.245)

    def test_confusion_counts_and_zero_precision(self):
        metrics, _ = evaluate_model([0, 0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4, 0.4])

        self.assertEqual([metrics[key] for key in ("tp", "fp", "tn", "fn")], [0, 0, 3, 2])
        for name in ("precision", "recall", "f1", "fpr"):
            self.assertEqual(metrics[name], 0)
        self.assertAlmostEqual(metrics["roc_auc"], 1)


class SplitIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.dataset = pd.DataFrame({
            "row_id": [40, 10, 50, 30, 20, 60],
            "is_phishing": [1, 0, 0, 0, 1, 1],
            "registered_domain": ["b.example", "a.example", "c.example",
                                  "b.example", "a.example", "c.example"],
        }).set_index("row_id")
        self.assignments = pd.DataFrame({
            "row_id": [60, 20, 40, 50, 10, 30],
            "split": ["test", "train", "val", "test", "train", "val"],
        })

    def test_shuffled_files_align_by_row_id(self):
        row_ids = validate_split_integrity(self.dataset, self.assignments, "domain")

        self.assertEqual(row_ids["train"].tolist(), [10, 20])
        self.assertEqual(row_ids["val"].tolist(), [30, 40])
        self.assertEqual(row_ids["test"].tolist(), [50, 60])
        self.assertEqual(self.dataset.loc[row_ids["val"], "is_phishing"].tolist(), [0, 1])

    def test_unknown_row_id_cannot_replace_a_missing_id(self):
        self.assignments.loc[0, "row_id"] = 999

        with self.assertRaisesRegex(ValueError, "1 missing, 1 unknown"):
            validate_split_integrity(self.dataset, self.assignments, "random")

    def test_row_id_cannot_appear_in_multiple_partitions(self):
        self.assignments.loc[0, "row_id"] = 20

        with self.assertRaisesRegex(ValueError, "train and test overlap"):
            validate_split_integrity(self.dataset, self.assignments, "random")

    def test_each_partition_must_contain_both_classes(self):
        self.dataset.loc[40, "is_phishing"] = 0

        with self.assertRaisesRegex(ValueError, "val must contain both classes"):
            validate_split_integrity(self.dataset, self.assignments, "random")

    def test_registered_domain_overlap_is_rejected_for_domain_split(self):
        self.dataset.loc[60, "registered_domain"] = " B.EXAMPLE "

        validate_split_integrity(self.dataset, self.assignments, "random")
        with self.assertRaisesRegex(ValueError, "val and test overlap by 1 registered domains"):
            validate_split_integrity(self.dataset, self.assignments, "domain")


class FeatureTests(unittest.TestCase):
    def test_manifest_defines_the_model_columns_and_their_order(self):
        manifest = {"url_only": ["url_length"], "webpage": ["images"],
                    "full": ["images", "url_length"], "excluded": ["other"]}

        self.assertEqual(validate_features(manifest), {
            "url": ["url_length"], "full": ["images", "url_length"],
        })

    def test_leakage_columns_are_rejected_even_if_omitted_from_excluded(self):
        for column in FORBIDDEN_FEATURES | {"manifest_exclusion"}:
            with self.subTest(column=column):
                manifest = {"url_only": [column], "webpage": ["images"],
                            "full": [column, "images"], "excluded": ["manifest_exclusion"]}

                with self.assertRaisesRegex(ValueError, f"prohibited features.*{column}"):
                    validate_features(manifest)


if __name__ == "__main__":
    unittest.main()
