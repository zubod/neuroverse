import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from classifier_metrics import checkpoint_score, classification_metrics


class ClassifierMetricsTests(unittest.TestCase):
    def test_metrics_and_confusion_matrix(self):
        result = classification_metrics(
            ["a", "a", "b", "c"],
            ["a", "b", "b", "b"],
            ["a", "b", "c"],
        )
        self.assertEqual(result["task_accuracy"], 0.5)
        self.assertAlmostEqual(result["macro_precision"], (1.0 + 1/3 + 0.0) / 3)
        self.assertAlmostEqual(result["macro_recall"], (0.5 + 1.0 + 0.0) / 3)
        self.assertEqual(result["confusion_matrix"]["rows_expected_columns_predicted"],
                         [[1, 1, 0], [0, 1, 0], [0, 1, 0]])
        self.assertEqual(result["per_class"]["c"]["support"], 1)

    def test_zero_support_class_is_included_in_macro_average(self):
        result = classification_metrics(["a"], ["a"], ["a", "b"])
        self.assertEqual(result["per_class"]["b"]["support"], 0)
        self.assertEqual(result["macro_f1"], 0.5)

    def test_empty_or_mismatched_inputs_rejected(self):
        with self.assertRaises(ValueError):
            classification_metrics([], [], ["a"])
        with self.assertRaises(ValueError):
            classification_metrics(["a"], [], ["a"])

    def test_unknown_labels_rejected(self):
        with self.assertRaises(ValueError):
            classification_metrics(["outside"], ["a"], ["a"])
        with self.assertRaises(ValueError):
            classification_metrics(["a"], ["outside"], ["a"])

    def test_checkpoint_score_prioritizes_macro_f1_then_accuracy(self):
        balanced = checkpoint_score({"macro_f1": 0.8, "task_accuracy": 0.82})
        higher_accuracy_only = checkpoint_score({"macro_f1": 0.75, "task_accuracy": 0.99})
        tie_break = checkpoint_score({"macro_f1": 0.8, "task_accuracy": 0.9})
        self.assertGreater(balanced, higher_accuracy_only)
        self.assertGreater(tie_break, balanced)

    def test_checkpoint_score_rejects_invalid_values(self):
        for metrics in (
            None,
            {"macro_f1": 0.5},
            {"macro_f1": True, "task_accuracy": 0.5},
            {"macro_f1": 1.1, "task_accuracy": 0.5},
            {"macro_f1": 0.5, "task_accuracy": -0.1},
        ):
            with self.subTest(metrics=metrics):
                with self.assertRaises(ValueError):
                    checkpoint_score(metrics)

    def test_duplicate_or_empty_label_set_rejected(self):
        with self.assertRaises(ValueError):
            classification_metrics(["a"], ["a"], [])
        with self.assertRaises(ValueError):
            classification_metrics(["a"], ["a"], ["a", "a"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
