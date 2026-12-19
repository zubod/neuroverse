import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from classifier_metrics import classification_metrics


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

    def test_duplicate_or_empty_label_set_rejected(self):
        with self.assertRaises(ValueError):
            classification_metrics(["a"], ["a"], [])
        with self.assertRaises(ValueError):
            classification_metrics(["a"], ["a"], ["a", "a"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
