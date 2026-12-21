import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from classifier_data import validate_class_coverage


class ClassifierDataTests(unittest.TestCase):
    def test_complete_class_coverage_is_accepted(self):
        rows = [{"task": label} for label in ("a", "a", "b", "b")]
        self.assertEqual(
            validate_class_coverage(rows, ["a", "b"]),
            {"a": 2, "b": 2},
        )

    def test_missing_or_rare_class_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "b=1"):
            validate_class_coverage(
                [{"task": "a"}, {"task": "a"}, {"task": "b"}],
                ["a", "b"],
            )

    def test_unknown_task_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown task"):
            validate_class_coverage([{"task": "outside"}], ["a", "b"])

    def test_invalid_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_class_coverage([], [], 2)
        with self.assertRaises(ValueError):
            validate_class_coverage([], ["a", "a"], 2)
        with self.assertRaises(ValueError):
            validate_class_coverage([], ["a"], True)
        with self.assertRaises(ValueError):
            validate_class_coverage([], ["a"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
