import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from classifier_data import group_aware_split
from classifier_eval_data import validate_source_group_separation


def examples_by_group():
    rows = []
    for group in ("report-a", "report-b"):
        for task in ("task_a", "task_b"):
            rows.extend([
                {"task": task, "source_group_id": group},
                {"task": task, "source_group_id": group},
            ])
    return rows


class GroupAwareClassifierSplitTests(unittest.TestCase):
    def test_split_keeps_each_source_group_wholly_in_one_partition(self):
        rows = examples_by_group()
        train, validation = group_aware_split(rows, ["task_a", "task_b"], validation_fraction=0.25, seed=7)
        train_groups = {rows[index]["source_group_id"] for index in train}
        validation_groups = {rows[index]["source_group_id"] for index in validation}
        self.assertTrue(train_groups)
        self.assertTrue(validation_groups)
        self.assertFalse(train_groups & validation_groups)
        self.assertEqual({rows[index]["task"] for index in train}, {"task_a", "task_b"})
        self.assertEqual({rows[index]["task"] for index in validation}, {"task_a", "task_b"})

    def test_split_is_deterministic_for_same_seed(self):
        rows = examples_by_group()
        first = group_aware_split(rows, ["task_a", "task_b"], seed=11)
        second = group_aware_split(rows, ["task_a", "task_b"], seed=11)
        self.assertEqual(first, second)

    def test_one_source_group_cannot_create_validation(self):
        rows = [
            {"task": task, "source_group_id": "one-report"}
            for task in ("task_a", "task_b") for _ in range(4)
        ]
        with self.assertRaisesRegex(ValueError, "at least two independent source groups"):
            group_aware_split(rows, ["task_a", "task_b"])

    def test_each_class_must_appear_in_two_groups(self):
        rows = [
            {"task": "task_a", "source_group_id": "report-a"},
            {"task": "task_a", "source_group_id": "report-b"},
            {"task": "task_b", "source_group_id": "report-a"},
            {"task": "task_b", "source_group_id": "report-a"},
        ]
        with self.assertRaisesRegex(ValueError, "each task must appear in at least two"):
            group_aware_split(rows, ["task_a", "task_b"])

    def test_missing_group_id_is_rejected(self):
        rows = [{"task": "task_a"}, {"task": "task_b"}]
        with self.assertRaisesRegex(ValueError, "requires a non-empty source_group_id"):
            group_aware_split(rows, ["task_a", "task_b"])

    def test_training_split_requires_two_examples_per_class(self):
        rows = [
            {"task": "task_a", "source_group_id": "report-a"},
            {"task": "task_a", "source_group_id": "report-b"},
            {"task": "task_b", "source_group_id": "report-a"},
            {"task": "task_b", "source_group_id": "report-b"},
        ]
        with self.assertRaisesRegex(ValueError, "training split lacks minimum class support"):
            group_aware_split(rows, ["task_a", "task_b"], min_train_per_class=2)


class SourceGroupSeparationTests(unittest.TestCase):
    def test_disjoint_report_groups_pass(self):
        result = validate_source_group_separation(
            [{"source_group_id": "train-report"}],
            [{"source_group_id": "eval-report"}],
            require=True,
        )
        self.assertTrue(result["verified"])
        self.assertEqual(result["overlap_count"], 0)

    def test_overlap_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "source-group overlap"):
            validate_source_group_separation(
                [{"source_group_id": "same-report"}],
                [{"source_group_id": "same-report"}],
            )

    def test_reviewed_evaluation_requires_group_ids(self):
        with self.assertRaisesRegex(ValueError, "missing source_group_id"):
            validate_source_group_separation(
                [{"source_group_id": "train-report"}],
                [{"input": "telemetry"}],
                require=True,
            )

    def test_smoke_rows_without_group_ids_are_not_claim_eligible(self):
        result = validate_source_group_separation([{"source_group_id": None}], [{"input": "x"}])
        self.assertFalse(result["verified"])
        self.assertEqual(result["evaluation_source_group_count"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
