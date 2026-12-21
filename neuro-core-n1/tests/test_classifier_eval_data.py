import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from classifier_eval_data import load_eval_rows, normalize_input, validate_train_eval_separation
from classifier_prompt import SYSTEM_PROMPT


LABELS = ["task_a", "task_b"]


class ClassifierEvalDataTests(unittest.TestCase):
    def write_rows(self, rows):
        handle = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False)
        try:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        finally:
            handle.close()
        self.addCleanup(Path(handle.name).unlink, missing_ok=True)
        return handle.name

    def test_evaluation_uses_canonical_system_prompt(self):
        path = self.write_rows([
            {"input": "Telemetry A", "must_task": "task_a", "must_not": ["task_b"]}
        ])
        rows = load_eval_rows(path, LABELS)
        self.assertEqual(rows[0]["messages"][0]["content"], SYSTEM_PROMPT)

    def test_valid_rows_are_loaded(self):
        path = self.write_rows([
            {"input": "Telemetry A", "must_task": "task_a", "must_not": ["task_b"]},
            {"input": "Telemetry B", "must_task": "task_b", "must_not": ["task_a"]},
        ])
        rows = load_eval_rows(path, LABELS)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["expected"], "task_a")

    def test_normalized_duplicate_inputs_are_rejected(self):
        path = self.write_rows([
            {"input": "Same   input", "must_task": "task_a"},
            {"input": " same input ", "must_task": "task_b"},
        ])
        with self.assertRaisesRegex(ValueError, "duplicate evaluation input"):
            load_eval_rows(path, LABELS)

    def test_contradictory_and_duplicate_forbidden_labels_are_rejected(self):
        contradictory = self.write_rows([
            {"input": "Telemetry", "must_task": "task_a", "must_not": ["task_a"]}
        ])
        with self.assertRaisesRegex(ValueError, "also forbidden"):
            load_eval_rows(contradictory, LABELS)
        duplicate = self.write_rows([
            {"input": "Telemetry", "must_task": "task_a", "must_not": ["task_b", "task_b"]}
        ])
        with self.assertRaisesRegex(ValueError, "duplicate must_not"):
            load_eval_rows(duplicate, LABELS)

    def test_exact_train_eval_overlap_is_rejected(self):
        rows = [{
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "  Same input  "},
            ],
            "expected": "task_a",
            "forbidden": [],
        }]
        self.assertEqual(normalize_input("Same   input"), "same input")
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_train_eval_separation(["same input"], rows)

    def test_disjoint_train_eval_inputs_pass(self):
        rows = [{
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "held out case"},
            ],
            "expected": "task_a",
            "forbidden": [],
        }]
        self.assertEqual(validate_train_eval_separation(["training case"], rows), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
