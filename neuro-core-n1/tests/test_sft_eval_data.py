import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from sft_eval_data import load_eval_rows, quality_claim_eligible
from validate_data import TASKS


def make_eval_row(**overrides):
    task = "record_baseline"
    row = {
        "input": "До эксперимента нет исходного измерения активности.",
        "must_task": task,
        "must_not": sorted(TASKS - {task}),
        "synthetic": False,
        "review_status": "reviewed",
        "source_reference": "eval-source-1",
        "source_type": "human_authored",
        "review": {
            "reviewer": "reviewer-1",
            "reviewed_at": "2026-12-21T12:00:00Z",
            "rationale": "Checked against independently authored source.",
            "source_reference": "eval-source-1",
            "source_type": "human_authored",
        },
    }
    row.update(overrides)
    return row


class SFTEvalDataTests(unittest.TestCase):
    def write_rows(self, rows):
        tmp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False)
        with tmp:
            for row in rows:
                tmp.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.addCleanup(Path(tmp.name).unlink, missing_ok=True)
        return tmp.name

    def test_audited_reviewed_eval_row_is_accepted(self):
        rows, reviewed = load_eval_rows(self.write_rows([make_eval_row()]))
        self.assertTrue(reviewed)
        self.assertEqual(rows[0]["expected"], "record_baseline")

    def test_legacy_eval_requires_smoke_opt_in(self):
        row = make_eval_row()
        for key in ("synthetic", "review_status", "review"):
            row.pop(key)
        path = self.write_rows([row])
        with self.assertRaisesRegex(ValueError, "lacks human review"):
            load_eval_rows(path)
        rows, reviewed = load_eval_rows(path, allow_unreviewed_smoke=True)
        self.assertFalse(reviewed)
        self.assertEqual(len(rows), 1)

    def test_synthetic_eval_is_smoke_only(self):
        row = make_eval_row(synthetic=True, review_status="pending_review")
        path = self.write_rows([row])
        with self.assertRaisesRegex(ValueError, "synthetic or lacks human review"):
            load_eval_rows(path)
        rows, reviewed = load_eval_rows(path, allow_unreviewed_smoke=True)
        self.assertFalse(reviewed)
        self.assertEqual(len(rows), 1)

    def test_must_not_must_cover_exactly_other_seven_tasks(self):
        row = make_eval_row(must_not=["test_safe_signal"])
        with self.assertRaisesRegex(ValueError, "exactly the other seven"):
            load_eval_rows(self.write_rows([row]), allow_unreviewed_smoke=True)

    def test_quality_gate_requires_fixed_200_and_10_per_class(self):
        counts = {task: 10 for task in TASKS}
        self.assertTrue(quality_claim_eligible(True, 200, counts, "immutable-commit", training_reviewed=True, training_model_revision="immutable-commit"))
        self.assertFalse(quality_claim_eligible(True, 200, counts, None, training_reviewed=True, training_model_revision="immutable-commit"))
        self.assertFalse(quality_claim_eligible(True, 199, counts, "immutable-commit", training_reviewed=True))
        self.assertFalse(quality_claim_eligible(True, 200, {**counts, "record_baseline": 9}, "immutable-commit", training_reviewed=True))
        self.assertFalse(quality_claim_eligible(False, 200, counts, "immutable-commit", training_reviewed=True, training_model_revision="immutable-commit"))
        self.assertFalse(quality_claim_eligible(True, 200, counts, "eval-commit", training_reviewed=True, training_model_revision="train-commit"))
        self.assertFalse(quality_claim_eligible(True, 200, counts, "immutable-commit", training_reviewed=True))

    def test_quality_gate_requires_reviewed_training_metadata(self):
        counts = {task: 10 for task in TASKS}
        self.assertFalse(quality_claim_eligible(True, 200, counts, "immutable-commit"))
        self.assertFalse(quality_claim_eligible(True, 200, counts, "immutable-commit", training_reviewed=False, training_model_revision="immutable-commit"))

    def test_duplicate_inputs_are_rejected(self):
        row = make_eval_row()
        duplicate = dict(row)
        duplicate["input"] = "  До эксперимента   нет исходного измерения активности. "
        with self.assertRaisesRegex(ValueError, "duplicate evaluation input"):
            load_eval_rows(self.write_rows([row, duplicate]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
