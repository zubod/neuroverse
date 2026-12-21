import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from sft_eval_data import load_eval_rows
from validate_data import TASKS


def reviewed_eval_row(source_group_id="report-a"):
    task = "diagnose_runtime"
    source_reference = "NEURO CORE reportVersion 10 at 2026-12-19T10:02:00+00:00"
    row = {
        "input": json.dumps({"network": {"meanActivity": 0.02}, "runtime": {"recoveryRequired": True}}),
        "must_task": task,
        "must_not": sorted(TASKS - {task}),
        "source_type": "human_authored",
        "source_reference": source_reference,
        "source_group_id": source_group_id,
        "review_status": "reviewed",
        "synthetic": False,
        "review": {
            "reviewer_type": "human",
            "reviewer": "human-reviewer",
            "reviewed_at": "2026-12-19T10:03:00Z",
            "rationale": "Runtime recovery flag is active in the observed telemetry.",
            "source_reference": source_reference,
            "source_type": "human_authored",
        },
    }
    return row


class EvalSourceGroupTests(unittest.TestCase):
    def write_rows(self, rows):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "eval.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        return path

    def test_reviewed_eval_row_preserves_source_group(self):
        rows, reviewed = load_eval_rows(self.write_rows([reviewed_eval_row()]))
        self.assertTrue(reviewed)
        self.assertEqual(rows[0]["source_group_id"], "report-a")

    def test_missing_group_uses_report_level_source_reference(self):
        row = reviewed_eval_row()
        row.pop("source_group_id")
        rows, reviewed = load_eval_rows(self.write_rows([row]))
        self.assertTrue(reviewed)
        self.assertEqual(rows[0]["source_group_id"], row["source_reference"])

    def test_source_reference_must_match_review_receipt(self):
        row = reviewed_eval_row()
        row["source_reference"] = "different-report"
        with self.assertRaisesRegex(ValueError, "source_reference must match"):
            load_eval_rows(self.write_rows([row]))

    def test_source_type_must_match_review_receipt(self):
        row = reviewed_eval_row()
        row["source_type"] = "observed_telemetry"
        with self.assertRaisesRegex(ValueError, "source_type must match"):
            load_eval_rows(self.write_rows([row]))

    def test_unreviewed_smoke_row_has_no_claimable_group(self):
        row = {
            "input": '{"telemetry":true}',
            "must_task": "record_baseline",
            "must_not": sorted(TASKS - {"record_baseline"}),
            "review_status": "pending_review",
            "synthetic": False,
        }
        rows, reviewed = load_eval_rows(self.write_rows([row]), allow_unreviewed_smoke=True)
        self.assertFalse(reviewed)
        self.assertIsNone(rows[0]["source_group_id"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
