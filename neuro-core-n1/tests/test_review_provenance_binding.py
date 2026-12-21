import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from classifier_data import reject_unreviewed_training_row


def reviewed_row():
    source = "reports/sha256:" + "a" * 64
    return {
        "synthetic": False,
        "review_status": "reviewed",
        "source_type": "observed_telemetry",
        "source_reference": source,
        "candidate_id": "b" * 64,
        "source_group_id": "c" * 64,
        "source_trace_id": "d" * 64,
        "cycle": 2,
        "review": {
            "reviewer_type": "human",
            "reviewer": "reviewer-01",
            "reviewed_at": "2026-12-21T12:00:00Z",
            "rationale": "Task matches the recorded telemetry and safety constraints.",
            "source_reference": source,
            "source_type": "observed_telemetry",
        },
    }


class ReviewProvenanceBindingTests(unittest.TestCase):
    def test_matching_row_and_review_source_is_accepted(self):
        reject_unreviewed_training_row(reviewed_row())

    def test_missing_row_source_reference_is_rejected(self):
        row = reviewed_row()
        del row["source_reference"]
        with self.assertRaisesRegex(ValueError, "stable source_reference"):
            reject_unreviewed_training_row(row)

    def test_mismatched_row_and_review_source_reference_is_rejected(self):
        row = reviewed_row()
        row["source_reference"] = "reports/sha256:different"
        with self.assertRaisesRegex(ValueError, "must match"):
            reject_unreviewed_training_row(row)

    def test_mismatched_source_type_is_rejected(self):
        row = reviewed_row()
        row["source_type"] = "human_authored"
        with self.assertRaisesRegex(ValueError, "must match review source_type"):
            reject_unreviewed_training_row(row)

    def test_synthetic_and_pending_rows_remain_rejected(self):
        row = reviewed_row()
        row["synthetic"] = True
        with self.assertRaisesRegex(ValueError, "synthetic or pending-review"):
            reject_unreviewed_training_row(row)
        row = reviewed_row()
        row["review_status"] = "pending_review"
        with self.assertRaisesRegex(ValueError, "synthetic or pending-review"):
            reject_unreviewed_training_row(row)


if __name__ == "__main__":
    unittest.main(verbosity=2)
