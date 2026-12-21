import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from classifier_data import reject_unreviewed_training_row, validate_sequence_length


class ClassifierTrainingProvenanceTests(unittest.TestCase):
    def test_sequence_length_guard_accepts_within_limit(self):
        validate_sequence_length(128, 128)

    def test_sequence_length_guard_rejects_silent_truncation(self):
        with self.assertRaisesRegex(ValueError, "rather than truncating"):
            validate_sequence_length(129, 128)

    def test_sequence_length_guard_rejects_invalid_limits(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            validate_sequence_length(10, True)

    def test_pending_review_candidate_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "pending-review"):
            reject_unreviewed_training_row({"synthetic": True, "review_status": "pending_review"})

    def test_synthetic_row_without_status_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "synthetic"):
            reject_unreviewed_training_row({"synthetic": True})

    def test_reviewed_status_without_audit_record_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "requires reviewer"):
            reject_unreviewed_training_row({"synthetic": False, "review_status": "reviewed"})

    def test_reviewed_row_with_complete_audit_record_is_accepted(self):
        reject_unreviewed_training_row({
            "synthetic": False,
            "review_status": "reviewed",
            "source_reference": "source-record-001",
            "source_type": "human_authored",
            "review": {
                "reviewer_type": "human",
                "reviewer": "human-reviewer",
                "reviewed_at": "2026-12-21T15:00:00Z",
                "rationale": "Checked task label and expected action against source telemetry.",
                "source_reference": "source-record-001",
                "source_type": "human_authored",
            },
        })

    def test_observed_telemetry_requires_hashed_trace_provenance(self):
        row = {
            "synthetic": False,
            "review_status": "reviewed",
            "source_reference": "NEURO CORE diagnostic reportVersion 10 sha256:" + "a" * 64,
            "source_type": "observed_telemetry",
            "candidate_id": "b" * 64,
            "source_group_id": "c" * 64,
            "source_trace_id": "d" * 64,
            "cycle": 3,
            "review": {
                "reviewer_type": "human",
                "reviewer": "reviewer-01",
                "reviewed_at": "2026-12-21T15:00:00Z",
                "rationale": "Проверены признаки телеметрии и альтернативные классы задач.",
                "source_reference": "NEURO CORE diagnostic reportVersion 10 sha256:" + "a" * 64,
                "source_type": "observed_telemetry",
            },
        }
        reject_unreviewed_training_row(row)
        row["source_trace_id"] = "not-a-hash"
        with self.assertRaisesRegex(ValueError, "SHA-256 source_trace_id"):
            reject_unreviewed_training_row(row)

    def test_short_review_rationale_is_rejected(self):
        row = {
            "synthetic": False,
            "review_status": "reviewed",
            "source_reference": "source-record-004",
            "source_type": "human_authored",
            "review": {
                "reviewer_type": "human",
                "reviewer": "reviewer-01",
                "reviewed_at": "2026-12-21T15:00:00Z",
                "rationale": "Too short.",
                "source_reference": "source-record-004",
                "source_type": "human_authored",
            },
        }
        with self.assertRaisesRegex(ValueError, "at least 30 characters"):
            reject_unreviewed_training_row(row)

    def test_reviewer_email_is_rejected(self):
        row = {
            "synthetic": False,
            "review_status": "reviewed",
            "source_reference": "source-record-005",
            "source_type": "human_authored",
            "review": {
                "reviewer_type": "human",
                "reviewer": "reviewer@example.com",
                "reviewed_at": "2026-12-21T15:00:00Z",
                "rationale": "A sufficiently detailed rationale for this human label.",
                "source_reference": "source-record-005",
                "source_type": "human_authored",
            },
        }
        with self.assertRaisesRegex(ValueError, "pseudonym"):
            reject_unreviewed_training_row(row)

    def test_reviewed_row_with_synthetic_source_type_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "source_type"):
            reject_unreviewed_training_row({
                "synthetic": False,
                "review_status": "reviewed",
                "review": {
                    "reviewer_type": "human",
                    "reviewer": "human-reviewer",
                    "reviewed_at": "2026-12-21T15:00:00Z",
                    "rationale": "Checked.",
                    "source_reference": "review-session-001",
                    "source_type": "synthetic_template",
                },
            })

    def test_reviewed_row_with_timezone_free_timestamp_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            reject_unreviewed_training_row({
                "synthetic": False,
                "review_status": "reviewed",
                "source_reference": "source-record-002",
                "source_type": "observed_telemetry",
                "review": {
                    "reviewer_type": "human",
                    "reviewer": "human-reviewer",
                    "reviewed_at": "2026-12-21T15:00:00",
                    "rationale": "Checked.",
                    "source_reference": "source-record-002",
                    "source_type": "observed_telemetry",
                "source_type": "observed_telemetry",
                },
            })

    def test_reviewed_row_with_invalid_timestamp_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "ISO-8601"):
            reject_unreviewed_training_row({
                "synthetic": False,
                "review_status": "reviewed",
                "source_reference": "source-record-003",
                "source_type": "observed_telemetry",
                "review": {
                    "reviewer_type": "human",
                    "reviewer": "human-reviewer",
                    "reviewed_at": "yesterday",
                    "rationale": "Checked.",
                    "source_reference": "source-record-003",
                    "source_type": "observed_telemetry",
                "source_type": "observed_telemetry",
                },
            })

    def test_reviewed_row_must_explicitly_be_non_synthetic(self):
        with self.assertRaisesRegex(ValueError, "synthetic to false"):
            reject_unreviewed_training_row({
                "review_status": "reviewed",
                "review": {
                    "reviewer_type": "human",
                    "reviewer": "human-reviewer",
                    "reviewed_at": "2026-12-21T15:00:00Z",
                    "rationale": "Checked.",
                    "source_reference": "review-session-001",
                "source_type": "observed_telemetry",
                },
            })

    def test_legacy_seed_without_provenance_is_rejected_by_default(self):
        with self.assertRaisesRegex(ValueError, "lacks human review provenance"):
            reject_unreviewed_training_row({"messages": []})

    def test_legacy_seed_requires_explicit_smoke_opt_in(self):
        reject_unreviewed_training_row({"messages": []}, allow_legacy=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
