import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from classifier_data import reject_unreviewed_training_row


class ClassifierTrainingProvenanceTests(unittest.TestCase):
    def test_pending_review_candidate_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "pending-review"):
            reject_unreviewed_training_row({
                "synthetic": True,
                "review_status": "pending_review",
            })

    def test_synthetic_row_without_status_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "synthetic"):
            reject_unreviewed_training_row({"synthetic": True})

    def test_explicitly_reviewed_row_is_accepted(self):
        reject_unreviewed_training_row({
            "synthetic": False,
            "review_status": "reviewed",
        })

    def test_legacy_seed_without_provenance_fields_remains_accepted(self):
        reject_unreviewed_training_row({"messages": []})


if __name__ == "__main__":
    unittest.main(verbosity=2)
