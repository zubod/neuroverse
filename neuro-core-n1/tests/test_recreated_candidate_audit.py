import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from audit_recreated_candidates import audit_rows, read_jsonl

DATA = ROOT / "data" / "recreated_candidates"


class RecreatedCandidateAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = read_jsonl(DATA / "train_recreated_pending_v1.jsonl")
        cls.evaluation = read_jsonl(DATA / "eval_recreated_pending_v1.jsonl")

    def test_checked_in_candidate_corpus_passes_structural_audit(self):
        result = audit_rows(self.train, self.evaluation)
        self.assertEqual(result["train"], 58)
        self.assertEqual(result["evaluation"], 200)
        self.assertEqual(result["normalized_prompt_overlap"], 0)
        self.assertFalse(result["training_eligible"])

    def test_synthetic_candidate_cannot_be_relabelled_as_reviewed(self):
        train = [dict(row) for row in self.train]
        train[0]["synthetic"] = False
        with self.assertRaisesRegex(ValueError, "synthetic pending-review provenance"):
            audit_rows(train, self.evaluation)

    def test_eval_must_forbid_exactly_the_other_seven_tasks(self):
        evaluation = [dict(row) for row in self.evaluation]
        evaluation[0] = dict(evaluation[0])
        evaluation[0]["must_not"] = evaluation[0]["must_not"][:-1]
        with self.assertRaisesRegex(ValueError, "other seven tasks"):
            audit_rows(self.train, evaluation)

    def test_duplicate_train_prompt_is_rejected(self):
        train = [dict(row) for row in self.train]
        train[1] = dict(train[1])
        train[1]["messages"] = [dict(item) for item in train[1]["messages"]]
        train[1]["messages"][1]["content"] = train[0]["messages"][1]["content"]
        with self.assertRaisesRegex(ValueError, "duplicate normalized training"):
            audit_rows(train, self.evaluation)


if __name__ == "__main__":
    unittest.main(verbosity=2)
