import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from audit_contract_revised_candidates import audit, read_jsonl


class ContractRevisedCandidateTests(unittest.TestCase):
    def setUp(self):
        base = ROOT / "data/recreated_candidates"
        self.train = read_jsonl(base / "train_recreated_pending_v4.jsonl")
        self.evaluation = read_jsonl(base / "eval_recreated_pending_v3.jsonl")
        self.sidecar = read_jsonl(base / "contract_replay_train_v4_eval_v3.jsonl")

    def test_candidate_rows_are_bound_to_real_gate_replay(self):
        result = audit(self.train, self.evaluation, self.sidecar)
        self.assertEqual(result["row_bound_gate_replays"], 97)
        self.assertFalse(result["training_eligible"])
        self.assertFalse(result["independent_blind_benchmark_eligible"])

    def test_prompt_tampering_breaks_sidecar_binding(self):
        bound = self.sidecar[0]
        self.train[bound["row_index"]]["messages"][1]["content"] += " changed"
        with self.assertRaisesRegex(ValueError, "sidecar does not exactly bind"):
            audit(self.train, self.evaluation, self.sidecar)

    def test_gate_state_tampering_fails_closed(self):
        row = next(item for item in self.sidecar if item["task"] == "test_safe_signal")
        row["state"]["explicit_signal_permission"] = False
        with self.assertRaises(AssertionError):
            audit(self.train, self.evaluation, self.sidecar)

    def test_synthetic_rows_cannot_be_promoted(self):
        self.evaluation[0]["synthetic"] = False
        with self.assertRaisesRegex(ValueError, "provenance/status mismatch"):
            audit(self.train, self.evaluation, self.sidecar)


if __name__ == "__main__":
    unittest.main(verbosity=2)
