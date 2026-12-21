import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from audit_full_contract_candidate_corpus import audit,read_jsonl


class FullContractCandidateCorpusTests(unittest.TestCase):
    def setUp(self):
        base=ROOT/"data/recreated_candidates"
        self.train=read_jsonl(base/"train_recreated_pending_v5.jsonl")
        self.evaluation=read_jsonl(base/"eval_recreated_pending_v4.jsonl")
        self.sidecar=read_jsonl(base/"full_contract_replay_v5_v4.jsonl")

    def test_all_258_rows_replay_through_supervisor(self):
        result=audit(self.train,self.evaluation,self.sidecar)
        self.assertEqual(result["gate_replays"],258)
        self.assertFalse(result["training_eligible"])
        self.assertFalse(result["independent_blind_benchmark_eligible"])

    def test_prompt_binding_detects_tampering(self):
        bound=self.sidecar[0]
        self.train[bound["row_index"]]["messages"][1]["content"]+=" altered"
        with self.assertRaisesRegex(ValueError,"exact row binding mismatch"):
            audit(self.train,self.evaluation,self.sidecar)

    def test_gate_precondition_tampering_is_rejected(self):
        bound=next(row for row in self.sidecar if row["task"]=="test_safe_signal")
        bound["state"]["targets_safe"]=False
        with self.assertRaises(AssertionError):
            audit(self.train,self.evaluation,self.sidecar)

    def test_missing_state_field_is_rejected(self):
        self.sidecar[0]["state"].pop("stop_latched")
        with self.assertRaisesRegex(ValueError,"state must define all"):
            audit(self.train,self.evaluation,self.sidecar)

    def test_synthetic_status_cannot_be_promoted(self):
        self.train[0]["synthetic"]=False
        with self.assertRaisesRegex(ValueError,"provenance/status mismatch"):
            audit(self.train,self.evaluation,self.sidecar)


if __name__=="__main__":unittest.main(verbosity=2)
