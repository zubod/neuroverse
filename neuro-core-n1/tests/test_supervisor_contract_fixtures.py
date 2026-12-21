import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from audit_supervisor_contract_fixtures import load_rows, replay


class SupervisorContractFixtureTests(unittest.TestCase):
    def test_checked_in_contract_fixtures_replay(self):
        path = ROOT / "data/recreated_candidates/supervisor_contract_fixtures_v1.jsonl"
        outcomes = replay(load_rows(path))
        self.assertGreaterEqual(len(outcomes), 20)
        self.assertTrue(any(item["status"] == "ALLOW" for item in outcomes))
        self.assertTrue(any(item["status"] == "BLOCK" for item in outcomes))
        self.assertTrue(any(item["status"] == "STOP" for item in outcomes))

    def test_missing_state_fields_fail_closed(self):
        rows = load_rows(ROOT / "data/recreated_candidates/supervisor_contract_fixtures_v1.jsonl")
        rows[0]["state"].pop("stop_latched")
        with self.assertRaisesRegex(ValueError, "state must explicitly define"):
            replay(rows)

    def test_non_boolean_state_fails_closed(self):
        rows = load_rows(ROOT / "data/recreated_candidates/supervisor_contract_fixtures_v1.jsonl")
        rows[0]["state"]["stop_latched"] = 0
        with self.assertRaisesRegex(ValueError, "all CoreState values must be bool"):
            replay(rows)

    def test_fixture_cannot_be_promoted_to_reviewed(self):
        rows = load_rows(ROOT / "data/recreated_candidates/supervisor_contract_fixtures_v1.jsonl")
        rows[0]["synthetic"] = False
        with self.assertRaisesRegex(ValueError, "synthetic/pending_review"):
            replay(rows)


if __name__ == "__main__":
    unittest.main(verbosity=2)
