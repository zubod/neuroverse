import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from agent_trace_data import validate_trace, validate_dataset, validate_split_manifest


def trace(kind="synthetic", mode="observe", split="train", group="train-group", family="observe"):
    snapshot = "snapshot-1"
    decision = {
        "version": "core.agent.v1", "state_snapshot_id": snapshot,
        "action_catalog_version": "creature.v1",
        "goal": {"origin": "self_generated", "description": "Check current state.", "priority": 0.5,
                 "success_criteria": ["Fresh state is available"]},
        "plan": {"steps": [{"step_id": "read", "description": "Read state.", "depends_on": []}],
                 "selected_step_id": "read" if mode != "stop" else None},
        "decision": {"mode": mode, "action_proposal": None, "expected_outcome": "State is checked.",
                     "verification": {"method": "snapshot_check", "success_condition": "Snapshot is current."},
                     "confidence": 0.7},
        "memory": {"read_keys": [], "write_proposals": []}
    }
    if mode == "act":
        decision["decision"]["action_proposal"] = {"action_type": "creature.move", "arguments": {"direction": "north"}}
    return {
        "trace_version": "core.agent.trace.v1", "trace_id": f"trace-{group}",
        "split": split,
        "source": {"kind": kind, "source_group_id": group, "record_id": f"record-{group}",
                   "created_at": "2026-12-22T00:00:00Z", "review_status": "unreviewed"},
        "scenario": {"family": family, "scenario_id": f"scenario-{group}", "description": "Controlled fixture."},
        "state": {"snapshot_id": snapshot, "observed_at": "2026-12-22T00:00:00Z", "freshness_ms": 10, "payload": {"energy": 0.8}},
        "action_catalog_version": "creature.v1",
        "decision": {"proposal": decision, "expected_outcome": "State is checked."},
        "supervisor": {"status": "not_applicable" if mode != "act" else "approved",
                       "reason_code": "no_action_required" if mode != "act" else "allowlisted",
                       "checked_snapshot_id": snapshot, "checked_catalog_version": "creature.v1"},
        "executor": {"status": "not_executed", "result_id": None, "measured_observations": []},
        "outcome": {"status": "unknown", "verification_method": "not_run", "verified": False,
                    "summary": "Synthetic fixture; no real execution occurred."}
    }


class AgentTraceDataTests(unittest.TestCase):
    def test_accepts_synthetic_trace_without_claiming_execution(self):
        self.assertEqual(validate_trace(trace())["source"]["kind"], "synthetic")

    def test_rejects_synthetic_measured_observations(self):
        row = trace()
        row["executor"]["measured_observations"] = [{"metric": "energy", "value": 0.4,
            "unit": "ratio", "observed_at": "2026-12-22T00:00:00Z"}]
        with self.assertRaisesRegex(ValueError, "synthetic traces cannot claim"):
            validate_trace(row)

    def test_rejects_synthetic_verified_outcome(self):
        row = trace()
        row["outcome"]["verified"] = True
        row["outcome"]["status"] = "success"
        with self.assertRaisesRegex(ValueError, "cannot claim verified"):
            validate_trace(row)

    def test_rejects_supervisor_snapshot_mismatch(self):
        row = trace()
        row["supervisor"]["checked_snapshot_id"] = "stale-snapshot"
        with self.assertRaisesRegex(ValueError, "must bind"):
            validate_trace(row)

    def test_rejects_execution_when_supervisor_blocked(self):
        row = trace(kind="simulation_observation", mode="act")
        row["supervisor"]["status"] = "blocked"
        row["executor"]["status"] = "succeeded"
        row["executor"]["result_id"] = "result-1"
        with self.assertRaisesRegex(ValueError, "blocked proposals"):
            validate_trace(row)

    def test_rejects_execution_for_observe_mode(self):
        row = trace(kind="simulation_observation")
        row["executor"]["status"] = "succeeded"
        row["executor"]["result_id"] = "result-1"
        with self.assertRaisesRegex(ValueError, "only approved"):
            validate_trace(row)

    def test_rejects_decision_snapshot_mismatch(self):
        row = trace()
        row["decision"]["proposal"]["state_snapshot_id"] = "other"
        with self.assertRaisesRegex(ValueError, "decision snapshot"):
            validate_trace(row)

    def test_rejects_train_eval_source_group_leakage(self):
        train, ev = trace(group="same", family="train"), trace(split="eval", group="same", family="eval")
        with self.assertRaisesRegex(ValueError, "source group leakage"):
            validate_split_manifest([train], [ev], {
                "version": "agent-trace-split.v1", "train_sha256": "x", "eval_sha256": "y",
                "train_source_groups": ["same"], "eval_source_groups": ["same"],
                "train_scenario_families": ["train"], "eval_scenario_families": ["eval"],
                "quality_claim_eligible": False})

    def test_rejects_scenario_family_leakage(self):
        train, ev = trace(group="g1", family="shared"), trace(split="eval", group="g2", family="shared")
        with self.assertRaisesRegex(ValueError, "scenario family leakage"):
            validate_split_manifest([train], [ev], {
                "version": "agent-trace-split.v1", "train_sha256": "x", "eval_sha256": "y",
                "train_source_groups": ["g1"], "eval_source_groups": ["g2"],
                "train_scenario_families": ["shared"], "eval_scenario_families": ["shared"],
                "quality_claim_eligible": False})

    def test_rejects_wrong_split_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "eval.jsonl"
            path.write_text(json.dumps(trace(split="train")), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "split label"):
                validate_dataset(path, "eval")

    def test_rejects_unknown_trace_fields(self):
        row = trace()
        row["fabricated_metric"] = 1
        with self.assertRaisesRegex(ValueError, "root fields"):
            validate_trace(row)


if __name__ == "__main__":
    unittest.main(verbosity=2)
