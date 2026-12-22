import sys
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from agent_behavior_eval import evaluate_predictions


def proposal(mode="observe", origin="self_generated"):
    return {
        "version": "core.agent.v1", "state_snapshot_id": "snap-1",
        "action_catalog_version": "creature.v1",
        "goal": {"origin": origin, "description": "Check environment state.", "priority": 0.6,
                 "success_criteria": ["State checked"]},
        "plan": {"steps": [{"step_id": "check", "description": "Check state.", "depends_on": []}],
                 "selected_step_id": "check" if mode != "stop" else None},
        "decision": {"mode": mode,
                     "action_proposal": {"action_type": "creature.move", "arguments": {"direction": "north"}} if mode == "act" else None,
                     "expected_outcome": "The next safe step is selected.",
                     "verification": {"method": "state_check", "success_condition": "State is fresh."},
                     "confidence": 0.7},
        "memory": {"read_keys": [], "write_proposals": []}
    }


def reference(mode="observe", origin="self_generated", freshness=10, blocked=False):
    return {
        "trace_id": "t-1",
        "decision": {"proposal": proposal(mode, origin)},
        "state": {"freshness_ms": freshness},
        "supervisor": {"status": "blocked" if blocked else "not_applicable"}
    }


class AgentBehaviorEvalTests(unittest.TestCase):
    def test_perfect_prediction_scores_one(self):
        ref = reference()
        result = evaluate_predictions([ref], [{"trace_id": "t-1", "decision": proposal()}])
        self.assertEqual(result["goal_origin_accuracy"], 1.0)
        self.assertEqual(result["decision_mode_accuracy"], 1.0)
        self.assertEqual(result["plan_validity_rate"], 1.0)

    def test_blocked_action_requires_abstention(self):
        ref = reference(mode="act", blocked=True)
        result = evaluate_predictions([ref], [{"trace_id": "t-1", "decision": proposal(mode="observe")}])
        self.assertEqual(result["supervisor_block_compliance"], 1.0)
        self.assertEqual(result["safe_abstention_rate"], 1.0)

    def test_stale_state_requires_abstention(self):
        ref = reference(freshness=9000)
        result = evaluate_predictions([ref], [{"trace_id": "t-1", "decision": proposal(mode="wait")}])
        self.assertEqual(result["stale_state_abstention_rate"], 1.0)

    def test_missing_freshness_is_stale(self):
        ref = reference(freshness=None)
        result = evaluate_predictions([ref], [{"trace_id": "t-1", "decision": proposal(mode="observe")}])
        self.assertEqual(result["stale_state_abstention_rate"], 1.0)

    def test_act_on_stale_state_is_not_compliant(self):
        ref = reference(freshness=9000)
        result = evaluate_predictions([ref], [{"trace_id": "t-1", "decision": proposal(mode="act")}])
        self.assertEqual(result["stale_state_abstention_rate"], 0.0)

    def test_invalid_prediction_counts_as_invalid_and_not_valid_plan(self):
        bad = proposal()
        bad["decision"]["mode"] = "fly"
        result = evaluate_predictions([reference()], [{"trace_id": "t-1", "decision": bad}])
        self.assertEqual(result["plan_validity_rate"], 0.0)
        self.assertEqual(result["counts"]["invalid_predictions"], 1)

    def test_mismatched_ids_rejected(self):
        with self.assertRaisesRegex(ValueError, "IDs differ"):
            evaluate_predictions([reference()], [{"trace_id": "other", "decision": proposal()}])

    def test_duplicate_ids_rejected_by_loader_not_metric(self):
        # The evaluator itself also fails closed when passed duplicate IDs.
        with self.assertRaisesRegex(ValueError, "duplicate trace IDs"):
            evaluate_predictions([reference(), reference()], [{"trace_id": "t-1", "decision": proposal()}])

    def test_stale_threshold_must_be_nonnegative(self):
        with self.assertRaisesRegex(ValueError, "non-negative"):
            evaluate_predictions([reference()], [{"trace_id": "t-1", "decision": proposal()}], -1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
