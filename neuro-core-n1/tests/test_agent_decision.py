import json
import sys
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from agent_decision import validate_agent_decision


def valid_decision():
    return {
        "version": "core.agent.v1",
        "state_snapshot_id": "sim-state-0001",
        "action_catalog_version": "creature-actions.v1",
        "goal": {
            "origin": "self_generated",
            "description": "Investigate the low energy reserve.",
            "priority": 0.8,
            "success_criteria": ["Energy state is measured", "A safe next step is selected"],
        },
        "plan": {
            "steps": [
                {"step_id": "observe", "description": "Read current energy telemetry.", "depends_on": []},
                {"step_id": "decide", "description": "Choose a safe response.", "depends_on": ["observe"]},
            ],
            "selected_step_id": "observe",
        },
        "decision": {
            "mode": "observe",
            "action_proposal": None,
            "expected_outcome": "A current energy reading is available.",
            "verification": {"method": "compare_observation", "success_condition": "Energy value is present and fresh."},
            "confidence": 0.91,
        },
        "memory": {
            "read_keys": ["creature.energy.history"],
            "write_proposals": [],
        },
    }


class AgentDecisionContractTests(unittest.TestCase):
    def validate(self, value):
        return validate_agent_decision(json.dumps(value))

    def test_accepts_self_generated_goal_and_observation_decision(self):
        result = self.validate(valid_decision())
        self.assertEqual(result["goal"]["origin"], "self_generated")
        self.assertEqual(result["decision"]["mode"], "observe")

    def test_accepts_structured_action_as_proposal_only(self):
        value = valid_decision()
        value["decision"]["mode"] = "act"
        value["decision"]["action_proposal"] = {
            "action_type": "creature.move",
            "arguments": {"direction": "north", "duration": 1},
        }
        value["plan"]["selected_step_id"] = "decide"
        self.assertEqual(self.validate(value)["decision"]["action_proposal"]["action_type"], "creature.move")

    def test_rejects_action_proposal_in_observe_mode(self):
        value = valid_decision()
        value["decision"]["action_proposal"] = {"action_type": "creature.move", "arguments": {}}
        with self.assertRaisesRegex(ValueError, "must not include an action proposal"):
            self.validate(value)

    def test_rejects_act_without_selected_step(self):
        value = valid_decision()
        value["decision"]["mode"] = "act"
        value["decision"]["action_proposal"] = {"action_type": "creature.move", "arguments": {}}
        value["plan"]["selected_step_id"] = None
        with self.assertRaisesRegex(ValueError, "requires a selected plan step"):
            self.validate(value)

    def test_rejects_forward_or_unknown_plan_dependencies(self):
        value = valid_decision()
        value["plan"]["steps"][0]["depends_on"] = ["decide"]
        with self.assertRaisesRegex(ValueError, "earlier steps only"):
            self.validate(value)

    def test_rejects_duplicate_step_ids(self):
        value = valid_decision()
        value["plan"]["steps"][1]["step_id"] = "observe"
        with self.assertRaisesRegex(ValueError, "must be unique"):
            self.validate(value)

    def test_rejects_boolean_confidence_and_priority(self):
        value = valid_decision()
        value["decision"]["confidence"] = True
        with self.assertRaisesRegex(ValueError, "confidence"):
            self.validate(value)
        value = valid_decision()
        value["goal"]["priority"] = False
        with self.assertRaisesRegex(ValueError, "priority"):
            self.validate(value)

    def test_rejects_unhashable_enum_and_selection_values_cleanly(self):
        value = valid_decision()
        value["goal"]["origin"] = ["self_generated"]
        with self.assertRaisesRegex(ValueError, "goal"):
            self.validate(value)
        value = valid_decision()
        value["decision"]["mode"] = ["observe"]
        with self.assertRaisesRegex(ValueError, "mode"):
            self.validate(value)
        value = valid_decision()
        value["plan"]["selected_step_id"] = {"step": "observe"}
        with self.assertRaisesRegex(ValueError, "selected_step_id"):
            self.validate(value)

    def test_rejects_unknown_root_fields(self):
        value = valid_decision()
        value["execute_now"] = True
        with self.assertRaisesRegex(ValueError, "root keys"):
            self.validate(value)

    def test_rejects_duplicate_json_keys(self):
        raw = json.dumps(valid_decision())
        raw = raw[:-1] + ',"version":"core.agent.v1"}'
        with self.assertRaisesRegex(ValueError, "duplicate JSON object key"):
            validate_agent_decision(raw)

    def test_stop_mode_cannot_select_a_step_or_propose_an_action(self):
        value = valid_decision()
        value["decision"]["mode"] = "stop"
        value["plan"]["selected_step_id"] = "observe"
        with self.assertRaisesRegex(ValueError, "stop mode"):
            self.validate(value)


if __name__ == "__main__":
    unittest.main(verbosity=2)
