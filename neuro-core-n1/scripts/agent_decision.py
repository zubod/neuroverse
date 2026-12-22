"""Strict, dependency-light contract for future autonomous NEURO CORE decisions.

This validates a model proposal envelope only. It never authorizes or executes actions.
"""
import json
import math
import re

from validate_data import strict_json_loads

VERSION = "core.agent.v1"
GOAL_ORIGINS = {"self_generated", "assigned", "maintenance"}
DECISION_MODES = {"act", "observe", "wait", "stop"}
ACTION_TYPE_RE = re.compile(r"^[a-z][a-z0-9_.-]{0,63}$")


def _text(value, field, maximum=500):
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise ValueError(f"{field} must be non-empty text <= {maximum} characters")


def _string_list(value, field, maximum_items, maximum_text=120):
    if not isinstance(value, list) or len(value) > maximum_items:
        raise ValueError(f"{field} must be a list with at most {maximum_items} items")
    if any(not isinstance(item, str) or not item.strip() or len(item) > maximum_text for item in value):
        raise ValueError(f"{field} items must be non-empty text <= {maximum_text} characters")
    if len(value) != len(set(value)):
        raise ValueError(f"{field} must not contain duplicates")


def _unit_interval(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number in [0, 1]")
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{field} must be a finite number in [0, 1]")


def validate_agent_decision(raw):
    """Parse and validate one core.agent.v1 decision proposal; return its object."""
    if not isinstance(raw, str):
        raise ValueError("agent decision must be JSON text")
    try:
        obj = strict_json_loads(raw)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"invalid agent decision JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("agent decision root must be an object")

    required = {"version", "state_snapshot_id", "action_catalog_version", "goal", "plan", "decision", "memory"}
    if set(obj) != required:
        raise ValueError("agent decision root keys do not match core.agent.v1")
    if obj["version"] != VERSION:
        raise ValueError("unsupported agent decision version")
    _text(obj["state_snapshot_id"], "state_snapshot_id", 160)
    _text(obj["action_catalog_version"], "action_catalog_version", 80)

    goal = obj["goal"]
    if not isinstance(goal, dict) or set(goal) != {"origin", "description", "priority", "success_criteria"}:
        raise ValueError("invalid goal object")
    if not isinstance(goal["origin"], str) or goal["origin"] not in GOAL_ORIGINS:
        raise ValueError("invalid goal origin")
    _text(goal["description"], "goal.description", 500)
    _unit_interval(goal["priority"], "goal.priority")
    criteria = goal["success_criteria"]
    if not isinstance(criteria, list) or not 1 <= len(criteria) <= 5:
        raise ValueError("goal.success_criteria must contain 1 to 5 items")
    for index, criterion in enumerate(criteria):
        _text(criterion, f"goal.success_criteria[{index}]", 240)

    plan = obj["plan"]
    if not isinstance(plan, dict) or set(plan) != {"steps", "selected_step_id"}:
        raise ValueError("invalid plan object")
    steps = plan["steps"]
    if not isinstance(steps, list) or not 1 <= len(steps) <= 8:
        raise ValueError("plan.steps must contain 1 to 8 steps")
    seen = set()
    for index, step in enumerate(steps):
        if not isinstance(step, dict) or set(step) != {"step_id", "description", "depends_on"}:
            raise ValueError(f"invalid plan step at index {index}")
        _text(step["step_id"], f"plan.steps[{index}].step_id", 64)
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", step["step_id"]):
            raise ValueError(f"invalid step_id at index {index}")
        if step["step_id"] in seen:
            raise ValueError("plan step IDs must be unique")
        _text(step["description"], f"plan.steps[{index}].description", 300)
        _string_list(step["depends_on"], f"plan.steps[{index}].depends_on", 8, 64)
        if any(dependency not in seen for dependency in step["depends_on"]):
            raise ValueError("plan dependencies must reference earlier steps only")
        seen.add(step["step_id"])
    selected = plan["selected_step_id"]
    if selected is not None and (not isinstance(selected, str) or selected not in seen):
        raise ValueError("selected_step_id must reference a plan step or be null")

    decision = obj["decision"]
    if not isinstance(decision, dict) or set(decision) != {
        "mode", "action_proposal", "expected_outcome", "verification", "confidence"
    }:
        raise ValueError("invalid decision object")
    mode = decision["mode"]
    if not isinstance(mode, str) or mode not in DECISION_MODES:
        raise ValueError("invalid decision mode")
    action = decision["action_proposal"]
    if mode == "act":
        if selected is None:
            raise ValueError("act mode requires a selected plan step")
        if not isinstance(action, dict) or set(action) != {"action_type", "arguments"}:
            raise ValueError("act mode requires a structured action_proposal")
        if not isinstance(action["action_type"], str) or not ACTION_TYPE_RE.fullmatch(action["action_type"]):
            raise ValueError("invalid action_proposal.action_type")
        if not isinstance(action["arguments"], dict):
            raise ValueError("action_proposal.arguments must be an object")
        if len(action["arguments"]) > 32:
            raise ValueError("action_proposal.arguments has too many fields")
    elif action is not None:
        raise ValueError("observe/wait/stop modes must not include an action proposal")
    if mode == "stop" and selected is not None:
        raise ValueError("stop mode must not select a plan step")
    _text(decision["expected_outcome"], "decision.expected_outcome", 400)
    verification = decision["verification"]
    if not isinstance(verification, dict) or set(verification) != {"method", "success_condition"}:
        raise ValueError("invalid decision.verification")
    _text(verification["method"], "decision.verification.method", 80)
    _text(verification["success_condition"], "decision.verification.success_condition", 300)
    _unit_interval(decision["confidence"], "decision.confidence")

    memory = obj["memory"]
    if not isinstance(memory, dict) or set(memory) != {"read_keys", "write_proposals"}:
        raise ValueError("invalid memory object")
    _string_list(memory["read_keys"], "memory.read_keys", 10, 120)
    writes = memory["write_proposals"]
    if not isinstance(writes, list) or len(writes) > 5:
        raise ValueError("memory.write_proposals must contain at most 5 items")
    for index, proposal in enumerate(writes):
        if not isinstance(proposal, dict) or set(proposal) != {"key", "value_summary", "source_snapshot_id"}:
            raise ValueError(f"invalid memory write proposal at index {index}")
        _text(proposal["key"], f"memory.write_proposals[{index}].key", 120)
        _text(proposal["value_summary"], f"memory.write_proposals[{index}].value_summary", 400)
        _text(proposal["source_snapshot_id"], f"memory.write_proposals[{index}].source_snapshot_id", 160)

    return obj
