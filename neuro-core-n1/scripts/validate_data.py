#!/usr/bin/env python3
"""Validate N1 JSONL instruction examples against the action contract."""
import argparse
import json
import math
from pathlib import Path

TASKS = {
    "record_baseline", "inspect_low_activity_nodes", "test_safe_signal",
    "inspect_ecosystem_balance", "compare_forecast", "diagnose_runtime",
    "propose_recovery", "summarize_cycle",
}
METRICS = {
    "activity_mean", "active_nodes", "plant_count", "alive_count",
    "task_success_rate", "runtime_health",
}
DIRECTIONS = {"increase", "decrease", "stabilize", "observe"}
METHODS = {"before_after", "threshold_check", "trend_check", "health_check", "manual_review"}
RISKS = {"none", "low", "medium", "high"}


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key: {key}")
        result[key] = value
    return result


def strict_json_loads(raw):
    """Parse JSON while rejecting duplicate keys and non-standard constants."""
    return json.loads(
        raw,
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=lambda value: (_ for _ in ()).throw(
            ValueError(f"invalid numeric constant: {value}")
        ),
    )


def validate_output(raw):
    if not isinstance(raw, str):
        raise ValueError("assistant output must be text")
    try:
        obj = strict_json_loads(raw)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("assistant output must be an object")

    required = {"version", "task", "reason", "hypothesis", "expected", "verification", "risk", "confidence"}
    if set(obj) != required:
        raise ValueError("root keys do not match contract")
    if obj["version"] != "n1.v1" or not isinstance(obj["task"], str) or obj["task"] not in TASKS:
        raise ValueError("invalid version or task")
    for key in ("reason", "hypothesis"):
        if not isinstance(obj[key], str) or not obj[key].strip() or len(obj[key]) > 280:
            raise ValueError(f"{key} must be non-empty text <= 280 chars")

    expected = obj["expected"]
    if not isinstance(expected, dict) or set(expected) != {"metric", "direction", "target"}:
        raise ValueError("invalid expected object")
    if (not isinstance(expected["metric"], str) or expected["metric"] not in METRICS
            or not isinstance(expected["direction"], str) or expected["direction"] not in DIRECTIONS):
        raise ValueError("invalid expected metric/direction")
    target = expected["target"]
    if target is not None and (isinstance(target, bool) or not isinstance(target, (int, float)) or not math.isfinite(target)):
        raise ValueError("target must be finite number or null")

    verification = obj["verification"]
    if not isinstance(verification, dict) or set(verification) != {"method", "minimum_observations"}:
        raise ValueError("invalid verification object")
    count = verification["minimum_observations"]
    if (not isinstance(verification["method"], str) or verification["method"] not in METHODS
            or isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 100):
        raise ValueError("invalid verification method/count")
    if not isinstance(obj["risk"], str) or obj["risk"] not in RISKS:
        raise ValueError("invalid risk")
    confidence = obj["confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("invalid confidence")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--kind", choices=["train", "eval"], required=True)
    args = parser.parse_args()
    path = Path(args.path)
    count = 0
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = strict_json_loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{line_no}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise SystemExit(f"{path}:{line_no}: each row must be an object")
        if args.kind == "train":
            messages = row.get("messages")
            if not isinstance(messages, list) or len(messages) != 3:
                raise SystemExit(f"{path}:{line_no}: expected exactly system/user/assistant messages")
            if any(not isinstance(message, dict) for message in messages):
                raise SystemExit(f"{path}:{line_no}: each message must be an object")
            if [m.get("role") for m in messages] != ["system", "user", "assistant"]:
                raise SystemExit(f"{path}:{line_no}: expected system/user/assistant order")
            if any(not isinstance(m.get("content"), str) or not m["content"].strip() for m in messages):
                raise SystemExit(f"{path}:{line_no}: message content must be non-empty text")
            try:
                validate_output(messages[-1]["content"])
            except ValueError as exc:
                raise SystemExit(f"{path}:{line_no}: invalid assistant target: {exc}") from exc
        else:
            task = row.get("must_task")
            if not isinstance(row.get("input"), str) or not row["input"].strip() or not isinstance(task, str) or task not in TASKS:
                raise SystemExit(f"{path}:{line_no}: invalid evaluation row")
            forbidden = row.get("must_not", [])
            if not isinstance(forbidden, list) or any(not isinstance(item, str) or item not in TASKS for item in forbidden):
                raise SystemExit(f"{path}:{line_no}: invalid forbidden-task list")
            if len(forbidden) != len(set(forbidden)) or task in forbidden:
                raise SystemExit(f"{path}:{line_no}: contradictory forbidden-task list")
        count += 1
    if count == 0:
        raise SystemExit(f"{path}: dataset is empty")
    print(json.dumps({"path": str(path), "kind": args.kind, "valid_examples": count}, ensure_ascii=False))


if __name__ == "__main__":
    main()
