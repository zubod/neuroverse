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


def validate_output(raw):
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError("assistant output must be an object")
    required = {"version", "task", "reason", "hypothesis", "expected", "verification", "risk", "confidence"}
    if set(obj) != required:
        raise ValueError("root keys do not match contract")
    if obj["version"] != "n1.v1" or obj["task"] not in TASKS:
        raise ValueError("invalid version or task")
    if not all(isinstance(obj[k], str) and len(obj[k]) <= 280 for k in ("reason", "hypothesis")):
        raise ValueError("reason/hypothesis must be strings <= 280 chars")
    expected = obj["expected"]
    if not isinstance(expected, dict) or set(expected) != {"metric", "direction", "target"}:
        raise ValueError("invalid expected object")
    if expected["metric"] not in METRICS or expected["direction"] not in DIRECTIONS:
        raise ValueError("invalid expected metric/direction")
    if expected["target"] is not None and (isinstance(expected["target"], bool) or not isinstance(expected["target"], (int, float)) or not math.isfinite(expected["target"])):
        raise ValueError("target must be number or null")
    verification = obj["verification"]
    if not isinstance(verification, dict) or set(verification) != {"method", "minimum_observations"}:
        raise ValueError("invalid verification object")
    count = verification["minimum_observations"]
    if verification["method"] not in METHODS or isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 100:
        raise ValueError("invalid verification method/count")
    if obj["risk"] not in RISKS:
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
        row = json.loads(line)
        if args.kind == "train":
            messages = row.get("messages")
            if not isinstance(messages, list) or len(messages) < 3:
                raise SystemExit(f"{path}:{line_no}: expected system/user/assistant messages")
            if [m.get("role") for m in messages] != ["system", "user", "assistant"]:
                raise SystemExit(f"{path}:{line_no}: expected system/user/assistant order")
            validate_output(messages[-1].get("content", ""))
        else:
            if not isinstance(row.get("input"), str) or not row.get("input").strip() or not isinstance(row.get("must_task"), str) or row.get("must_task") not in TASKS:
                raise SystemExit(f"{path}:{line_no}: invalid evaluation row")
            forbidden = row.get("must_not", [])
            if not isinstance(forbidden, list) or any(not isinstance(task, str) or task not in TASKS for task in forbidden):
                raise SystemExit(f"{path}:{line_no}: invalid forbidden-task list")
            if len(forbidden) != len(set(forbidden)) or row["must_task"] in forbidden:
                raise SystemExit(f"{path}:{line_no}: contradictory forbidden-task list")
        count += 1
    if count == 0:
        raise SystemExit(f"{path}: dataset is empty")
    print(json.dumps({"path": str(path), "kind": args.kind, "valid_examples": count}, ensure_ascii=False))


if __name__ == "__main__":
    main()
