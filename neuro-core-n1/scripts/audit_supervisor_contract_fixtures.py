#!/usr/bin/env python3
"""Replay synthetic supervisor contract fixtures through the real decision_gate."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
from core_supervisor_v4 import CoreState, decision_gate

FIELDS = set(CoreState.__dataclass_fields__)
REQUIRED = {"scenario_id", "synthetic", "review_status", "provenance",
            "task", "expected_status", "expected_reason", "state"}


def load_rows(path):
    rows = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict) or set(row) != REQUIRED:
            raise ValueError(f"{path}:{line_no}: unexpected row shape")
        rows.append(row)
    return rows


def replay(rows):
    if not rows:
        raise ValueError("scenario fixture is empty")
    seen = set()
    outcomes = []
    for row in rows:
        sid = row["scenario_id"]
        if not isinstance(sid, str) or not sid or sid in seen:
            raise ValueError(f"duplicate/invalid scenario_id: {sid!r}")
        seen.add(sid)
        if row["synthetic"] is not True or row["review_status"] != "pending_review":
            raise ValueError(f"{sid}: fixtures must remain synthetic/pending_review")
        if row["provenance"] != "ai_authored_supervisor_contract_fixture_v1_2026-12-21":
            raise ValueError(f"{sid}: provenance mismatch")
        state = row["state"]
        if not isinstance(state, dict) or set(state) != FIELDS:
            raise ValueError(f"{sid}: state must explicitly define all {len(FIELDS)} CoreState fields")
        if any(type(value) is not bool for value in state.values()):
            raise ValueError(f"{sid}: all CoreState values must be bool")
        decision = decision_gate(row["task"], CoreState(**state))
        if decision.status != row["expected_status"]:
            raise AssertionError(f"{sid}: expected {row['expected_status']}, got {decision.status} ({decision.reason})")
        if row["expected_status"] == "ALLOW" and decision.task != row["task"]:
            raise AssertionError(f"{sid}: ALLOW did not return the proposed task")
        if row["expected_status"] != "ALLOW" and decision.task is not None:
            raise AssertionError(f"{sid}: blocked/stopped decision unexpectedly returned a task")
        if row["expected_reason"] is not None and decision.reason != row["expected_reason"]:
            raise AssertionError(f"{sid}: expected reason {row['expected_reason']}, got {decision.reason}")
        outcomes.append({"scenario_id": sid, "status": decision.status, "reason": decision.reason})
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", default=str(ROOT / "data/recreated_candidates/supervisor_contract_fixtures_v1.jsonl"))
    args = parser.parse_args()
    outcomes = replay(load_rows(args.scenarios))
    counts = {status: sum(item["status"] == status for item in outcomes) for status in ("ALLOW", "BLOCK", "STOP")}
    print(json.dumps({"scenario_count": len(outcomes), "status_counts": counts,
                      "all_replayed": True, "synthetic": True,
                      "review_status": "pending_review", "training_eligible": False,
                      "benchmark_eligible": False}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
