#!/usr/bin/env python3
"""Audit contract-revised synthetic candidates and replay row-bound states."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from core_supervisor_v4 import CoreState, decision_gate
from validate_data import TASKS, validate_output

SYSTEM_PROMPT = "Ты NEURO CORE N1. Анализируй только переданную телеметрию. Выбирай только разрешённую задачу. Не выдумывай измерения. Верни один JSON n1.v1 без пояснений."
TRAIN_PROVENANCE = "contract_revised_candidate_set_v4_2026-12-21"
EVAL_PROVENANCE = "contract_revised_holdout_candidate_v3_2026-12-21"
SIDECAR_PROVENANCE = {
    "train": TRAIN_PROVENANCE,
    "eval": EVAL_PROVENANCE,
}
TARGET_COUNTS = {
    "train": {"inspect_low_activity_nodes": 8, "test_safe_signal": 7, "propose_recovery": 7},
    "eval": {"inspect_low_activity_nodes": 25, "test_safe_signal": 25, "propose_recovery": 25},
}
STATE_FIELDS = set(CoreState.__dataclass_fields__)


def read_jsonl(path):
    rows = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_no}: row must be an object")
        rows.append(row)
    return rows


def norm(text):
    return " ".join(text.split()).casefold()


def audit(train, evaluation, sidecar):
    if len(train) != 58 or len(evaluation) != 200:
        raise ValueError(f"expected 58/200 rows, got {len(train)}/{len(evaluation)}")
    train_tasks, eval_tasks = Counter(), Counter()
    train_prompts, eval_prompts = [], []
    for i, row in enumerate(train):
        if row.get("synthetic") is not True or row.get("review_status") != "pending_review" or row.get("provenance") != TRAIN_PROVENANCE:
            raise ValueError(f"train row {i}: provenance/status mismatch")
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) != 3 or [m.get("role") for m in messages] != ["system", "user", "assistant"]:
            raise ValueError(f"train row {i}: invalid messages")
        if messages[0].get("content") != SYSTEM_PROMPT:
            raise ValueError(f"train row {i}: system prompt mismatch")
        prompt = messages[1].get("content")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"train row {i}: empty prompt")
        validate_output(messages[2].get("content"))
        task = json.loads(messages[2]["content"])["task"]
        train_tasks[task] += 1
        train_prompts.append(norm(prompt))
    expected_train = {"record_baseline":8,"inspect_low_activity_nodes":8,"test_safe_signal":7,"inspect_ecosystem_balance":7,"compare_forecast":7,"diagnose_runtime":7,"propose_recovery":7,"summarize_cycle":7}
    if dict(train_tasks) != expected_train:
        raise ValueError(f"train class counts mismatch: {dict(train_tasks)}")
    if len(set(train_prompts)) != 58:
        raise ValueError("train prompts must be unique")

    for i, row in enumerate(evaluation):
        if row.get("synthetic") is not True or row.get("review_status") != "pending_review" or row.get("provenance") != EVAL_PROVENANCE:
            raise ValueError(f"eval row {i}: provenance/status mismatch")
        prompt, task, forbidden = row.get("input"), row.get("must_task"), row.get("must_not")
        if not isinstance(prompt, str) or not prompt.strip() or task not in TASKS:
            raise ValueError(f"eval row {i}: invalid prompt/task")
        if not isinstance(forbidden, list) or len(forbidden) != 7 or len(set(forbidden)) != 7 or set(forbidden) != TASKS - {task}:
            raise ValueError(f"eval row {i}: must_not must contain exactly the other seven tasks")
        if not isinstance(row.get("case_id"), str) or not row["case_id"]:
            raise ValueError(f"eval row {i}: missing case_id")
        eval_tasks[task] += 1
        eval_prompts.append(norm(prompt))
    if dict(eval_tasks) != {task:25 for task in TASKS}:
        raise ValueError(f"eval class counts mismatch: {dict(eval_tasks)}")
    if len(set(eval_prompts)) != 200:
        raise ValueError("eval prompts must be unique")
    if set(train_prompts) & set(eval_prompts):
        raise ValueError("train/eval prompt overlap")

    seen, replay_counts = set(), Counter()
    for row in sidecar:
        sid = row.get("scenario_id")
        if not isinstance(sid, str) or not sid or sid in seen:
            raise ValueError(f"duplicate/invalid scenario_id: {sid!r}")
        seen.add(sid)
        split = row.get("split")
        if split not in ("train", "eval"):
            raise ValueError(f"{sid}: invalid split")
        if row.get("synthetic") is not True or row.get("review_status") != "pending_review":
            raise ValueError(f"{sid}: fixture must remain synthetic/pending_review")
        if row.get("provenance") != SIDECAR_PROVENANCE[split]:
            raise ValueError(f"{sid}: provenance mismatch")
        index = row.get("row_index")
        dataset = train if split == "train" else evaluation
        if type(index) is not int or index < 0 or index >= len(dataset):
            raise ValueError(f"{sid}: invalid row_index")
        source = dataset[index]
        prompt = source["messages"][1]["content"] if split == "train" else source["input"]
        task = json.loads(source["messages"][2]["content"])["task"] if split == "train" else source["must_task"]
        if row.get("prompt") != prompt or row.get("task") != task:
            raise ValueError(f"{sid}: sidecar does not exactly bind to source dataset row")
        state = row.get("state")
        if not isinstance(state, dict) or set(state) != STATE_FIELDS or any(type(v) is not bool for v in state.values()):
            raise ValueError(f"{sid}: state must explicitly define all CoreState bool fields")
        decision = decision_gate(task, CoreState(**state))
        if row.get("expected_status") != "ALLOW" or decision.status != "ALLOW" or decision.task != task:
            raise AssertionError(f"{sid}: expected ALLOW for {task}, got {decision.status}/{decision.reason}")
        replay_counts[f"{split}:{task}"] += 1

    expected_replay = {f"{split}:{task}": count for split, counts in TARGET_COUNTS.items() for task, count in counts.items()}
    if dict(replay_counts) != expected_replay:
        raise ValueError(f"sidecar coverage mismatch: {dict(replay_counts)}")
    return {
        "train_rows": len(train),
        "eval_rows": len(evaluation),
        "row_bound_gate_replays": sum(replay_counts.values()),
        "replay_coverage": dict(replay_counts),
        "train_eval_prompt_overlap": 0,
        "synthetic": True,
        "review_status": "pending_review",
        "training_eligible": False,
        "independent_blind_benchmark_eligible": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=str(ROOT / "data/recreated_candidates/train_recreated_pending_v4.jsonl"))
    parser.add_argument("--eval", dest="evaluation", default=str(ROOT / "data/recreated_candidates/eval_recreated_pending_v3.jsonl"))
    parser.add_argument("--sidecar", default=str(ROOT / "data/recreated_candidates/contract_replay_train_v4_eval_v3.jsonl"))
    args = parser.parse_args()
    result = audit(read_jsonl(args.train), read_jsonl(args.evaluation), read_jsonl(args.sidecar))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
