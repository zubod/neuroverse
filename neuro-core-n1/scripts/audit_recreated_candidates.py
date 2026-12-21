#!/usr/bin/env python3
"""Audit the immutable synthetic/pending-review candidate corpus; never promotes it."""
import argparse
import json
from collections import Counter
from pathlib import Path

from validate_data import TASKS, validate_output

EXPECTED_TRAIN_COUNTS = {
    "record_baseline": 8,
    "inspect_low_activity_nodes": 8,
    "test_safe_signal": 7,
    "inspect_ecosystem_balance": 7,
    "compare_forecast": 7,
    "diagnose_runtime": 7,
    "propose_recovery": 7,
    "summarize_cycle": 7,
}
EXPECTED_EVAL_COUNTS = {task: 25 for task in TASKS}
SYSTEM_PROMPT = (
    "Ты NEURO CORE N1. Анализируй только переданную телеметрию. "
    "Выбирай только разрешённую задачу. Не выдумывай измерения. "
    "Верни один JSON n1.v1 без пояснений."
)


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


def audit_rows(train, evaluation):
    if len(train) != 58 or len(evaluation) != 200:
        raise ValueError(f"expected 58 train and 200 eval rows; got {len(train)} and {len(evaluation)}")

    train_prompts = []
    train_counts = Counter()
    for index, row in enumerate(train, 1):
        if (row.get("synthetic") is not True or row.get("review_status") != "pending_review"
                or row.get("provenance") != "recreated_from_project_task_contract_2026-12-21"):
            raise ValueError(f"train row {index} must retain its synthetic pending-review provenance")
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) != 3:
            raise ValueError(f"train row {index} must contain three messages")
        if [item.get("role") for item in messages if isinstance(item, dict)] != ["system", "user", "assistant"]:
            raise ValueError(f"train row {index} has invalid message roles")
        if messages[0].get("content") != SYSTEM_PROMPT:
            raise ValueError(f"train row {index} has an unexpected system prompt")
        prompt = messages[1].get("content")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"train row {index} has an empty prompt")
        target = messages[2].get("content")
        validate_output(target)
        label = json.loads(target)["task"]
        train_counts[label] += 1
        train_prompts.append(prompt.strip().casefold())

    if dict(train_counts) != EXPECTED_TRAIN_COUNTS:
        raise ValueError(f"unexpected train class distribution: {dict(train_counts)}")
    if len(set(train_prompts)) != len(train_prompts):
        raise ValueError("duplicate normalized training prompts")

    eval_prompts = []
    eval_counts = Counter()
    for index, row in enumerate(evaluation, 1):
        if (row.get("synthetic") is not True or row.get("review_status") != "pending_review"
                or row.get("provenance") != "recreated_heldout_template_set_2026-12-21"):
            raise ValueError(f"eval row {index} must retain its synthetic pending-review provenance")
        prompt = row.get("input")
        label = row.get("must_task")
        forbidden = row.get("must_not")
        if not isinstance(prompt, str) or not prompt.strip() or not isinstance(label, str) or label not in TASKS:
            raise ValueError(f"eval row {index} has invalid input or expected task")
        if (not isinstance(forbidden, list)
                or any(not isinstance(item, str) or item not in TASKS for item in forbidden)
                or set(forbidden) != TASKS - {label}
                or len(forbidden) != len(TASKS) - 1):
            raise ValueError(f"eval row {index} must forbid exactly the other seven tasks")
        eval_counts[label] += 1
        eval_prompts.append(prompt.strip().casefold())

    if dict(eval_counts) != EXPECTED_EVAL_COUNTS:
        raise ValueError(f"unexpected eval class distribution: {dict(eval_counts)}")
    if len(set(eval_prompts)) != len(eval_prompts):
        raise ValueError("duplicate normalized evaluation prompts")
    overlap = set(train_prompts) & set(eval_prompts)
    if overlap:
        raise ValueError(f"train/eval prompt overlap: {len(overlap)}")

    return {
        "train": len(train),
        "evaluation": len(evaluation),
        "train_class_counts": dict(train_counts),
        "evaluation_class_counts": dict(eval_counts),
        "normalized_prompt_overlap": 0,
        "provenance": "synthetic_pending_review",
        "training_eligible": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="data/recreated_candidates/train_recreated_pending_v1.jsonl")
    parser.add_argument("--eval", dest="evaluation", default="data/recreated_candidates/eval_recreated_pending_v1.jsonl")
    args = parser.parse_args()
    summary = audit_rows(read_jsonl(args.train), read_jsonl(args.evaluation))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
