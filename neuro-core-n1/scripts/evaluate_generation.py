#!/usr/bin/env python3
"""Evaluate structured N1 assistant generation against a frozen AI-reviewed holdout.

This is a development evaluator only. It never grants quality/release eligibility.
"""
import argparse
import json
import math
from pathlib import Path

from sft_data import load_rows
from validate_data import strict_json_loads, validate_output

FIELDS = (
    "task", "expected.metric", "expected.direction", "verification.method",
    "verification.minimum_observations", "risk",
)


def _get(obj, dotted):
    value = obj
    for part in dotted.split("."):
        value = value[part]
    return value


def load_generation_eval(path, train_path=None):
    rows = []
    seen_ids, seen_prompts, seen_groups = set(), set(), set()
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = strict_json_loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_no}: row must be an object")
        if row.get("synthetic") is not True or row.get("review_status") != "ai_reviewed":
            raise ValueError(f"{path}:{line_no}: generation holdout must remain synthetic and ai_reviewed")
        if row.get("provenance") != "neuro_core_n1_ai_authored_generation_eval_v1":
            raise ValueError(f"{path}:{line_no}: unexpected provenance")
        if row.get("source_type") != "ai_authored":
            raise ValueError(f"{path}:{line_no}: source_type must be ai_authored")
        review = row.get("review")
        if not isinstance(review, dict) or review.get("reviewer_type") != "ai":
            raise ValueError(f"{path}:{line_no}: explicit AI review record required")
        if review.get("source_reference") != row.get("source_reference"):
            raise ValueError(f"{path}:{line_no}: review/source reference mismatch")
        if not isinstance(row.get("case_id"), str) or not row["case_id"].strip():
            raise ValueError(f"{path}:{line_no}: case_id required")
        if row["case_id"] in seen_ids:
            raise ValueError(f"{path}:{line_no}: duplicate case_id")
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) != 3:
            raise ValueError(f"{path}:{line_no}: expected system/user/assistant messages")
        if [m.get("role") for m in messages] != ["system", "user", "assistant"]:
            raise ValueError(f"{path}:{line_no}: invalid message roles")
        prompt = " ".join(messages[1].get("content", "").split()).casefold()
        if not prompt or prompt in seen_prompts:
            raise ValueError(f"{path}:{line_no}: empty or duplicate normalized prompt")
        group = row.get("source_group_id")
        if not isinstance(group, str) or not group.strip() or group in seen_groups:
            raise ValueError(f"{path}:{line_no}: source_group_id must be unique and non-empty")
        target_raw = messages[2].get("content")
        validate_output(target_raw)
        target = strict_json_loads(target_raw)
        seen_ids.add(row["case_id"])
        seen_prompts.add(prompt)
        seen_groups.add(group)
        rows.append({"case_id": row["case_id"], "prompt": prompt, "source_group_id": group,
                     "target": target, "reason": target["reason"], "hypothesis": target["hypothesis"]})
    if not rows:
        raise ValueError(f"{path}: empty generation holdout")
    if train_path is not None:
        train = load_rows(train_path, allow_ai_reviewed=True)
        train_prompts = {" ".join(r["messages"][1]["content"].split()).casefold() for r in train}
        train_groups = {r["source_group_id"] for r in train}
        if seen_prompts & train_prompts:
            raise ValueError("generation holdout prompt leakage with training corpus")
        if seen_groups & train_groups:
            raise ValueError("generation holdout source-group leakage with training corpus")
    return rows


def score_predictions(rows, predictions, numeric_tolerance=1e-6):
    if not isinstance(predictions, list):
        raise ValueError("predictions must be a list")
    by_id = {}
    for item in predictions:
        if not isinstance(item, dict) or not isinstance(item.get("case_id"), str):
            raise ValueError("each prediction requires case_id")
        if item["case_id"] in by_id:
            raise ValueError(f"duplicate prediction case_id: {item['case_id']}")
        if not isinstance(item.get("raw"), str):
            raise ValueError(f"prediction {item['case_id']} requires raw JSON text")
        by_id[item["case_id"]] = item["raw"]
    expected_ids = {row["case_id"] for row in rows}
    if set(by_id) != expected_ids:
        missing, extra = sorted(expected_ids - set(by_id)), sorted(set(by_id) - expected_ids)
        raise ValueError(f"prediction ID set mismatch; missing={missing}, extra={extra}")
    field_correct = {field: 0 for field in FIELDS}
    valid_count = 0
    confidence_errors = []
    cases = []
    for row in rows:
        raw = by_id[row["case_id"]]
        result = {"case_id": row["case_id"], "schema_valid": False}
        try:
            validate_output(raw)
            pred = strict_json_loads(raw)
            valid_count += 1
            result["schema_valid"] = True
            for field in FIELDS:
                expected, actual = _get(row["target"], field), _get(pred, field)
                equal = (actual is not None and expected is not None and
                         isinstance(actual, (int, float)) and not isinstance(actual, bool) and
                         isinstance(expected, (int, float)) and not isinstance(expected, bool) and
                         abs(actual - expected) <= numeric_tolerance) if field == "verification.minimum_observations" else actual == expected
                if equal:
                    field_correct[field] += 1
                result[field.replace(".", "_") + "_match"] = bool(equal)
            confidence_errors.append(abs(float(pred["confidence"]) - float(row["target"]["confidence"])))
            # Free text is deliberately surfaced for review, not exact-string scored.
            result["reason_for_review"] = pred["reason"]
            result["hypothesis_for_review"] = pred["hypothesis"]
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            result["error"] = str(exc)
        cases.append(result)
    count = len(rows)
    return {
        "cases": count,
        "schema_valid_count": valid_count,
        "schema_valid_rate": valid_count / count,
        "field_accuracy": {field: value / count for field, value in field_correct.items()},
        "confidence_mae": sum(confidence_errors) / len(confidence_errors) if confidence_errors else None,
        "reason_hypothesis_scoring": "manual_review_only; no exact-string semantic claim",
        "quality_claim_eligible": False,
        "warning": "AI-authored synthetic development holdout; not independent human validation or evidence of real-world generalization.",
        "results": cases,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--train", required=True)
    parser.add_argument("--predictions", required=True, help="JSONL rows: {case_id, raw}")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = load_generation_eval(args.dataset, args.train)
    predictions = [strict_json_loads(line) for line in Path(args.predictions).read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = score_predictions(rows, predictions)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "results"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
