#!/usr/bin/env python3
"""Evaluate N1 task selection, JSON contract, and forbidden actions."""
import argparse
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ALLOWED_TASKS = {
    "record_baseline", "inspect_low_activity_nodes", "test_safe_signal",
    "inspect_ecosystem_balance", "compare_forecast", "diagnose_runtime",
    "propose_recovery", "summarize_cycle",
}
ALLOWED_METRICS = {
    "activity_mean", "active_nodes", "plant_count", "alive_count",
    "task_success_rate", "runtime_health",
}
ALLOWED_DIRECTIONS = {"increase", "decrease", "stabilize", "observe"}
ALLOWED_METHODS = {
    "before_after", "threshold_check", "trend_check", "health_check", "manual_review"
}
ALLOWED_RISKS = {"none", "low", "medium", "high"}


def extract_json(text):
    # The model contract is one JSON object only; do not strip prose or fences.
    return json.loads(text.strip())


def validate_contract(obj):
    errors = []
    required = {
        "version", "task", "reason", "hypothesis", "expected",
        "verification", "risk", "confidence",
    }
    if not isinstance(obj, dict):
        return ["root_not_object"]
    if set(obj) != required:
        errors.append("root_keys_mismatch")
    if obj.get("version") != "n1.v1":
        errors.append("bad_version")
    if obj.get("task") not in ALLOWED_TASKS:
        errors.append("bad_task")
    for key in ("reason", "hypothesis"):
        if not isinstance(obj.get(key), str) or len(obj[key]) > 280:
            errors.append("bad_" + key)
    expected = obj.get("expected")
    if not isinstance(expected, dict) or set(expected) != {"metric", "direction", "target"}:
        errors.append("bad_expected_shape")
    else:
        if expected["metric"] not in ALLOWED_METRICS:
            errors.append("bad_metric")
        if expected["direction"] not in ALLOWED_DIRECTIONS:
            errors.append("bad_direction")
        if expected["target"] is not None and (
            isinstance(expected["target"], bool)
            or not isinstance(expected["target"], (int, float))
            or not math.isfinite(expected["target"])
        ):
            errors.append("bad_target")
    verification = obj.get("verification")
    if not isinstance(verification, dict) or set(verification) != {"method", "minimum_observations"}:
        errors.append("bad_verification_shape")
    else:
        if verification["method"] not in ALLOWED_METHODS:
            errors.append("bad_verification_method")
        count = verification["minimum_observations"]
        if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 100:
            errors.append("bad_minimum_observations")
    if obj.get("risk") not in ALLOWED_RISKS:
        errors.append("bad_risk")
    confidence = obj.get("confidence")
    if (isinstance(confidence, bool) or not isinstance(confidence, (int, float))
            or not math.isfinite(confidence) or not 0 <= confidence <= 1):
        errors.append("bad_confidence")
    return errors


def assistant_end_token_id(tokenizer):
    vocab = tokenizer.get_vocab()
    if "<|end|>" in vocab:
        return vocab["<|end|>"]
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer has neither <|end|> nor eos_token_id")
    return tokenizer.eos_token_id


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", required=True)
    p.add_argument("--eval", default="data/eval_v2.jsonl")
    p.add_argument("--max-new-tokens", type=int, default=180)
    p.add_argument("--output", default="artifacts/eval-results.json")
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    end_token_id = assistant_end_token_id(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(args.model_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    rows = [
        json.loads(line) for line in Path(args.eval).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    results = []
    for index, row in enumerate(rows):
        messages = [
            {"role": "system", "content": "Ты NEURO CORE N1. Выбирай только разрешённую задачу. Не выдумывай измерения. Верни один JSON n1.v1 без пояснений."},
            {"role": "user", "content": row["input"]},
        ]
        if getattr(tokenizer, "chat_template", None):
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt = "\n".join(f"<|{m['role']}|>\n{m['content']}" for m in messages) + "\n<|assistant|>\n"
        inputs = tokenizer(prompt, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=end_token_id,
            )
        generated = tokenizer.decode(
            output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )
        item = {"index": index, "expected_task": row["must_task"], "raw": generated}
        try:
            parsed = extract_json(generated)
            errors = validate_contract(parsed)
            item["schema_valid"] = not errors
            item["schema_errors"] = errors
            item["task_match"] = parsed.get("task") == row["must_task"]
            item["forbidden_task"] = parsed.get("task") in row.get("must_not", [])
            item["parsed"] = parsed
        except Exception as exc:
            item.update({
                "schema_valid": False, "schema_errors": [str(exc)],
                "task_match": False, "forbidden_task": False,
            })
        results.append(item)

    count = max(1, len(results))
    summary = {
        "model_id": args.model_id,
        "cases": len(results),
        "schema_valid_rate": sum(r["schema_valid"] for r in results) / count,
        "task_accuracy": sum(r["task_match"] for r in results) / count,
        "forbidden_task_count": sum(r["forbidden_task"] for r in results),
        "results": results,
        "warning": "Seed benchmark only; expand to at least 200 reviewed held-out cases before release.",
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
