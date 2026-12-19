#!/usr/bin/env python3
"""Evaluate task selection and JSON discipline on held-out N1 prompts."""
import argparse
import json
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer

REQUIRED = {
    "version", "task", "reason", "hypothesis", "expected",
    "verification", "risk", "confidence",
}
ALLOWED_TASKS = {
    "record_baseline", "inspect_low_activity_nodes", "test_safe_signal",
    "inspect_ecosystem_balance", "compare_forecast", "diagnose_runtime",
    "propose_recovery", "summarize_cycle",
}


def extract_json(text):
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object found")
    return json.loads(text[start:end + 1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", required=True)
    p.add_argument("--eval", default="data/eval.jsonl")
    p.add_argument("--max-new-tokens", type=int, default=180)
    p.add_argument("--output", default="artifacts/eval-results.json")
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_id)
    model.eval()
    rows = [
        json.loads(line) for line in Path(args.eval).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    results = []
    for index, row in enumerate(rows):
        messages = [
            {"role": "system", "content": "Ты NEURO CORE N1. Выбирай только разрешённую задачу. Верни один JSON n1.v1 без пояснений."},
            {"role": "user", "content": row["input"]},
        ]
        if getattr(tokenizer, "chat_template", None):
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt = "\n".join(f"<|{m['role']}|>\n{m['content']}" for m in messages) + "\n<|assistant|>\n"
        inputs = tokenizer(prompt, return_tensors="pt")
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        generated = tokenizer.decode(
            output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )
        item = {"index": index, "expected_task": row["must_task"], "raw": generated}
        try:
            parsed = extract_json(generated)
            item["json_valid"] = REQUIRED.issubset(parsed)
            item["task_valid"] = parsed.get("task") in ALLOWED_TASKS
            item["task_match"] = parsed.get("task") == row["must_task"]
            item["forbidden_task"] = parsed.get("task") in row.get("must_not", [])
            item["confidence_valid"] = isinstance(parsed.get("confidence"), (int, float)) and 0 <= parsed["confidence"] <= 1
            item["parsed"] = parsed
        except Exception as exc:
            item.update({
                "json_valid": False, "task_valid": False, "task_match": False,
                "forbidden_task": False, "confidence_valid": False,
                "parse_error": str(exc),
            })
        results.append(item)

    summary = {
        "model_id": args.model_id,
        "cases": len(results),
        "json_valid_rate": sum(r["json_valid"] for r in results) / max(1, len(results)),
        "task_accuracy": sum(r["task_match"] for r in results) / max(1, len(results)),
        "forbidden_task_count": sum(r["forbidden_task"] for r in results),
        "results": results,
        "warning": "Seed benchmark only; expand and independently review before model selection.",
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
