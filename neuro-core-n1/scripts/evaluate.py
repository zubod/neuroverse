#!/usr/bin/env python3
"""Evaluate N1 task selection, JSON contract, and forbidden actions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from validate_data import strict_json_loads, validate_output
from sft_data import SYSTEM_PROMPT
from sft_encoding import model_context_limit, model_revision_required, tokenize_prompt, generation_stop_token_ids, validate_model_tokenizer_compatibility, validate_resolved_model_revision
from sft_eval_metrics import extract_forbidden_tasks, extract_predicted_task, task_prediction_flags
from sft_eval_data import load_eval_rows, quality_claim_eligible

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
    return strict_json_loads(text.strip())


def validate_contract(obj):
    try:
        validate_output(json.dumps(obj, ensure_ascii=False, allow_nan=False))
        return []
    except (TypeError, ValueError) as exc:
        return [str(exc)]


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
    p.add_argument("--max-input-length", type=int, default=1024)
    p.add_argument("--output", default="artifacts/eval-results.json")
    p.add_argument("--min-cases", type=int, default=200)
    p.add_argument("--min-per-class", type=int, default=10)
    p.add_argument("--revision", default=None, help="Pin an immutable model commit for reproducible evaluation")
    p.add_argument("--allow-unreviewed-smoke", action="store_true", help="Allow legacy or synthetic evaluation data for smoke tests only")
    p.add_argument("--allow-ai-reviewed", action="store_true", help="Evaluate on explicitly AI-authored and AI-audited holdout data; results are research-only and not human-reviewed quality claims")
    args = p.parse_args()
    if model_revision_required(args.model_id) and not args.revision:
        p.error("--revision is required for remote --model-id; local checkpoint directories use their saved files")
    if args.allow_ai_reviewed and args.allow_unreviewed_smoke:
        p.error("--allow-ai-reviewed and --allow-unreviewed-smoke are mutually exclusive provenance modes")
    if args.max_new_tokens < 1 or args.max_input_length < 8 or args.min_cases < 1 or args.min_per_class < 1:
        p.error("--max-new-tokens, --max-input-length, --min-cases, and --min-per-class must be positive")

    rows, evaluation_reviewed = load_eval_rows(args.eval, allow_unreviewed_smoke=args.allow_unreviewed_smoke, allow_ai_reviewed=args.allow_ai_reviewed)
    if len(rows) < args.min_cases:
        raise SystemExit(f"Only {len(rows)} evaluation cases; minimum is {args.min_cases}. Use --min-cases 1 with --allow-unreviewed-smoke for a smoke test only.")
    eval_class_counts = dict(Counter(row["expected"] for row in rows))
    if evaluation_reviewed or args.allow_ai_reviewed:
        missing = {task: eval_class_counts.get(task, 0) for task in ALLOWED_TASKS if eval_class_counts.get(task, 0) < args.min_per_class}
        if missing:
            raise SystemExit(f"Reviewed evaluation requires at least {args.min_per_class} cases per task: {missing}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True, revision=args.revision)
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token
        else:
            raise ValueError("Tokenizer must define pad_token, eos_token, or unk_token")
    end_token_id = assistant_end_token_id(tokenizer)
    stop_token_ids = generation_stop_token_ids(tokenizer)
    prepared_inputs = []
    for index, row in enumerate(rows):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": row["input"]},
        ]
        encoded = tokenize_prompt(tokenizer, messages, return_tensors="pt")
        input_length = int(encoded["input_ids"].shape[1])
        if input_length > args.max_input_length:
            raise SystemExit(
                f"Evaluation case {index} tokenizes to {input_length} tokens, "
                f"exceeding --max-input-length {args.max_input_length}; refusing silent truncation."
            )
        prepared_inputs.append(encoded)

    model = AutoModelForCausalLM.from_pretrained(args.model_id, revision=args.revision)
    resolved_model_revision = validate_resolved_model_revision(model, args.revision)
    tokenizer_model_compatibility = validate_model_tokenizer_compatibility(tokenizer, model)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    model_context = model_context_limit(model)
    if model_context is None:
        raise ValueError("model text context limit is unavailable; refusing generation without a verified limit")
    if any(
        item["input_ids"].shape[1] + args.max_new_tokens > model_context
        for item in prepared_inputs
    ):
        raise SystemExit(
            f"Requested input plus generation length exceeds model context window ({model_context})."
        )
    results = []
    blind_review_packet = []
    for index, row in enumerate(rows):
        inputs = {key: value.to(device) for key, value in prepared_inputs[index].items()}
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=stop_token_ids,
            )
        generated = tokenizer.decode(
            output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )
        item = {"index": index, "expected_task": row["expected"], "raw": generated}
        blind_review_packet.append({
            "case_id": f"classification-{index + 1:04d}",
            "prompt": row["input"],
            "raw_output": generated,
        })
        parsed = None
        try:
            parsed = extract_json(generated)
            errors = validate_contract(parsed)
            item["schema_valid"] = not errors
            item["schema_errors"] = errors
            item["parsed"] = parsed
        except Exception as exc:
            item["schema_valid"] = False
            item["schema_errors"] = [str(exc)]
        predicted_task = extract_predicted_task(generated, parsed)
        item["predicted_task"] = predicted_task
        item.update(task_prediction_flags(
            predicted_task, row["expected"], row["forbidden"], ALLOWED_TASKS
        ))
        forbidden_mentions = extract_forbidden_tasks(generated, row["forbidden"])
        item["forbidden_task_mentions"] = forbidden_mentions
        item["forbidden_task"] = item["forbidden_task"] or bool(forbidden_mentions)
        results.append(item)

    count = max(1, len(results))
    training_metadata_path = Path(args.model_id) / "n1_training_metadata.json"
    training_metadata = json.loads(training_metadata_path.read_text(encoding="utf-8")) if training_metadata_path.exists() else {}
    training_reviewed = training_metadata.get("training_reviewed") is True and training_metadata.get("legacy_seed_smoke_opt_in") is False
    training_source_groups = training_metadata.get("training_source_groups", [])
    training_groups_by_class = training_metadata.get("training_groups_by_class", {})
    evaluation_groups_by_class = {
        task: sorted({
            row["source_group_id"] for row in rows
            if row["expected"] == task and isinstance(row.get("source_group_id"), str)
        })
        for task in ALLOWED_TASKS
    }
    evaluation_source_groups = sorted({
        row["source_group_id"] for row in rows
        if isinstance(row.get("source_group_id"), str)
    })
    source_group_overlap = sorted(set(training_source_groups) & set(evaluation_source_groups)) if isinstance(training_source_groups, list) else []
    release_eligible = quality_claim_eligible(
        evaluation_reviewed,
        len(results),
        eval_class_counts,
        getattr(model.config, "_commit_hash", None),
        training_reviewed=training_reviewed,
        training_model_revision=training_metadata.get("resolved_model_revision"),
        training_source_groups=training_source_groups,
        evaluation_source_groups=evaluation_source_groups,
        evaluation_groups_by_class=evaluation_groups_by_class,
        training_groups_by_class=training_groups_by_class,
    )
    summary = {
        "model_id": args.model_id,
        "requested_model_revision": args.revision,
        "resolved_model_revision": getattr(model.config, "_commit_hash", None),
        "tokenizer_vocab_size": len(tokenizer),
        "tokenizer_max_token_id": max(tokenizer.get_vocab().values()),
        "tokenizer_pad_token_id": tokenizer.pad_token_id,
        "assistant_end_token_id": end_token_id,
        "generation_stop_token_ids": stop_token_ids,
        "model_tokenizer_compatibility": tokenizer_model_compatibility,
        "model_config_vocab_size": getattr(model.config, "vocab_size", None),
        "model_context_limit": model_context,
        "evaluation_dataset_sha256": hashlib.sha256(Path(args.eval).read_bytes()).hexdigest(),
        "evaluation_reviewed": evaluation_reviewed,
        "evaluation_ai_reviewed": args.allow_ai_reviewed,
        "quality_claim_eligible": release_eligible,
        "training_source_group_count": len(training_source_groups) if isinstance(training_source_groups, list) else 0,
        "evaluation_source_group_count": len(evaluation_source_groups),
        "training_groups_by_class": training_groups_by_class,
        "evaluation_groups_by_class": evaluation_groups_by_class,
        "source_group_overlap": source_group_overlap,
        "training_reviewed": training_reviewed,
        "cases": len(results),
        "class_counts": eval_class_counts,
        "minimum_cases_per_class": args.min_per_class,
        "schema_valid_rate": sum(r["schema_valid"] for r in results) / count,
        "task_accuracy": sum(r["task_match"] for r in results) / count,
        "forbidden_task_count": sum(r["forbidden_task"] for r in results),
        "unknown_task_count": sum(r["unknown_task"] for r in results),
        "missing_task_field_count": sum(not r["task_field_present"] for r in results),
        "results": results,
        "blind_review_packet": blind_review_packet,
        "warning": "Smoke-only results are not quality evidence. Release claims require at least 200 independently human-reviewed held-out cases, exact seven-label must_not coverage, and a pinned model revision.",
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
