#!/usr/bin/env python3
"""Evaluate structured N1 assistant generation against a frozen AI-reviewed holdout.

This is a development evaluator only. It never grants quality/release eligibility.
"""
import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

from sft_data import load_rows
from validate_data import strict_json_loads, validate_output
from classifier_prompt import SYSTEM_PROMPT
from sft_encoding import model_context_limit, model_revision_required, validate_model_tokenizer_compatibility, validate_resolved_model_revision

FIELDS = (
    "task", "expected.metric", "expected.direction", "expected.target", "verification.method",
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
        if not isinstance(review.get("reviewer"), str) or not review["reviewer"].strip():
            raise ValueError(f"{path}:{line_no}: AI reviewer identity label required")
        if not isinstance(review.get("rationale"), str) or len(review["rationale"].strip()) < 20:
            raise ValueError(f"{path}:{line_no}: substantive AI review rationale required")
        if review.get("source_type") != "ai_authored":
            raise ValueError(f"{path}:{line_no}: review source_type must be ai_authored")
        reviewed_at = review.get("reviewed_at")
        if not isinstance(reviewed_at, str) or not reviewed_at.strip():
            raise ValueError(f"{path}:{line_no}: review timestamp required")
        try:
            parsed_reviewed_at = datetime.fromisoformat(reviewed_at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"{path}:{line_no}: invalid AI review timestamp") from exc
        if parsed_reviewed_at.tzinfo is None or parsed_reviewed_at.utcoffset() is None:
            raise ValueError(f"{path}:{line_no}: AI review timestamp must include a timezone")
        if not isinstance(row.get("source_reference"), str) or not row["source_reference"].strip():
            raise ValueError(f"{path}:{line_no}: source_reference required")
        if review.get("source_reference") != row.get("source_reference"):
            raise ValueError(f"{path}:{line_no}: review/source reference mismatch")
        if not isinstance(row.get("case_id"), str) or not row["case_id"].strip():
            raise ValueError(f"{path}:{line_no}: case_id required")
        if row["case_id"] in seen_ids:
            raise ValueError(f"{path}:{line_no}: duplicate case_id")
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) != 3:
            raise ValueError(f"{path}:{line_no}: expected system/user/assistant messages")
        if any(not isinstance(message, dict) for message in messages):
            raise ValueError(f"{path}:{line_no}: each message must be an object")
        if [m.get("role") for m in messages] != ["system", "user", "assistant"]:
            raise ValueError(f"{path}:{line_no}: invalid message roles")
        if messages[0].get("content") != SYSTEM_PROMPT:
            raise ValueError(f"{path}:{line_no}: system prompt differs from canonical N1 prompt")
        prompt = messages[1].get("content")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{path}:{line_no}: user prompt must be non-empty text")
        normalized_prompt = " ".join(prompt.split()).casefold()
        if normalized_prompt in seen_prompts:
            raise ValueError(f"{path}:{line_no}: empty or duplicate normalized prompt")
        group = row.get("source_group_id")
        if not isinstance(group, str) or not group.strip() or group in seen_groups:
            raise ValueError(f"{path}:{line_no}: source_group_id must be unique and non-empty")
        target_raw = messages[2].get("content")
        validate_output(target_raw)
        target = strict_json_loads(target_raw)
        seen_ids.add(row["case_id"])
        seen_prompts.add(normalized_prompt)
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
                if field in {"expected.target", "verification.minimum_observations"}:
                    if actual is None or expected is None:
                        equal = actual is expected
                    else:
                        equal = (isinstance(actual, (int, float)) and not isinstance(actual, bool)
                                 and isinstance(expected, (int, float)) and not isinstance(expected, bool)
                                 and math.isfinite(actual) and math.isfinite(expected)
                                 and abs(actual - expected) <= numeric_tolerance)
                else:
                    equal = actual == expected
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
    blind_review_packet = [
        {
            "case_id": row["case_id"],
            "prompt": row["prompt"],
            "raw_output": by_id[row["case_id"]],
        }
        for row in rows
    ]
    return {
        "blind_review_packet": blind_review_packet,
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


def validate_generation_model_tokenizer(tokenizer, model):
    """Apply the same fail-closed vocabulary gate used by SFT and task evaluation."""
    return validate_model_tokenizer_compatibility(tokenizer, model)


def validate_generation_context(model, prepared, max_new_tokens):
    """Reject unknown or exceeded context limits before allocating a device copy."""
    if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    context = model_context_limit(model)
    if context is None:
        raise ValueError("model context limit is unavailable; refusing unverified generation")
    for index, encoded in enumerate(prepared):
        getter = getattr(encoded, "get", None)
        input_ids = getter("input_ids") if callable(getter) else None
        shape = getattr(input_ids, "shape", None)
        if shape is None or len(shape) < 2:
            raise ValueError(f"prepared input {index} has no verifiable token sequence length")
        if int(shape[1]) + max_new_tokens > context:
            raise ValueError(f"prepared input {index} plus generation exceeds verified model context")
    return context


def build_generation_config(tokenizer, model, max_input_length, max_new_tokens, stop_ids):
    """Return the exact decoding and context contract used by model.generate."""
    vocab = tokenizer.get_vocab()
    if not isinstance(vocab, dict) or not vocab:
        raise ValueError("tokenizer vocabulary is unavailable; refusing unpinned generation config")
    vocab_payload = json.dumps(vocab, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or not callable(getattr(backend, "to_str", None)):
        raise ValueError("fast tokenizer backend serialization is unavailable; refusing incomplete tokenizer fingerprint")
    backend_payload = backend.to_str().encode("utf-8")
    chat_template = getattr(tokenizer, "chat_template", None)
    if not isinstance(chat_template, str) or not chat_template:
        raise ValueError("tokenizer chat template is unavailable; refusing unpinned prompt formatting")
    special_tokens = getattr(tokenizer, "special_tokens_map", None)
    if not isinstance(special_tokens, dict):
        raise ValueError("tokenizer special token map is unavailable; refusing incomplete tokenizer fingerprint")
    special_payload = json.dumps(special_tokens, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":")).encode("utf-8")
    context_limit = model_context_limit(model)
    if context_limit is None:
        raise ValueError("model context limit is unavailable; refusing unverified generation")
    pad_token_id = tokenizer.pad_token_id
    if not isinstance(pad_token_id, int) or isinstance(pad_token_id, bool):
        raise ValueError("tokenizer pad_token_id must be an integer")
    if not isinstance(stop_ids, list) or not stop_ids or any(not isinstance(item, int) or isinstance(item, bool) for item in stop_ids):
        raise ValueError("generation stop token IDs must be a non-empty integer list")
    return {
        "config_version": "generation.decode.v1",
        "max_input_length": max_input_length,
        "max_new_tokens": max_new_tokens,
        "model_context_limit": context_limit,
        "do_sample": False,
        "num_beams": 1,
        "repetition_penalty": 1.0,
        "length_penalty": 1.0,
        "pad_token_id": pad_token_id,
        "eos_token_ids": list(stop_ids),
        "tokenizer_vocab_size": len(vocab),
        "tokenizer_vocab_sha256": hashlib.sha256(vocab_payload).hexdigest(),
        "tokenizer_backend_sha256": hashlib.sha256(backend_payload).hexdigest(),
        "chat_template_sha256": hashlib.sha256(chat_template.encode("utf-8")).hexdigest(),
        "special_tokens_map_sha256": hashlib.sha256(special_payload).hexdigest(),
    }


def generate_predictions(rows, model_id, revision, max_input_length=1024, max_new_tokens=180):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sft_encoding import generation_stop_token_ids, tokenize_prompt, model_context_limit, validate_model_tokenizer_compatibility
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, use_fast=True)
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token
        else:
            raise ValueError("Tokenizer has no usable pad token")
    stop_ids = generation_stop_token_ids(tokenizer)
    prepared = []
    for row in rows:
        encoded = tokenize_prompt(tokenizer, [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": row["prompt"]},
        ], return_tensors="pt")
        length = int(encoded["input_ids"].shape[1])
        if length > max_input_length:
            raise ValueError(f"{row['case_id']} input length {length} exceeds {max_input_length}")
        prepared.append(encoded)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision)
    validate_generation_model_tokenizer(tokenizer, model)
    validate_resolved_model_revision(model, revision)
    context_limit = validate_generation_context(model, prepared, max_new_tokens)
    generation_config = build_generation_config(tokenizer, model, max_input_length, max_new_tokens, stop_ids)
    if generation_config["model_context_limit"] != context_limit:
        raise ValueError("generation config context limit changed during validation")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    predictions = []
    for row, encoded in zip(rows, prepared):
        inputs = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                    num_beams=1, repetition_penalty=1.0, length_penalty=1.0,
                                    pad_token_id=tokenizer.pad_token_id, eos_token_id=stop_ids)
        raw = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        predictions.append({"case_id": row["case_id"], "raw": raw})
    return predictions, generation_config


def attach_run_metadata(summary, dataset_path, train_path, model_id=None, revision=None, prediction_source="precomputed_predictions", generation_config=None):
    """Bind scores to the exact dataset bytes, training corpus, model request, and provenance."""
    dataset_path = Path(dataset_path)
    train_path = Path(train_path)
    result = dict(summary)
    result.update({
        "evaluation_dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "training_dataset_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
        "model_id": model_id,
        "requested_model_revision": revision,
        "evaluation_ai_reviewed": True,
        "evaluation_reviewed": False,
        "prediction_source": prediction_source,
        "generation_config": generation_config,
    })
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--train", required=True)
    parser.add_argument("--predictions", help="Existing JSONL rows: {case_id, raw}")
    parser.add_argument("--model-id", help="Generate predictions directly from this model")
    parser.add_argument("--revision", help="Immutable model revision for base-model evaluation")
    parser.add_argument("--max-input-length", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=180)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if bool(args.predictions) == bool(args.model_id):
        parser.error("provide exactly one of --predictions or --model-id")
    if args.model_id and model_revision_required(args.model_id) and not args.revision:
        parser.error("--revision is required for remote --model-id; local checkpoint directories use their saved files")
    if args.max_input_length < 1 or args.max_new_tokens < 1:
        parser.error("--max-input-length and --max-new-tokens must both be positive")
    rows = load_generation_eval(args.dataset, args.train)
    if args.model_id:
        predictions, generation_config = generate_predictions(rows, args.model_id, args.revision,
                                                               args.max_input_length, args.max_new_tokens)
    else:
        predictions = [strict_json_loads(line) for line in Path(args.predictions).read_text(encoding="utf-8").splitlines() if line.strip()]
        generation_config = None
    summary = attach_run_metadata(
        score_predictions(rows, predictions),
        args.dataset,
        args.train,
        model_id=args.model_id,
        revision=args.revision,
        prediction_source="model_generation" if args.model_id else "precomputed_predictions",
        generation_config=generation_config,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "results"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
