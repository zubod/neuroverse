#!/usr/bin/env python3
"""Compare baseline and post-SFT generation evaluations on the exact same holdout.

This report is descriptive only: the current holdout is synthetic and AI-reviewed.
"""
import argparse
import json
import math
from pathlib import Path


def _load(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: evaluation must be a JSON object")
    return value


def compare_runs(baseline, post_sft):
    for label, run in (("baseline", baseline), ("post_sft", post_sft)):
        if run.get("quality_claim_eligible") is not False:
            raise ValueError(f"{label}: quality_claim_eligible must be false")
        if run.get("evaluation_ai_reviewed") is not True or run.get("evaluation_reviewed") is not False:
            raise ValueError(f"{label}: expected AI-reviewed, not human-reviewed provenance")
        for key in ("evaluation_dataset_sha256", "training_dataset_sha256"):
            value = run.get(key)
            if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError(f"{label}: missing or invalid {key}")
        if not isinstance(run.get("cases"), int) or isinstance(run.get("cases"), bool) or run["cases"] < 1:
            raise ValueError(f"{label}: cases must be a positive integer")
        rate = run.get("schema_valid_rate")
        if not isinstance(rate, (int, float)) or isinstance(rate, bool) or not math.isfinite(rate) or not 0 <= rate <= 1:
            raise ValueError(f"{label}: schema_valid_rate must be finite and in [0, 1]")
        fields = run.get("field_accuracy")
        if not isinstance(fields, dict) or not fields:
            raise ValueError(f"{label}: field_accuracy must be a non-empty object")
        for name, score in fields.items():
            if not isinstance(name, str) or not isinstance(score, (int, float)) or isinstance(score, bool) or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f"{label}: invalid field accuracy for {name!r}")
        mae = run.get("confidence_mae")
        if mae is not None and (not isinstance(mae, (int, float)) or isinstance(mae, bool) or not math.isfinite(mae) or mae < 0):
            raise ValueError(f"{label}: confidence_mae must be null or a finite non-negative number")
        config = run.get("generation_config")
        required_config = {
            "config_version", "max_input_length", "max_new_tokens", "model_context_limit",
            "do_sample", "num_beams", "repetition_penalty", "length_penalty",
            "pad_token_id", "eos_token_ids", "tokenizer_vocab_size", "tokenizer_vocab_sha256",
            "tokenizer_backend_sha256", "chat_template_sha256", "special_tokens_map_sha256",
        }
        if not isinstance(config, dict) or set(config) != required_config:
            raise ValueError(f"{label}: missing or invalid generation_config fields")
        if config.get("config_version") != "generation.decode.v1":
            raise ValueError(f"{label}: unsupported generation_config version")
        for key in ("max_input_length", "max_new_tokens", "model_context_limit", "num_beams", "tokenizer_vocab_size"):
            value = config.get(key)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{label}: generation_config.{key} must be a positive integer")
        if config["max_input_length"] > config["model_context_limit"]:
            raise ValueError(f"{label}: generation_config input cap exceeds model context")
        if config.get("do_sample") is not False or config.get("num_beams") != 1:
            raise ValueError(f"{label}: unsupported non-deterministic decoding configuration")
        for key in ("repetition_penalty", "length_penalty"):
            value = config.get(key)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{label}: invalid generation_config.{key}")
        if not isinstance(config.get("pad_token_id"), int) or isinstance(config.get("pad_token_id"), bool):
            raise ValueError(f"{label}: generation_config.pad_token_id must be an integer")
        stop_ids = config.get("eos_token_ids")
        if not isinstance(stop_ids, list) or not stop_ids or any(not isinstance(item, int) or isinstance(item, bool) for item in stop_ids):
            raise ValueError(f"{label}: generation_config.eos_token_ids must be a non-empty integer list")
        for key in ("tokenizer_vocab_sha256", "tokenizer_backend_sha256", "chat_template_sha256", "special_tokens_map_sha256"):
            digest = config.get(key)
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError(f"{label}: invalid {key} SHA-256")

    if baseline["evaluation_dataset_sha256"] != post_sft["evaluation_dataset_sha256"]:
        raise ValueError("evaluation dataset SHA-256 mismatch; runs are not comparable")
    if baseline["training_dataset_sha256"] != post_sft["training_dataset_sha256"]:
        raise ValueError("training dataset SHA-256 mismatch; runs are not comparable")
    if baseline["cases"] != post_sft["cases"]:
        raise ValueError("case count mismatch; runs are not comparable")
    if baseline["generation_config"] != post_sft["generation_config"]:
        raise ValueError("generation config mismatch; decoding conditions are not comparable")
    if set(baseline["field_accuracy"]) != set(post_sft["field_accuracy"]):
        raise ValueError("field accuracy keys mismatch; runs are not comparable")

    fields = {
        key: {
            "baseline": baseline["field_accuracy"][key],
            "post_sft": post_sft["field_accuracy"][key],
            "delta": post_sft["field_accuracy"][key] - baseline["field_accuracy"][key],
        }
        for key in sorted(baseline["field_accuracy"])
    }
    confidence_delta = None
    if baseline.get("confidence_mae") is not None and post_sft.get("confidence_mae") is not None:
        confidence_delta = post_sft["confidence_mae"] - baseline["confidence_mae"]
    return {
        "comparison_type": "same_holdout_baseline_vs_post_sft",
        "cases": baseline["cases"],
        "evaluation_dataset_sha256": baseline["evaluation_dataset_sha256"],
        "training_dataset_sha256": baseline["training_dataset_sha256"],
        "generation_config": baseline["generation_config"],
        "baseline_model_id": baseline.get("model_id"),
        "post_sft_model_id": post_sft.get("model_id"),
        "schema_valid_rate": {
            "baseline": baseline["schema_valid_rate"],
            "post_sft": post_sft["schema_valid_rate"],
            "delta": post_sft["schema_valid_rate"] - baseline["schema_valid_rate"],
        },
        "field_accuracy": fields,
        "confidence_mae": {
            "baseline": baseline.get("confidence_mae"),
            "post_sft": post_sft.get("confidence_mae"),
            "delta": confidence_delta,
        },
        "quality_claim_eligible": False,
        "interpretation_limit": "Synthetic AI-authored/AI-reviewed holdout; descriptive regression signal only, not independent human validation or evidence of real-world generalization.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--post-sft", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = compare_runs(_load(args.baseline), _load(args.post_sft))
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
