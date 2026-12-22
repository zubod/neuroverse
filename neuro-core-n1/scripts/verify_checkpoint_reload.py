#!/usr/bin/env python3
"""Fail-closed local checkpoint reload audit for an exported SFT research package."""
import argparse
import hashlib
import json
from pathlib import Path

from sft_encoding import (
    generation_stop_token_ids,
    model_context_limit,
    validate_model_tokenizer_compatibility,
)


def validate_checkpoint_metadata(root, metadata):
    root = Path(root)
    if not isinstance(metadata, dict):
        raise ValueError("training metadata must be a JSON object")
    if metadata.get("status") != "research_checkpoint_not_mobile_release":
        raise ValueError("checkpoint status is missing or unexpected")
    if metadata.get("best_model_checkpoint_exists") is not True:
        raise ValueError("best checkpoint existence was not verified during training")
    relative = metadata.get("best_model_checkpoint")
    if not isinstance(relative, str) or not relative:
        raise ValueError("best_model_checkpoint must be a non-empty relative path")
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError("best_model_checkpoint escapes checkpoint root") from exc
    if not candidate.is_dir():
        raise ValueError("recorded best checkpoint directory is missing")
    recognized_weights = ("model.safetensors", "pytorch_model.bin")
    best_weight_files = [candidate / name for name in recognized_weights if (candidate / name).is_file()]
    exported_weight_files = [root / name for name in recognized_weights if (root / name).is_file()]
    if len(best_weight_files) != 1 or len(exported_weight_files) != 1:
        raise ValueError("best checkpoint and exported package must each contain exactly one recognized root weight file")
    best_hash = hashlib.sha256(best_weight_files[0].read_bytes()).hexdigest()
    exported_hash = hashlib.sha256(exported_weight_files[0].read_bytes()).hexdigest()
    if best_weight_files[0].name != exported_weight_files[0].name or best_hash != exported_hash:
        raise ValueError("exported weights do not match the selected best checkpoint")
    if metadata.get("best_checkpoint_weights_sha256") != best_hash:
        raise ValueError("best checkpoint weights SHA-256 differs from training metadata")
    if metadata.get("exported_weights_sha256") != exported_hash:
        raise ValueError("exported weights SHA-256 differs from training metadata")
    if metadata.get("best_model_checkpoint_policy") != "validation_loss_minimum; path relative to output_dir":
        raise ValueError("unexpected best checkpoint selection policy")
    if metadata.get("training_dataset_sha256") is None:
        raise ValueError("training dataset hash is missing")
    expected_tokenizer_hash = metadata.get("saved_tokenizer_sha256")
    tokenizer_file = root / "tokenizer.json"
    if not isinstance(expected_tokenizer_hash, str) or len(expected_tokenizer_hash) != 64:
        raise ValueError("saved tokenizer SHA-256 is missing or malformed")
    if not tokenizer_file.is_file():
        raise ValueError("root tokenizer.json is missing")
    actual_hash = hashlib.sha256(tokenizer_file.read_bytes()).hexdigest()
    if actual_hash != expected_tokenizer_hash:
        raise ValueError("saved tokenizer SHA-256 mismatch")
    for filename in ("config.json", "tokenizer.json"):
        if not (root / filename).is_file():
            raise ValueError(f"checkpoint package is missing {filename}")
    if not any((root / filename).is_file() for filename in ("model.safetensors", "pytorch_model.bin")):
        raise ValueError("checkpoint package has no recognized root-level model weights")
    return candidate, actual_hash


def audit_loaded_model(root, metadata, tokenizer, model):
    _, tokenizer_hash = validate_checkpoint_metadata(root, metadata)
    compatibility = validate_model_tokenizer_compatibility(tokenizer, model)
    expected = metadata.get("model_tokenizer_compatibility")
    if not isinstance(expected, dict):
        raise ValueError("training metadata lacks model/tokenizer compatibility record")
    for key in ("input_embeddings", "output_vocabulary"):
        if expected.get(key) != compatibility.get(key):
            raise ValueError(f"reloaded model/tokenizer compatibility mismatch: {key}")
    if len(tokenizer) != metadata.get("tokenizer_vocab_size"):
        raise ValueError("reloaded tokenizer vocabulary size differs from training metadata")
    if getattr(model.config, "vocab_size", None) != metadata.get("model_config_vocab_size"):
        raise ValueError("reloaded model config vocabulary differs from training metadata")
    if generation_stop_token_ids(tokenizer) != metadata.get("generation_stop_token_ids"):
        raise ValueError("reloaded tokenizer generation stop IDs differ from training metadata")
    context = model_context_limit(model)
    if context is None or context != metadata.get("model_context_limit"):
        raise ValueError("reloaded model context limit differs from training metadata")
    return {
        "tokenizer_sha256": tokenizer_hash,
        "tokenizer_vocab_size": len(tokenizer),
        "model_context_limit": context,
        "generation_stop_token_ids": generation_stop_token_ids(tokenizer),
        "model_tokenizer_compatibility": compatibility,
        "reload_verified": True,
        "quality_claim_eligible": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    root = Path(args.checkpoint).resolve()
    metadata_path = root / "n1_training_metadata.json"
    if not metadata_path.is_file():
        raise SystemExit("checkpoint metadata file is missing")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    validate_checkpoint_metadata(root, metadata)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(root), use_fast=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(root), local_files_only=True)
    report = audit_loaded_model(root, metadata, tokenizer, model)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
