#!/usr/bin/env python3
"""Fail-closed local checkpoint reload audit for an exported SFT research package."""
import argparse
import hashlib
import json
import re
from pathlib import Path

from sft_encoding import (
    generation_stop_token_ids,
    model_context_limit,
    validate_model_tokenizer_compatibility,
)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def valid_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def reject_symlink_components(path, label):
    candidate = Path(path).absolute()
    cursor = Path(candidate.anchor)
    for part in candidate.parts[1:]:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError(f"{label} path contains a symlink")


def validate_checkpoint_metadata(root, metadata):
    root_input = Path(root).absolute()
    reject_symlink_components(root_input, "checkpoint root")
    root = root_input.resolve()
    if not root.is_dir():
        raise ValueError("checkpoint root directory is missing")
    if (root / "n1_training_metadata.json").is_symlink():
        raise ValueError("checkpoint metadata file must not be a symlink")
    if not isinstance(metadata, dict):
        raise ValueError("training metadata must be a JSON object")
    if metadata.get("status") != "research_checkpoint_not_mobile_release":
        raise ValueError("checkpoint status is missing or unexpected")
    if metadata.get("best_model_checkpoint_exists") is not True:
        raise ValueError("best checkpoint existence was not verified during training")
    relative = metadata.get("best_model_checkpoint")
    if not isinstance(relative, str) or not relative:
        raise ValueError("best_model_checkpoint must be a non-empty relative path")
    relative_path = Path(relative)
    if relative_path.is_absolute():
        raise ValueError("best_model_checkpoint must be relative to checkpoint root")
    unresolved_candidate = root / relative_path
    cursor = root
    for part in relative_path.parts:
        if part in ("", "."):
            continue
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError("best_model_checkpoint path contains a symlink")
    candidate = unresolved_candidate.resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError("best_model_checkpoint escapes checkpoint root") from exc
    if not candidate.is_dir() or candidate.is_symlink():
        raise ValueError("recorded best checkpoint directory is missing or symlinked")
    recognized_weights = ("model.safetensors", "pytorch_model.bin")
    best_weight_files = [candidate / name for name in recognized_weights if (candidate / name).is_file() and not (candidate / name).is_symlink()]
    exported_weight_files = [root / name for name in recognized_weights if (root / name).is_file() and not (root / name).is_symlink()]
    if len(best_weight_files) != 1 or len(exported_weight_files) != 1:
        raise ValueError("best checkpoint and exported package must each contain exactly one recognized root weight file")
    best_hash = sha256_file(best_weight_files[0])
    exported_hash = sha256_file(exported_weight_files[0])
    if best_weight_files[0].name != exported_weight_files[0].name or best_hash != exported_hash:
        raise ValueError("exported weights do not match the selected best checkpoint")
    if metadata.get("best_checkpoint_weights_sha256") != best_hash:
        raise ValueError("best checkpoint weights SHA-256 differs from training metadata")
    if metadata.get("exported_weights_sha256") != exported_hash:
        raise ValueError("exported weights SHA-256 differs from training metadata")
    if metadata.get("best_model_checkpoint_policy") != "validation_loss_minimum; path relative to output_dir":
        raise ValueError("unexpected best checkpoint selection policy")
    package_manifest = metadata.get("exported_package_files")
    if not isinstance(package_manifest, list) or not package_manifest:
        raise ValueError("exported package file manifest is missing or empty")
    expected_files = {}
    for item in package_manifest:
        if not isinstance(item, dict) or set(item) != {"path", "size_bytes", "sha256"}:
            raise ValueError("exported package file manifest entry is malformed")
        name = item.get("path")
        size = item.get("size_bytes")
        digest = item.get("sha256")
        if not isinstance(name, str) or not name or Path(name).name != name or name == "n1_training_metadata.json":
            raise ValueError("exported package manifest path must be a non-metadata root filename")
        if name in expected_files:
            raise ValueError("exported package manifest contains duplicate paths")
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise ValueError(f"exported package manifest size is invalid: {name}")
        if not valid_sha256(digest):
            raise ValueError(f"exported package manifest SHA-256 is invalid: {name}")
        expected_files[name] = (size, digest)
    actual_files = {}
    for item in root.iterdir():
        if item.name == "n1_training_metadata.json":
            continue
        if item.is_symlink():
            raise ValueError(f"exported package contains a symlink: {item.name}")
        if item.is_file():
            actual_files[item.name] = item
    if set(actual_files) != set(expected_files):
        missing = sorted(set(expected_files) - set(actual_files))
        extra = sorted(set(actual_files) - set(expected_files))
        raise ValueError(f"exported package file inventory mismatch; missing={missing}, extra={extra}")
    for name, item_path in actual_files.items():
        expected_size, expected_hash = expected_files[name]
        if item_path.stat().st_size != expected_size:
            raise ValueError(f"exported package file size mismatch: {name}")
        if sha256_file(item_path) != expected_hash:
            raise ValueError(f"exported package file SHA-256 mismatch: {name}")
    if not valid_sha256(metadata.get("training_dataset_sha256")):
        raise ValueError("training dataset SHA-256 is missing or malformed")
    if not valid_sha256(metadata.get("best_checkpoint_weights_sha256")) or not valid_sha256(metadata.get("exported_weights_sha256")):
        raise ValueError("checkpoint weight SHA-256 metadata is missing or malformed")
    expected_tokenizer_hash = metadata.get("saved_tokenizer_sha256")
    tokenizer_file = root / "tokenizer.json"
    if not valid_sha256(expected_tokenizer_hash):
        raise ValueError("saved tokenizer SHA-256 is missing or malformed")
    if not tokenizer_file.is_file():
        raise ValueError("root tokenizer.json is missing")
    if tokenizer_file.is_symlink():
        raise ValueError("root tokenizer.json must not be a symlink")
    actual_hash = sha256_file(tokenizer_file)
    if actual_hash != expected_tokenizer_hash:
        raise ValueError("saved tokenizer SHA-256 mismatch")
    for filename in ("config.json", "tokenizer.json"):
        if not (root / filename).is_file() or (root / filename).is_symlink():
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
        "exported_package_file_count": len(expected_files),
        "exported_package_files_sha256": {
            name: digest for name, (_, digest) in sorted(expected_files.items())
        },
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
    root_input = Path(args.checkpoint).absolute()
    reject_symlink_components(root_input, "checkpoint root")
    root = root_input.resolve()
    metadata_path = root / "n1_training_metadata.json"
    if metadata_path.is_symlink():
        raise SystemExit("checkpoint metadata file must not be a symlink")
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
