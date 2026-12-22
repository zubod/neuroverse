#!/usr/bin/env python3
"""Assistant-only supervised fine-tuning starter for NEURO CORE N1."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import platform
import random
from pathlib import Path

from sft_data import load_rows
from sft_encoding import assistant_end_token_id, encode_example, generation_stop_token_ids, model_context_limit, model_revision_required, validate_model_tokenizer_compatibility, validate_resolved_model_revision
from classifier_data import group_aware_split
from validate_data import TASKS

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    default_data_collator,
)


def reject_symlink_components(path, label):
    candidate = Path(path).absolute()
    cursor = Path(candidate.anchor)
    for part in candidate.parts[1:]:
        cursor = cursor / part
        if cursor.is_symlink():
            raise RuntimeError(f"{label} path contains a symlink: {cursor}")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True, help="Verified base model repo or local path")
    parser.add_argument("--train", default="data/train.jsonl")
    parser.add_argument("--output-dir", default="artifacts/n1-checkpoint")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accumulation", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--min-examples", type=int, default=40, help="Minimum reviewed training examples; lower only for explicit legacy smoke tests")
    parser.add_argument("--revision", default=None, help="Pin an immutable model commit for reproducible runs")
    parser.add_argument("--allow-legacy-seed-smoke", action="store_true", help="Allow provenance-free historical seed rows for smoke tests only; synthetic data remains blocked")
    parser.add_argument("--allow-ai-reviewed", action="store_true", help="Allow explicitly AI-authored and AI-audited generated rows for experimental training; never eligible for human-reviewed quality claims")
    args = parser.parse_args()
    if model_revision_required(args.model_id) and not args.revision:
        parser.error("--revision is required for remote --model-id; local checkpoint directories use their saved files")
    if args.allow_ai_reviewed and args.allow_legacy_seed_smoke:
        parser.error("--allow-ai-reviewed and --allow-legacy-seed-smoke are mutually exclusive provenance modes")
    if args.max_length < 8 or args.min_examples < 1 or args.epochs <= 0 or args.batch_size < 1 or args.grad_accumulation < 1 or args.learning_rate <= 0:
        parser.error("max-length/min-examples/batch-size/grad-accumulation must be positive, epochs and learning-rate must be > 0")
    if not args.allow_legacy_seed_smoke and args.min_examples < 40:
        parser.error("normal reviewed-data runs require --min-examples >= 40")

    # Validate the destination before Trainer can create files or write checkpoints.
    output_root_input = Path(args.output_dir).absolute()
    reject_symlink_components(output_root_input, "output directory")
    if output_root_input.exists() and not output_root_input.is_dir():
        raise ValueError(f"output directory exists but is not a directory: {output_root_input}")
    if output_root_input.exists() and any(output_root_input.iterdir()):
        raise RuntimeError(f"output directory must be empty for a fresh reproducible SFT run: {output_root_input}")

    rows = load_rows(args.train, allow_legacy=args.allow_legacy_seed_smoke, allow_ai_reviewed=args.allow_ai_reviewed)
    if len(rows) < args.min_examples:
        raise SystemExit(f"Only {len(rows)} training examples; minimum is {args.min_examples}.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True, revision=args.revision)
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token
        else:
            raise ValueError("Tokenizer must define pad_token, eos_token, or unk_token")
    tokenizer.padding_side = "right"
    end_token_id = assistant_end_token_id(tokenizer)
    stop_token_ids = generation_stop_token_ids(tokenizer)

    if args.allow_legacy_seed_smoke:
        # Legacy smoke data is not eligible for quality claims; isolate each row
        # and use a deterministic row split because it has no trustworthy groups.
        indices = list(range(len(rows)))
        random.Random(args.seed).shuffle(indices)
        validation_size = max(1, round(len(indices) * 0.2))
        validation_indices = indices[:validation_size]
        train_indices = indices[validation_size:]
        if not train_indices:
            raise SystemExit("Legacy smoke split requires at least two rows.")
        split_method = "deterministic_row_split_legacy_smoke_only"
    else:
        train_indices, validation_indices = group_aware_split(
            rows,
            sorted(TASKS),
            validation_fraction=0.2,
            seed=args.seed,
            min_train_per_class=2,
            min_validation_per_class=1,
        )
        split_method = "source_group_held_out"
    train_rows = [rows[index] for index in train_indices]
    validation_rows = [rows[index] for index in validation_indices]
    train_class_counts = dict(Counter(row["task"] for row in train_rows))
    validation_class_counts = dict(Counter(row["task"] for row in validation_rows))
    train_source_groups = sorted({row["source_group_id"] for row in train_rows})
    validation_source_groups = sorted({row["source_group_id"] for row in validation_rows})
    training_groups_by_class = {
        task: sorted({row["source_group_id"] for row in train_rows if row["task"] == task})
        for task in sorted(TASKS)
    }
    insufficient_training_groups = {
        task: len(groups) for task, groups in training_groups_by_class.items() if len(groups) < 2
    }
    if insufficient_training_groups and not args.allow_legacy_seed_smoke:
        raise SystemExit(
            "Normal SFT training requires at least two independent training source groups per task "
            f"after the held-out split: {insufficient_training_groups}"
        )
    source_group_overlap = sorted(set(train_source_groups) & set(validation_source_groups))
    if source_group_overlap:
        raise RuntimeError(f"source-group leakage between SFT train and validation: {source_group_overlap}")

    train_dataset = Dataset.from_list(train_rows)
    validation_dataset = Dataset.from_list(validation_rows)

    def tokenize_batch(batch):
        encoded = [
            encode_example(tokenizer, messages, args.max_length, end_token_id)
            for messages in batch["messages"]
        ]
        return {
            key: [item[key] for item in encoded]
            for key in ("input_ids", "attention_mask", "labels")
        }

    tokenized_train = train_dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=train_dataset.column_names,
        desc="Tokenizing assistant-only training targets",
    )
    tokenized_validation = validation_dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=validation_dataset.column_names,
        desc="Tokenizing assistant-only validation targets",
    )
    # Validate and tokenize every row before allocating the base model weights.
    model = AutoModelForCausalLM.from_pretrained(args.model_id, revision=args.revision)
    resolved_model_revision = validate_resolved_model_revision(model, args.revision)
    tokenizer_model_compatibility = validate_model_tokenizer_compatibility(tokenizer, model)
    resolved_context_limit = model_context_limit(model)
    if resolved_context_limit is None:
        raise ValueError("model text context limit is unavailable; refusing to train without a verified limit")
    if args.max_length > resolved_context_limit:
        raise ValueError(
            f"--max-length {args.max_length} exceeds model text context limit "
            f"{resolved_context_limit}; choose a smaller value explicitly"
        )
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accumulation,
        learning_rate=args.learning_rate,
        warmup_ratio=0.05,
        weight_decay=0.01,
        logging_steps=5,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=[],
        seed=args.seed,
        data_seed=args.seed,
        full_determinism=True,
        fp16=bool(torch.cuda.is_available()),
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_validation,
        data_collator=default_data_collator,
    )
    trainer.train()

    # Fail closed if Trainer did not retain the validation-loss-selected checkpoint.
    if not trainer.state.best_model_checkpoint or trainer.state.best_metric is None:
        raise RuntimeError("Trainer did not record a best checkpoint and validation loss")
    output_root_input = Path(args.output_dir).absolute()
    reject_symlink_components(output_root_input, "output directory")
    output_root = output_root_input.resolve()
    best_checkpoint_input = Path(trainer.state.best_model_checkpoint).absolute()
    reject_symlink_components(best_checkpoint_input, "best checkpoint")
    best_checkpoint_path = best_checkpoint_input.resolve()
    try:
        best_checkpoint_relative = best_checkpoint_path.relative_to(output_root)
    except ValueError as exc:
        raise RuntimeError("best checkpoint is outside the configured output directory") from exc
    if not best_checkpoint_path.is_dir() or best_checkpoint_path.is_symlink():
        raise RuntimeError(f"best checkpoint directory is missing or symlinked: {best_checkpoint_path}")
    best_checkpoint_files = {item.name for item in best_checkpoint_path.iterdir() if item.is_file() and not item.is_symlink()}
    if "config.json" not in best_checkpoint_files:
        raise RuntimeError("best checkpoint is missing config.json")
    if not ({"model.safetensors", "pytorch_model.bin"} & best_checkpoint_files):
        raise RuntimeError("best checkpoint is missing recognized model weights")

    # load_best_model_at_end=True has restored these selected weights into trainer.model.
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    final_package_files = {item.name for item in Path(args.output_dir).iterdir() if item.is_file() and not item.is_symlink()}
    if "config.json" not in final_package_files or "tokenizer.json" not in final_package_files:
        raise RuntimeError("final SFT package is missing model or tokenizer configuration")
    recognized_weight_names = {"model.safetensors", "pytorch_model.bin"}
    best_weight_names = recognized_weight_names & best_checkpoint_files
    exported_weight_names = recognized_weight_names & final_package_files
    if len(best_weight_names) != 1 or len(exported_weight_names) != 1:
        raise RuntimeError("best checkpoint and exported package must each contain exactly one recognized root weight file")
    best_weight_path = best_checkpoint_path / next(iter(best_weight_names))
    exported_weight_path = Path(args.output_dir) / next(iter(exported_weight_names))
    best_checkpoint_weights_sha256 = sha256_file(best_weight_path)
    exported_weights_sha256 = sha256_file(exported_weight_path)
    if best_weight_path.name != exported_weight_path.name or best_checkpoint_weights_sha256 != exported_weights_sha256:
        raise RuntimeError("exported model weights do not exactly match the validation-loss-selected best checkpoint")
    exported_package_files = []
    for package_file in sorted(Path(args.output_dir).iterdir(), key=lambda item: item.name):
        if package_file.is_symlink():
            raise RuntimeError(f"final SFT package contains a symlink: {package_file.name}")
        if package_file.is_file():
            exported_package_files.append({
                "path": package_file.name,
                "size_bytes": package_file.stat().st_size,
                "sha256": sha256_file(package_file),
            })
    if not exported_package_files:
        raise RuntimeError("final SFT package file inventory is empty")

    try:
        transformers_version = importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError:
        transformers_version = None
    try:
        datasets_version = importlib.metadata.version("datasets")
    except importlib.metadata.PackageNotFoundError:
        datasets_version = None
    metadata = {
        "base_model": args.model_id,
        "requested_model_revision": args.revision,
        "resolved_model_revision": resolved_model_revision,
        "training_dataset_path": str(Path(args.train)),
        "training_dataset_sha256": sha256_file(Path(args.train)),
        "legacy_seed_smoke_opt_in": args.allow_legacy_seed_smoke,
        "training_reviewed": not args.allow_legacy_seed_smoke and not args.allow_ai_reviewed,
        "training_ai_reviewed": args.allow_ai_reviewed,
        "training_data_review_mode": "ai_reviewed" if args.allow_ai_reviewed else ("legacy_smoke" if args.allow_legacy_seed_smoke else "human_reviewed"),
        "training_examples": len(train_rows),
        "validation_examples": len(validation_rows),
        "total_reviewed_examples": len(rows),
        "minimum_training_examples": args.min_examples,
        "training_class_counts": train_class_counts,
        "validation_class_counts": validation_class_counts,
        "split_method": split_method,
        "training_source_group_count": len(train_source_groups),
        "training_source_groups": train_source_groups,
        "training_groups_by_class": training_groups_by_class,
        "validation_source_group_count": len(validation_source_groups),
        "validation_source_groups": validation_source_groups,
        "source_group_overlap": source_group_overlap,
        "best_validation_loss": trainer.state.best_metric,
        "best_model_checkpoint": best_checkpoint_relative.as_posix(),
        "best_model_checkpoint_exists": True,
        "best_checkpoint_weights_sha256": best_checkpoint_weights_sha256,
        "exported_weights_sha256": exported_weights_sha256,
        "exported_package_files": exported_package_files,
        "best_model_checkpoint_policy": "validation_loss_minimum; path relative to output_dir",
        "max_length": args.max_length,
        "model_context_limit": resolved_context_limit,
        "epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accumulation,
        "effective_batch_size_per_device": args.batch_size * args.grad_accumulation,
        "learning_rate": args.learning_rate,
        "warmup_ratio": 0.05,
        "weight_decay": 0.01,
        "seed": args.seed,
        "data_seed": args.seed,
        "full_determinism": True,
        "fp16": bool(torch.cuda.is_available()),
        "training_objective": "assistant_only_causal_lm",
        "assistant_end_token_id": end_token_id,
        "generation_stop_token_ids": stop_token_ids,
        "assistant_target_stop_token_ids": stop_token_ids,
        "assistant_end_token": tokenizer.convert_ids_to_tokens(end_token_id),
        "tokenizer_name_or_path": getattr(tokenizer, "name_or_path", None),
        "tokenizer_revision": args.revision,
        "saved_tokenizer_sha256": sha256_file(Path(args.output_dir, "tokenizer.json")),
        "tokenizer_padding_side": tokenizer.padding_side,
        "tokenizer_pad_token_id": tokenizer.pad_token_id,
        "tokenizer_vocab_size": len(tokenizer),
        "tokenizer_max_token_id": max(tokenizer.get_vocab().values()),
        "model_tokenizer_compatibility": tokenizer_model_compatibility,
        "model_config_vocab_size": getattr(model.config, "vocab_size", None),
        "world_size": getattr(training_args, "world_size", 1),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torch_git_version": getattr(torch.version, "git_version", None),
            "transformers": transformers_version,
            "datasets": datasets_version,
            "accelerate": importlib.metadata.version("accelerate"),
            "installed_distributions": sorted(
                f"{dist.metadata.get('Name', 'unknown')}=={dist.version}"
                for dist in importlib.metadata.distributions()
                if dist.metadata.get("Name")
            ),
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
            "cuda_devices": [
                {
                    "index": index,
                    "name": torch.cuda.get_device_name(index),
                    "total_memory_bytes": torch.cuda.get_device_properties(index).total_memory,
                    "multi_processor_count": torch.cuda.get_device_properties(index).multi_processor_count,
                    "compute_capability": list(torch.cuda.get_device_capability(index)),
                }
                for index in range(torch.cuda.device_count())
            ],
            "deterministic_algorithms_enabled": torch.are_deterministic_algorithms_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        },
        "training_arguments": training_args.to_dict(),
        "trainer_state": {
            "global_step": trainer.state.global_step,
            "epoch": trainer.state.epoch,
            "best_metric": trainer.state.best_metric,
            "best_model_checkpoint": best_checkpoint_relative.as_posix(),
        },
        "training_case_ids": [row.get("case_id") for row in train_rows],
        "validation_case_ids": [row.get("case_id") for row in validation_rows],
        "status": "research_checkpoint_not_mobile_release",
        "reproducibility_note": "Pin requested_model_revision to an immutable commit; resolved_model_revision records the fetched commit when exposed by Transformers.",
        "warning": "AI-authored synthetic rows are permitted only with --allow-ai-reviewed for experimental training; pending-review rows remain blocked, and AI-authored data cannot support human-reviewed or release-quality claims. Legacy seed opt-in is smoke-test only.",
    }
    Path(args.output_dir, "n1_training_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
