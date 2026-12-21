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
from classifier_data import validate_class_coverage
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


def assistant_end_token_id(tokenizer):
    vocab = tokenizer.get_vocab()
    if "<|end|>" in vocab:
        return vocab["<|end|>"]
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer has neither <|end|> nor eos_token_id")
    return tokenizer.eos_token_id


def encode_example(tokenizer, messages, max_length, end_token_id):
    prompt_messages = messages[:-1]
    answer = messages[-1]["content"]

    if getattr(tokenizer, "chat_template", None):
        prompt_ids = tokenizer.apply_chat_template(
            prompt_messages, tokenize=True, add_generation_prompt=True
        )
    else:
        prompt = "\n".join(
            f"<|{m['role']}|>\n{m['content']}" for m in prompt_messages
        ) + "\n<|assistant|>\n"
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]

    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    # Use the chat-template assistant terminator when the tokenizer defines it.
    # Some models (including Mossez) use <|end|>, not the generic EOS token.
    answer_ids = answer_ids + [end_token_id]

    # Keep the end of the prompt and the complete answer whenever possible.
    if not answer_ids:
        raise ValueError("assistant target tokenized to an empty sequence")
    if len(answer_ids) >= max_length:
        raise ValueError("assistant target exceeds max_length; increase --max-length")
    prompt_ids = prompt_ids[-(max_length - len(answer_ids)):]

    input_ids = prompt_ids + answer_ids
    labels = ([-100] * len(prompt_ids)) + answer_ids[:]
    attention_mask = [1] * len(input_ids)
    pad_id = tokenizer.pad_token_id
    pad_count = max_length - len(input_ids)
    input_ids += [pad_id] * pad_count
    labels += [-100] * pad_count
    attention_mask += [0] * pad_count
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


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
    args = parser.parse_args()
    if args.max_length < 8 or args.min_examples < 1 or args.epochs <= 0 or args.batch_size < 1 or args.grad_accumulation < 1 or args.learning_rate <= 0:
        parser.error("max-length/min-examples/batch-size/grad-accumulation must be positive, epochs and learning-rate must be > 0")
    if not args.allow_legacy_seed_smoke and args.min_examples < 40:
        parser.error("normal reviewed-data runs require --min-examples >= 40")

    rows = load_rows(args.train, allow_legacy=args.allow_legacy_seed_smoke)
    if len(rows) < args.min_examples:
        raise SystemExit(f"Only {len(rows)} training examples; minimum is {args.min_examples}.")
    task_labels = [json.loads(row["messages"][2]["content"])["task"] for row in rows]
    class_counts = dict(Counter(task_labels))
    if not args.allow_legacy_seed_smoke:
        validate_class_coverage([{"task": task} for task in task_labels], sorted(TASKS), minimum_per_class=2)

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

    model = AutoModelForCausalLM.from_pretrained(args.model_id, revision=args.revision)
    dataset = Dataset.from_list(rows)

    def tokenize_batch(batch):
        encoded = [
            encode_example(tokenizer, messages, args.max_length, end_token_id)
            for messages in batch["messages"]
        ]
        return {
            key: [item[key] for item in encoded]
            for key in ("input_ids", "attention_mask", "labels")
        }

    tokenized = dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing assistant-only targets",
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
        save_strategy="epoch",
        save_total_limit=2,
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
        train_dataset=tokenized,
        data_collator=default_data_collator,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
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
        "resolved_model_revision": getattr(model.config, "_commit_hash", None),
        "training_dataset_path": str(Path(args.train)),
        "training_dataset_sha256": hashlib.sha256(Path(args.train).read_bytes()).hexdigest(),
        "legacy_seed_smoke_opt_in": args.allow_legacy_seed_smoke,
        "training_examples": len(rows),
        "minimum_training_examples": args.min_examples,
        "class_counts": class_counts,
        "max_length": args.max_length,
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
        "assistant_end_token": tokenizer.convert_ids_to_tokens(end_token_id),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers_version,
            "datasets": datasets_version,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
        },
        "status": "research_checkpoint_not_mobile_release",
        "reproducibility_note": "Pin requested_model_revision to an immutable commit; resolved_model_revision records the fetched commit when exposed by Transformers.",
        "warning": "Legacy seed opt-in is for pipeline smoke tests only. Never use synthetic or pending-review rows for training or quality claims.",
    }
    Path(args.output_dir, "n1_training_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
