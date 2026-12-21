#!/usr/bin/env python3
"""Train a small task-selection head over a frozen language-model backbone.

This is the classifier-head approach tested in the earlier Colab experiments.
The backbone stays frozen; only a linear 8-class head is optimized.
"""
import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from validate_data import TASKS, validate_output
from classifier_data import reject_unreviewed_training_row, validate_class_coverage, validate_sequence_length

LABELS = sorted(TASKS)
SYSTEM_PROMPT = (
    "Ты NEURO CORE N1. Анализируй только переданную телеметрию. "
    "Выбирай только разрешённую задачу. Не выдумывай измерения. "
    "Верни один JSON n1.v1 без пояснений."
)


def load_examples(path, allow_legacy=False):
    examples = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        reject_unreviewed_training_row(row, allow_legacy=allow_legacy)
        messages = row.get("messages") if isinstance(row, dict) else None
        if not isinstance(messages, list) or len(messages) != 3:
            raise ValueError(f"{path}:{line_no}: expected system/user/assistant messages")
        if any(not isinstance(item, dict) for item in messages):
            raise ValueError(f"{path}:{line_no}: every message must be an object")
        if [item.get("role") for item in messages] != ["system", "user", "assistant"]:
            raise ValueError(f"{path}:{line_no}: expected system/user/assistant order")
        if messages[0].get("content") != SYSTEM_PROMPT:
            raise ValueError(f"{path}:{line_no}: unexpected system prompt")
        validate_output(messages[-1].get("content"))
        target = json.loads(messages[-1]["content"])["task"]
        if target not in LABELS:
            raise ValueError(f"{path}:{line_no}: unknown task label {target}")
        examples.append({"messages": messages[:2], "task": target})
    if not examples:
        raise ValueError(f"{path}: no examples")
    return examples


def stratified_split(examples, validation_fraction=0.2, seed=17):
    groups = defaultdict(list)
    for index, row in enumerate(examples):
        groups[row["task"]].append(index)
    rng = random.Random(seed)
    train_indices, validation_indices = [], []
    for label in LABELS:
        indices = groups[label][:]
        rng.shuffle(indices)
        if len(indices) >= 2:
            count = max(1, round(len(indices) * validation_fraction))
            count = min(count, len(indices) - 1)
        else:
            count = 0
        validation_indices.extend(indices[:count])
        train_indices.extend(indices[count:])
    rng.shuffle(train_indices)
    rng.shuffle(validation_indices)
    if not validation_indices:
        raise ValueError("Need at least one class with two examples for validation")
    return train_indices, validation_indices


def format_prompt(tokenizer, messages):
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return (
        f"<|system|>\n{messages[0]['content']}\n"
        f"<|user|>\n{messages[1]['content']}\n<|assistant|>\n"
    )


def encode_features(model, tokenizer, examples, device, max_length, batch_size):
    features = []
    model.eval()
    for start in range(0, len(examples), batch_size):
        batch = examples[start:start + batch_size]
        prompts = [format_prompt(tokenizer, row["messages"]) for row in batch]
        encoded = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=False,
        )
        validate_sequence_length(int(encoded["input_ids"].shape[1]), max_length)
        encoded = {key: value for key, value in encoded.items()}
        # Batch padding is allowed; token truncation is not.
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            hidden = model(**encoded).last_hidden_state
            last_positions = encoded["attention_mask"].sum(dim=1) - 1
            pooled = hidden[
                torch.arange(hidden.shape[0], device=device), last_positions
            ]
        features.append(pooled.float().cpu())
    return torch.cat(features, dim=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="mossez-systems/Mossez-100M-Instruct")
    parser.add_argument("--revision", default=None, help="Pin an immutable backbone commit")
    parser.add_argument("--train", default="data/train_v2.jsonl")
    parser.add_argument("--output-dir", default="artifacts/n1-classifier")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--min-examples", type=int, default=40)
    parser.add_argument(
        "--allow-legacy-seed-smoke",
        action="store_true",
        help="Allow provenance-free historical seed rows for smoke tests only; never use for quality claims.",
    )
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.max_length < 8:
        parser.error("epochs, batch-size, and max-length must be positive")
    if not 0 < args.validation_fraction < 1:
        parser.error("validation-fraction must be between 0 and 1")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    examples = load_examples(args.train, allow_legacy=args.allow_legacy_seed_smoke)
    if len(examples) < args.min_examples:
        raise SystemExit(
            f"Only {len(examples)} reviewed examples; need at least "
            f"{args.min_examples}. Synthetic data is not a substitute."
        )
    class_counts = validate_class_coverage(examples, LABELS, minimum_per_class=2)
    train_indices, validation_indices = stratified_split(
        examples, args.validation_fraction, args.seed
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True, revision=args.revision)
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token
        else:
            raise ValueError("Tokenizer must define pad_token, eos_token, or unk_token")
    tokenizer.padding_side = "right"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    backbone = AutoModel.from_pretrained(args.model_id, torch_dtype=dtype, revision=args.revision).to(device)
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    backbone.eval()

    all_features = encode_features(
        backbone, tokenizer, examples, device, args.max_length, args.batch_size
    )
    label_to_id = {label: index for index, label in enumerate(LABELS)}
    targets = torch.tensor([label_to_id[row["task"]] for row in examples], dtype=torch.long)

    hidden_size = int(backbone.config.hidden_size)
    head = nn.Linear(hidden_size, len(LABELS), bias=False).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=args.learning_rate, weight_decay=0.01
    )
    counts = Counter(targets[train_indices].tolist())
    weights = torch.tensor(
        [
            len(train_indices) / (len(LABELS) * max(1, counts.get(i, 0)))
            for i in range(len(LABELS))
        ],
        dtype=torch.float32,
        device=device,
    )
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    train_x = all_features[train_indices].to(device)
    train_y = targets[train_indices].to(device)
    val_x = all_features[validation_indices].to(device)
    val_y = targets[validation_indices].to(device)

    best_accuracy = -1.0
    best_state = None
    history = []
    for epoch in range(1, args.epochs + 1):
        head.train()
        order = torch.randperm(len(train_y), device=device)
        epoch_loss = 0.0
        for start in range(0, len(order), args.batch_size):
            indices = order[start:start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = head(train_x[indices])
            loss = loss_fn(logits, train_y[indices])
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach()) * len(indices)
        head.eval()
        with torch.inference_mode():
            predictions = head(val_x).argmax(dim=1)
            accuracy = float((predictions == val_y).float().mean())
        record = {
            "epoch": epoch,
            "train_loss": epoch_loss / len(train_y),
            "validation_accuracy": accuracy,
        }
        history.append(record)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in head.state_dict().items()
            }

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": best_state, "labels": LABELS, "hidden_size": hidden_size},
        output / "classifier_head.pt",
    )
    tokenizer.save_pretrained(output / "tokenizer")
    metadata = {
        "base_model": args.model_id,
        "requested_model_revision": args.revision,
        "resolved_model_revision": getattr(backbone.config, "_commit_hash", None),
        "tokenizer_name_or_path": getattr(tokenizer, "name_or_path", None),
        "tokenizer_revision": args.revision,
        "tokenizer_padding_side": tokenizer.padding_side,
        "training_dataset_sha256": hashlib.sha256(Path(args.train).read_bytes()).hexdigest(),
        "legacy_seed_smoke_opt_in": args.allow_legacy_seed_smoke,
        "training_examples": len(examples),
        "train_examples": len(train_indices),
        "validation_examples": len(validation_indices),
        "class_counts": class_counts,
        "best_validation_accuracy": best_accuracy,
        "history": history,
        "trainable_parameters": hidden_size * len(LABELS),
        "backbone_frozen": True,
        "seed": args.seed,
        "status": "research_classifier_not_mobile_release",
        "warning": "Validation is small and must not be treated as independent release evidence.",
    }
    (output / "training_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in metadata.items() if k != "history"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            hidden = model(**encoded).last_hidden_state
            last_positions = encoded["attention_mask"].sum(dim=1) - 1
            pooled = hidden[
                torch.arange(hidden.shape[0], device=device), last_positions
            ]
        features.append(pooled.float().cpu())
    return torch.cat(features, dim=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="mossez-systems/Mossez-100M-Instruct")
    parser.add_argument("--train", default="data/train_v2.jsonl")
    parser.add_argument("--output-dir", default="artifacts/n1-classifier")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--min-examples", type=int, default=40)
    parser.add_argument(
        "--allow-legacy-seed-smoke",
        action="store_true",
        help="Allow provenance-free historical seed rows for smoke tests only; never use for quality claims.",
    )
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.max_length < 8:
        parser.error("epochs, batch-size, and max-length must be positive")
    if not 0 < args.validation_fraction < 1:
        parser.error("validation-fraction must be between 0 and 1")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    examples = load_examples(args.train, allow_legacy=args.allow_legacy_seed_smoke)
    if len(examples) < args.min_examples:
        raise SystemExit(
            f"Only {len(examples)} reviewed examples; need at least "
            f"{args.min_examples}. Synthetic data is not a substitute."
        )
    class_counts = validate_class_coverage(examples, LABELS, minimum_per_class=2)
    train_indices, validation_indices = stratified_split(
        examples, args.validation_fraction, args.seed
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token
        else:
            raise ValueError("Tokenizer must define pad_token, eos_token, or unk_token")
    tokenizer.padding_side = "right"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    backbone = AutoModel.from_pretrained(args.model_id, torch_dtype=dtype).to(device)
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    backbone.eval()

    all_features = encode_features(
        backbone, tokenizer, examples, device, args.max_length, args.batch_size
    )
    label_to_id = {label: index for index, label in enumerate(LABELS)}
    targets = torch.tensor([label_to_id[row["task"]] for row in examples], dtype=torch.long)

    hidden_size = int(backbone.config.hidden_size)
    head = nn.Linear(hidden_size, len(LABELS), bias=False).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=args.learning_rate, weight_decay=0.01
    )
    counts = Counter(targets[train_indices].tolist())
    weights = torch.tensor(
        [
            len(train_indices) / (len(LABELS) * max(1, counts.get(i, 0)))
            for i in range(len(LABELS))
        ],
        dtype=torch.float32,
        device=device,
    )
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    train_x = all_features[train_indices].to(device)
    train_y = targets[train_indices].to(device)
    val_x = all_features[validation_indices].to(device)
    val_y = targets[validation_indices].to(device)

    best_accuracy = -1.0
    best_state = None
    history = []
    for epoch in range(1, args.epochs + 1):
        head.train()
        order = torch.randperm(len(train_y), device=device)
        epoch_loss = 0.0
        for start in range(0, len(order), args.batch_size):
            indices = order[start:start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = head(train_x[indices])
            loss = loss_fn(logits, train_y[indices])
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach()) * len(indices)
        head.eval()
        with torch.inference_mode():
            predictions = head(val_x).argmax(dim=1)
            accuracy = float((predictions == val_y).float().mean())
        record = {
            "epoch": epoch,
            "train_loss": epoch_loss / len(train_y),
            "validation_accuracy": accuracy,
        }
        history.append(record)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in head.state_dict().items()
            }

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": best_state, "labels": LABELS, "hidden_size": hidden_size},
        output / "classifier_head.pt",
    )
    tokenizer.save_pretrained(output / "tokenizer")
    metadata = {
        "base_model": args.model_id,
        "training_dataset_sha256": hashlib.sha256(Path(args.train).read_bytes()).hexdigest(),
        "legacy_seed_smoke_opt_in": args.allow_legacy_seed_smoke,
        "training_examples": len(examples),
        "train_examples": len(train_indices),
        "validation_examples": len(validation_indices),
        "class_counts": class_counts,
        "best_validation_accuracy": best_accuracy,
        "history": history,
        "trainable_parameters": hidden_size * len(LABELS),
        "backbone_frozen": True,
        "status": "research_classifier_not_mobile_release",
        "warning": "Validation is small and must not be treated as independent release evidence.",
    }
    (output / "training_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in metadata.items() if k != "history"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
