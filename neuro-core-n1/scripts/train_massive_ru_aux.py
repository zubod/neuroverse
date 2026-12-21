"""Fine-tune a compact Russian encoder on the separate MASSIVE auxiliary NLU corpus.

This experiment predicts MASSIVE's original 60 general assistant intents. It does
not train or evaluate NEURO CORE's eight task labels and must not be used to
bypass the primary N1 reviewed-data provenance gate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

MODEL_ID = "cointegrated/rubert-tiny2"
MODEL_REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
DATASET_ID = "Amazon MASSIVE"
DATASET_REVISION = "1.1"
SOURCE_ARCHIVE_URL = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_split(path, split_name):
    dataset = load_dataset("json", data_files=str(path), split="train")
    required = {
        "source_dataset", "source_revision", "source_reference", "source_url", "locale", "partition", "source_row_id",
        "text", "intent", "license", "source_type", "human_judged", "distinct_judges",
        "review_timestamp", "review_timestamp_provided", "review_status",
        "n1_eight_class_training_eligible",
    }
    missing = required.difference(dataset.column_names)
    if missing:
        raise ValueError(f"{split_name}: missing fields: {sorted(missing)}")
    if len(dataset) == 0:
        raise ValueError(f"{split_name}: filtered dataset is empty")

    for row in dataset:
        if row["source_dataset"] != DATASET_ID or row["source_revision"] != DATASET_REVISION:
            raise ValueError(f"{split_name}: unexpected source dataset or revision")
        if row["locale"] != "ru-RU":
            raise ValueError(f"{split_name}: non-Russian row found")
        if row["source_url"] != SOURCE_ARCHIVE_URL:
            raise ValueError(f"{split_name}: unexpected raw source URL")
        if row["license"] != "CC-BY-4.0":
            raise ValueError(f"{split_name}: unexpected dataset license")
        if row["source_type"] != "external_expert_labeled" or row["human_judged"] is not True:
            raise ValueError(f"{split_name}: external human-judgment provenance missing")
        if type(row["distinct_judges"]) is not int or row["distinct_judges"] < 2:
            raise ValueError(f"{split_name}: insufficient distinct human judges")
        if row["review_timestamp"] is not None or row["review_timestamp_provided"] is not False:
            raise ValueError(f"{split_name}: source review timestamp must remain explicitly unavailable")
        if row["review_status"] != "external_human_judged":
            raise ValueError(f"{split_name}: unexpected review status")
        if row["n1_eight_class_training_eligible"] is not False:
            raise ValueError(f"{split_name}: N1 eligibility must remain false")
        expected_partition = "validation" if split_name == "validation" else split_name
        if row["partition"] != expected_partition:
            raise ValueError(f"{split_name}: row partition mismatch")
        if not isinstance(row["source_row_id"], str) or not row["source_row_id"].strip():
            raise ValueError(f"{split_name}: invalid source row id")
        expected_reference = (
            f"{DATASET_ID}@{DATASET_REVISION}:ru-RU:"
            f"{expected_partition}:{row['source_row_id']}"
        )
        if row["source_reference"] != expected_reference:
            raise ValueError(f"{split_name}: source reference mismatch")
        if not isinstance(row["text"], str) or not row["text"].strip():
            raise ValueError(f"{split_name}: empty text")
        if not isinstance(row["intent"], str) or not row["intent"].strip():
            raise ValueError(f"{split_name}: empty intent")
    return dataset


def _class_counts(dataset):
    return Counter(dataset["intent"])


def _tokenize_splits(splits, tokenizer, max_length):
    max_seen = 0
    tokenized = {}
    for split_name, dataset in splits.items():
        lengths = [
            len(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])
            for text in dataset["text"]
        ]
        if lengths:
            max_seen = max(max_seen, max(lengths))
        if lengths and max(lengths) > max_length:
            raise ValueError(
                f"{split_name}: sequence length {max(lengths)} exceeds max_length={max_length}; "
                "increase max_length instead of silently truncating"
            )
        def encode(batch):
            return tokenizer(batch["text"], truncation=False)
        tokenized[split_name] = dataset.map(encode, batched=True)
    return tokenized, max_seen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--epochs", type=float, default=5)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--min-train-per-class", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.max_length < 8 or args.max_length > 2048:
        parser.error("--max-length must be between 8 and 2048")
    if args.min_train_per_class < 1:
        parser.error("--min-train-per-class must be positive")

    input_paths = {
        "train": Path(args.train),
        "validation": Path(args.validation),
        "test": Path(args.test),
    }
    hashes = {split: _sha256(path) for split, path in input_paths.items()}
    if len(set(hashes.values())) != 3:
        raise ValueError("train, validation, and test files must be distinct")

    splits = {
        split: _load_split(path, split)
        for split, path in input_paths.items()
    }
    # Re-check row identity at the training boundary; do not rely solely on
    # the preparation script having been used to create these files.
    seen_source_ids = {}
    for split_name, dataset in splits.items():
        for source_id in dataset["source_row_id"]:
            if source_id in seen_source_ids:
                raise ValueError(
                    f"source row leakage: {source_id} occurs in "
                    f"{seen_source_ids[source_id]} and {split_name}"
                )
            seen_source_ids[source_id] = split_name

    train_labels = sorted(set(splits["train"]["intent"]))
    label2id = {label: index for index, label in enumerate(train_labels)}
    id2label = {index: label for label, index in label2id.items()}

    if len(train_labels) < 2:
        raise ValueError("at least two training intent classes are required")
    train_counts = _class_counts(splits["train"])
    low_support = {label: count for label, count in train_counts.items()
                   if count < args.min_train_per_class}
    if low_support:
        raise ValueError(f"training classes below minimum support: {low_support}")

    for split_name in ("validation", "test"):
        split_labels = set(splits[split_name]["intent"])
        unknown = sorted(split_labels - set(label2id))
        if unknown:
            raise ValueError(f"{split_name} contains intents absent from train: {unknown}")
        missing = sorted(set(label2id) - split_labels)
        if missing:
            raise ValueError(f"{split_name} is missing training intents: {missing}")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, use_fast=True
    )
    tokenized, max_seen = _tokenize_splits(splits, tokenizer, args.max_length)

    def add_label(example):
        example["labels"] = label2id[example["intent"]]
        return example

    tokenized = {
        split: dataset.map(add_label)
        for split, dataset in tokenized.items()
    }
    keep_columns = {"input_ids", "attention_mask", "token_type_ids", "labels"}
    for split, dataset in tokenized.items():
        remove = [column for column in dataset.column_names if column not in keep_columns]
        if remove:
            tokenized[split] = dataset.remove_columns(remove)

    summary = {
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "model_license": "MIT",
        "dataset_license": "CC-BY-4.0",
        "train_rows": len(splits["train"]),
        "validation_rows": len(splits["validation"]),
        "test_rows": len(splits["test"]),
        "num_intent_classes": len(label2id),
        "label2id": label2id,
        "train_class_counts": dict(sorted(train_counts.items())),
        "validation_class_counts": dict(sorted(_class_counts(splits["validation"]).items())),
        "test_class_counts": dict(sorted(_class_counts(splits["test"]).items())),
        "validation_intent_coverage": len(set(splits["validation"]["intent"])) / len(train_labels),
        "test_intent_coverage": len(set(splits["test"]["intent"])) / len(train_labels),
        "max_observed_token_length": max_seen,
        "configured_max_length": args.max_length,
        "input_sha256": hashes,
        "n1_eight_class_training_eligible": False,
        "test_split_policy": "held out for one final auxiliary NLU evaluation; not used for model selection",
    }
    if args.dry_run:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, predictions),
            "macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
            "weighted_f1": f1_score(labels, predictions, average="weighted", zero_division=0),
        }

    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty; refusing to overwrite: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        warmup_ratio=0.06,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        logging_strategy="steps",
        logging_steps=100,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        full_determinism=True,
        fp16=torch.cuda.is_available(),
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    train_result = trainer.train()
    validation_metrics = trainer.evaluate(tokenized["validation"], metric_key_prefix="validation")
    test_output = trainer.predict(tokenized["test"], metric_key_prefix="test")

    trainer.save_model(str(output_dir / "best_model"))
    tokenizer.save_pretrained(output_dir / "best_model")
    summary.update({
        "train_metrics": train_result.metrics,
        "validation_metrics": validation_metrics,
        "test_metrics": test_output.metrics,
        "training_log_history": trainer.state.log_history,
        "model_parameter_count": model.num_parameters(),
        "training_args": {
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "max_length": args.max_length,
            "seed": args.seed,
        },
        "result_scope": "auxiliary Russian intent classification only",
    })
    (output_dir / "experiment_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
