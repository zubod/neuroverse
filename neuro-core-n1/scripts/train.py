#!/usr/bin/env python3
"""Small supervised fine-tuning starter for NEURO CORE N1.

This is a research baseline. It does not imply that a 200 MB mobile artifact
has been produced; quantization/export and mobile validation are separate steps.
"""
import argparse
import json
from pathlib import Path

from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)


def load_rows(path: Path):
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        messages = item.get("messages")
        if not isinstance(messages, list) or len(messages) < 2:
            raise ValueError(f"{path}:{line_no}: expected a messages array")
        rows.append({"messages": messages})
    if not rows:
        raise ValueError(f"No training examples found in {path}")
    return rows


def render_messages(tokenizer, messages):
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
    # Explicit fallback for base tokenizers without a chat template.
    return "\n".join(
        f"<|{m['role']}|>\n{m['content']}" for m in messages
    ) + "\n"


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
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(args.model_id)
    rows = load_rows(Path(args.train))
    rendered = [render_messages(tokenizer, row["messages"]) for row in rows]
    dataset = Dataset.from_dict({"text": rendered})

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=args.max_length,
            padding="max_length",
        )

    tokenized = dataset.map(tokenize, batched=True, remove_columns=["text"])
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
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
        fp16=bool(__import__("torch").cuda.is_available()),
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        data_collator=collator,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    metadata = {
        "base_model": args.model_id,
        "training_examples": len(rows),
        "max_length": args.max_length,
        "epochs": args.epochs,
        "seed": args.seed,
        "status": "research_checkpoint_not_mobile_release",
    }
    Path(args.output_dir, "n1_training_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
