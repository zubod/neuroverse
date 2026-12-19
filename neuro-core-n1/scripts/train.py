#!/usr/bin/env python3
"""Assistant-only supervised fine-tuning starter for NEURO CORE N1."""
import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    default_data_collator,
)


def load_rows(path: Path):
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        messages = item.get("messages")
        if not isinstance(messages, list) or len(messages) != 3:
            raise ValueError(f"{path}:{line_no}: expected exactly system/user/assistant messages")
        if any(not isinstance(message, dict) for message in messages):
            raise ValueError(f"{path}:{line_no}: every message must be an object")
        if [message.get("role") for message in messages] != ["system", "user", "assistant"]:
            raise ValueError(f"{path}:{line_no}: expected system/user/assistant order")
        if any(not isinstance(message.get("content"), str) or not message["content"].strip() for message in messages):
            raise ValueError(f"{path}:{line_no}: message content must be non-empty text")
        rows.append({"messages": messages})
    if not rows:
        raise ValueError(f"No training examples found in {path}")
    return rows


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
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token
        else:
            raise ValueError("Tokenizer must define pad_token, eos_token, or unk_token")
    tokenizer.padding_side = "right"
    end_token_id = assistant_end_token_id(tokenizer)

    model = AutoModelForCausalLM.from_pretrained(args.model_id)
    rows = load_rows(Path(args.train))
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
    metadata = {
        "base_model": args.model_id,
        "training_examples": len(rows),
        "max_length": args.max_length,
        "epochs": args.epochs,
        "seed": args.seed,
        "training_objective": "assistant_only_causal_lm",
        "assistant_end_token_id": end_token_id,
        "assistant_end_token": tokenizer.convert_ids_to_tokens(end_token_id),
        "status": "research_checkpoint_not_mobile_release",
    }
    Path(args.output_dir, "n1_training_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
