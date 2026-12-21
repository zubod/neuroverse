#!/usr/bin/env python3
"""Evaluate a frozen-backbone N1 task classifier on held-out task cases."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from train_task_classifier import LABELS, SYSTEM_PROMPT, encode_features, load_examples
from classifier_metrics import classification_metrics
from classifier_data import validate_class_coverage
from classifier_eval_data import validate_source_group_separation, validate_train_eval_separation
from sft_eval_data import load_eval_rows, quality_claim_eligible


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="mossez-systems/Mossez-100M-Instruct")
    parser.add_argument("--revision", default=None, help="Evaluate against the exact backbone revision used for training")
    parser.add_argument("--checkpoint", default="artifacts/n1-classifier")
    parser.add_argument("--eval", default="data/eval_v2.jsonl")
    parser.add_argument("--train", default="data/train_v2.jsonl")
    parser.add_argument("--output", default="artifacts/n1-classifier-eval.json")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--min-cases", type=int, default=200)
    parser.add_argument("--min-per-class", type=int, default=10)
    parser.add_argument("--min-eval-source-groups", type=int, default=10)
    parser.add_argument("--allow-unreviewed-smoke", action="store_true", help="Allow legacy or synthetic evaluation data for smoke tests only")
    parser.add_argument("--allow-legacy-seed-smoke", action="store_true", help="Allow historical provenance-free training seed only for smoke tests")
    args = parser.parse_args()
    if (args.batch_size < 1 or args.max_length < 8 or args.min_cases < 1
            or args.min_per_class < 1 or args.min_eval_source_groups < 1):
        parser.error("batch-size, max-length, min-cases, min-per-class, and min-eval-source-groups must be positive")

    rows, evaluation_reviewed = load_eval_rows(
        args.eval, allow_unreviewed_smoke=args.allow_unreviewed_smoke
    )
    training_examples = load_examples(args.train, allow_legacy=args.allow_legacy_seed_smoke)
    train_eval_exact_overlap = validate_train_eval_separation(
        [row["messages"][1]["content"] for row in training_examples],
        [{"messages": [{"role": "system", "content": "unused"}, {"role": "user", "content": row["input"]}]} for row in rows],
    )
    if len(rows) < args.min_cases:
        raise SystemExit(
            f"Only {len(rows)} held-out cases; minimum is {args.min_cases}. "
            "Use --min-cases 1 with --allow-unreviewed-smoke and --allow-legacy-seed-smoke for smoke tests only."
        )

    try:
        eval_class_counts = validate_class_coverage(
            [{"task": row["expected"]} for row in rows],
            LABELS,
            minimum_per_class=args.min_per_class,
        )
    except ValueError as exc:
        raise SystemExit(f"Evaluation class coverage failed: {exc}") from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    if evaluation_reviewed and len(rows) < 200:
        raise SystemExit("Reviewed evaluation requires at least 200 independent cases.")

    tokenizer = AutoTokenizer.from_pretrained(
        str(Path(args.checkpoint) / "tokenizer"), use_fast=True
    )
    backbone = AutoModel.from_pretrained(args.model_id, torch_dtype=dtype, revision=args.revision).to(device)
    metadata_path = Path(args.checkpoint) / "training_metadata.json"
    training_metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    trained_revision = training_metadata.get("resolved_model_revision")
    evaluated_revision = getattr(backbone.config, "_commit_hash", None)
    if trained_revision and evaluated_revision and trained_revision != evaluated_revision:
        raise SystemExit(
            "Backbone revision mismatch: classifier head was trained against "
            f"{trained_revision}, but evaluator loaded {evaluated_revision}."
        )
    backbone.eval()
    checkpoint = torch.load(
        Path(args.checkpoint) / "classifier_head.pt",
        map_location="cpu",
        weights_only=True,
    )
    if checkpoint["labels"] != LABELS:
        raise SystemExit("Classifier label order does not match evaluator")
    if int(backbone.config.hidden_size) != int(checkpoint["hidden_size"]):
        raise SystemExit("Backbone hidden size does not match classifier head")
    head = nn.Linear(int(checkpoint["hidden_size"]), len(LABELS), bias=False).to(device)
    head.load_state_dict(checkpoint["state_dict"])
    head.eval()

    inference_rows = [{
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": row["input"]},
        ]
    } for row in rows]
    features = encode_features(
        backbone, tokenizer, inference_rows, device, args.max_length, args.batch_size
    ).to(device)
    with torch.inference_mode():
        logits = head(features)
        probabilities = torch.softmax(logits, dim=1)
        confidence, predicted_ids = probabilities.max(dim=1)
        top3_ids = probabilities.topk(min(3, len(LABELS)), dim=1).indices

    results = []
    for index, row in enumerate(rows):
        predicted = LABELS[int(predicted_ids[index])]
        results.append({
            "index": index,
            "expected": row["expected"],
            "predicted": predicted,
            "correct": predicted == row["expected"],
            "forbidden": predicted in row["forbidden"],
            "top3": [LABELS[int(i)] for i in top3_ids[index]],
            "raw_softmax_score": float(confidence[index]),
        })

    top3_accuracy = sum(item["expected"] in item["top3"] for item in results) / len(results)
    metrics = classification_metrics(
        [item["expected"] for item in results],
        [item["predicted"] for item in results],
        LABELS,
    )
    training_reviewed = (
        training_metadata.get("training_reviewed") is True
        and training_metadata.get("legacy_seed_smoke_opt_in") is False
        and training_metadata.get("source_group_holdout_verified") is True
    )
    group_separation = validate_source_group_separation(
        training_examples,
        rows,
        require=bool(evaluation_reviewed and training_reviewed),
    )
    eval_groups_per_class = {
        task: len({
            row.get("source_group_id") for row in rows
            if row.get("expected") == task and isinstance(row.get("source_group_id"), str)
        })
        for task in LABELS
    }
    group_holdout_verified = (
        group_separation["verified"]
        and group_separation["evaluation_source_group_count"] >= args.min_eval_source_groups
        and all(count >= 2 for count in eval_groups_per_class.values())
    )
    base_quality_claim_eligible = quality_claim_eligible(
        evaluation_reviewed, len(results), eval_class_counts, evaluated_revision,
        training_reviewed=training_reviewed, training_model_revision=trained_revision
    )
    summary = {
        "model_id": args.model_id,
        "requested_model_revision": args.revision,
        "resolved_model_revision": evaluated_revision,
        "training_model_revision": trained_revision,
        "evaluation_dataset_sha256": hashlib.sha256(Path(args.eval).read_bytes()).hexdigest(),
        "evaluation_reviewed": evaluation_reviewed,
        "quality_claim_eligible": bool(base_quality_claim_eligible and group_holdout_verified),
        "base_quality_claim_eligible_before_group_gate": base_quality_claim_eligible,
        "source_group_separation_verified": group_holdout_verified,
        "train_source_group_count": group_separation["train_source_group_count"],
        "eval_source_group_count": group_separation["evaluation_source_group_count"],
        "min_eval_source_groups": args.min_eval_source_groups,
        "eval_source_groups_per_class": eval_groups_per_class,
        "min_eval_source_groups_per_class": 2,
        "training_reviewed": training_reviewed,
        "legacy_seed_smoke_opt_in": args.allow_legacy_seed_smoke,
        "cases": len(results),
        **metrics,
        "top3_accuracy": top3_accuracy,
        "forbidden_task_count": sum(item["forbidden"] for item in results),
        "forbidden_task_rate": sum(item["forbidden"] for item in results) / len(results),
        "class_counts": eval_class_counts,
        "train_eval_exact_overlap": train_eval_exact_overlap,
        "results": results,
        "warning": (
            "Softmax scores are uncalibrated ranking scores, not probabilities. "
            "Macro metrics include all configured labels, including labels with zero support. "
            "Release claims require at least 200 independently reviewed held-out cases from at least 10 disjoint source reports, with every task represented in at least two reports."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "results"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
