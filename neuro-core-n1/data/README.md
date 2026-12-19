# N1 dataset

`train.jsonl` is a tiny seed set to validate the pipeline, not a sufficient fine-tuning corpus.

`eval.jsonl` is a held-out smoke benchmark. It must not be copied into training data.

Before training a candidate:
- expand the training set to at least several thousand reviewed examples;
- include balanced examples for every allowed task and failure mode;
- include paraphrases in Russian and English;
- include malformed telemetry, missing fields, conflicting signals, and adversarial prompts;
- keep a separate, never-trained-on evaluation set;
- remove personal data, secrets, URLs containing credentials, and account identifiers;
- have each expected action and risk label reviewed against the deterministic CORE rules.

Never train on unverified model-generated outputs as if they were ground truth. Teacher-generated examples require deterministic checks and human review.
