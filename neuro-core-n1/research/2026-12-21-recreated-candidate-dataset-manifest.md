# NEURO CORE recreated candidate datasets v1

Created: 2026-12-21
Branch: `feature/core-evolution`

## Contents
- `train_recreated_pending_v1.jsonl`: 58 generated training candidates.
- `eval_recreated_pending_v1.jsonl`: 200 generated held-out evaluation candidates.

## Provenance and status
These records are newly generated from the existing eight-task project contract and prompt templates. They are **not recovered copies** of the missing historical 58-example corpus, and they have **not been reviewed by a human**. Every row is marked `synthetic: true` and `review_status: pending_review`.

Do not describe these data as reviewed, validated human labels, or release evidence. Do not use them for a production/release training run. They are candidate material for later review and pipeline smoke checks only.

## Automated pre-upload checks
- Training rows: 58
- Evaluation rows: 200
- Training label distribution: {"record_baseline":8,"inspect_low_activity_nodes":8,"test_safe_signal":7,"inspect_ecosystem_balance":7,"compare_forecast":7,"diagnose_runtime":7,"propose_recovery":7,"summarize_cycle":7}
- Unique normalized training inputs: 58/58
- Unique normalized evaluation inputs: 200/200
- Exact normalized train/evaluation overlap: 0
- Output contract root keys and task labels: passed structural check
- Evaluation labels and forbidden labels: passed structural check

## Limitations
- Template-generated examples may contain lexical shortcuts and are not an independent measure of model generalization.
- Evaluation rows are synthetic and must not be used to claim benchmark performance.
- Human review is required before any record can be promoted to a reviewed corpus.
- The previous seed files `train_v2.jsonl` and `eval_v2.jsonl` are unchanged.

## Training safety gate

The classifier training loader rejects synthetic/pending rows and requires an auditable human review record for every row marked `reviewed`: reviewer, timezone-aware timestamp, rationale, source reference, and source type (`observed_telemetry` or `human_authored`). Provenance-free historical seed rows are rejected by default and require an explicit `--allow-legacy-seed-smoke` opt-in for pipeline smoke tests only. A reusable audit script checks candidate row counts, class balance, schema, exact forbidden-label complements, provenance flags, duplicate prompts, and train/evaluation separation. CI runs this audit and unit tests.

This gate prevents these candidate files from being accidentally passed to the classifier trainer as reviewed training data. It does not perform human review or promote any row. The original candidate JSONL files remain synthetic and pending-review; do not flip their provenance flags to make them trainable. Any reviewed dataset must be newly authored from independent observed telemetry or human-authored sources.
