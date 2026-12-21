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

The classifier training loader now rejects rows explicitly marked `synthetic: true` or carrying a `review_status` other than `reviewed`. Legacy seed files without provenance fields remain available for smoke tests. A unit test covers pending-review rejection, synthetic rejection, explicitly reviewed acceptance, and legacy compatibility.

This gate prevents these candidate files from being accidentally passed to the classifier trainer as reviewed training data. It does not perform human review or promote any row.
