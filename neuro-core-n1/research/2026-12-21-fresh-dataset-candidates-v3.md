# Fresh NEURO CORE dataset candidates v3

Status: **synthetic, pending independent human review; not training-eligible and not benchmark evidence**.

Created from scratch on 2026-12-21 in response to the project owner's instruction to stop searching for the old reviewed files and build new datasets instead. These files are new candidate corpora, not recovered copies of `train_reviewed_v4.jsonl` or `eval_reviewed_v1.jsonl`.

## Contents

- `data/recreated_candidates/train_recreated_pending_v3.jsonl`: 58 newly authored Russian-language task-selection examples.
- `data/recreated_candidates/eval_recreated_pending_v2.jsonl`: 200 separately authored holdout candidates, 25 per task.
- All rows carry `synthetic: true`, `review_status: "pending_review"`, and explicit provenance.
- Exact normalized prompt duplicates: 0 in train, 0 in eval.
- Normalized prompt overlap between train and eval: 0.
- Train distribution: {"record_baseline":8,"inspect_low_activity_nodes":8,"test_safe_signal":7,"inspect_ecosystem_balance":7,"compare_forecast":7,"diagnose_runtime":7,"propose_recovery":7,"summarize_cycle":7}.
- Eval distribution: {"record_baseline":25,"inspect_low_activity_nodes":25,"test_safe_signal":25,"inspect_ecosystem_balance":25,"compare_forecast":25,"diagnose_runtime":25,"propose_recovery":25,"summarize_cycle":25}.

## Integrity and limitations

These are authored scenario candidates, not observations from a live CORE runtime and not independently human-reviewed records. Automated schema, uniqueness, class-balance, and leakage checks do not constitute human review. Do not flip the provenance flags or use these files for SFT/classifier training, quality claims, release decisions, or benchmark comparisons.

The training loader must continue to reject these rows. The evaluation loader may read them only in explicit smoke mode. The evaluation set must remain held out: do not use it to tune prompts, select models, or adjust thresholds.

## Human review path

Review each item independently for input fidelity, best task label, action-contract correctness, safety, measurable expected outcome, ambiguity, and train/eval leakage. Rejected or rewritten rows need a fresh audit trail. For reviewed training data, create a separate immutable dataset from independently reviewed source material with reviewer identity, timezone-aware timestamp, rationale, source reference, and source type. Never promote these synthetic rows by changing flags.
