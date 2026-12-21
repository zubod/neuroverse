# NEURO CORE — full-contract AI expert audit

Date: 2026-12-21  
Reviewer type: **AI expert audit (GPT-6)**  
Human review: **not performed**  
Branch: `feature/core-evolution`

## Result

A full synthetic candidate revision now covers all eight allowed supervisor tasks with
machine-readable, row-bound state vectors. This closes the earlier gap where only three
task classes had candidate-to-gate replay.

## Artifacts

- `data/recreated_candidates/train_recreated_pending_v5.jsonl`: 58 examples.
- `data/recreated_candidates/eval_recreated_pending_v4.jsonl`: 200 examples.
- `data/recreated_candidates/full_contract_replay_v5_v4.jsonl`: 258 row-bound state vectors.
- `scripts/audit_full_contract_candidate_corpus.py`: full data and gate replay auditor.
- `tests/test_full_contract_candidate_corpus.py`: tamper, missing-state and gate-denial tests.
- `research/FULL_CONTRACT_CANDIDATES_V5_V4.md`: scope and usage limitations.

## Verified counts

Train class counts: 8/8/7/7/7/7/7/7.  
Evaluation candidate counts: 25 per class.  
Row-bound supervisor replays: 258/258 ALLOW.  
Normalized train/eval prompt overlap: 0.

Each sidecar record binds to a specific split, zero-based row index, exact prompt text,
task label and complete 17-field boolean `CoreState`. The auditor calls the actual
`decision_gate` implementation and rejects state or prompt tampering.

Separate supervisor contract fixtures cover negative/near-miss cases, global STOP,
unhealthy simulation, missing safe-signal prerequisites, and recovery without a ready
fallback.

## CI verification

GitHub Actions run #294 passed:
https://github.com/zubod/neuroverse/actions/runs/50844605338

- 151 unit tests passed.
- 58 train and 200 evaluation candidate files passed structural validation.
- All 258 state-bound examples passed real `decision_gate` replay.
- The complete workflow passed, including prior supervisor contract replay and proposal
  schema validation.

## Critical limitations

This is **not a human review** and not an independent external audit. The prompts,
labels and state annotations were authored within the same AI workflow. Replaying a
state vector through the gate proves that the gate authorizes the labelled task for
that vector; it does not prove that the natural-language prompt is truthful, that the
scenario is representative of real telemetry, or that a language model will classify
it correctly.

The evaluation corpus is not an independent blind benchmark. All rows remain
`synthetic: true` and `review_status: pending_review`. Training eligibility remains
false. No model training was run and no benchmark quality claim is supported.

No changes were made to `main`, Production, original Colab/Kaggle notebooks, or recovery
archives. Earlier candidate versions remain preserved unchanged.

## Next priorities

1. Obtain genuine observed telemetry or independently human-authored scenarios.
2. Arrange an actual human review with traceable reviewer identity and rationale.
3. Build a blind evaluation set through a separate author/reviewer path.
4. Only after provenance gates pass, run a small, reproducible classifier experiment;
   keep the deterministic supervisor authoritative.
