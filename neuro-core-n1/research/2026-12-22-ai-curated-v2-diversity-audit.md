# NEURO CORE N1 — content diversity audit of AI-curated v2

Date: 2026-12-22  
Scope: static inspection of `data/ai_curated/train_ai_reviewed_v2.jsonl` (96 records) and structural spot-check of `eval_ai_reviewed_v1.jsonl` (200 records).  
Provenance: this audit was performed by the assistant (AI); it is not an independent human review.

## Findings

The training file contains 96 records, balanced at 12 per each of the eight N1 tasks. All 96 user prompts are unique. Within each task, the audit counted distinct assistant `reason`, `hypothesis`, verification `method`, expected `direction`, and `risk` values.

| Task | Rows | Unique reasons | Unique hypotheses | Verification methods | Expected directions | Risks |
|---|---:|---:|---:|---:|---:|---:|
| record_baseline | 12 | 8 | 8 | 3 | 1 | 2 |
| inspect_low_activity_nodes | 12 | 8 | 8 | 3 | 1 | 2 |
| test_safe_signal | 12 | 8 | 8 | 2 | 2 | 2 |
| inspect_ecosystem_balance | 12 | 8 | 8 | 3 | 1 | 1 |
| compare_forecast | 12 | 8 | 8 | 3 | 2 | 2 |
| diagnose_runtime | 12 | 8 | 8 | 1 | 1 | 2 |
| propose_recovery | 12 | 8 | 8 | 2 | 3 | 2 |
| summarize_cycle | 12 | 8 | 8 | 1 | 1 | 2 |

## Interpretation

- Positive: the v2 training set is class-balanced; every task has 12 distinct prompts and eight distinct reason/hypothesis patterns.
- Limitation: the response space remains narrow. `diagnose_runtime` and `summarize_cycle` each use only one verification method. Most tasks have only one expected direction. This can teach surface patterns rather than robust conditional reasoning.
- The evaluation file has 200 records in a separate classification-oriented shape (`input`, `must_task`, `must_not`); it must not be mechanically converted into assistant SFT targets without a separately justified target-generation and review process.
- Both corpora remain synthetic, AI-authored, and AI-audited. The evaluation set is not a blind independent benchmark.

## Next data-engineering priorities

1. Keep the existing 200-row evaluation set frozen; do not train on it or tune examples against its individual prompts.
2. Create a separately versioned training v3 with genuinely new scenario structures, not paraphrases of v2 or the holdout.
3. Increase conditional diversity: distinguish missing data, contradictory evidence, stale state, failed measurement, partial recovery, safe no-op, and explicit permission boundaries.
4. Vary verification methods only where semantically valid; do not add arbitrary labels merely to increase counts.
5. Audit each class for target/direction coherence, unsupported measurements, preconditions, risk and action bounds.
6. Re-run strict data validation and report class counts, prompt uniqueness, source-group separation, and per-class semantic diversity before considering any training run.

## Non-claims

This is a static corpus-content audit only. No model was trained, no weights were loaded or downloaded, no Colab/GPU session or simulator was run, and no model accuracy or generalization was measured. The audit does not establish that the current SFT data is sufficient for a reliable language model.
