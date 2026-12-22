# NEURO CORE N1 — Generative evaluation holdout v1

Date: 2026-12-22  
Branch: `feature/core-evolution`

## Dataset

Created `data/ai_curated/generation_eval_ai_reviewed_v1.jsonl` with 24 synthetic AI-authored reference assistant targets, balanced at three per each of the eight N1 tasks. The prompts and source-group IDs are distinct from the 128-row v3 training corpus. The loader independently checks normalized prompt and source-group separation.

Each row records `synthetic=true`, `review_status=ai_reviewed`, `source_type=ai_authored`, AI reviewer type, source reference, and a unique case ID. These labels are intentionally not human review.

## Evaluator

Added `scripts/evaluate_generation.py`:
- Loads and validates every reference assistant target against the strict `n1.v1` contract.
- Requires a complete, exact prediction case-ID set; rejects duplicates, missing IDs and extras.
- Parses generated output strictly and counts malformed/schema-invalid responses as invalid rather than crediting them.
- Scores exact task, expected metric/direction, risk, verification method and observation-count fields.
- Scores numeric `expected.target` with a small tolerance and reports confidence mean absolute error.
- Surfaces generated `reason` and `hypothesis` for manual review without treating exact-string matching as semantic evaluation.
- Always sets `quality_claim_eligible=false`.
- Supports either precomputed prediction JSONL or deterministic generation from a pinned model/revision.

Tests cover balanced coverage, prompt/group separation, perfect predictions, invalid JSON, duplicate/missing prediction IDs, duplicate dataset IDs, AI provenance, and expected-target scoring.

## Notebook wiring

The Colab notebook now copies and hashes the generative holdout, evaluates the pinned base model on it before SFT, and evaluates the trained checkpoint on the same holdout after SFT. The existing 200-row classification holdout remains separate and unchanged. Both datasets are retained in each run artifact directory.

## Limitations and readiness

- The 24-row holdout is a small development benchmark and is AI-authored/AI-audited, not independently human-reviewed.
- No predictions have been generated yet; there are no baseline or post-SFT metrics.
- The pinned real model/tokenizer must still pass the notebook's runtime preflight in Colab.
- GitHub Actions run #704 (ID `50987794434`) failed in the newly added CI holdout-validation step because the test snippet imported the module without adding `scripts/` to `sys.path`. The CI import path was corrected in a later commit, but a successful run on the corrected branch head has not yet been observed.
- Therefore this work does not yet satisfy the final Colab readiness gate. Do not start training or claim model quality.
