# NEURO CORE N1 — AI-curated corpus content audit

Date: 2026-12-22
Branch: `feature/core-evolution`
Scope: content-level audit of the first AI-authored research corpora. This is an AI audit, not human review or an independent external evaluation.

## Files and provenance

- `data/ai_curated/train_ai_reviewed_v1.jsonl`: 64 synthetic AI-authored examples, 8 per task.
- `data/ai_curated/eval_ai_reviewed_v1.jsonl`: 200 synthetic AI-authored evaluation prompts, 25 per task.
- Both sets explicitly declare `review_status=ai_reviewed`, `reviewer_type=ai`, `source_type=ai_authored`, and `synthetic=true`.
- Training and evaluation prompts and source-group IDs are disjoint.
- The evaluation set has 5 AI-authored source groups per task; training has 4 per task.

## Structural findings

- All 8 task classes are balanced.
- All 64 training prompts and 200 evaluation prompts are unique after whitespace/case normalization.
- No normalized prompt overlap and no source-group overlap were found between train and evaluation.
- The strict SFT and evaluation loaders accept these corpora only with explicit `--allow-ai-reviewed`.
- AI evaluation remains `evaluation_reviewed=false` and `quality_claim_eligible=false`.

## Material training-data weakness

The 64-row training set has low target diversity despite unique prompts. For every task:

- 8 rows and 8 distinct prompts;
- only 4 distinct `reason` values;
- only 4 distinct `hypothesis` values;
- 1 distinct expected metric/direction/target for 6 of 8 tasks, and 3 for the other 2;
- only 1 verification method;
- only 1 risk value.

The confidence score is varied, but confidence-only variation does not create a meaningfully new learning target. This creates a substantial memorization risk and weak coverage of the output contract. The corpus should not be treated as a final training set.

## Evaluation-set limitations

The 200 evaluation prompts are unique and balanced (25 per task), with 5 source groups per task. They are still authored and audited by the same AI process that created the training corpus. Disjoint IDs and prompts prevent direct record leakage, but do not establish blind independence or remove shared authoring assumptions. Results should be interpreted as development regression signals only.

## AI content-review checklist

The review checked:

1. Task-label fit against the eight-task N1 taxonomy.
2. Whether each prompt contains enough context to justify its expected task.
3. Whether a proposed signal test states explicit permission and bounded safe targets.
4. Whether diagnosis is distinguished from recovery, and observation from intervention.
5. Whether expected metrics and verification methods are coherent with the selected task.
6. Whether train/evaluation prompts and source groups are separated.
7. Whether outputs satisfy the strict `n1.v1` contract and allowed enums.

The audit is fallible and may share the generator's blind spots. It does not certify correctness by an independent person.

## Decision

- Keep v1 immutable as the first AI-curated baseline.
- Permit it only for explicitly opted-in pipeline smoke/early-learning experiments.
- Do not use its metrics as evidence of generalization or release readiness.
- Create a more diverse training v2 with multiple distinct reasoning/target patterns per task, varied telemetry states, missing/conflicting data, no-op/observe decisions, safe and blocked signal scenarios, runtime failure variants, and recovery preconditions.
- Keep a separate fixed evaluation set; do not train on or tune directly against its labels.
- Continue to record AI authorship honestly. No human-review metadata is to be fabricated.


## Follow-up: training corpus v2

A second training corpus was created without changing v1:

- `data/ai_curated/train_ai_reviewed_v2.jsonl`: 96 rows, 12 per task.
- It preserves the original 64 rows and adds 32 scenario-specific rows (4 per task).
- Each task now has 8 distinct `reason` patterns and 8 distinct `hypothesis` patterns, up from 4 in v1.
- Each task has 8 distinct source groups; all prompts and groups remain disjoint from the 200-row evaluation set.
- `data/ai_curated/manifest_v2.json` records counts, source separation, authorship, and limitations.
- `tests/test_ai_curated_corpus_v2.py` validates schema acceptance, class balance, target diversity, source-group split behavior, train/evaluation separation, and explicit AI provenance.
- The Colab SFT notebook now targets v2 and writes outputs to `artifacts/ai_curated_v2`.

This is a material improvement in target coverage, but 96 examples are still a small synthetic research corpus. It is not evidence that the model will generalize to unseen real telemetry. The fixed 200-case AI-authored holdout remains a development regression set, not a blind benchmark. The v2 corpus may be used for experimental training with `--allow-ai-reviewed`; the resulting checkpoint must remain labeled AI-trained and research-only.
