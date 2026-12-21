# NEURO CORE N1 — AI expert audit of full-contract candidate language

Date: 2026-12-21  
Reviewer type: **AI expert audit (GPT-6)**  
Human review: **not performed**  
Branch: `feature/core-evolution`  
Inputs: `train_recreated_pending_v5.jsonl`, `eval_recreated_pending_v4.jsonl`, `full_contract_replay_v5_v4.jsonl`, `core_supervisor_v4.py`

## Executive disposition

**Do not train on these corpora and do not treat eval v4 as an independent benchmark.** The corpora are useful as synthetic contract-coverage fixtures, but the language task is too easy and too templated to establish generalization. Every row remains `synthetic: true` and `review_status: pending_review`.

The earlier full-contract replay proves that each supplied state vector is accepted by the deterministic supervisor. It does not prove that the natural-language prompt accurately reflects a real observed state, that a model can infer the state from varied language, or that the label is correct in a real operational context.

## Source and gate review

The deterministic supervisor has eight allow-listed task labels and 17 boolean state fields. The v5/v4 sidecar supplies a complete state vector for all 258 rows and the auditor replays each row through the actual `decision_gate`. This is a useful machine-checkable contract fixture.

However, all 258 candidate rows are positive ALLOW cases. The candidate corpora do not form a balanced decision benchmark containing realistic near-misses, ambiguous prompts, conflicting telemetry, missing facts, and states that must lead to BLOCK/STOP/WAIT. The separate supervisor fixtures cover some negative and STOP states, but they are not a substitute for paired natural-language task-selection examples.

## Direct prompt and target inspection

All 58 training prompts and all 200 evaluation prompts were inspected by task group. The following patterns were observed:

- The prompts often expose the exact state field names and values, e.g. `baseline_exists=false`, `forecast_available=true`, `model_unavailable=true`, or `fallback_ready=true`. This tests reading explicit flags more than robust interpretation of telemetry.
- The evaluation prompts frequently use the same semantic templates and state-wording patterns as training prompts. Exact normalized prompt overlap is zero, but exact-text separation alone does not establish an independent holdout.
- Several classes explicitly state the task contract in the input, making the target label close to a direct lookup.
- All training examples within each task share exactly one unique hypothesis string (8 unique hypotheses total across 58 rows). The reason field varies, but is largely a task-template paraphrase. This encourages template reproduction rather than diverse evidence-grounded reasoning.
- There are no human-observed telemetry records or human-authored provenance records in these corpora. The evaluation set was produced in the same AI-authored candidate-generation workflow and is not an independently authored blind test.

### Exploratory lexical similarity diagnostic

For each evaluation prompt, token-set Jaccard similarity was calculated against every training prompt of the same class; the maximum same-class similarity was then averaged across the 25 evaluation prompts in that class. This is a descriptive heuristic, not a formal leakage test or model score.

| Task | Mean max same-class Jaccard |
|---|---:|
| record_baseline | 0.183 |
| inspect_low_activity_nodes | 0.196 |
| test_safe_signal | 0.299 |
| inspect_ecosystem_balance | 0.224 |
| compare_forecast | 0.202 |
| diagnose_runtime | 0.202 |
| propose_recovery | 0.205 |
| summarize_cycle | 0.262 |

The elevated values for `test_safe_signal` and `summarize_cycle`, together with repeated state vocabulary and identical per-class hypothesis targets, warrant a new independently authored evaluation design. These values do not alone prove data leakage.

## Model-readiness implications

The project currently has:
- a deterministic supervisor and a constrained eight-label action space;
- strict training/evaluation provenance gates;
- a frozen-backbone task-classifier training pipeline;
- a causal-LM fine-tuning pipeline;
- deterministic validation, repair, and proposal-registry research components;
- synthetic structural and supervisor replay coverage.

The project does **not** yet have:
- an eligible reviewed training corpus (the 18-row historical seed is only a smoke set and lacks the required row-level review audit);
- an independently authored, blind, human-reviewed evaluation corpus of at least 200 cases;
- a trained checkpoint with reproducible metrics on an eligible benchmark;
- calibrated confidence thresholds and demonstrated out-of-distribution behavior;
- a measured exported mobile bundle and repeat-load/inference/unload evidence on target iPhones;
- evidence that a trained candidate beats the deterministic baseline on real, varied Russian telemetry.

Therefore, the present state is **research infrastructure and synthetic contract validation, not a trained NEURO CORE language model**.

## Required next data work

1. Preserve v5/v4 unchanged as historical synthetic contract fixtures.
2. Build a new train corpus only from genuine observed telemetry or genuinely human-authored scenarios, with source references and auditable human review. Keep private identifiers and secrets out of the corpus.
3. Build the evaluation set through a separate author/reviewer path. Reviewers should not see model predictions or training prompts.
4. Include positive and negative/near-miss examples for all eight tasks, with incomplete facts, conflicting sources, safe WAIT states, and STOP/BLOCK conditions.
5. Vary wording naturally; do not put internal state variable names in every prompt. Keep the expected state annotation in a separate audit sidecar.
6. Include a task-independent split by source/session, not merely unique prompt strings, to prevent near-duplicate leakage.
7. Only after provenance and class-coverage gates pass, compare frozen-backbone classification against a small SFT run on the same base model and the same blind benchmark.
8. Keep the deterministic supervisor authoritative. The model may suggest a task; it must not execute it or override safety gates.

## Separate supervisor test coverage

The adversarial test suite was expanded to exercise missing prerequisites across all eight task contracts, the OR semantics for runtime diagnosis and cycle summarization, and global STOP/unhealthy-simulation preemption. This is implementation-level unit coverage only. It does not validate the natural-language candidate labels.

## Safety and scope

No training was run. No synthetic row was promoted to reviewed status. No candidate corpus, original notebook, recovery archive, `main`, or Production was modified. This is an AI expert audit, not a human or external third-party sign-off.
