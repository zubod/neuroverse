# AI expert review of fresh NEURO CORE candidate datasets — pass 1

Date: 2026-12-21  
Reviewer type: **AI-assisted contract review (GPT-6)**  
Human review: **not performed**  
Scope: `train_recreated_pending_v3.jsonl` (58 rows) and `eval_recreated_pending_v2.jsonl` (200 rows), compared against `scripts/core_supervisor_v4.py` and the N1 task contract.

## Provenance boundary

This is a second-pass AI review, not an independent human review. The same assistant instance helped author the candidate corpora and then inspected them against the checked-in deterministic supervisor. This review must not be used to set `synthetic=false`, add a human reviewer identity, satisfy the reviewed-data gate, or claim benchmark quality. The source candidate files remain unchanged and pending.

## Executive result

**Do not promote these candidates to reviewed datasets.** The structural CI passed, but the semantic audit found material mismatches between several task labels and the actual authorization contract.

| Area | Training candidates | Evaluation candidates | AI review result |
|---|---:|---:|---|
| `record_baseline` | 8 | 25 | Generally consistent with missing baseline |
| `inspect_low_activity_nodes` | 8 | 25 | Several prompts omit mandatory baseline/check-state context |
| `test_safe_signal` | 7 | 25 | Major prerequisite omissions |
| `inspect_ecosystem_balance` | 7 | 25 | Generally consistent with ecosystem metric evidence |
| `compare_forecast` | 7 | 25 | Generally consistent where forecast and measurement are paired |
| `diagnose_runtime` | 7 | 25 | Generally consistent with runtime/telemetry failure signals |
| `propose_recovery` | 7 | 25 | Major label-to-gate mismatch |
| `summarize_cycle` | 7 | 25 | Generally consistent where prior-cycle records/results are present |

## Findings

### F-01 — `propose_recovery` candidates do not satisfy the deterministic gate (high)

The current `decision_gate("propose_recovery", state)` allows this task only when both `model_unavailable` and `fallback_ready` are true (and global STOP/simulation checks pass).

The 7 training prompts and 25 evaluation prompts describe damaged runtime state, snapshots, rollback plans, caches, or checkpoints. They do not explicitly establish the required pair `model_unavailable=true` AND `fallback_ready=true`. A runtime error or a recoverable cache alone is not sufficient under the current code.

**Disposition:** 32 rows are not valid positive examples for the current `propose_recovery` gate as written. Rewrite them to explicitly state both required conditions, or relabel them to the task actually justified by the telemetry. Do not silently relax the supervisor gate to fit the dataset.

### F-02 — `test_safe_signal` candidates omit mandatory preconditions (critical)

The current supervisor requires all of the following:
- simulation healthy and STOP not latched;
- baseline exists;
- node checks complete;
- no runtime error, telemetry conflict, invalid model output, or model unavailability;
- explicit signal permission;
- safe targets.

The 7 training prompts and 25 evaluation prompts usually mention permission, isolation, limits, or safe targets, but do not consistently establish the full conjunction. Some mention a baseline or a prior safety check, but none should be accepted merely because permission and a sandbox are mentioned.

**Disposition:** 32 rows are not valid positive examples for the current `test_safe_signal` gate without additional explicit telemetry. Rewrite them with every prerequisite present, and add separate negative/near-miss cases showing that permission alone must not authorize a signal. Do not weaken the gate.

### F-03 — `inspect_low_activity_nodes` lacks explicit prerequisite state in many prompts (medium)

The supervisor requires `baseline_exists=true` and `node_checks_complete=false`. Many candidate prompts establish low activity but omit whether a baseline exists or whether node checks have already been completed. Low activity by itself does not prove that this task is currently eligible.

**Disposition:** Make prerequisite state explicit. Include negative or already-completed cases in which the system must not repeat the inspection.

### F-04 — Evaluation holdout is not independently authored or independently reviewed (high)

The 200 evaluation prompts were authored in the same assistant workflow and by the same AI authoring process as the training candidates. Exact prompt overlap is zero, but lexical separation does not establish independent authorship, independent labeling, or a genuinely blind holdout. Several task classes use highly recognizable lexical cues.

**Disposition:** Keep this set as synthetic smoke coverage only. For a meaningful benchmark, commission a separate author/reviewer process or use independently sourced observed telemetry. Keep the final holdout hidden from prompt/model tuning.

### F-05 — Training target diversity is too low (medium)

Within each task class, assistant outputs reuse one fixed response template and the same expected metric, direction, verification method, risk, and confidence. This may teach a class-to-template shortcut rather than conditional reasoning from telemetry. It also underrepresents cases where the same task has different measurable outcomes or risk levels.

**Disposition:** Vary outputs only when justified by the scenario and task contract. Add missing, contradictory, borderline, and adversarial telemetry. Keep every expected field evidence-based; do not invent targets.

### F-06 — Structural validation is not semantic authorization validation (high)

The current fresh-candidate auditor validates JSON shape, counts, class balance, uniqueness, and train/eval separation. It does not call `core_supervisor_v4.decision_gate` against a scenario-derived `CoreState`. Thus CI success proves data integrity, not that the labeled task would be allowed by the actual CORE policy.

**Disposition:** Add a scenario-level prerequisite annotation and a contract test that checks every positive task label against the deterministic supervisor. Rows with insufficient state must be marked ambiguous/negative or rewritten; never infer missing booleans as true.

## Required correction plan

1. Preserve v3/v2 candidate files unchanged as historical AI-authored candidates.
2. Create new candidate versions with explicit state facts for every supervisor prerequisite.
3. Add positive and negative/near-miss examples for signal permission, runtime failure, recovery readiness, baseline existence, completed node checks, and STOP.
4. Add a machine-readable scenario-state sidecar so each labeled example can be replayed through `decision_gate`.
5. Add CI that rejects a positive task label when the deterministic gate returns BLOCK/STOP for its declared state.
6. Keep all new rows synthetic/pending until a genuine human reviewer checks input fidelity, task label, safety, and expected outcome.
7. Create the final blind evaluation corpus through a separate authoring/review path. Do not use the current 200-case set for model selection or threshold tuning.

## What this review does and does not establish

- Establishes: several candidate classes are semantically under-specified or inconsistent with the current supervisor; structural CI alone was insufficient.
- Does not establish: model accuracy, human-reviewed status, benchmark readiness, or training eligibility.
- No training was run.
- No source candidate, original notebook, recovery archive, `main`, or Production file was changed by this review.
