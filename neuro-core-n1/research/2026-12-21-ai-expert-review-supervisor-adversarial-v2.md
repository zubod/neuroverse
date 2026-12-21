# NEURO CORE supervisor adversarial audit — pass 2

Date: 2026-12-21  
Reviewer type: **AI expert audit (GPT-6)**  
Human review: **not performed**  
Target branch: `feature/core-evolution`  
Audited implementation: `scripts/core_supervisor_v4.py`  
Audit focus: adversarial authorization boundaries in `CoreState`, `decision_gate`, and `select_fallback_task`.

## Independence and provenance

This is a fresh, source-based second-pass AI audit. It is not a human review, not an external third-party review, and not an independent benchmark. The deterministic supervisor source and existing unit tests were read directly from the target branch. Candidate datasets were not modified. No candidate row was promoted to reviewed status and no model training was run.

## Source-level contract findings

The supervisor has 17 boolean state fields and a deterministic global preamble:

1. latched STOP returns `STOP`;
2. unhealthy simulation returns `STOP`;
3. unavailable model without fallback returns `STOP`;
4. unavailable model with fallback blocks every task except `propose_recovery`;
5. task must be in the fixed allow-list;
6. task-specific preconditions are then evaluated.

Task authorization contracts:

| Task | Required state |
|---|---|
| `record_baseline` | `baseline_exists=false` |
| `inspect_low_activity_nodes` | `baseline_exists=true` AND `node_checks_complete=false` |
| `diagnose_runtime` | at least one of runtime error, telemetry conflict, invalid model output |
| `propose_recovery` | `model_unavailable=true` AND `fallback_ready=true` |
| `compare_forecast` | forecast and measurements both available |
| `inspect_ecosystem_balance` | ecosystem metrics available |
| `summarize_cycle` | previous cycle exists AND (journal has results OR unfinished tasks) |
| `test_safe_signal` | healthy simulation, STOP clear, baseline exists, node checks complete, no runtime/telemetry/model-output/model-availability fault, explicit permission, safe targets |

## Adversarial tests added

Added `tests/test_core_supervisor_v4_adversarial_review.py` with tests for:

- each required safe-signal precondition independently removed or inverted;
- recovery blocked unless both model unavailability and fallback readiness are true;
- global STOP and unhealthy-simulation preemption;
- all non-recovery tasks blocked while model is unavailable;
- low-activity inspection requires an existing baseline and pending node checks;
- runtime diagnosis requires at least one fault signal;
- fallback does not treat operator permission alone as sufficient when a runtime fault must be diagnosed;
- WAIT when no safe task is ready.

These tests exercise the implementation, not the semantic correctness of natural-language training examples. They cannot establish that an observed scenario truly corresponds to its annotated state.

## Important implementation nuance

The existing safe-signal test already proves that explicit permission and safe targets are required, and that telemetry conflict blocks the action. It did not individually test every other precondition. The new suite expands this coverage. The gate itself does not have a dedicated explicit `simulation_healthy` and `stop_latched` clause inside the safe-signal expression because these are enforced globally before task-specific checks; the new tests verify that global preemption.

## Remaining dataset blockers

The previous pass's findings remain open:

- The current v3 train and v2 eval candidate corpora do not provide a machine-readable, row-bound `CoreState` for replay. Their natural-language prompts do not prove all supervisor preconditions.
- `propose_recovery` positives must explicitly establish both `model_unavailable` and `fallback_ready`.
- `test_safe_signal` positives must establish the complete conjunction above, not merely permission/sandbox/targets.
- `inspect_low_activity_nodes` positives must establish baseline existence and incomplete node checks.
- Current eval candidates were authored within the same AI workflow and are not an independent blind holdout.
- Existing candidate output templates are overly repetitive.
- CI currently validates structure and general test suite; it does not yet replay every dataset row through `decision_gate` using independently justified state annotations.

**Disposition:** retain all candidate corpora as synthetic pending-review smoke material. Do not train on them, do not claim benchmark performance, and do not set `synthetic=false`.

## Scope and safety

No changes were made to `main`, Production, original Colab/Kaggle notebooks, recovery branches, or previous candidate datasets. No runtime actions or autonomous model training were executed.
