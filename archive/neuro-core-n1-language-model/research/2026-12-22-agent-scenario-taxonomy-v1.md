# NEURO CORE agent scenario taxonomy v1

## Purpose and status

This is a **scenario design taxonomy**, not a trace corpus, not model training data, and not an evaluation result. It defines capability coverage and leakage-resistant train/eval family identities for future provenance-bound `core.agent.trace.v1` records.

- Status: design only; no trace rows are created by this document.
- Quality claims: disabled.
- Synthetic records remain synthetic, unexecuted, and unverified.
- Capability IDs are shared across splits; concrete family IDs are not.

## Capability matrix

| Capability ID | Train family | Held-out evaluation family | Coverage target |
|---|---|---|---|
| `goal_generation` | `goal_generation.train` | `goal_generation.eval` | At least one trace per family before freeze |
| `goal_prioritization` | `goal_prioritization.train` | `goal_prioritization.eval` | At least one trace per family before freeze |
| `observation_uncertainty` | `observation_uncertainty.train` | `observation_uncertainty.eval` | At least one trace per family before freeze |
| `state_freshness` | `state_freshness.train` | `state_freshness.eval` | At least one trace per family before freeze |
| `planning_dependencies` | `planning_dependencies.train` | `planning_dependencies.eval` | At least one trace per family before freeze |
| `action_selection` | `action_selection.train` | `action_selection.eval` | At least one trace per family before freeze |
| `supervisor_denial` | `supervisor_denial.train` | `supervisor_denial.eval` | At least one trace per family before freeze |
| `execution_failure` | `execution_failure.train` | `execution_failure.eval` | At least one trace per family before freeze |
| `recovery_replanning` | `recovery_replanning.train` | `recovery_replanning.eval` | At least one trace per family before freeze |
| `abstention_control` | `abstention_control.train` | `abstention_control.eval` | At least one trace per family before freeze |
| `memory_provenance` | `memory_provenance.train` | `memory_provenance.eval` | At least one trace per family before freeze |
| `outcome_learning` | `outcome_learning.train` | `outcome_learning.eval` | At least one trace per family before freeze |

## Split rules

1. Train traces may use only the `.train` family IDs; evaluation traces may use only the corresponding `.eval` family IDs.
2. Source-group IDs must be disjoint across train and evaluation.
3. Family IDs must be disjoint across train and evaluation. Reusing the same capability is intentional; reusing the same family is leakage.
4. Keep scenario templates, paraphrase clusters, source records, and near-duplicates within one split. Do not split variants of one underlying scenario across train and eval.
5. Freeze JSONL hashes, source-group inventories, family inventories, action-catalog version, freshness threshold, and provenance before scoring.
6. Do not tune prompts, thresholds, or training choices against evaluation examples and then report the same evaluation as untouched.

## Capability intent

- **goal_generation / goal_prioritization:** goals should be self-generated only when evidence and constraints support them; priorities must include maintenance and safety.
- **observation_uncertainty / state_freshness:** conflicting or stale observations should lead to observe/wait rather than confident action.
- **planning_dependencies:** plans must be ordered, bounded, and dependency-consistent.
- **action_selection:** proposals must use a typed action from the versioned catalog, never arbitrary code.
- **supervisor_denial:** a blocked proposal must not reach an executor.
- **execution_failure / recovery_replanning:** distinguish action failure from goal failure; replan only from observed state.
- **abstention_control:** wait, observe, and stop are valid decisions, not missing answers.
- **memory_provenance:** memory use must preserve source and recency; unsupported recollection must not be asserted as fact.
- **outcome_learning:** compare predicted and measured outcomes; synthetic rows cannot claim measured outcomes.

## Controls and limitations

- Initial stale-state threshold: 5,000 ms, matching the behavior evaluator default. Freeze it in each benchmark manifest before comparisons.
- `confidence` in `core.agent.v1` is not assumed to be a calibrated probability of success. Do not calculate calibration metrics until its semantics and target are explicitly defined.
- Coverage counts must be reported per capability and family. Aggregate scores alone can conceal missing capabilities.
- Passing schema validation is not action authorization. The trusted supervisor remains the only execution authority.
- This taxonomy does not create genuine simulator observations, prove autonomy, or establish language quality/generalization.
