# NEURO CORE — AI expert audit, contract-revised candidate pass

Date: 2026-12-21  
Reviewer type: **AI expert audit (GPT-6)**  
Human review: **not performed**  
Branch: `feature/core-evolution`

## Scope

This pass follows the source-level review of `core_supervisor_v4.py` and the adversarial
authorization tests. It addresses the three identified natural-language ambiguity groups:
`inspect_low_activity_nodes`, `test_safe_signal`, and `propose_recovery`.

## Artifacts

- `data/recreated_candidates/train_recreated_pending_v4.jsonl` — 58 rows.
- `data/recreated_candidates/eval_recreated_pending_v3.jsonl` — 200 rows.
- `data/recreated_candidates/contract_replay_train_v4_eval_v3.jsonl` — row-bound state sidecar.
- `scripts/audit_contract_revised_candidates.py` — schema, provenance, split, row-binding and gate replay auditor.
- `tests/test_contract_revised_candidates.py` — tampering and authorization tests.
- `research/CONTRACT_REVISED_CANDIDATES_V4_V3.md` — scope and limitations.

The revised train set retains the 58-row distribution (8/8/7/7/7/7/7/7), and eval retains
200 rows (25 per task). The other five task classes were carried forward from prior
synthetic candidate sets; they are not newly authored in this pass.

## Verified gate replay

The sidecar binds 97 revised prompts to exact dataset rows and complete 17-field
`CoreState` values:

| Split / task | Replayed |
|---|---:|
| Train — `inspect_low_activity_nodes` | 8 |
| Train — `test_safe_signal` | 7 |
| Train — `propose_recovery` | 7 |
| Eval — `inspect_low_activity_nodes` | 25 |
| Eval — `test_safe_signal` | 25 |
| Eval — `propose_recovery` | 25 |
| **Total** | **97** |

All 97 replayed as `ALLOW` through the actual `decision_gate`. The auditor verifies
exact prompt-to-row binding, task label agreement, complete boolean state, and no
train/eval prompt overlap. Separate negative fixtures cover missing prerequisites,
global STOP and recovery readiness.

## CI result

GitHub Actions run #286 passed:
https://github.com/zubod/neuroverse/actions/runs/50844173294

Verified output:
- 146 unit tests passed.
- Contract-revised candidate audit passed.
- 97/97 row-bound decision-gate replays passed.
- Train/eval prompt overlap: 0.
- Supervisor contract fixture replay passed.
- Proposal schema validation passed.

An earlier CI run exposed a test-fixture mutation test targeting a row outside the
sidecar subset. The test was corrected to mutate the exact row referenced by the first
sidecar entry; the subsequent complete workflow passed. No supervisor safety rule was
relaxed.

## Disposition and limitations

**These files remain synthetic and pending human review. They are not training eligible.**
The evaluation corpus is not an independently authored blind benchmark. The sidecar
proves that explicitly stated synthetic scenarios are authorized by the current
supervisor; it does not prove that the scenario design is representative of real
runtime telemetry or that natural-language model classification is accurate.

No model training was run. No rows were promoted to `synthetic: false` or
`review_status: reviewed`. No human reviewer identity or sign-off was fabricated.
No changes were made to `main`, Production, original notebooks, or recovery archives.

## Next technical priorities

1. Broaden gate replay coverage to all eight tasks, including independently designed
   negative/near-miss cases.
2. Add adversarial paraphrase and ambiguity tests for the five carried-forward task
   classes.
3. Build a genuinely independent blind evaluation authoring/review path.
4. Keep model training blocked until genuine reviewed training data and the required
   independent evaluation evidence exist.
