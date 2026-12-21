# Supervisor contract fixtures v1

This file is an AI-authored, synthetic contract-test fixture set. Every row spells out all
17 `CoreState` boolean fields and is replayed through the real
`scripts/core_supervisor_v4.py::decision_gate` implementation.

Run from `neuro-core-n1`:

```bash
python scripts/audit_supervisor_contract_fixtures.py
python -m unittest tests.test_core_supervisor_v4_adversarial_review tests.test_supervisor_contract_fixtures -v
```

The fixtures cover positive authorization, task-specific near misses, safe-signal
precondition failures, model recovery readiness, global STOP, and unhealthy simulation.

The first CI replay exposed a useful precedence edge case: when `model_unavailable=true`
and `fallback_ready=false`, the global gate returns `STOP` before evaluating the
proposed task. The safe-signal negative fixture was corrected to expect this exact
STOP reason (`MODEL_UNAVAILABLE_NO_FALLBACK`); the supervisor was not weakened or changed.

**Scope limitation:** these fixtures test the deterministic gate against explicit
state vectors. They do not prove that natural-language dataset prompts truthfully
describe those state vectors. They are not human-reviewed examples, not training data,
and not an independent benchmark. They must remain `synthetic: true` and
`review_status: pending_review`.
