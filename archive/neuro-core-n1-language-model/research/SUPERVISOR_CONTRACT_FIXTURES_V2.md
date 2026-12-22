# Supervisor contract replay fixtures v2

Date: 2026-12-21  
Status: synthetic, pending independent human review  
Provenance: `ai_authored_supervisor_contract_fixture_v2_2026-12-21`

This v2 fixture corpus supersedes v1 as the default machine replay suite while preserving v1 unchanged.

## Coverage

- 39 scenarios replayed through the real `core_supervisor_v4.decision_gate`.
- 11 ALLOW, 24 BLOCK, 4 STOP outcomes.
- All eight allow-listed task labels are represented.
- Includes task-specific positive and negative states, near-miss cases, the OR alternatives for runtime diagnosis and cycle summarization, and recovery-priority blocking when the model is unavailable.
- Every row supplies all 17 boolean `CoreState` fields explicitly.
- Every row remains `synthetic: true` and `review_status: pending_review`.

The auditor checks exact provenance, complete state vectors, strict booleans, unique scenario IDs, and exact expected status/reason replay against the actual supervisor implementation.

## Limitations

These are AI-authored state-level contract fixtures. They are not human-reviewed telemetry, not natural-language benchmark cases, not training data, and not evidence of model task-selection accuracy. In particular, they prove only that the supervisor returns the expected decision for the supplied state vector. They do not prove that a real-world prompt or telemetry stream should be mapped to that state vector.

Run:

```bash
python scripts/audit_supervisor_contract_fixtures.py
python -m unittest tests.test_supervisor_contract_fixtures
```
