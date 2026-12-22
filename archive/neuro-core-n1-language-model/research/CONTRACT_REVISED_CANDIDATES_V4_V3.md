# Contract-revised candidate corpora v4 / v3

These revisions preserve the existing 58/200 class balance while explicitly correcting
the three previously identified authorization ambiguities:

- `inspect_low_activity_nodes`: prompts state that a valid baseline exists and
  `node_checks_complete=false`.
- `test_safe_signal`: prompts state every supervisor prerequisite, including healthy
  simulation, clear STOP, baseline, completed node checks, absence of all fault flags,
  model availability, explicit operator permission, and safe targets.
- `propose_recovery`: prompts explicitly state both `model_unavailable=true` and
  `fallback_ready=true`.

The other five classes are carried forward from the prior synthetic candidate versions;
they are not represented as newly authored or independently reviewed. A machine-readable
sidecar binds 22 revised train rows and 75 revised eval rows to exact prompt text, dataset
row indices, and complete `CoreState` vectors. The auditor replays each through the actual
`decision_gate`.

Run from `neuro-core-n1`:

```bash
python scripts/audit_contract_revised_candidates.py
```

**Status:** all rows remain `synthetic: true`, `review_status: pending_review`.
These are AI-authored candidates and contract smoke fixtures only. The 200-row evaluation
candidate is not an independent blind benchmark. Do not train on these files, do not claim
human review, and do not promote them to reviewed status.
