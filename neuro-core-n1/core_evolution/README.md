# CORE EVOLUTION registry prototype

This is a research-only local registry. It records capability proposals and gated lifecycle
transitions in an append-only JSONL event log.

## Validate a proposal

From the repository root, validate the checked-in non-executable example:

```bash
python neuro-core-n1/scripts/validate_evolution_proposal.py neuro-core-n1/examples/sample_evolution_proposal.json
```

Validation only checks structure and declared constraints. It does not execute, approve, or activate the proposal.

## Run tests

From the repository root:

```bash
python -m unittest discover -s neuro-core-n1/tests -v
```

## Current guarantees

- Proposal JSON is checked against the checked-in schema before it can enter the registry; duplicate proposal IDs are rejected.
- Sequential event replay; duplicate capability IDs and sequence gaps are rejected.
- SHA-256 hash chaining detects altered event contents and reordered events during replay.
- Advisory file locking serializes append operations on supported Unix-like hosts; stale registry instances fail closed.
- Explicit lifecycle transitions; skipped or reversed transitions are rejected.
- Screening evidence must include a passing policy check and no rejected findings.
- Sandbox evidence must match the proposal's fixture suite, network/filesystem policy, runtime ceiling, and memory ceiling.
- Evaluation evidence must use an independent holdout, include baseline and sample-size references, report zero forbidden actions, and pass schema validation.
- Every declared success metric must be reported exactly once; observed results plus their uncertainty bounds must clear the proposal's predeclared target and baseline. There is no generic post-hoc 0.85 accuracy shortcut.
- The `approved` transition requires a human-review record; activation then requires an exact-shape, single-use receipt bound to both that approval request and the capability ID. Model/agent approval is rejected.
- Event log is appended with restrictive file permissions where supported and fsync.

## Important limitations

- This prototype is not a security boundary or a cryptographic identity/receipt verifier.
  The operator-controlled application must authenticate the approver and verify receipts.
- The proposal validator is a dependency-free implementation of the keywords used by the checked-in schema; extend its tests whenever the schema adds new JSON Schema keywords.
- It does not execute code, create OS permissions, provide a hardened sandbox, or connect
  to the production CORE runtime.
- The file lock uses the Unix `fcntl` interface and is intended for Colab/Kaggle/Linux research runtimes; this prototype is not a portable multi-host database.
- The unkeyed hash chain is tamper-evident, not tamper-proof: a party able to rewrite the full log can recompute it. It does not authenticate human identity or approval receipts.
- Older unhashed logs are rejected; preserve them unchanged and handle any migration as a separately reviewed export/import.
- Evidence values are assertions supplied by the caller; independent evaluators must
  produce and authenticate the evidence before lifecycle promotion.
