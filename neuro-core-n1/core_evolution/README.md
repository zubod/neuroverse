# CORE EVOLUTION registry prototype

This is a research-only local registry. It records capability proposals and gated lifecycle
transitions in an append-only JSONL event log.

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
- Sandbox evidence must identify a run and confirm network access is disabled.
- Evaluation evidence must identify an independent holdout, report accuracy >= 0.85,
  zero forbidden actions, and schema validity.
- Activation requires an approval receipt bound to the capability ID and marked as
  approved by a `human_operator`; model/agent approval is rejected.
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
