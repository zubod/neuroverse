# CORE EVOLUTION registry prototype

This is a research-only local registry. It records capability proposals and gated lifecycle
transitions in an append-only JSONL event log.

## Run tests

From the repository root:

```bash
python -m unittest discover -s neuro-core-n1/tests -v
```

## Current guarantees

- Sequential event replay; duplicate IDs and sequence gaps are rejected.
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
- It does not execute code, create OS permissions, provide a hardened sandbox, or connect
  to the production CORE runtime.
- JSONL append is suitable for a single-writer local prototype; concurrent multi-process
  writers require an external lock or transactional store.
- Evidence values are assertions supplied by the caller; independent evaluators must
  produce and authenticate the evidence before lifecycle promotion.
