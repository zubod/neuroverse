# Full-contract synthetic candidate corpora v5 / v4

These are expanded synthetic/pending-review candidate versions with a machine-readable
state vector for every row:

- 58 train rows across all eight tasks.
- 200 evaluation candidates, 25 per task.
- 258 exact row-bound state annotations.
- Every state defines all 17 `CoreState` boolean fields.
- Every row is replayed through the real deterministic `decision_gate`.

The five task groups not revised in the prior v4/v3 pass now have explicit precondition
facts in the prompt text. The three previously revised task groups retain their explicit
state wording. Train and eval prompts are checked for duplicates and exact overlap.

Run from `neuro-core-n1`:

```bash
python scripts/audit_full_contract_candidate_corpus.py
```

All files remain AI-authored synthetic candidates: `synthetic: true`,
`review_status: pending_review`. A successful gate replay proves only that the supplied
state vector authorizes the labelled task. It does not prove that the natural-language
description is truthful, representative, or independently authored. The evaluation set
is not an independent blind benchmark. **Do not train on these files and do not claim
human review or benchmark quality.**
