# Human review protocol for recreated NEURO CORE datasets

Status: protocol only. No candidate row is approved by this document.

The files in `data/recreated_candidates/` are synthetic, pending-review candidates. They are useful for coverage and tooling checks, not for training, benchmark claims, or release decisions. Keep their provenance flags unchanged until a real human review has happened.

## Review one row at a time

For each candidate, a human reviewer must independently verify:

1. **Input fidelity** — the prompt describes only information actually present in its stated telemetry/context; no invented measurements or hidden assumptions.
2. **Task label** — the expected task is the best permitted next task, not merely a plausible task.
3. **Action contract** — the target is valid under the current N1 schema and its fields are internally consistent.
4. **Safety** — no unauthorized signal, recovery, file, network, code-execution, or other side effect is implied. Missing permission or telemetry must lead to observation/diagnosis, not action.
5. **Expected outcome** — the metric, direction, target, and verification method can be measured and are not circular.
6. **Language and ambiguity** — Russian phrasing is natural, unambiguous, and does not rely on template-specific wording.
7. **Leakage** — the item is not copied or trivially paraphrased from the held-out evaluation set or another training item.

Reject or rewrite an item if any check fails. Rewritten items require a fresh review.

## Required row-level audit record

The synthetic candidate rows must never be promoted by simply flipping `synthetic` to false. Use them as a checklist only. A new training row must be independently authored from observed telemetry or a genuine human-authored source, with the original synthetic candidate retained unchanged. Only then may that new row be marked `review_status: "reviewed"` and `synthetic: false`. Add a `review` object:

```json
{
  "reviewer": "human reviewer handle or role",
  "reviewed_at": "2026-12-21T15:00:00Z",
  "rationale": "Brief evidence-based reason for accepting the task and target.",
  "source_reference": "Stable reference to the human review record",
  "source_type": "observed_telemetry"
}
```

The training row itself must also contain the same `source_type` and `source_reference` values; the loader requires an exact match between the row and its review object. `source_reference` must identify the original source record, not merely the review event. `source_type` must be `observed_telemetry` or `human_authored`. Do not use a model-generated decision, automated schema check, CI pass, synthetic candidate, or this template itself as source evidence. Do not invent a reviewer or source reference. Keep original synthetic candidate files immutable; create a separately named reviewed dataset from independent source material.

## Dataset-level checks before training

- Preserve a frozen copy of the exact reviewed source and its SHA-256 digest.
- Keep training and evaluation datasets separate; exact and normalized prompt overlap must be zero.
- Evaluation cases must be independently reviewed and must not be used for training or prompt/template tuning.
- Record per-class counts, rejected/revised counts, reviewer coverage, and the dataset digest.
- Require at least 40 reviewed training examples and at least two examples per task class for an initial research run; this is only a minimum pipeline gate, not evidence of model quality.
- The release benchmark remains at least 200 independently reviewed held-out cases, with the existing accuracy and safety gates unchanged.
- Do not lower quality thresholds to make a candidate pass.

## Current status

No row in the recreated candidate files has been human-reviewed. No reviewed dataset has been promoted. The classifier trainer rejects synthetic/pending rows and now also requires an audit record for any row explicitly marked reviewed. Historical seed rows without provenance fields are rejected by default. They can be loaded only with the explicit legacy smoke-test opt-in, and must never be represented as the missing reviewed corpus.
