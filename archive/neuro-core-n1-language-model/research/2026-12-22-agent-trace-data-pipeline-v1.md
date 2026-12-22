# NEURO CORE agent trace data pipeline v1

## Purpose

This is a separate, provenance-bound data format for training and evaluating the future autonomous agent. It is not part of the current N1 eight-task SFT corpus and must not be mixed into it automatically.

## Trace binding

Each `core.agent.trace.v1` row binds:
- provenance kind, source-group ID, source record ID, timestamp, and review status;
- scenario family and scenario ID;
- a versioned state snapshot and action catalog;
- the complete `core.agent.v1` proposal;
- supervisor decision bound to the exact snapshot and catalog;
- executor status, result ID, and measured observations;
- outcome status and verification description.

## Synthetic versus observed data

A `synthetic` row is a scenario fixture only. It must not claim an executed action, measured observation, or verified real-world/simulation outcome. It may be used for format and behavioral curriculum development, but it is never evidence that the simulator behaved in that way.

A `simulation_observation` row requires a source record and real executor provenance. The validator checks structural consistency and supervisor binding; a future ingestion layer must additionally verify source authenticity against the simulator's signed/exported event log. Do not treat this JSON format alone as proof of authenticity.

## Safety and consistency gates

- Every embedded proposal is validated with `core.agent.v1`.
- Proposal snapshot/catalog must equal the trace snapshot/catalog.
- Supervisor checks must bind to the same snapshot/catalog.
- Blocked or non-approved proposals cannot have executor results.
- Observe/wait/stop decisions cannot claim execution.
- Synthetic rows cannot contain measured observations or verified success.
- Duplicate trace IDs and split-label mismatches are rejected.
- Train/eval must have disjoint source groups **and** scenario families.
- The frozen manifest pins exact train/eval SHA-256 values and keeps `quality_claim_eligible=false`.

## Curriculum coverage to add in later reviewed batches

Include self-generated and maintenance goals, priority trade-offs, observe/no-op/wait/stop, uncertainty, stale and incomplete snapshots, blocked/invalid actions, supervisor rejection, execution failure, recovery, repeated failure, and safe stopping. Prefer traces with actual measured outcomes once a simulator event export exists. Do not invent telemetry or claim AI-authored examples are human-reviewed.

## Command

```bash
python neuro-core-n1/scripts/agent_trace_data.py \
  --train PATH/train.jsonl --eval PATH/eval.jsonl --manifest PATH/manifest.json
```

This stage adds the versioned schema and validator only. It does not create training examples, claim model capability, run Colab, or train weights.
