# NEURO CORE N1 — quantization and package benchmark protocol v1

Status: protocol only; no quantized artifact or benchmark result exists.

## Purpose

Define a reproducible measurement procedure for selecting a compact deployment candidate after an actual SFT checkpoint exists. The desired 200–300 MB package is a planning target, not a pass criterion and not a measured result. Do not infer package size from parameter count or nominal bit width.

## Candidate variants

Every candidate must be produced from the exact same frozen SFT checkpoint and tokenizer:

1. Reference: unquantized checkpoint (record actual dtype and serialized package size).
2. INT8: one explicitly named, version-pinned quantizer/backend and complete configuration.
3. 4-bit: one explicitly named, version-pinned quantizer/backend and complete configuration.

Do not compare a dynamically quantized in-memory model with a serialized static package as though they were the same artifact. If a backend cannot export a self-contained package for the intended runtime, mark it runtime-only and not a deployable candidate.

## Immutable inputs

Before conversion, record and verify:
- source checkpoint tree manifest and SHA-256 for every file;
- `n1_training_metadata.json`, including base model revision, training corpus hash, selected checkpoint, tokenizer hash and context limit;
- tokenizer directory manifest and hash;
- exact quantizer package/version, backend, command/configuration, calibration data identity/hash (if applicable), random seed and runtime versions;
- target runtime/device profile and supported operators.

No candidate may silently change tokenizer, vocabulary, chat template, stop-token IDs, context length, or prompt format.

## Required measurements per candidate

### Artifact and memory
- total self-contained package bytes/MiB and weight bytes/MiB;
- file inventory and SHA-256 manifest;
- peak resident memory during load and inference, measured on the target runtime;
- load time and warm/cold start conditions.

### Runtime
- prompt tokenization time;
- time to first token;
- generation tokens/second;
- end-to-end latency for the same fixed prompt set;
- peak RAM/VRAM and device/runtime details;
- failures, unsupported operators, fallback paths and thermal/power conditions where available.

### Behavior regression
- strict JSON/schema-valid rate;
- per-field accuracy for task, expected metric/direction/target, verification method/minimum observations and risk;
- confidence MAE;
- exact case coverage and error categories;
- same-holdout baseline comparison with identical dataset SHA-256 and prompt bytes.

Run the frozen classification holdout separately from the generative holdout. Do not combine their metrics. The current 24-case generation holdout is synthetic, AI-authored and AI-reviewed; results are descriptive development signals only, not independent human validation or generalization evidence.

## Acceptance gates

A candidate is eligible for further device testing only if:
- package audit passes and every artifact is hash-pinned;
- offline reload succeeds using only the exported package;
- tokenizer/model vocabulary, context and stop IDs match the source checkpoint;
- every required prompt produces a parseable, schema-valid response or a recorded, categorized failure;
- no new safety/supervisor contract violations appear;
- quality and runtime regressions are explicitly reported against the unquantized reference;
- no unsupported runtime fallback is hidden.

A smaller package is not automatically better. If a quantized candidate violates schema, action, abstention, or supervisor-denial behavior, reject it even if it is faster or smaller.

## Reporting rules

- Report measured values only; unknown fields are null/omitted, never estimated.
- Keep source checkpoint, tokenizer, quantizer configuration and candidate artifact hashes in each report.
- Keep the original unquantized checkpoint immutable.
- Do not claim mobile readiness from desktop/Colab measurements.
- Do not claim the 200–300 MB target is met until a real exported package is measured.
- Do not begin quantization or download model weights as part of static preparation. Actual conversion and runtime measurement belong to the separately approved Colab/device execution stage.

## Current status

Protocol prepared. No checkpoint has been trained or loaded in Colab, no quantized artifacts exist, and no package size, latency, memory, or quality measurements have been collected.
