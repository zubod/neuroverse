# NEURO CORE N1 architecture candidate decision

Status: research candidate; not a production decision.

## Proposed division of responsibilities

1. **Qwen2.5-0.5B-Instruct (existing local generative runtime):** Russian-language explanations, compact reasoning, and natural-language interaction. It remains untrusted and may propose invalid or malformed outputs.
2. **RuBERT-tiny2 (candidate N1 encoder):** a small Russian-focused encoder that classifies the current telemetry state into one of the eight allow-listed CORE tasks. It does not generate free-form actions.
3. **Deterministic CORE supervisor:** checks prerequisites, state freshness, permission, recovery/STOP priority, and action schema. It remains the only authority that can authorize execution.
4. **Signal parameter guard:** validates actual numeric intensity and node indices before any signal is applied.

This is still one NEURO CORE autonomous system, but it avoids forcing one small generative model to do every job. The task selector can be much smaller and faster than the generative runtime.

## Why evaluate RuBERT-tiny2

- 29.4M parameters; approximately 118 MB FP32 weights.
- Russian-focused BERT encoder, MIT license, pinned model revision in massive_ru_aux_manifest.json.
- Can be fine-tuned as a 60-class Russian intent classifier on the strict-filtered MASSIVE ru-RU auxiliary corpus.
- Candidate path to ONNX dynamic INT8 weights, approximately one quarter of FP32 storage in the ideal case; actual size must be measured.
- ONNX Runtime Web's WASM CPU provider could avoid reliance on WebGPU availability in iOS browsers. This is a hypothesis to test, not a proven device result.

## Why it is not yet selected

- MASSIVE's 60 general assistant intents are not the eight CORE telemetry task labels.
- A strong MASSIVE score does not prove N1 task-selection quality.
- The encoder must be compared against Qwen2.5-0.5B and existing small-model candidates on identical auxiliary splits.
- ONNX/PyTorch parity must pass, then actual iPhone latency, memory, and offline behavior must be measured.
- The final eight-class head still requires genuine reviewed NEURO CORE examples with complete provenance.

## Acceptance sequence

1. Run the strict MASSIVE filter and inspect per-intent coverage; if strict filtering removes classes, do not silently relax the criteria.
2. Train the auxiliary 60-intent classifier on train only; select checkpoints on validation only.
3. Evaluate the official test split once and preserve the result.
4. Export dynamic INT8 ONNX and require at least 95% top-1 agreement with the PyTorch checkpoint on a fixed validation sample.
5. Measure browser inference using ONNX Runtime Web/WASM on the target iPhone; compare with the current Qwen-based task-selection path.
6. Only if the encoder proves useful, initialize the N1 eight-class task head from it when real reviewed CORE data becomes available.

No MASSIVE labels are mapped into the eight N1 classes, and no auxiliary checkpoint is eligible for production activation by itself.
