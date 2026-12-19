# NEURO CORE N1

A compact, Russian-first language model adapter for NEUROVERSE. This directory is an isolated research project; it does not change the production CORE runtime.

## Hard constraints

- Maximum packaged model bundle: **200 MB** (weights + tokenizer + config + runtime-specific metadata).
- Target languages: Russian first, English second.
- Target context: 1,024 tokens initially; evaluate 2,048 only if memory permits.
- No image, audio, video, general-purpose coding, or long-form chat capability.
- The model proposes structured plans. It never executes actions directly.
- The deterministic CORE validates every response and remains functional when N1 is absent or fails.

## Intended capabilities

1. Read a compact telemetry snapshot.
2. Select one useful next task from an allow-list.
3. Produce a short hypothesis and measurable expected outcome.
4. Suggest a bounded experiment.
5. Compare forecast and observed result.
6. Classify a failure and suggest a safe recovery action.
7. Emit one strict JSON object matching `schemas/core_action.schema.json`.

## Candidate strategy

The initial candidate set is Mossez-100M-Instruct, Jarvis-138M, SmolLM2-135M-Instruct, and Qwen2.5-0.5B-Instruct as a possible teacher/reference model. Candidate selection is not final until the same Russian task benchmark is run against each candidate and license, tokenizer, architecture, and export compatibility are checked.

Do not average or merge weights from different architectures. Distill behavior through curated examples instead.

## Size accounting

The 200 MB limit applies to the complete downloadable bundle, not just the weight file. Every release must publish:
- exact weight file size;
- tokenizer and config size;
- runtime/WASM size if bundled with the model;
- total compressed and uncompressed size;
- peak memory during load and inference on a real iPhone.

A model that fits the file-size budget but exceeds iPhone memory limits does not pass.

## Project stages

- [x] Isolated Git branch created: `feature/neuro-core-n1`.
- [x] Initial task taxonomy, JSON contract, and seed dataset created.
- [ ] Verify candidate repositories, licenses, and tokenizer formats.
- [ ] Build a balanced Russian-first training and held-out evaluation corpus.
- [ ] Benchmark candidates on the held-out corpus.
- [ ] Fine-tune the selected base model.
- [ ] Quantize and export to a browser-compatible format.
- [ ] Verify total bundle <= 200 MB.
- [ ] Run mobile load, memory, latency, and quality tests.
- [ ] Integrate behind an optional feature flag in Preview only.

## Training

The starter training script uses Hugging Face Transformers and a JSONL instruction dataset. It does not download or commit model weights automatically. Pass a verified base model ID only after license and compatibility review.

Example:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python scripts/train.py --model-id <verified-model-id> --train data/train.jsonl --output-dir artifacts/n1-checkpoint
```

The first checkpoint is a research artifact, not a deployable mobile model. Quantization/export is a separate stage and must be measured.

## Safety and correctness

- The model can only select from task/action enums.
- No arbitrary JavaScript, shell, URL, or file operation is accepted as an action.
- Missing, malformed, oversized, or low-confidence output falls back to deterministic planning.
- A model suggestion is not marked as completed work until the deterministic executor verifies it.
- Training and evaluation examples must not contain secrets, user identifiers, or private account data.
