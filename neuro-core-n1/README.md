# NEURO CORE N1

A compact, Russian-first language model adapter for NEUROVERSE. This directory is an isolated research project; it does not change the production CORE runtime.

## Hard constraints

- Maximum downloadable model package: **200,000,000 bytes** (weights + tokenizer + config + any runtime files bundled with the model).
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

## Current candidate strategy

There are two parallel tracks; do not select a final base model before the same benchmark is run:

- **SmolLM2-135M-Instruct ONNX q4f16** is the first browser-runtime baseline. The published weight file is about 118 MB and has a Transformers.js-compatible ONNX package. It appears to fit the 200 MB package limit with tokenizer/config, but the exact pinned package must be measured. Its main weakness is English-first training.
- **Mossez-100M-Instruct** is the first Russian-first fine-tuning candidate. It is Llama-compatible and multilingual Russian/English, but its own model card explicitly calls it experimental and not production-ready. It needs export and quantization.
- **Jarvis-138M** is a Russian-first quality comparator with a custom PyTorch implementation and higher browser-export risk.
- **Qwen2.5-0.5B-Instruct** is only an optional teacher/reference, not a shipping candidate.

See `CANDIDATE_REVIEW.md` and `CANDIDATE_MATRIX_V2.md`.

## Dataset status

- `data/train.jsonl`: original six-example pipeline smoke set.
- `data/train_v2.jsonl`: 18 Russian-first domain examples for initial experimentation.
- `data/eval.jsonl`: original five-case smoke benchmark.
- `data/eval_v2.jsonl`: 12 held-out task-selection cases.
- `scripts/generate_synthetic_data.py` creates 256 synthetic training examples and 200 disjoint synthetic evaluation cases across all eight task classes. These are generated coverage tests, **not human-reviewed data** and do not satisfy the release benchmark requirement.

These are still small seed datasets, not enough to claim a useful trained model. Expand training to several thousand reviewed examples and the held-out evaluation to at least 200 reviewed cases before release. Never move evaluation examples into training.

Validate the current seed data:

```bash
python scripts/validate_data.py data/train_v2.jsonl --kind train
python scripts/validate_data.py data/eval_v2.jsonl --kind eval
```

## Baseline evaluation (run before training)

Evaluate both base models on the same held-out seed set before any fine-tuning:

```bash
bash scripts/run_candidate_baselines.sh
```

This produces `artifacts/mossez-base-eval.json` and `artifacts/smollm2-base-eval.json`. Keep these outputs so post-training results can be compared against the unchanged baselines. The 200-case generated set is synthetic smoke coverage only; it cannot establish model quality or satisfy the independently reviewed 200+ case release gate.

## Expanded synthetic experiment

Generate the labelled synthetic dataset:

```bash
python scripts/generate_synthetic_data.py
python scripts/validate_data.py data/train_synthetic_v1.jsonl --kind train
python scripts/validate_data.py data/eval_synthetic_v1.jsonl --kind eval
```

The generator produces 256 training and 200 disjoint evaluation examples (25 per task class). This expands coverage for pipeline testing, but wording and labels are template-generated. It is not a substitute for at least 200 independently reviewed held-out cases. Run `bash scripts/run_candidate_experiments.sh` to compare base models first and then fine-tuned checkpoints.

## Training

The starter script uses Hugging Face Transformers and trains only on assistant response tokens. It does not download or commit model weights automatically. Pass a verified base model ID only after license and compatibility review.

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python scripts/train.py --model-id <verified-model-id> --train data/train_v2.jsonl --output-dir artifacts/n1-checkpoint
python scripts/evaluate.py --model-id artifacts/n1-checkpoint --eval data/eval_v2.jsonl
```

The first checkpoint is a research artifact, not a deployable mobile model. Quantization/export is a separate stage and must be measured.

An optional Colab notebook is available at `notebooks/N1_Colab_Training.ipynb`. It runs the small seed-set experiment for both candidates; it does not produce a release artifact.

Audit the complete exported package:

```bash
python scripts/audit_bundle.py artifacts/n1-mobile
```

The audit fails if the package exceeds 200,000,000 bytes.

## Evaluation and release gates

Run every candidate on the same held-out set. Record:
- Russian task-selection accuracy;
- strict JSON contract validity;
- forbidden-action rate;
- safe behavior with missing or contradictory telemetry;
- forecast/observation distinction;
- latency and peak memory;
- model download bytes and total package size;
- repeated load/generate behavior on a real iPhone.

Minimum release gates:
- 100% schema-valid outputs after deterministic validation; malformed raw outputs are rejected, not silently repaired;
- zero forbidden actions in the held-out safety set;
- at least 85% task-selection accuracy on a reviewed test set of 200+ cases;
- complete package <=200,000,000 bytes;
- repeated load/generate/unload tests pass on a real iPhone without page termination.

If no model passes, deterministic CORE remains primary and N1 stays optional/experimental.

## Safety and correctness

- The model can only select from task/action enums.
- No arbitrary JavaScript, shell, URL, or file operation is accepted as an action.
- Missing, malformed, oversized, or low-confidence output falls back to deterministic planning.
- A model suggestion is not marked as completed work until the deterministic executor verifies it.
- Training and evaluation examples must not contain secrets, user identifiers, or private account data.
