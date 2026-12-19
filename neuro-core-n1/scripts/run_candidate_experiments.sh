#!/usr/bin/env bash
set -euo pipefail

# Run from neuro-core-n1/ after installing requirements.txt.
# Stage 1: baseline first, before any fine-tuning.
bash scripts/run_candidate_baselines.sh

# Stage 2: create disjoint, clearly labelled synthetic coverage.
python scripts/generate_synthetic_data.py
python scripts/validate_data.py data/train_synthetic_v1.jsonl --kind train
python scripts/validate_data.py data/eval_synthetic_v1.jsonl --kind eval

# Stage 3: fine-tune each candidate on the same synthetic training set.
python scripts/train.py \
  --model-id mossez-systems/Mossez-100M-Instruct \
  --train data/train_synthetic_v1.jsonl \
  --output-dir artifacts/mossez-n1 \
  --epochs 3 --max-length 1024

python scripts/evaluate.py \
  --model-id artifacts/mossez-n1 \
  --eval data/eval_synthetic_v1.jsonl \
  --output artifacts/mossez-n1-synthetic-eval.json

python scripts/train.py \
  --model-id HuggingFaceTB/SmolLM2-135M-Instruct \
  --train data/train_synthetic_v1.jsonl \
  --output-dir artifacts/smollm2-n1 \
  --epochs 3 --max-length 1024

python scripts/evaluate.py \
  --model-id artifacts/smollm2-n1 \
  --eval data/eval_synthetic_v1.jsonl \
  --output artifacts/smollm2-n1-synthetic-eval.json

echo "Synthetic experiments completed. Compare base and tuned outputs."
echo "Synthetic metrics are not reviewed release-benchmark results."
