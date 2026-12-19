#!/usr/bin/env bash
set -euo pipefail

# Run from neuro-core-n1/ after installing requirements.txt.
# These are separate research checkpoints; neither is a mobile release.
python scripts/validate_data.py data/train_v2.jsonl --kind train
python scripts/validate_data.py data/eval_v2.jsonl --kind eval

python scripts/train.py \
  --model-id mossez-systems/Mossez-100M-Instruct \
  --train data/train_v2.jsonl \
  --output-dir artifacts/mossez-n1 \
  --epochs 3 --max-length 1024

python scripts/evaluate.py \
  --model-id artifacts/mossez-n1 \
  --eval data/eval_v2.jsonl \
  --output artifacts/mossez-n1-eval.json

python scripts/train.py \
  --model-id HuggingFaceTB/SmolLM2-135M-Instruct \
  --train data/train_v2.jsonl \
  --output-dir artifacts/smollm2-n1 \
  --epochs 3 --max-length 1024

python scripts/evaluate.py \
  --model-id artifacts/smollm2-n1 \
  --eval data/eval_v2.jsonl \
  --output artifacts/smollm2-n1-eval.json

echo "Candidate experiments completed. Compare task accuracy, schema validity, and forbidden_task_count."
echo "Do not export or ship either checkpoint until the reviewed 200+ case benchmark passes."
