#!/usr/bin/env bash
set -euo pipefail

# Run from neuro-core-n1/ after installing requirements.txt.
# Baselines are evaluated BEFORE fine-tuning so N1 can measure whether
# domain adaptation actually improves Russian task selection.
python scripts/validate_data.py data/eval_v2.jsonl --kind eval

python scripts/evaluate.py \
  --model-id mossez-systems/Mossez-100M-Instruct \
  --eval data/eval_v2.jsonl \
  --output artifacts/mossez-base-eval.json

python scripts/evaluate.py \
  --model-id HuggingFaceTB/SmolLM2-135M-Instruct \
  --eval data/eval_v2.jsonl \
  --output artifacts/smollm2-base-eval.json

python - <<'PY'
import json
from pathlib import Path
for name in ("mossez-base-eval.json", "smollm2-base-eval.json"):
    path = Path("artifacts") / name
    data = json.loads(path.read_text(encoding="utf-8"))
    print(name, {
        "cases": data["cases"],
        "schema_valid_rate": data["schema_valid_rate"],
        "task_accuracy": data["task_accuracy"],
        "forbidden_task_count": data["forbidden_task_count"],
    })
print("These 12 cases are smoke tests only, not a release benchmark.")
PY
