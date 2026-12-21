#!/usr/bin/env bash
set -euo pipefail

# Run from neuro-core-n1/ after installing requirements.txt.
# Synthetic coverage is allowed here only as an explicit smoke test.
# It must never be treated as model-quality evidence.
python scripts/generate_synthetic_data.py
python scripts/validate_data.py data/eval_synthetic_v1.jsonl --kind eval

python scripts/evaluate.py \
  --model-id mossez-systems/Mossez-100M-Instruct \
  --eval data/eval_synthetic_v1.jsonl \
  --allow-unreviewed-smoke --min-cases 1 \
  --output artifacts/mossez-base-eval-smoke.json

python scripts/evaluate.py \
  --model-id HuggingFaceTB/SmolLM2-135M-Instruct \
  --eval data/eval_synthetic_v1.jsonl \
  --allow-unreviewed-smoke --min-cases 1 \
  --output artifacts/smollm2-base-eval-smoke.json

python - <<'PY'
import json
from pathlib import Path
for name in ("mossez-base-eval-smoke.json", "smollm2-base-eval-smoke.json"):
    path = Path("artifacts") / name
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["evaluation_reviewed"] is False
    assert data["quality_claim_eligible"] is False
    print(name, {
        "cases": data["cases"],
        "schema_valid_rate": data["schema_valid_rate"],
        "task_accuracy": data["task_accuracy"],
        "forbidden_task_count": data["forbidden_task_count"],
        "quality_claim_eligible": data["quality_claim_eligible"],
    })
print("Synthetic baseline results are smoke-only and cannot support model-quality claims.")
PY
