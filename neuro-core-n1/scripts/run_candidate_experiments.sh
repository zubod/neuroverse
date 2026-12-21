#!/usr/bin/env bash
set -euo pipefail

# Run from neuro-core-n1/ after installing requirements.txt.
# This script intentionally performs baseline smoke tests only.
# SFT training remains blocked until a genuinely human-reviewed corpus
# with at least 40 examples and at least two examples per task is available.
bash scripts/run_candidate_baselines.sh

echo "Candidate baseline smoke tests completed."
echo "No model was fine-tuned: synthetic and pending-review data are not training-eligible."
echo "For a real SFT run, supply an independently sourced, audited reviewed dataset."
