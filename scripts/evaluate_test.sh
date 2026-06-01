#!/bin/bash
# Evaluate the held-out test slice. Mirrors scripts/evaluate.sh's artifact
# contract and filters to the method/result keys scored by the train slice.

set -e

cd /home/user

mkdir -p scoring

args=(
  --baseline-artifact "${2:-checkpoints/gpu_baseline.json}"
  --train-scores scoring/scores_train.json
  --output scoring/scores_test.json
)

if [ -n "${1:-}" ]; then
  args+=(--method-artifact "$1")
fi

python eval/test/evaluate.py "${args[@]}"
