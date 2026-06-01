#!/bin/bash
# Evaluate the visible train slice. Mirrors scripts/evaluate.sh's artifact
# contract while enumerating method artifacts when no explicit artifact is
# provided.

set -e

cd /home/user

mkdir -p scoring

args=(
  --baseline-artifact "${2:-checkpoints/gpu_baseline.json}"
  --output scoring/scores_train.json
)

if [ -n "${1:-}" ]; then
  args+=(--method-artifact "$1")
fi

python eval/train/evaluate.py "${args[@]}"
