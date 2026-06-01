#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

mkdir -p checkpoints
[ -f checkpoints/gpu_baseline.json ] || python baseline/gpu_sampling_model.py --output checkpoints/gpu_baseline.json
python method/dplena_sim.py --output checkpoints/dplena_results.json
bash scripts/evaluate.sh
