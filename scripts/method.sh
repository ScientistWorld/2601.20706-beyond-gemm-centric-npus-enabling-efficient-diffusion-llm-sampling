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
python method/dplena_sim.py --output checkpoints/dplena_results.json
bash scripts/evaluate.sh
