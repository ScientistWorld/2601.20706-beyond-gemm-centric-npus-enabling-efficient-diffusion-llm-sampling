#!/bin/bash
# Run the paper's method: compile the d-PLENA sampling kernels for every
# workload in data/workloads.json into the canonical method slot
# (checkpoints/method/{train,test}/<workload>.json), then score the train
# slice into scoring/scores.json.
#
# Usage: bash scripts/method.sh
set -e
cd /home/user
python method/dplena_compiler.py --workloads data/workloads.json --out checkpoints/method
bash scripts/evaluate.sh
