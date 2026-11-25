#!/bin/bash
# Baseline: the standard software-softmax sampler (paper Algorithm 1,
# Method 1) on the same machine.  Programs go to checkpoints/_baseline_softmax
# (directories starting with '_' are not picked up as methods by the
# evaluators); its train-slice scores go to scoring/baseline_softmax_train.json.
# The A6000 GPU baseline is a fixed constant inside eval/ (paper Table II).
#
# Usage: bash scripts/baseline.sh
set -e
cd /home/user
python baseline/softmax_compiler.py --workloads data/workloads.json --out checkpoints/_baseline_softmax
python eval/train/evaluate.py --methods _baseline_softmax --output scoring/baseline_softmax_train.json
