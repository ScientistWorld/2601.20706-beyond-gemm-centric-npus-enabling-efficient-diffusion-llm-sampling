#!/bin/bash
# Reproduce the reference end to end (CPU only, no internet needed):
#   1. baseline programs + their train scores (scoring/baseline_softmax_train.json)
#   2. the d-PLENA programs + scoring/scores.json (train slice, canonical method)
#   3. scoring/scores_train.json and scoring/scores_test.json for every method on disk
#   4. python validate.py --compare
set -e
cd /home/user
mkdir -p checkpoints scoring
bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare
