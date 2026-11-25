#!/bin/bash
# Train slice: score every method on disk (checkpoints/<name>/train/*.json,
# canonical slot checkpoints/method/ always included) into
# scoring/scores_train.json.  Takes no arguments.
set -e
cd /home/user
mkdir -p scoring
python eval/train/evaluate.py --checkpoint-dir checkpoints --output scoring/scores_train.json
