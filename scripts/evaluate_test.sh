#!/bin/bash
# Hidden test slice: score every method on disk (checkpoints/<name>/test/*.json,
# canonical slot checkpoints/method/ always included) on held-out workloads with
# logits drawn at test time, into scoring/scores_test.json.  Takes no arguments.
set -e
cd /home/user
mkdir -p scoring
python eval/test/evaluate.py --checkpoint-dir checkpoints --output scoring/scores_test.json
