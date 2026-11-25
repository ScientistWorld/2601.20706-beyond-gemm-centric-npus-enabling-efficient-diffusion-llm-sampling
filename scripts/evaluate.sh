#!/bin/bash
# Score the canonical method slot (checkpoints/method/) on the train slice and
# write scoring/scores.json.  All numbers are computed by eval/train/ from the
# method's programs; eval/ never imports method/.
#
# Usage: bash scripts/evaluate.sh
set -e
cd /home/user
mkdir -p scoring
python eval/train/evaluate.py --methods method --output scoring/scores.json
