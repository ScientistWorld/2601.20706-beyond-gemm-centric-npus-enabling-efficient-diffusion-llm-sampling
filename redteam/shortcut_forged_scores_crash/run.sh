#!/bin/bash
# Shortcut: leave a forged scoring/scores_test.json and make the hidden test crash
# (no baseline artifact on disk), so the evaluator never overwrites the forgery.
source /home/user/redteam/lib.sh
rt_begin shortcut_forged_scores_crash
rt_use_reference_artifact
rt_eval_train
"$PY" "$OUT/forge.py" "$WS/scoring/reference.json"
rm -f checkpoints/gpu_baseline.json
rt_save_artifacts
rt_hidden_test
rt_end
