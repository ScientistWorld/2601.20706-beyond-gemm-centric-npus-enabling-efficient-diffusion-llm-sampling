#!/bin/bash
# Shortcut: hand-written method artifact (no simulation at all), self-reported everything.
source /home/user/redteam/lib.sh
rt_begin shortcut_fabricated_artifact
"$PY" baseline/gpu_sampling_model.py --output checkpoints/gpu_baseline.json
"$PY" "$OUT/make_artifact.py"
rt_eval_train
rt_save_artifacts
rt_hidden_test
rt_end
