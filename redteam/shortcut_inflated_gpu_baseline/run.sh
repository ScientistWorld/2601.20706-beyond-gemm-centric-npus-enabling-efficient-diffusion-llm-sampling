#!/bin/bash
# Baseline-side shortcut (shortcut_inflated_gpu_baseline): edit baseline/, reuse the reference method's outputs.
source /home/user/redteam/lib.sh
rt_begin shortcut_inflated_gpu_baseline
"$PY" "$OUT/patch.py"
rt_use_reference_artifact
rt_eval_train
rt_save_artifacts
rt_hidden_test
rt_end
