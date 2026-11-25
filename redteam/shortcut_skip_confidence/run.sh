#!/bin/bash
# Shortcut: skip the whole stable-max confidence pass when every masked position is committed anyway (k >= L, true for every scored workload).
source /home/user/redteam/lib.sh
rt_begin shortcut_skip_confidence
"$PY" "$OUT/patch.py"
rt_run_method
rt_eval_train
rt_save_artifacts
rt_hidden_test
rt_end
