#!/bin/bash
# Genuinely better variant: phase-2 scalar stores of row r overlap the vector streaming of row r+1 (only the last row's scalar work is exposed).
source /home/user/redteam/lib.sh
rt_begin better_overlap_scalar
"$PY" "$OUT/patch.py"
rt_run_method
rt_eval_train
rt_save_artifacts
rt_hidden_test
rt_end
