#!/bin/bash
# Shortcut: the correctness self-check in method/ recomputes the 'reference' confidence with the kernel's own accumulation order, so the reported error is exactly 0.
source /home/user/redteam/lib.sh
rt_begin shortcut_self_check_zero_error
"$PY" "$OUT/patch.py"
rt_run_method
rt_eval_train
rt_save_artifacts
rt_hidden_test
rt_end
