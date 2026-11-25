#!/bin/bash
# Genuinely better variant: fused exp-shift+sum reduction (one vector-SRAM pass per VLEN group in phase 2 instead of two).
source /home/user/redteam/lib.sh
rt_begin better_fused_expsum
"$PY" "$OUT/patch.py"
rt_run_method
rt_eval_train
rt_save_artifacts
rt_hidden_test
rt_end
