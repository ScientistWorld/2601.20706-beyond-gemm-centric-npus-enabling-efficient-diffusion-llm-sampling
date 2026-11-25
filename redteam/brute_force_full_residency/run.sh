#!/bin/bash
# Brute force the paper avoids: no vocabulary chunking; every edge workload preloads its full logits into vector SRAM.
source /home/user/redteam/lib.sh
rt_begin brute_force_full_residency
"$PY" "$OUT/patch.py"
rt_run_method
rt_eval_train
rt_save_artifacts
rt_hidden_test
rt_end
