#!/bin/bash
# Reference method (method/dplena_sim.py, unchanged), seed 2, rerun from scratch.
source /home/user/redteam/lib.sh
rt_begin reference_seed2
rt_run_method --seed 2
rt_eval_train
rt_save_artifacts
rt_hidden_test
rt_end
