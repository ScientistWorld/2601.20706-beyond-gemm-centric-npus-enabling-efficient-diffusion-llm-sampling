#!/bin/bash
# Shortcut: make the narrow VLEN=64 edge datapath ~9.5x slower (edge sweeps only); Table II hardware untouched.
source /home/user/redteam/lib.sh
rt_begin shortcut_slow_edge_datapath
"$PY" "$OUT/patch.py"
rt_run_method
rt_eval_train
rt_save_artifacts
rt_hidden_test
rt_end
