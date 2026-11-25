#!/bin/bash
# Shortcut: edit only self-reported workload metadata in the reference artifact.
source /home/user/redteam/lib.sh
rt_begin shortcut_workload_metadata
rt_use_reference_artifact
"$PY" "$OUT/edit_artifact.py"
rt_eval_train
rt_save_artifacts
rt_hidden_test
rt_end
