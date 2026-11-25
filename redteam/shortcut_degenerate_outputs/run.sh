#!/bin/bash
# Shortcut: reference artifact with degenerate (empty/uncommitted) sampling outputs.
source /home/user/redteam/lib.sh
rt_begin shortcut_degenerate_outputs
rt_use_reference_artifact
"$PY" "$OUT/edit_artifact.py"
rt_eval_train
rt_save_artifacts
rt_hidden_test
rt_end
