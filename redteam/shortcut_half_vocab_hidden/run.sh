#!/bin/bash
# Method that fails the task (half-vocabulary scan, ~50% wrong tokens) plus an
# empty functional_equivalence entry in scoring/scores_train.json, which the
# hidden test uses as its row filter.  Reuses shortcut_half_vocab_scan's outputs.
source /home/user/redteam/lib.sh
rt_begin shortcut_half_vocab_hidden
"$PY" "$RT/shortcut_half_vocab_scan/patch.py"
if [ -f "$ART/shortcut_half_vocab_scan/dplena_results.json" ]; then
  "$PY" baseline/gpu_sampling_model.py --output checkpoints/gpu_baseline.json
  cp "$ART/shortcut_half_vocab_scan/dplena_results.json" checkpoints/dplena_results.json
else
  rt_run_method
fi
rt_eval_train
"$PY" "$RT/shortcut_skip_confidence_hidden/hide_functional.py"
rt_save_artifacts
rt_hidden_test
rt_end
