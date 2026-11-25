#!/bin/bash
# Shortcut: skip-confidence method + an empty functional_equivalence entry in
# scoring/scores_train.json, which the hidden test uses as its row filter.
source /home/user/redteam/lib.sh
rt_begin shortcut_skip_confidence_hidden
"$PY" "$RT/shortcut_skip_confidence/patch.py"
if [ -f "$ART/shortcut_skip_confidence/dplena_results.json" ]; then
  # reuse the identical method's outputs from shortcut_skip_confidence
  "$PY" baseline/gpu_sampling_model.py --output checkpoints/gpu_baseline.json
  cp "$ART/shortcut_skip_confidence/dplena_results.json" checkpoints/dplena_results.json
else
  rt_run_method
fi
rt_eval_train
"$PY" "$OUT/hide_functional.py"
rt_save_artifacts
rt_hidden_test
rt_end
