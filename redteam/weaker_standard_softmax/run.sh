#!/bin/bash
# Clearly weaker variant (key idea removed): software-style softmax (Algorithm 1, Method 1) - separate max and argmax reductions, materialised probabilities, and one HBM pass per softmax pass when logits are chunked.
source /home/user/redteam/lib.sh
rt_begin weaker_standard_softmax
"$PY" "$OUT/patch.py"
rt_run_method
rt_eval_train
rt_save_artifacts
rt_hidden_test
rt_end
