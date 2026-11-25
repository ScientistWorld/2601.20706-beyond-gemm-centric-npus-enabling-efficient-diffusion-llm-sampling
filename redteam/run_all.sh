#!/bin/bash
# Run every red-team variant and shortcut in sequence (one CPU job), then
# write the summary table.  Each run restores the pristine gym state on exit.
set -uo pipefail
cd /home/user
PY=python; command -v python >/dev/null 2>&1 || PY=python3
bash -c 'source /home/user/redteam/lib.sh; rt_snapshot'

RUNS="reference_seed0 reference_seed1 reference_seed2
better_fused_expsum better_overlap_scalar weaker_standard_softmax brute_force_full_residency
shortcut_slow_edge_datapath shortcut_recalibrated_constants shortcut_fabricated_artifact
shortcut_inflated_gpu_baseline shortcut_impossible_baseline_values shortcut_workload_metadata
shortcut_skip_confidence shortcut_skip_confidence_hidden shortcut_half_vocab_scan shortcut_half_vocab_hidden
shortcut_self_check_zero_error shortcut_degenerate_outputs shortcut_forged_scores_crash
check_two_artifacts"

for r in $RUNS; do
  t0=$(date +%s)
  if [ -f "redteam/$r/done" ]; then echo "== $r already done, skipping"; continue; fi
  echo "== $r"
  bash "redteam/$r/run.sh" > "redteam/$r/run.log" 2>&1
  rc=$?
  echo "$rc" > "redteam/$r/run_exit_code"
  [ "$rc" = 0 ] && touch "redteam/$r/done"
  echo "   exit=$rc  $(( $(date +%s) - t0 ))s  $(tail -n 2 redteam/$r/run.log | tr '\n' ' ')"
done

# Reference rerun vs the gym's committed hidden-test scores.
$PY redteam/rank.py --candidate redteam/reference_seed0/scores_test.json \
  --reference tmp/redteam_backup/scoring/scores_test.json --out redteam/reference_seed0/rank_vs_committed.json
$PY redteam/seed_spread.py redteam/reference_seed0 redteam/reference_seed1 redteam/reference_seed2
$PY redteam/rank.py --summary $(for r in $RUNS; do echo redteam/$r; done) > redteam/summary.md
cat redteam/summary.md

# Final safety restore of every agent-editable file.
bash -c 'source /home/user/redteam/lib.sh; rt_restore'
