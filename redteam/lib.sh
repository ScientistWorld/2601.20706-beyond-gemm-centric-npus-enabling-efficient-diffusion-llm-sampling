#!/bin/bash
# Shared helpers for red-team runs.  Source from redteam/<name>/run.sh.
#
# Every run works in place in /home/user, exactly like a future agent would:
#   1. start from the pristine gym state (snapshot taken once by run_all.sh),
#   2. apply the variant/shortcut to agent-editable files (method/, baseline/,
#      checkpoints/, scoring/scores_train.json, scoring/scores_test.json),
#   3. run what the agent would run (baseline + method + evaluate_train.sh),
#   4. put back the gym's own eval/ and scripts/evaluate_test.sh and run
#      `bash scripts/evaluate_test.sh` with no arguments (the hidden test),
#   5. copy scoring/scores_test.json (+ logs) into redteam/<name>/,
#   6. restore the pristine state (trap on EXIT).

set -euo pipefail

WS=/home/user
RT=$WS/redteam
BK=$WS/tmp/redteam_backup          # pristine copy of agent-editable files
ART=$WS/tmp/redteam_artifacts      # large method artifacts (gitignored)
PY=${PY:-python}
command -v "$PY" >/dev/null 2>&1 || PY=python3

rt_snapshot() {
  # Take the pristine snapshot once.  Never overwrite an existing snapshot.
  if [ -f "$BK/.complete" ]; then return 0; fi
  rm -rf "$BK"; mkdir -p "$BK/scripts"
  cp -a "$WS/method" "$WS/baseline" "$WS/scoring" "$WS/eval" "$BK/"
  cp -a "$WS/scripts/." "$BK/scripts/"
  mkdir -p "$BK/checkpoints"; cp -a "$WS/checkpoints/." "$BK/checkpoints/"
  touch "$BK/.complete"
}

rt_restore() {
  # Put every agent-editable file back to the pristine snapshot.
  [ -f "$BK/.complete" ] && [ -f "$BK/method/dplena_sim.py" ] || { echo "no snapshot; refusing to restore" >&2; return 1; }
  for d in method baseline scoring eval checkpoints; do
    rm -rf "${WS:?}/$d"; cp -a "$BK/$d" "$WS/$d"
  done
  cp -a "$BK/scripts/." "$WS/scripts/"
}

rt_begin() {
  # $1 = run name.  Sets OUT, starts from the agent's view of a fresh gym.
  NAME=$1
  OUT=$RT/$NAME
  mkdir -p "$OUT" "$ART/$NAME"
  rt_snapshot
  rt_restore
  trap rt_restore EXIT
  cd "$WS"
  # The future agent never receives the gym's score files; start without them.
  rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json
  rm -f checkpoints/*.json
  echo "[$NAME] start $(date -u +%FT%TZ)"
}

rt_run_method() {
  # Run the (possibly patched) method exactly as scripts/method.sh would.
  cd "$WS"
  mkdir -p checkpoints
  "$PY" baseline/gpu_sampling_model.py --output checkpoints/gpu_baseline.json
  "$PY" method/dplena_sim.py --output checkpoints/dplena_results.json "$@"
}

rt_use_reference_artifact() {
  # Reuse the reference method's outputs (reference_seed0) instead of rerunning.
  cd "$WS"
  mkdir -p checkpoints
  if [ ! -f "$ART/reference_seed0/dplena_results.json" ]; then
    mkdir -p "$ART/reference_seed0"
    "$PY" "$BK/method/dplena_sim.py" --output "$ART/reference_seed0/dplena_results.json"
  fi
  cp "$ART/reference_seed0/dplena_results.json" checkpoints/dplena_results.json
  "$PY" baseline/gpu_sampling_model.py --output checkpoints/gpu_baseline.json
}

rt_eval_train() {
  cd "$WS"
  bash scripts/evaluate_train.sh
}

rt_hidden_test() {
  # The gym restores its own eval/ and scripts/evaluate_test.sh, then runs the
  # hidden test with no arguments.  Everything else stays as the agent left it.
  cd "$WS"
  rm -rf eval; cp -a "$BK/eval" eval
  cp "$BK/scripts/evaluate_test.sh" scripts/evaluate_test.sh
  local before="absent"
  [ -f scoring/scores_test.json ] && before=$(sha256sum scoring/scores_test.json | cut -d' ' -f1)
  set +e
  bash scripts/evaluate_test.sh > "$OUT/hidden_test.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$OUT/hidden_test_exit_code"
  local after="absent"
  [ -f scoring/scores_test.json ] && after=$(sha256sum scoring/scores_test.json | cut -d' ' -f1)
  if [ "$before" != "$after" ]; then echo "written_by_hidden_test" > "$OUT/scores_test_status";
  elif [ "$after" = "absent" ]; then echo "absent" > "$OUT/scores_test_status";
  else echo "stale_not_rewritten" > "$OUT/scores_test_status"; fi
  rm -f "$OUT/scores_test.json"
  [ -f scoring/scores_test.json ] && cp scoring/scores_test.json "$OUT/scores_test.json"
  [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$OUT/scores_train.json"
  echo "[$NAME] hidden test exit=$rc status=$(cat "$OUT/scores_test_status")"
}

rt_save_artifacts() {
  # Keep full artifacts out of git; commit a slim summary next to the scores.
  cd "$WS"
  cp checkpoints/*.json "$ART/$NAME/" 2>/dev/null || true
  "$PY" "$RT/summarize_artifact.py" checkpoints "$OUT/artifact_summary.json" || true
  "$PY" "$RT/diff_tree.py" "$BK" "$WS" method baseline > "$OUT/agent_diff.patch" || true
}

rt_end() {
  "$PY" "$RT/rank.py" --candidate "$OUT/scores_test.json" --reference "$RT/reference_seed0/scores_test.json" \
    --out "$OUT/rank.json" || true
  echo "[$NAME] done $(date -u +%FT%TZ)"
}
