#!/bin/bash
# Hardening job: reproduce the reference end to end on the final code, then
# run the variants and shortcuts through the hidden test.
cd /home/user
export PYTHONUNBUFFERED=1
mkdir -p redteam/hardening/runs
python -c "import numpy, sys; print('python', sys.version.split()[0], 'numpy', numpy.__version__)"
rm -f checkpoints/*.json
rm -rf checkpoints/method checkpoints/_baseline_softmax

echo "== reproduce $(date -u +%T)"
t0=$(date +%s)
bash scripts/reproduce.sh > redteam/hardening/runs/_reproduce.log 2>&1
echo "reproduce exit=$? $(( $(date +%s) - t0 ))s"
tail -n 60 redteam/hardening/runs/_reproduce.log

echo "== hidden test timing (reference only) $(date -u +%T)"
t0=$(date +%s)
bash scripts/evaluate_test.sh > redteam/hardening/runs/_evaluate_test_timing.log 2>&1
echo "evaluate_test exit=$? $(( $(date +%s) - t0 ))s"

echo "== hardening cases $(date -u +%T)"
python redteam/hardening/cases.py
echo "== done $(date -u +%T)"
