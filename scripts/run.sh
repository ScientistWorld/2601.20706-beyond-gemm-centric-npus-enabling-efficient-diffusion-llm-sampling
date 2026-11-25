#!/bin/bash
# Regenerate the reference scores (Figure 5 SRAM now in bytes) and rerun the
# hardening cases through the hidden test.
cd /home/user
export PYTHONUNBUFFERED=1
rm -rf checkpoints/method checkpoints/_baseline_softmax
bash scripts/reproduce.sh > redteam/hardening/results/_reproduce.log 2>&1
echo "reproduce exit=$?"
tail -n 30 redteam/hardening/results/_reproduce.log
python redteam/hardening/cases.py
