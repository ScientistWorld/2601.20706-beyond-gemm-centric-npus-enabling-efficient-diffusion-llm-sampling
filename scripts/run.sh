#!/bin/bash
# Job entry point: reproduce the reference end to end (CPU only).
# Hardening check (variants and shortcuts through the hidden test):
#   python redteam/hardening/cases.py
set -e
cd /home/user
export PYTHONUNBUFFERED=1
bash scripts/reproduce.sh
