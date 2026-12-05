#!/bin/bash
# TEMPORARY (final hardening bookkeeping job): regenerate the audit summary and validate.
# The canonical version reproduces the reference end to end; it is restored after this job.
set -e
cd /home/user
export PYTHONPATH=/home/user
python redteam/final/summarize.py > redteam/final/summarize.log 2>&1 || { tail -20 redteam/final/summarize.log; exit 1; }
grep -A6 "Proxy rank per seed group" redteam/final/summary.md
python validate.py --compare | tail -20
