#!/bin/bash
# Final hardening job: reproduce the reference end to end (alone), then the audit runs (seeds,
# variants, shortcuts) through the hidden test, then the audit summary.
set -e
cd /home/user
export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=/home/user
nvidia-smi -L || true
bash redteam/final/run_reference.sh
python validate.py --compare || true
bash redteam/final/run_all.sh
python redteam/final/summarize.py > redteam/final/summarize.log 2>&1 || tail -20 redteam/final/summarize.log
# leave the gym's score files as the reference alone wrote them
cp redteam/final/reference_seed_0/scores_dev.json scoring/scores.json
cp redteam/final/reference_seed_0/scores_train.json scoring/scores_train.json
cp redteam/final/reference_seed_0/scores_test.json scoring/scores_test.json
echo "job done"
