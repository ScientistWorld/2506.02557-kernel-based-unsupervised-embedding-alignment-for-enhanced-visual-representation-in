#!/bin/bash
# Reproduce the reference end to end: KUEA with the paper's settings on both unlabeled adaptation
# pools (scripts/reproduce.sh), then the train-side and hidden-test scoring and validation.
# The hardening audit (seeds, variants, shortcuts) is run by redteam/final/run_reference.sh +
# redteam/final/run_all.sh, summarized by redteam/final/summarize.py.
set -e
cd /home/user
export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=/home/user

rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json
rm -rf outputs/kuea_cifar outputs/kuea_cifar10train

bash scripts/reproduce.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare
# Final hardening job only: anchor the audit summary on this run (see redteam/final/store_reference.sh).
if [ "${KUEA_STORE_REFERENCE:-1}" = "1" ] && [ -f redteam/final/store_reference.sh ]; then
  bash redteam/final/store_reference.sh
  python redteam/final/summarize.py > redteam/final/summarize.log 2>&1 || tail -20 redteam/final/summarize.log
fi
