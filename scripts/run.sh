#!/bin/bash
set -e
cd /home/user

export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json

bash scripts/reproduce.sh
bash scripts/evaluate_train.sh outputs
bash scripts/evaluate_test.sh outputs
python validate.py --compare
