#!/bin/bash
set -e
cd /home/user

export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json

bash scripts/evaluate.sh outputs/kuea_cifar cifar100_train_zero_shot_alignment
bash scripts/evaluate.sh outputs/kuea_cifar10train cifar10_train_zero_shot_alignment --merge
bash scripts/evaluate_train.sh outputs
bash scripts/evaluate_test.sh outputs
python validate.py --compare
