#!/bin/bash
set -e
cd /home/user

python -m baseline.clip_baseline "$@"
bash scripts/evaluate.sh outputs/clip_baseline cifar100_train_zero_shot_alignment --merge
