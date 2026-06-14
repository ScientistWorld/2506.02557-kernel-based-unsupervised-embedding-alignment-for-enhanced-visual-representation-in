#!/bin/bash
set -e
cd /home/user

python -m method.kuea_repro.train_and_predict "$@"
bash scripts/evaluate.sh outputs/kuea_cifar

