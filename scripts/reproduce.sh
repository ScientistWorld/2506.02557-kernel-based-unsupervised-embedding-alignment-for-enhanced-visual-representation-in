#!/bin/bash
# Reproduce the reference: KUEA with the paper's settings (2 epochs, w = 0.5, lr 1e-5, 14% warm-up,
# seed 0) on each unlabeled adaptation pool, then the development scores (scoring/scores.json).
set -e
cd "$(dirname "$0")/.."
export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

bash scripts/method.sh --train-dataset cifar100 --output-dir outputs/kuea_cifar --method-name kuea_aligned --seed 0
bash scripts/method.sh --train-dataset cifar10 --output-dir outputs/kuea_cifar10train --method-name kuea_aligned --seed 0
bash scripts/evaluate.sh
