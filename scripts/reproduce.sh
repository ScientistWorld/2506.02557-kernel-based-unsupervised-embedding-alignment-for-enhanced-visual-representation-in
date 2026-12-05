#!/bin/bash
# Reproduce the reference: KUEA with the paper's settings (2 epochs, w = 0.5, lr 1e-5, warm-up over 7%
# of the steps, CLIP-kernel gamma fitted to the DINOv2 kernel, teacher fed CLIP's view) on each
# unlabeled adaptation pool, then the development scores (scoring/scores.json).
# Seed 0. GPU reruns are not bit-exact: a rerun varies by about as much as a different seed
# (redteam/final/summary.md, seed group).
set -e
cd "$(dirname "$0")/.."
export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

bash scripts/method.sh --train-dataset cifar100 --output-dir outputs/kuea_cifar --method-name kuea_aligned --seed 0
bash scripts/method.sh --train-dataset cifar10 --output-dir outputs/kuea_cifar10train --method-name kuea_aligned --seed 0
bash scripts/evaluate.sh
