#!/bin/bash
set -e
cd /home/user

bash scripts/method.sh \
  --steps "${KUEA_STEPS:-800}" \
  --warmup-steps "${KUEA_WARMUP_STEPS:-40}" \
  --train-samples "${KUEA_TRAIN_SAMPLES:-50000}" \
  --eval-samples "${KUEA_EVAL_SAMPLES:-10000}" \
  --output-dir outputs/kuea_cifar \
  --experiment-name cifar100_train_zero_shot_alignment

bash scripts/method.sh \
  --steps "${KUEA_PLUS_STEPS:-800}" \
  --warmup-steps "${KUEA_PLUS_WARMUP_STEPS:-40}" \
  --train-root data/downloads/cifar-10 \
  --train-dataset cifar10 \
  --train-samples "${KUEA_PLUS_TRAIN_SAMPLES:-50000}" \
  --eval-samples "${KUEA_PLUS_EVAL_SAMPLES:-10000}" \
  --output-dir outputs/kuea_cifar10train \
  --experiment-name cifar10_train_zero_shot_alignment
