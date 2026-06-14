#!/bin/bash
set -e
cd /home/user

bash scripts/method.sh \
  --steps "${KUEA_STEPS:-800}" \
  --warmup-steps "${KUEA_WARMUP_STEPS:-40}" \
  --train-samples "${KUEA_TRAIN_SAMPLES:-50000}" \
  --eval-samples "${KUEA_EVAL_SAMPLES:-10000}" \
  --output-dir outputs/kuea_cifar
