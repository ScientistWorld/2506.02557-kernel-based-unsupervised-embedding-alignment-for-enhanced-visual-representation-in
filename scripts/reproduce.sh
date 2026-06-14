#!/bin/bash
set -e
cd /home/user

bash scripts/method.sh \
  --steps "${KUEA_STEPS:-400}" \
  --train-samples "${KUEA_TRAIN_SAMPLES:-10000}" \
  --eval-samples "${KUEA_EVAL_SAMPLES:-2000}" \
  --output-dir outputs/kuea_cifar

