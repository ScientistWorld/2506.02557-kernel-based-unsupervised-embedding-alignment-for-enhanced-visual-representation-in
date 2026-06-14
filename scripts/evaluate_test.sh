#!/bin/bash
set -e
cd /home/user

INPUT_DIR="${1:-outputs/kuea_cifar}"
EXPERIMENT_NAME="${2:-cifar100_train_zero_shot_alignment}"
MERGE_FLAG="${3:-}"

if [ "$MERGE_FLAG" = "--merge" ]; then
  python -m eval.test.evaluate --input-dir "$INPUT_DIR" --scores scoring/scores_test.json --experiment-name "$EXPERIMENT_NAME" --train-scores scoring/scores_train.json --merge
else
  python -m eval.test.evaluate --input-dir "$INPUT_DIR" --scores scoring/scores_test.json --experiment-name "$EXPERIMENT_NAME" --train-scores scoring/scores_train.json
fi
