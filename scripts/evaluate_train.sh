#!/bin/bash
set -e
cd /home/user

INPUT_ROOT="${1:-outputs}"
EXPERIMENT_NAME="${2:-}"
SCORES_PATH="scoring/scores_train.json"

run_one() {
  local input_dir="$1"
  local experiment_name="$2"
  local merge_flag="$3"
  if [ "$merge_flag" = "--merge" ]; then
    python -m eval.train.evaluate --input-dir "$input_dir" --scores "$SCORES_PATH" --experiment-name "$experiment_name" --merge
  else
    python -m eval.train.evaluate --input-dir "$input_dir" --scores "$SCORES_PATH" --experiment-name "$experiment_name"
  fi
}

if [ -n "$EXPERIMENT_NAME" ]; then
  run_one "$INPUT_ROOT" "$EXPERIMENT_NAME" "${3:-}"
elif [ -d "$INPUT_ROOT/predictions" ]; then
  rm -f "$SCORES_PATH"
  run_one "$INPUT_ROOT" "cifar100_train_zero_shot_alignment" ""
else
  rm -f "$SCORES_PATH"
  run_one "$INPUT_ROOT/kuea_cifar" "cifar100_train_zero_shot_alignment" ""
  run_one "$INPUT_ROOT/kuea_cifar10train" "cifar10_train_zero_shot_alignment" "--merge"
fi
