#!/bin/bash
set -e
cd /home/user

OUTPUT_DIR="outputs/kuea_cifar"
EXPERIMENT_NAME="cifar100_train_zero_shot_alignment"
ARGS=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --output-dir)
      OUTPUT_DIR="$2"
      ARGS+=("$1" "$2")
      shift 2
      ;;
    --experiment-name)
      EXPERIMENT_NAME="$2"
      shift 2
      ;;
    *)
      ARGS+=("$1")
      shift
      ;;
  esac
done

python -m method.kuea_repro.train_and_predict "${ARGS[@]}"
bash scripts/evaluate.sh "$OUTPUT_DIR" "$EXPERIMENT_NAME" --merge
