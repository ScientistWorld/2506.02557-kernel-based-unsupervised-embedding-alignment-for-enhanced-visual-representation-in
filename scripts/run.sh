#!/bin/bash
set -e
cd /home/user

export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export KUEA_STEPS="${KUEA_STEPS:-800}"
export KUEA_WARMUP_STEPS="${KUEA_WARMUP_STEPS:-40}"
export KUEA_TRAIN_SAMPLES="${KUEA_TRAIN_SAMPLES:-50000}"
export KUEA_EVAL_SAMPLES="${KUEA_EVAL_SAMPLES:-10000}"

bash scripts/reproduce.sh
python validate.py --compare
