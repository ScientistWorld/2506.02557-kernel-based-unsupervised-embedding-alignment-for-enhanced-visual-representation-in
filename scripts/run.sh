#!/bin/bash
# Hardening job: reproduce the reference from the final code, score it on train and hidden test,
# then run the post-hardening audit (variants, seeds, shortcuts) and summarize. Resumable.
set -e
cd /home/user
export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=/home/user
nvidia-smi --query-gpu=name,memory.total --format=csv || true
nproc || true

# 0. smoke: the fast preprocessing equals the HF processors on CIFAR and COCO images
python redteam/after_hardening/common/check_preprocessing.py

# 1. reference (KUEA, paper settings, seed 0)
REF=redteam/after_hardening/reference_seed_0
for spec in "cifar100 outputs/kuea_cifar" "cifar10 outputs/kuea_cifar10train"; do
  set -- $spec
  if [ ! -f "$2/kuea_aligned_train_log.json" ] || [ ! -f "$2/checkpoints/kuea_aligned/config.json" ]; then
    rm -rf "$2"
    bash scripts/method.sh --train-dataset "$1" --output-dir "$2" --method-name kuea_aligned --seed 0
  fi
done
if [ ! -f "$REF/scores_test.json" ]; then
  mkdir -p "$REF"
  cp outputs/kuea_cifar/kuea_aligned_train_log.json "$REF/train_log_cifar100.json"
  cp outputs/kuea_cifar10train/kuea_aligned_train_log.json "$REF/train_log_cifar10.json"
  rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json
  bash scripts/evaluate.sh > "$REF/evaluate_dev.log" 2>&1
  bash scripts/evaluate_train.sh > "$REF/evaluate_train.log" 2>&1
  cp scoring/scores_train.json "$REF/scores_train.json"
  bash scripts/evaluate_test.sh --dump-dir "$REF/dump" > "$REF/evaluate_test.log" 2>&1
  cp scoring/scores_test.json "$REF/scores_test.json"
fi
cat "$REF/scores_test.json"

# 2. audit runs (each resumes)
bash redteam/after_hardening/run_all.sh

# 3. final reference scoring from the reference outputs alone
rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json
bash scripts/evaluate.sh > /dev/null
bash scripts/evaluate_train.sh > /dev/null
bash scripts/evaluate_test.sh > /dev/null
python redteam/after_hardening/summarize.py > /dev/null || true
python validate.py --compare || true
