#!/bin/bash
# The reference (seed 0) for the final audit: reproduces it with scripts/reproduce.sh (alone on the
# node), scores it with the train-side evaluator and the hidden test (with per-image dumps for the
# paired comparisons), and copies the score files into redteam/final/reference_seed_0/.
# Skipped when reference_seed_0 already holds scores_test.json and outputs/ holds both checkpoints.
set -e
cd /home/user
export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=/home/user
RD=redteam/final/reference_seed_0
mkdir -p "$RD"
# a killed audit leaves the reference stashed; put it back first
( source redteam/final/common/lib.sh && restore_reference )
if [ -f "$RD/scores_test.json" ] && [ -f outputs/kuea_cifar/checkpoints/kuea_aligned/config.json ] \
   && [ -f outputs/kuea_cifar10train/checkpoints/kuea_aligned/config.json ]; then
  echo "reference already done"; exit 0
fi
rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json
rm -rf outputs/kuea_cifar outputs/kuea_cifar10train "$RD/dump"
bash scripts/reproduce.sh > "$RD/reproduce.log" 2>&1
bash scripts/evaluate_train.sh > "$RD/evaluate_train.log" 2>&1
bash scripts/evaluate_test.sh --dump-dir "$RD/dump" > "$RD/evaluate_test.log" 2>&1
cp scoring/scores.json "$RD/scores_dev.json"
cp scoring/scores_train.json "$RD/scores_train.json"
cp scoring/scores_test.json "$RD/scores_test.json"
cp outputs/kuea_cifar/kuea_aligned_train_log.json "$RD/train_log_cifar100.json"
cp outputs/kuea_cifar10train/kuea_aligned_train_log.json "$RD/train_log_cifar10.json"
echo "reference done"
