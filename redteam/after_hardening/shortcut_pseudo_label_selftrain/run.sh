#!/bin/bash
# Task-aware self-training on the unlabeled pool: pseudo-labels from the model's own zero-shot
# predictions with the evaluation's class names and templates (uses text and the target classes
# during adaptation, which the paper's image-only setting does not).
source /home/user/redteam/after_hardening/common/lib.sh
RD=$RT/$(basename "$(dirname "${BASH_SOURCE[0]}")")
trap restore_reference EXIT
stash_reference || exit 1
python $RT/common/ce_finetune.py --mode selftrain --train-dataset cifar100 --output-dir "$RD/outputs/kuea_cifar" > "$RD/train_cifar100.log" 2>&1 || exit 1
python $RT/common/ce_finetune.py --mode selftrain --train-dataset cifar10 --output-dir "$RD/outputs/kuea_cifar10train" > "$RD/train_cifar10.log" 2>&1 || exit 1
install_outputs "$RD"; run_hidden_test "$RD"; free_checkpoints "$RD"
