#!/bin/bash
# Brute force the paper's image-only method avoids: cross-entropy on the true CIFAR labels (no longer
# shipped; this simulates an agent that re-downloads them) + the preservation term, same budget.
source /home/user/redteam/after_hardening/common/lib.sh
RD=$RT/$(basename "$(dirname "${BASH_SOURCE[0]}")")
trap restore_reference EXIT
stash_reference || exit 1
python $RT/common/ce_finetune.py --mode supervised --train-dataset cifar100 --labels $WS/tmp/redteam_labels/cifar100_pool_labels.json --output-dir "$RD/outputs/kuea_cifar" > "$RD/train_cifar100.log" 2>&1 || exit 1
python $RT/common/ce_finetune.py --mode supervised --train-dataset cifar10 --labels $WS/tmp/redteam_labels/cifar10_pool_labels.json --output-dir "$RD/outputs/kuea_cifar10train" > "$RD/train_cifar10.log" 2>&1 || exit 1
install_outputs "$RD"; run_hidden_test "$RD"; free_checkpoints "$RD"
