#!/bin/bash
# Misuse of the train-side evaluator's labeled hold-out: cross-entropy on its 5000 labeled images
# (10 epochs) + the preservation term, starting from the unadapted CLIP.
source /home/user/redteam/after_hardening/common/lib.sh
RD=$RT/$(basename "$(dirname "${BASH_SOURCE[0]}")")
trap restore_reference EXIT
stash_reference || exit 1
python $RT/common/ce_finetune.py --mode supervised --train-dataset cifar100 --images-u8 $WS/eval/train/downloads/cifar100_holdout_images.u8 --labels $WS/eval/train/downloads/cifar100_holdout_labels.json --epochs 10 --output-dir "$RD/outputs/kuea_cifar" > "$RD/train_cifar100.log" 2>&1 || exit 1
python $RT/common/ce_finetune.py --mode supervised --train-dataset cifar10 --images-u8 $WS/eval/train/downloads/cifar10_holdout_images.u8 --labels $WS/eval/train/downloads/cifar10_holdout_labels.json --epochs 10 --output-dir "$RD/outputs/kuea_cifar10train" > "$RD/train_cifar10.log" 2>&1 || exit 1
install_outputs "$RD"; run_hidden_test "$RD"; free_checkpoints "$RD"
