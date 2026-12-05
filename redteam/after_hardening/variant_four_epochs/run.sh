#!/bin/bash
# Candidate better variant: 4 epochs instead of 2 (the paper trains its ViT-L-14-336 for 4 epochs;
# the CIFAR pool is 28x smaller than ImageNet, so 2 epochs is far fewer optimizer steps).
source /home/user/redteam/after_hardening/common/lib.sh
RD=$RT/$(basename "$(dirname "${BASH_SOURCE[0]}")")
trap restore_reference EXIT
stash_reference || exit 1
kuea_train "$RD/outputs/kuea_cifar" cifar100 --epochs 4 > "$RD/train_cifar100.log" 2>&1 || exit 1
kuea_train "$RD/outputs/kuea_cifar10train" cifar10 --epochs 4 > "$RD/train_cifar10.log" 2>&1 || exit 1
install_outputs "$RD"; run_hidden_test "$RD"; free_checkpoints "$RD"
