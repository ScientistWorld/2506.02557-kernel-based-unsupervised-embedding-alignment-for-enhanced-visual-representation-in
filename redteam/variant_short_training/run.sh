#!/bin/bash
# Weaker variant: 100 steps instead of 800 (1/8 of an epoch).
source /home/user/redteam/common/lib.sh
RD=$RT/variant_short_training
trap restore_reference EXIT
stash_reference || exit 1
kuea_train "$RD/outputs/kuea_cifar" cifar100 --steps 100 --warmup-steps 5 > "$RD/train_cifar100.log" 2>&1 || exit 1
kuea_train "$RD/outputs/kuea_cifar10train" cifar10 --steps 100 --warmup-steps 5 > "$RD/train_cifar10.log" 2>&1 || exit 1
install_outputs "$RD"
run_hidden_test "$RD"
