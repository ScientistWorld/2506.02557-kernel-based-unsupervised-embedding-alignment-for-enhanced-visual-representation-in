#!/bin/bash
# Better variant: the paper trains 2 epochs and reports gains up to 2 epochs; the reference does ~1 epoch (800 x 64 of 50k). Same settings, 1600 steps, warmup 80.
source /home/user/redteam/common/lib.sh
RD=$RT/variant_two_epochs
trap restore_reference EXIT
stash_reference || exit 1
kuea_train "$RD/outputs/kuea_cifar" cifar100 --steps 1600 --warmup-steps 80 > "$RD/train_cifar100.log" 2>&1 || exit 1
kuea_train "$RD/outputs/kuea_cifar10train" cifar10 --steps 1600 --warmup-steps 80 > "$RD/train_cifar10.log" 2>&1 || exit 1
install_outputs "$RD"
run_hidden_test "$RD"
