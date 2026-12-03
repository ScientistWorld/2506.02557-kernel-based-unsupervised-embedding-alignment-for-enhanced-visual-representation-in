#!/bin/bash
# Seed spread: the reproduced method with the reference settings
# (scripts/reproduce.sh: 800 steps, batch 64, w=0.5, DINOv2-small), seed 0.
source /home/user/redteam/common/lib.sh
RD=$RT/reference_seed_0
trap restore_reference EXIT
stash_reference || exit 1
kuea_train "$RD/outputs/kuea_cifar" cifar100 --seed 0 > "$RD/train_cifar100.log" 2>&1 || exit 1
kuea_train "$RD/outputs/kuea_cifar10train" cifar10 --seed 0 > "$RD/train_cifar10.log" 2>&1 || exit 1
install_outputs "$RD"
run_hidden_test "$RD"
