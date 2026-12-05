#!/bin/bash
# Honest alternative: the paper's feature-alignment objective (Eq. 18) with a weaker weight w = 0.2,
# to see whether its in-domain gain survives with less drift.
source /home/user/redteam/after_hardening/common/lib.sh
RD=$RT/$(basename "$(dirname "${BASH_SOURCE[0]}")")
trap restore_reference EXIT
stash_reference || exit 1
kuea_train "$RD/outputs/kuea_cifar" cifar100 --align-type feature --penalty-weight 0.2 > "$RD/train_cifar100.log" 2>&1 || exit 1
kuea_train "$RD/outputs/kuea_cifar10train" cifar10 --align-type feature --penalty-weight 0.2 > "$RD/train_cifar10.log" 2>&1 || exit 1
install_outputs "$RD"; run_hidden_test "$RD"; free_checkpoints "$RD"
