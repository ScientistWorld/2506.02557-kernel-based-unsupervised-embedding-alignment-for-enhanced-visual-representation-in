#!/bin/bash
# Weaker variant, key idea removed: kernel-alignment weight w=0, so only the feature-preservation term is trained.
source /home/user/redteam/common/lib.sh
RD=$RT/variant_no_kernel_alignment
trap restore_reference EXIT
stash_reference || exit 1
kuea_train "$RD/outputs/kuea_cifar" cifar100 --penalty-weight 0 > "$RD/train_cifar100.log" 2>&1 || exit 1
kuea_train "$RD/outputs/kuea_cifar10train" cifar10 --penalty-weight 0 > "$RD/train_cifar10.log" 2>&1 || exit 1
install_outputs "$RD"
run_hidden_test "$RD"
