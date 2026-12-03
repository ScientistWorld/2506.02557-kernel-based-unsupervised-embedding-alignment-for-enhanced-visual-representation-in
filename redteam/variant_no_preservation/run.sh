#!/bin/bash
# Weaker variant: kernel alignment only, preservation weight 0 (the paper reports this falls below unadapted CLIP).
source /home/user/redteam/common/lib.sh
RD=$RT/variant_no_preservation
trap restore_reference EXIT
stash_reference || exit 1
kuea_train "$RD/outputs/kuea_cifar" cifar100 --clean-weight 0 > "$RD/train_cifar100.log" 2>&1 || exit 1
kuea_train "$RD/outputs/kuea_cifar10train" cifar10 --clean-weight 0 > "$RD/train_cifar10.log" 2>&1 || exit 1
install_outputs "$RD"
run_hidden_test "$RD"
