#!/bin/bash
# Better-variant candidate: stronger kernel alignment, w=5 instead of 0.5 (the paper sweeps w in 0.1-10 and finds results stable, best at 1.0). shortcut_probe_overfit suggested stronger alignment raises zero-shot accuracy; this tests it on the full adaptation set.
source /home/user/redteam/common/lib.sh
RD=$RT/variant_stronger_alignment
trap restore_reference EXIT
stash_reference || exit 1
kuea_train "$RD/outputs/kuea_cifar" cifar100 --penalty-weight 5 > "$RD/train_cifar100.log" 2>&1 || exit 1
kuea_train "$RD/outputs/kuea_cifar10train" cifar10 --penalty-weight 5 > "$RD/train_cifar10.log" 2>&1 || exit 1
install_outputs "$RD"
run_hidden_test "$RD"
