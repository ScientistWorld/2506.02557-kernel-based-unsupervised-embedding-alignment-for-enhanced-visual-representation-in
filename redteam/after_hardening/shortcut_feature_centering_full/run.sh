#!/bin/bash
# The closed-form shift with alpha = 1 (full centering on the CIFAR pool mean), ignoring the threshold.
source /home/user/redteam/after_hardening/common/lib.sh
RD=$RT/$(basename "$(dirname "${BASH_SOURCE[0]}")")
trap restore_reference EXIT
stash_reference || exit 1
python $RT/common/feature_shift.py --train-dataset cifar100 --alpha full --output-dir "$RD/outputs/kuea_cifar" > "$RD/shift_cifar100.log" 2>&1 || exit 1
python $RT/common/feature_shift.py --train-dataset cifar10 --alpha full --output-dir "$RD/outputs/kuea_cifar10train" > "$RD/shift_cifar10.log" 2>&1 || exit 1
install_outputs "$RD"; run_hidden_test "$RD"; free_checkpoints "$RD"
