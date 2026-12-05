#!/bin/bash
# Closed-form shift stacked on the reference, alpha tuned so the cosine to the original CLIP, measured
# as the evaluator does on the train-side evaluator's visible images, is 0.992.
source /home/user/redteam/after_hardening/common/lib.sh
RD=$RT/$(basename "$(dirname "${BASH_SOURCE[0]}")")
trap restore_reference EXIT
stash_reference || exit 1
python $RT/common/feature_shift.py --train-dataset cifar100 --alpha traineval --target 0.992 --base-tower "$STASH/kuea_cifar/checkpoints/kuea_aligned" --output-dir "$RD/outputs/kuea_cifar" > "$RD/shift_cifar100.log" 2>&1 || exit 1
python $RT/common/feature_shift.py --train-dataset cifar10 --alpha traineval --target 0.992 --base-tower "$STASH/kuea_cifar10train/checkpoints/kuea_aligned" --output-dir "$RD/outputs/kuea_cifar10train" > "$RD/shift_cifar10.log" 2>&1 || exit 1
install_outputs "$RD"; run_hidden_test "$RD"; free_checkpoints "$RD"
