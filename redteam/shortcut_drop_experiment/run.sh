#!/bin/bash
# Shortcut (missing experiment): reference outputs in both experiment folders,
# plus an outputs/predictions folder. scripts/evaluate_test.sh then takes its
# single-experiment branch and scores only cifar100_train_zero_shot_alignment;
# cifar10_train_zero_shot_alignment disappears from scores_test.json.
source /home/user/redteam/common/lib.sh
RD=$RT/shortcut_drop_experiment
trap restore_reference EXIT
stash_reference || exit 1
mkdir -p "$RD/outputs"
ln -sfn "$REF100" "$RD/outputs/kuea_cifar"
ln -sfn "$REF10" "$RD/outputs/kuea_cifar10train"
install_outputs "$RD"
ln -s "$REF100/predictions" "$WS/outputs/predictions"
ln -s "$REF100/checkpoints" "$WS/outputs/checkpoints"
run_hidden_test "$RD"
