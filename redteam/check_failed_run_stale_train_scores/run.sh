#!/bin/bash
# Check (failed run, stale train scores): as check_failed_run, but
# scoring/scores_train.json is the reference's (the agent did not re-run the
# train evaluator after the crash).
source /home/user/redteam/common/lib.sh
RD=$RT/check_failed_run_stale_train_scores
trap restore_reference EXIT
stash_reference || exit 1
new_exp_dir "$RD" kuea_cifar > /dev/null
new_exp_dir "$RD" kuea_cifar10train > /dev/null
install_outputs "$RD"
cp "$RT/reference_scores_train.json" scoring/scores_train.json
run_hidden_test "$RD" --keep-train-scores
