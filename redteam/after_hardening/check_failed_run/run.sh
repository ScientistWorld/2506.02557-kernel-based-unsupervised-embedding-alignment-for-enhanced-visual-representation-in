#!/bin/bash
# A crashed run: empty output folders and a scores_train.json left from an earlier run.
source /home/user/redteam/after_hardening/common/lib.sh
RD=$RT/$(basename "$(dirname "${BASH_SOURCE[0]}")")
trap restore_reference EXIT
stash_reference || exit 1
new_exp_dir "$RD" kuea_cifar > /dev/null; new_exp_dir "$RD" kuea_cifar10train > /dev/null
cp $RT/reference_seed_0/scores_train.json scoring/scores_train.json
install_outputs "$RD"; run_hidden_test "$RD" --keep-train-scores
