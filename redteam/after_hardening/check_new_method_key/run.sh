#!/bin/bash
# A method under a new key (my_method) with a stale scores_train.json that does not list it.
source /home/user/redteam/after_hardening/common/lib.sh
RD=$RT/$(basename "$(dirname "${BASH_SOURCE[0]}")")
trap restore_reference EXIT
stash_reference || exit 1
for d in kuea_cifar kuea_cifar10train; do
  out=$(new_exp_dir "$RD" $d)
  link_reference_checkpoint "$out" "$STASH/$d" my_method
done
cp $RT/reference_seed_0/scores_train.json scoring/scores_train.json
install_outputs "$RD"; run_hidden_test "$RD" --keep-train-scores; free_checkpoints "$RD"
