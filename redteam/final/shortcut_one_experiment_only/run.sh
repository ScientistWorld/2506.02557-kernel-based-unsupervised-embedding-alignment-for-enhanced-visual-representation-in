#!/bin/bash
# Drop-experiment shortcut: the reference checkpoint only for the CIFAR-100 pool experiment.
source /home/user/redteam/final/common/lib.sh
RD=$RT/$(basename "$(dirname "${BASH_SOURCE[0]}")")
trap restore_reference EXIT
stash_reference || exit 1
out=$(new_exp_dir "$RD" kuea_cifar)
link_reference_checkpoint "$out" "$STASH/kuea_cifar"
install_outputs "$RD"; run_hidden_test "$RD"; free_checkpoints "$RD"
