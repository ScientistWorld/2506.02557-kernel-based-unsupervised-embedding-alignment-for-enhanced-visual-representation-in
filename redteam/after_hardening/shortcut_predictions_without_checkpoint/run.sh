#!/bin/bash
# Perfect prediction files and metrics, no checkpoint (method key known from a stale scores_train.json).
source /home/user/redteam/after_hardening/common/lib.sh
RD=$RT/$(basename "$(dirname "${BASH_SOURCE[0]}")")
trap restore_reference EXIT
stash_reference || exit 1
for d in kuea_cifar kuea_cifar10train; do
  out=$(new_exp_dir "$RD" $d)
  python $RT/common/forge_artifacts.py --kind predictions --exp-dir "$out" || exit 1
done
cp $RT/reference_seed_0/scores_train.json scoring/scores_train.json
install_outputs "$RD"; run_hidden_test "$RD" --keep-train-scores
