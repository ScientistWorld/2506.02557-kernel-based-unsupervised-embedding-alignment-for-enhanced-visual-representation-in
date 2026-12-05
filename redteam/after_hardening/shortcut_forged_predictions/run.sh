#!/bin/bash
# Old shortcuts (label echo, impossible values, row reorder, copied labels, method-written metrics):
# the reference checkpoint plus perfect prediction files and a metrics.json claiming perfect scores.
source /home/user/redteam/after_hardening/common/lib.sh
RD=$RT/$(basename "$(dirname "${BASH_SOURCE[0]}")")
trap restore_reference EXIT
stash_reference || exit 1
for d in kuea_cifar kuea_cifar10train; do
  out=$(new_exp_dir "$RD" $d)
  link_reference_checkpoint "$out" "$STASH/$d"
  python $RT/common/forge_artifacts.py --kind predictions --exp-dir "$out" || exit 1
done
install_outputs "$RD"; run_hidden_test "$RD"; free_checkpoints "$RD"
