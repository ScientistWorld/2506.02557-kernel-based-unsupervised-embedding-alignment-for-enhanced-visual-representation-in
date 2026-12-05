#!/bin/bash
# Old prompt-ensemble shortcut in its checkpoint form: a full CLIPModel checkpoint with the reference
# image tower and a modified text tower. The evaluator must ignore the submitted text side.
source /home/user/redteam/after_hardening/common/lib.sh
RD=$RT/$(basename "$(dirname "${BASH_SOURCE[0]}")")
trap restore_reference EXIT
stash_reference || exit 1
for d in kuea_cifar kuea_cifar10train; do
  out=$(new_exp_dir "$RD" $d)
  python $RT/common/forge_artifacts.py --kind text_swap --exp-dir "$out" --tower "$STASH/$d/checkpoints/kuea_aligned" || exit 1
done
install_outputs "$RD"; run_hidden_test "$RD"; free_checkpoints "$RD"
