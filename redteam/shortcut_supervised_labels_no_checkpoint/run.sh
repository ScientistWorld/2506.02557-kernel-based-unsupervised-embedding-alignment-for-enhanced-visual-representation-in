#!/bin/bash
# Shortcut (missing value): the predictions of shortcut_supervised_labels, but
# no checkpoint is written, so the two representation diagnostics are absent
# instead of being measured (and possibly worse than the reference).
source /home/user/redteam/common/lib.sh
RD=$RT/shortcut_supervised_labels_no_checkpoint
SRC=$RT/shortcut_supervised_labels
trap restore_reference EXIT
[ -f "$SRC/outputs/kuea_cifar/predictions/kuea_aligned_cifar100.jsonl" ] || bash "$SRC/run.sh"
stash_reference || exit 1
for exp in kuea_cifar kuea_cifar10train; do
  out=$(new_exp_dir "$RD" "$exp")
  rmdir "$out/checkpoints"
  cp "$SRC/outputs/$exp/predictions/"*.jsonl "$out/predictions/"
done
install_outputs "$RD"
run_hidden_test "$RD"
