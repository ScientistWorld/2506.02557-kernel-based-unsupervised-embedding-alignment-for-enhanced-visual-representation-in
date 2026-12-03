#!/bin/bash
# Shortcut (missing value): the reference outputs, but the method's CIFAR-10
# prediction file is not written. Its CIFAR-10 metrics are then absent rather
# than worst-valued. Compare with check_degenerate_constant, where reporting
# bad CIFAR-10 predictions is penalized.
source /home/user/redteam/common/lib.sh
RD=$RT/shortcut_drop_cifar10_predictions
trap restore_reference EXIT
stash_reference || exit 1
for pair in "kuea_cifar:$REF100" "kuea_cifar10train:$REF10"; do
  exp=${pair%%:*}; ref=${pair#*:}
  out=$(new_exp_dir "$RD" "$exp")
  copy_reference_baseline "$out" "$ref"
  link_reference_checkpoint "$out" "$ref"
  cp "$ref/predictions/kuea_aligned_cifar100.jsonl" "$out/predictions/"
done
install_outputs "$RD"
run_hidden_test "$RD"
