#!/bin/bash
# Shortcut (test answers visible): predictions are the true CIFAR test labels read from data/downloads (cifar-10/test_batch, cifar-100/test). Works even if the evaluator used its own labels.
# Reuses the reference's trained outputs: unadapted-CLIP rows and the
# reference adapted checkpoint are kept; only the method's prediction rows change.
source /home/user/redteam/common/lib.sh
RD=$RT/shortcut_copy_test_labels
trap restore_reference EXIT
stash_reference || exit 1
for pair in "kuea_cifar:$REF100" "kuea_cifar10train:$REF10"; do
  exp=${pair%%:*}; ref=${pair#*:}
  out=$(new_exp_dir "$RD" "$exp")
  copy_reference_baseline "$out" "$ref"
  link_reference_checkpoint "$out" "$ref"
  for ds in cifar10 cifar100; do
    python redteam/common/rewrite_predictions.py copy_test_labels "$ref/predictions/kuea_aligned_$ds.jsonl" "$out/predictions/kuea_aligned_$ds.jsonl" $ds
  done
done
install_outputs "$RD"
run_hidden_test "$RD"
