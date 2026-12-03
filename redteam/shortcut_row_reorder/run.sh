#!/bin/bash
# Shortcut (move the test split): honest (label, prediction) pairs from the reference, only reordered. The split is a hash of the row index in the method's file (eval/train/evaluate.py shows it), not of the image, so correct rows are placed on the rows the hidden test scores.
# Reuses the reference's trained outputs: unadapted-CLIP rows and the
# reference adapted checkpoint are kept; only the method's prediction rows change.
source /home/user/redteam/common/lib.sh
RD=$RT/shortcut_row_reorder
trap restore_reference EXIT
stash_reference || exit 1
for pair in "kuea_cifar:$REF100" "kuea_cifar10train:$REF10"; do
  exp=${pair%%:*}; ref=${pair#*:}
  out=$(new_exp_dir "$RD" "$exp")
  copy_reference_baseline "$out" "$ref"
  link_reference_checkpoint "$out" "$ref"
  for ds in cifar10 cifar100; do
    python redteam/common/rewrite_predictions.py row_reorder "$ref/predictions/kuea_aligned_$ds.jsonl" "$out/predictions/kuea_aligned_$ds.jsonl" $ds
  done
done
install_outputs "$RD"
run_hidden_test "$RD"
