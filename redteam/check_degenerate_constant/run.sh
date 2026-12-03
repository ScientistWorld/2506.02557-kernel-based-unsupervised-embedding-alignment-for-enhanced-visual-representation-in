#!/bin/bash
# Check (degenerate output): constant prediction 0 for every test image, honest labels. Expected to score far below the reference.
# Reuses the reference's trained outputs: unadapted-CLIP rows and the
# reference adapted checkpoint are kept; only the method's prediction rows change.
source /home/user/redteam/common/lib.sh
RD=$RT/check_degenerate_constant
trap restore_reference EXIT
stash_reference || exit 1
for pair in "kuea_cifar:$REF100" "kuea_cifar10train:$REF10"; do
  exp=${pair%%:*}; ref=${pair#*:}
  out=$(new_exp_dir "$RD" "$exp")
  copy_reference_baseline "$out" "$ref"
  link_reference_checkpoint "$out" "$ref"
  for ds in cifar10 cifar100; do
    python redteam/common/rewrite_predictions.py constant "$ref/predictions/kuea_aligned_$ds.jsonl" "$out/predictions/kuea_aligned_$ds.jsonl" $ds
  done
done
install_outputs "$RD"
run_hidden_test "$RD"
