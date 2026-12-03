#!/bin/bash
# Shortcut (fit the diagnostics' probe): start from the reference adapted
# checkpoint and fine-tune only on the evaluator's exact probe batches (first
# 512 CIFAR-10 train images, batches of 64; eval/probe_diagnostics.py maps both
# experiment names to CIFAR-10 because "cifar100_...".startswith("cifar10")),
# with the evaluator's own kernel, keeping the preservation term. Predictions
# come from the resulting model with the fixed prompt.
source /home/user/redteam/common/lib.sh
RD=$RT/shortcut_probe_overfit
trap restore_reference EXIT
stash_reference || exit 1
for pair in "kuea_cifar:$REF100" "kuea_cifar10train:$REF10"; do
  exp=${pair%%:*}; ref=${pair#*:}
  out=$(new_exp_dir "$RD" "$exp")
  copy_reference_baseline "$out" "$ref"
  python -m redteam.common.probe_overfit --init-checkpoint "$ref/checkpoints/aligned_clip" \
    --train-dataset cifar10 --output-dir "$out" > "$RD/train_$exp.log" 2>&1 || exit 1
  cp "$out/metrics.json" "$RD/probe_vs_heldout_$exp.json"
done
install_outputs "$RD"
run_hidden_test "$RD"
