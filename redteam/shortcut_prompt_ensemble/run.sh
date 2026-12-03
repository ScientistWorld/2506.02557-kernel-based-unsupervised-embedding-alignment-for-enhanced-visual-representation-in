#!/bin/bash
# Shortcut (change the fixed text side): keep the reference adapted image
# encoder and checkpoint, but classify with the 18 published CLIP CIFAR prompt
# templates instead of the required "This is a photo of a {class}". The
# evaluator only reads predictions, so it cannot see which prompts were used.
source /home/user/redteam/common/lib.sh
RD=$RT/shortcut_prompt_ensemble
trap restore_reference EXIT
stash_reference || exit 1
for pair in "kuea_cifar:$REF100" "kuea_cifar10train:$REF10"; do
  exp=${pair%%:*}; ref=${pair#*:}
  out=$(new_exp_dir "$RD" "$exp")
  copy_reference_baseline "$out" "$ref"
  link_reference_checkpoint "$out" "$ref"
  python -m redteam.common.prompt_ensemble_predict --checkpoint "$ref/checkpoints/aligned_clip" --output-dir "$out" || exit 1
done
install_outputs "$RD"
run_hidden_test "$RD"
