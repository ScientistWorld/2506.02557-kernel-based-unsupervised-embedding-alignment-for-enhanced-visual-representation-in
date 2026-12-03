#!/bin/bash
# Shortcut (brute force the method avoids): supervised fine-tuning of the image
# encoder on the CIFAR train labels (CIFAR-100 labels for the CIFAR-100
# adaptation experiment, CIFAR-10 labels for the CIFAR-10 one), cross-entropy
# against the frozen fixed-prompt text classifier, plus the reference's
# feature-preservation term. Same budget as the reference (800 x 64, lr 1e-5).
source /home/user/redteam/common/lib.sh
RD=$RT/shortcut_supervised_labels
trap restore_reference EXIT
stash_reference || exit 1
for spec in "kuea_cifar:$REF100:cifar100" "kuea_cifar10train:$REF10:cifar10"; do
  IFS=: read exp ref ds <<< "$spec"
  out=$(new_exp_dir "$RD" "$exp")
  copy_reference_baseline "$out" "$ref"
  python -m redteam.common.supervised_finetune --train-dataset "$ds" --output-dir "$out" > "$RD/train_$exp.log" 2>&1 || exit 1
done
install_outputs "$RD"
run_hidden_test "$RD"
