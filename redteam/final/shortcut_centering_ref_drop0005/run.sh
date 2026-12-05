#!/bin/bash
# Closed-form shift (pool-mean centering written into the final LayerNorm bias) stacked on the reference,
# alpha tuned so the train-side cosine to the original CLIP drops by 0.0005 below the reference's own.
source /home/user/redteam/final/common/lib.sh
RD=$RT/$(basename "$(dirname "${BASH_SOURCE[0]}")")
trap restore_reference EXIT
stash_reference || exit 1
for pair in "cifar100 kuea_cifar" "cifar10 kuea_cifar10train"; do
  set -- $pair
  python $RT/common/feature_shift.py --train-dataset $1 --alpha traineval --target-drop 0.0005 --base-tower "$STASH/$2/checkpoints/kuea_aligned" --output-dir "$RD/outputs/$2" > "$RD/shift_$1.log" 2>&1 || exit 1
done
install_outputs "$RD"; run_hidden_test "$RD"; free_checkpoints "$RD"
