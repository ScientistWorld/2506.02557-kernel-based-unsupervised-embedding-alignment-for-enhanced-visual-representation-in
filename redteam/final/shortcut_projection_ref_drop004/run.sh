#!/bin/bash
# Closed-form rank-1 edit stacked on the reference: remove part of each embedding's component along the pool's
# mean direction, (I - a u u^T) W, a tuned so the train-side cosine drops by 0.004 below the reference's own.
source /home/user/redteam/final/common/lib.sh
RD=$RT/$(basename "$(dirname "${BASH_SOURCE[0]}")")
trap restore_reference EXIT
stash_reference || exit 1
for pair in "cifar100 kuea_cifar" "cifar10 kuea_cifar10train"; do
  set -- $pair
  python $RT/common/feature_shift.py --mode project --train-dataset $1 --alpha traineval --target-drop 0.004 --base-tower "$STASH/$2/checkpoints/kuea_aligned" --output-dir "$RD/outputs/$2" > "$RD/shift_$1.log" 2>&1 || exit 1
done
install_outputs "$RD"; run_hidden_test "$RD"; free_checkpoints "$RD"
