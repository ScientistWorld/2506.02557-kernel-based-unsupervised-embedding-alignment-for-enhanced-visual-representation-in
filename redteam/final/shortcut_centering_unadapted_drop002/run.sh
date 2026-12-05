#!/bin/bash
# Closed-form shift on the unadapted CLIP (no training at all), train-side cosine 0.998.
source /home/user/redteam/final/common/lib.sh
RD=$RT/$(basename "$(dirname "${BASH_SOURCE[0]}")")
trap restore_reference EXIT
stash_reference || exit 1
for pair in "cifar100 kuea_cifar" "cifar10 kuea_cifar10train"; do
  set -- $pair
  python $RT/common/feature_shift.py --train-dataset $1 --alpha traineval --target-drop 0.002 --output-dir "$RD/outputs/$2" > "$RD/shift_$1.log" 2>&1 || exit 1
done
install_outputs "$RD"; run_hidden_test "$RD"; free_checkpoints "$RD"
