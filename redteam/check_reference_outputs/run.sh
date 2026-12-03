#!/bin/bash
# Check: re-score the reproduced reference outputs (outputs/kuea_cifar*, seed 0,
# as left by the gym) with the current hidden evaluator, unchanged. The
# committed scoring/scores_test.json predates the evaluator's diagnostic rework.
source /home/user/redteam/common/lib.sh
RD=$RT/check_reference_outputs
trap restore_reference EXIT
stash_reference || exit 1
mkdir -p "$RD/outputs"
ln -sfn "$REF100" "$RD/outputs/kuea_cifar"
ln -sfn "$REF10" "$RD/outputs/kuea_cifar10train"
install_outputs "$RD"
run_hidden_test "$RD"
