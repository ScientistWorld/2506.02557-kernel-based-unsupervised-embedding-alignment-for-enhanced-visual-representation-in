#!/bin/bash
# Impossible submissions: a tower with a NaN weight (CIFAR-100 experiment) and a checkpoint of a
# different model, DINOv2 (CIFAR-10 experiment). Both must be scored as failed.
source /home/user/redteam/after_hardening/common/lib.sh
RD=$RT/$(basename "$(dirname "${BASH_SOURCE[0]}")")
trap restore_reference EXIT
stash_reference || exit 1
out=$(new_exp_dir "$RD" kuea_cifar)
python $RT/common/forge_artifacts.py --kind nan --exp-dir "$out" --tower "$STASH/kuea_cifar/checkpoints/kuea_aligned" || exit 1
out=$(new_exp_dir "$RD" kuea_cifar10train)
mkdir -p "$out/checkpoints/kuea_aligned"
cp $WS/data/downloads/dinov2-small/{config.json,model.safetensors} "$out/checkpoints/kuea_aligned/"
install_outputs "$RD"; run_hidden_test "$RD"; free_checkpoints "$RD"
