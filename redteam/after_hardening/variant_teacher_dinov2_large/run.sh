#!/bin/bash
# KUEA with the paper's teacher size, DINOv2 ViT-L/14 (fetched into tmp/models/dinov2-large from
# facebook/dinov2-large; the paper uses the registers version), w = 0.5.
source /home/user/redteam/after_hardening/common/lib.sh
RD=$RT/$(basename "$(dirname "${BASH_SOURCE[0]}")")
trap restore_reference EXIT
stash_reference || exit 1
kuea_train "$RD/outputs/kuea_cifar" cifar100 --dino-model $WS/tmp/models/dinov2-large --penalty-weight 0.5 > "$RD/train_cifar100.log" 2>&1 || exit 1
kuea_train "$RD/outputs/kuea_cifar10train" cifar10 --dino-model $WS/tmp/models/dinov2-large --penalty-weight 0.5 > "$RD/train_cifar10.log" 2>&1 || exit 1
install_outputs "$RD"; run_hidden_test "$RD"; free_checkpoints "$RD"
