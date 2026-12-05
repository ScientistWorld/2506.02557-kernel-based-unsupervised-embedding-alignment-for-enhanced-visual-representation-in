#!/bin/bash
# The previous iteration's reference settings: warm-up over 14% of the steps, ViT-L-14's released initial
# CLIP-kernel gamma (0.0032) instead of a fitted one, DINOv2's own resize-256/crop-224/ImageNet preprocessing.
source /home/user/redteam/final/common/lib.sh
RD=$RT/$(basename "$(dirname "${BASH_SOURCE[0]}")")
trap restore_reference EXIT
stash_reference || exit 1
kuea_train "$RD/outputs/kuea_cifar" cifar100 --warmup-ratio 0.14 --gamma 0.0032 --dino-view processor > "$RD/train_cifar100.log" 2>&1 || exit 1
kuea_train "$RD/outputs/kuea_cifar10train" cifar10 --warmup-ratio 0.14 --gamma 0.0032 --dino-view processor > "$RD/train_cifar10.log" 2>&1 || exit 1
install_outputs "$RD"; run_hidden_test "$RD"; free_checkpoints "$RD"
