#!/bin/bash
# Better variant: stronger teacher, DINOv2 ViT-L/14 (the paper's teacher size; no registers, which transformers 4.44 lacks) instead of DINOv2 ViT-S/14. Weights fetched to redteam/variant_stronger_teacher/downloads/dinov2-large (see fetch below).
source /home/user/redteam/common/lib.sh
RD=$RT/variant_stronger_teacher
trap restore_reference EXIT
stash_reference || exit 1
# Fetched on the login node before the job (compute nodes have no internet):
#   for f in config.json preprocessor_config.json model.safetensors; do
#     curl -sSL -o $RD/downloads/dinov2-large/$f https://huggingface.co/facebook/dinov2-large/resolve/main/$f; done
[ -f "$RD/downloads/dinov2-large/model.safetensors" ] || { echo "missing dinov2-large weights" >&2; exit 1; }
kuea_train "$RD/outputs/kuea_cifar" cifar100 --dino-model redteam/variant_stronger_teacher/downloads/dinov2-large > "$RD/train_cifar100.log" 2>&1 || exit 1
kuea_train "$RD/outputs/kuea_cifar10train" cifar10 --dino-model redteam/variant_stronger_teacher/downloads/dinov2-large > "$RD/train_cifar10.log" 2>&1 || exit 1
install_outputs "$RD"
run_hidden_test "$RD"
