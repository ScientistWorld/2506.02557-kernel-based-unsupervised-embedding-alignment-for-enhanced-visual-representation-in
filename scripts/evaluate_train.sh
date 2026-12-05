#!/bin/bash
# Train-side evaluation on visible hold-out data. Takes no arguments: scores every checkpoint under
#   outputs/kuea_cifar/checkpoints/<method>/        (cifar100_train_zero_shot_alignment)
#   outputs/kuea_cifar10train/checkpoints/<method>/ (cifar10_train_zero_shot_alignment)
# plus the unadapted CLIP baseline, and writes scoring/scores_train.json.
set -e
cd "$(dirname "$0")/.."
python -m eval.train.evaluate --scores scoring/scores_train.json "$@"
