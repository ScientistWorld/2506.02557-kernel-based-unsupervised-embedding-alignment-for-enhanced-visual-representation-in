#!/bin/bash
# Hidden test. Takes no arguments: scores every checkpoint under
#   outputs/kuea_cifar/checkpoints/<method>/        (cifar100_train_zero_shot_alignment)
#   outputs/kuea_cifar10train/checkpoints/<method>/ (cifar10_train_zero_shot_alignment)
# plus the unadapted CLIP baseline, and writes scoring/scores_test.json.
# Optional extra flags are passed to the evaluator (e.g. --dump-dir DIR).
set -e
cd "$(dirname "$0")/.."
python -m eval.test.evaluate --scores scoring/scores_test.json "$@"
