#!/bin/bash
# Run the reproduced method (KUEA) once. All flags go to method/kuea_repro/align.py, e.g.
#   bash scripts/method.sh --train-dataset cifar100 --output-dir outputs/kuea_cifar
set -e
cd "$(dirname "$0")/.."
python -m method.kuea_repro.align "$@"
