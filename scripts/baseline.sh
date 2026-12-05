#!/bin/bash
# Optional pipeline check: submit the unadapted CLIP image tower as method `clip_unadapted` in both
# experiments. The evaluators already score the unadapted model as `clip_baseline`; this
# submission must score identically to it.
set -e
cd "$(dirname "$0")/.."
python -m baseline.clip_baseline --output-dir outputs/kuea_cifar
python -m baseline.clip_baseline --output-dir outputs/kuea_cifar10train
