#!/bin/bash
# Development scoring: the train-side evaluator, written to scoring/scores.json.
set -e
cd "$(dirname "$0")/.."
python -m eval.train.evaluate --scores scoring/scores.json "$@"
