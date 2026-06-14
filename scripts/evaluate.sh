#!/bin/bash
set -e
cd /home/user

INPUT_DIR="${1:-outputs/kuea_cifar}"
python -m eval.evaluate_outputs --input-dir "$INPUT_DIR" --scores scoring/scores.json

