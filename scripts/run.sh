#!/bin/bash
set -e
cd /home/user

export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

bash scripts/reproduce.sh
python validate.py --compare

