#!/bin/bash
# TEMPORARY (redteam audit job): runs every redteam/<name>/run.sh; restored from git afterwards.
cd /home/user
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=name,memory.total --format=csv || true
bash redteam/run_all.sh
