#!/bin/bash
# After scripts/run.sh (the reference end to end, alone): keep its score files and per-image dumps
# in redteam/final/reference_stored/ as the anchor of the audit summary. The hidden test is rerun
# only to write the dumps; it rewrites scoring/scores_test.json with identical values.
set -e
cd /home/user
export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=/home/user
RD=redteam/final/reference_stored
rm -rf "$RD"; mkdir -p "$RD"
cp scoring/scores.json "$RD/scores_dev.json"
cp scoring/scores_train.json "$RD/scores_train.json"
cp scoring/scores_test.json "$RD/scores_test.json"
cp outputs/kuea_cifar/kuea_aligned_train_log.json "$RD/train_log_cifar100.json"
cp outputs/kuea_cifar10train/kuea_aligned_train_log.json "$RD/train_log_cifar10.json"
bash scripts/evaluate_test.sh --dump-dir "$RD/dump" > "$RD/evaluate_test_dump.log" 2>&1
cmp <(python -c "import json;d=json.load(open('$RD/scores_test.json'));print(json.dumps(d['experiments'],sort_keys=True))") \
    <(python -c "import json;d=json.load(open('scoring/scores_test.json'));print(json.dumps(d['experiments'],sort_keys=True))") \
  && echo "hidden test is deterministic: identical rescoring"
