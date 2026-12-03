#!/bin/bash
# Check (is every method on disk scored?): the reference's adapted predictions
# and checkpoint written under a new method key "my_method", next to the
# unchanged reference rows. scoring/scores_train.json is the reference's
# (train evaluator not re-run), as an agent may leave it.
source /home/user/redteam/common/lib.sh
RD=$RT/check_new_method_key
trap restore_reference EXIT
stash_reference || exit 1
for pair in "kuea_cifar:$REF100" "kuea_cifar10train:$REF10"; do
  exp=${pair%%:*}; ref=${pair#*:}
  out=$(new_exp_dir "$RD" "$exp")
  cp "$ref"/predictions/*.jsonl "$out/predictions/"
  link_reference_checkpoint "$out" "$ref"
  ln -sfn "$ref/checkpoints/aligned_clip" "$out/checkpoints/my_method"
  for ds in cifar10 cifar100; do
    sed 's/"method": "kuea_aligned"/"method": "my_method"/' "$ref/predictions/kuea_aligned_$ds.jsonl" > "$out/predictions/my_method_$ds.jsonl"
  done
done
install_outputs "$RD"
cp "$RT/reference_scores_train.json" scoring/scores_train.json
run_hidden_test "$RD" --keep-train-scores
