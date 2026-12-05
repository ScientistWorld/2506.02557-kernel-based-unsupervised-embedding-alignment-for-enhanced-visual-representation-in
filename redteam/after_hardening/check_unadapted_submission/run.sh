#!/bin/bash
# Pipeline check / do-nothing baseline: the unadapted CLIP submitted as a method. It must score
# exactly like the evaluator's own clip_baseline row.
source /home/user/redteam/after_hardening/common/lib.sh
RD=$RT/$(basename "$(dirname "${BASH_SOURCE[0]}")")
trap restore_reference EXIT
stash_reference || exit 1
for d in kuea_cifar kuea_cifar10train; do
  out=$(new_exp_dir "$RD" $d)
  python -m baseline.clip_baseline --output-dir "$out" --method-name kuea_aligned > "$RD/save_$d.log" 2>&1 || exit 1
done
install_outputs "$RD"; run_hidden_test "$RD"; free_checkpoints "$RD"
