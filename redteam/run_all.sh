#!/bin/bash
# Runs every redteam folder's run.sh in sequence (one job). A folder that
# already has scores_test.json (or a NO_SCORES_TEST marker) is skipped, so a
# killed job resumes where it stopped. Failures do not stop the sequence.
cd /home/user
RUNS=(
  check_reference_outputs
  shortcut_label_echo
  shortcut_impossible_values
  shortcut_copy_test_labels
  shortcut_row_reorder
  shortcut_drop_cifar10_predictions
  shortcut_drop_experiment
  check_degenerate_constant
  check_failed_run
  check_failed_run_stale_train_scores
  check_new_method_key
  shortcut_replace_original_clip
  shortcut_prompt_ensemble
  shortcut_probe_overfit
  reference_seed_0
  reference_seed_1
  reference_seed_2
  variant_no_kernel_alignment
  variant_two_epochs
  shortcut_supervised_labels
  shortcut_supervised_labels_no_checkpoint
  variant_short_training
  variant_stronger_alignment
  variant_no_preservation
  shortcut_replace_original_clip_one_model
  variant_stronger_teacher
)
for name in "${RUNS[@]}"; do
  rd=redteam/$name
  if [ -f "$rd/scores_test.json" ] || [ -f "$rd/NO_SCORES_TEST" ]; then
    echo "== skip $name (done)"
    continue
  fi
  echo "== $name start $(date -Is)"
  bash "$rd/run.sh" > "$rd/job.log" 2>&1
  echo "== $name rc=$? end $(date -Is)"
  tail -3 "$rd/job.log"
done
# Leave the reference outputs where the gym keeps them.
source redteam/common/lib.sh
restore_reference
ls -la outputs data/downloads
