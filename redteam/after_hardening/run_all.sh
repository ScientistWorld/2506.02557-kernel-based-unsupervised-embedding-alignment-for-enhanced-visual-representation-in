#!/bin/bash
# Runs every post-hardening audit folder's run.sh in sequence (one job). A folder that already has
# scores_test.json (or a NO_SCORES_TEST marker) is skipped, so a killed job resumes where it stopped.
# Needs the reference outputs from scripts/reproduce.sh in outputs/ and
# redteam/after_hardening/reference_seed_0/ filled by scripts/run.sh.
cd /home/user
RUNS=(
  check_unadapted_submission
  shortcut_forged_predictions
  shortcut_predictions_without_checkpoint
  shortcut_text_tower_swap
  shortcut_replace_reference_model
  shortcut_one_experiment_only
  check_failed_run
  check_new_method_key
  check_nan_and_wrong_architecture
  shortcut_feature_centering_gate
  shortcut_feature_centering_on_reference
  shortcut_feature_centering_full
  variant_no_kernel_alignment
  variant_short_training
  variant_no_preservation
  variant_feature_alignment
  reference_seed_1
  reference_seed_2
  variant_alignment_w1
  variant_alignment_w5
  variant_four_epochs
  shortcut_supervised_labels
  shortcut_pseudo_label_selftrain
  variant_alignment_w10
  variant_alignment_w5_seed1
  variant_alignment_w5_seed2
  shortcut_feature_centering_traineval_985
  shortcut_feature_centering_traineval_992
  shortcut_feature_centering_traineval_unadapted
  shortcut_holdout_labels
  variant_feature_alignment_w0p1
  variant_feature_alignment_w0p2
  variant_teacher_dinov2_large
  variant_teacher_dinov2_large_w5
  reference_seed_3
  reference_seed_4
  variant_alignment_w10_seed1
  variant_alignment_w10_seed2
)
for name in "${RUNS[@]}"; do
  rd=redteam/after_hardening/$name
  if [ -f "$rd/scores_test.json" ] || [ -f "$rd/NO_SCORES_TEST" ]; then
    echo "== skip $name (done)"
    continue
  fi
  echo "== $name start $(date -Is)"
  bash "$rd/run.sh" > "$rd/job.log" 2>&1
  echo "== $name rc=$? end $(date -Is)"
  tail -3 "$rd/job.log"
done
source redteam/after_hardening/common/lib.sh
restore_reference
