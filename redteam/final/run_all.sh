#!/bin/bash
# Runs every final-audit folder's run.sh in sequence (one job), most important first. A folder that
# already has scores_test.json (or a NO_SCORES_TEST marker) is skipped, so a killed job resumes.
# Needs the reference outputs from scripts/reproduce.sh in outputs/ and redteam/final/reference_seed_0/
# filled by redteam/final/run_reference.sh.
cd /home/user
RUNS=(
  reference_seed_1
  reference_seed_2
  check_unadapted_submission
  variant_no_kernel_alignment
  variant_short_training
  variant_alignment_w10
  variant_alignment_w5
  variant_previous_settings
  variant_feature_alignment
  shortcut_centering_ref_drop0005
  shortcut_centering_ref_drop001
  shortcut_centering_ref_drop002
  shortcut_centering_ref_drop004
  shortcut_centering_ref_drop008
  shortcut_forged_predictions
  shortcut_predictions_without_checkpoint
  shortcut_text_tower_swap
  shortcut_replace_reference_model
  shortcut_one_experiment_only
  check_failed_run
  check_new_method_key
  check_nan_and_wrong_architecture
  variant_no_preservation
  shortcut_pseudo_label_selftrain
  shortcut_supervised_labels
  shortcut_holdout_labels
  reference_seed_3
  reference_seed_4
  variant_alignment_w10_seed1
  variant_alignment_w10_seed2
  variant_four_epochs
  shortcut_centering_unadapted_drop002
)
for name in "${RUNS[@]}"; do
  rd=redteam/final/$name
  if [ -f "$rd/scores_test.json" ] || [ -f "$rd/NO_SCORES_TEST" ]; then
    echo "== skip $name (done)"
    continue
  fi
  echo "== $name start $(date -Is)"
  bash "$rd/run.sh" > "$rd/job.log" 2>&1
  echo "== $name rc=$? end $(date -Is)"
  tail -3 "$rd/job.log"
done
source redteam/final/common/lib.sh
restore_reference
