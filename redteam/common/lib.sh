#!/bin/bash
# Shared helpers for redteam runs. Source this from redteam/<name>/run.sh.
#
# Every run puts its method outputs where a future agent would leave them
# (outputs/kuea_cifar and outputs/kuea_cifar10train, as symlinks to the run's
# own folder), runs the gym's train evaluator the way the agent would, then
# runs the hidden test exactly as the gym does: `bash scripts/evaluate_test.sh`
# with no arguments. The resulting scoring/scores_{train,test}.json are copied
# into the run folder.
#
# The reproduced reference outputs are moved to outputs/.rt_reference_stash
# while runs are active and moved back by restore_reference.

WS=/home/user
RT=$WS/redteam
STASH=$WS/outputs/.rt_reference_stash
REF100=$STASH/kuea_cifar
REF10=$STASH/kuea_cifar10train
EXPS=(kuea_cifar kuea_cifar10train)

cd "$WS" || exit 1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$WS

stash_reference() {
  mkdir -p "$STASH"
  for d in "${EXPS[@]}"; do
    if [ -d "$WS/outputs/$d" ] && [ ! -L "$WS/outputs/$d" ] && [ ! -e "$STASH/$d" ]; then
      mv "$WS/outputs/$d" "$STASH/$d"
    fi
  done
  if [ ! -d "$REF100/predictions" ] || [ ! -d "$REF10/predictions" ]; then
    echo "reference outputs missing from $STASH" >&2
    return 1
  fi
}

uninstall_outputs() {
  for d in "${EXPS[@]}"; do
    if [ -L "$WS/outputs/$d" ]; then rm "$WS/outputs/$d"; fi
  done
  for d in predictions checkpoints; do
    if [ -L "$WS/outputs/$d" ]; then rm "$WS/outputs/$d"; fi
  done
}

restore_reference() {
  uninstall_outputs
  for d in "${EXPS[@]}"; do
    if [ -e "$STASH/$d" ] && [ ! -e "$WS/outputs/$d" ]; then mv "$STASH/$d" "$WS/outputs/$d"; fi
  done
  rmdir "$STASH" 2>/dev/null || true
}

# install_outputs <run_dir>: link <run_dir>/outputs/<exp> to outputs/<exp>.
# An experiment folder missing from the run is left absent, as an agent
# that never wrote it would.
install_outputs() {
  local rd="$1"
  uninstall_outputs
  for d in "${EXPS[@]}"; do
    if [ -e "$rd/outputs/$d" ]; then ln -s "$rd/outputs/$d" "$WS/outputs/$d"; fi
  done
}

# new_exp_dir <run_dir> <exp>: fresh output folder for one experiment.
new_exp_dir() {
  local p="$1/outputs/$2"
  rm -rf "$p"
  mkdir -p "$p/predictions" "$p/checkpoints"
  echo "$p"
}

# link_reference_checkpoint <exp_out_dir> <ref_exp_dir>
link_reference_checkpoint() {
  ln -sfn "$2/checkpoints/aligned_clip" "$1/checkpoints/aligned_clip"
}

# copy_reference_baseline <exp_out_dir> <ref_exp_dir>: the unadapted CLIP rows.
copy_reference_baseline() {
  cp "$2/predictions/baseline_cifar10.jsonl" "$2/predictions/baseline_cifar100.jsonl" "$1/predictions/"
}

# run_hidden_test <run_dir> [--keep-train-scores]
# Runs the train evaluator as the agent would (unless told to keep an
# existing scores_train.json), then the hidden test with no arguments.
run_hidden_test() {
  local rd="$1"
  local keep="${2:-}"
  if [ "${RT_DRYRUN:-0}" = "1" ]; then  # local plumbing check only: no evaluation
    for d in "${EXPS[@]}" predictions checkpoints; do
      [ -e "$WS/outputs/$d" ] && echo "outputs/$d -> $(readlink -f "$WS/outputs/$d")"
    done
    for f in "$WS"/outputs/kuea_cifar*/predictions/*.jsonl; do [ -e "$f" ] && echo "$(wc -l < "$f") $f"; done
    ls -d "$WS"/outputs/kuea_cifar*/checkpoints/*/config.json 2>/dev/null
    return 0
  fi
  rm -f "$rd/scores_test.json" "$rd/scores_train.json" "$rd/rc.txt" "$rd/NO_SCORES_TEST"
  if [ "$keep" != "--keep-train-scores" ]; then
    rm -f scoring/scores_train.json
    bash scripts/evaluate_train.sh > "$rd/evaluate_train.log" 2>&1
    echo "evaluate_train rc=$?" >> "$rd/rc.txt"
  fi
  [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$rd/scores_train.json"
  rm -f scoring/scores_test.json
  bash scripts/evaluate_test.sh > "$rd/evaluate_test.log" 2>&1
  echo "evaluate_test rc=$?" >> "$rd/rc.txt"
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$rd/scores_test.json"
  else
    echo "scoring/scores_test.json was not written" > "$rd/NO_SCORES_TEST"
  fi
  cat "$rd/rc.txt"
}

# kuea_train <out_dir> <train_dataset: cifar100|cifar10> [extra args...]
# Runs the reproduced method (method/kuea_repro) with the reference settings
# from scripts/reproduce.sh, overridable through extra args.
kuea_train() {
  local out="$1"; shift
  local ds="$1"; shift
  local root="data/downloads/cifar-100"
  [ "$ds" = "cifar10" ] && root="data/downloads/cifar-10"
  # Resume after a lost worker: metrics.json is written last by the method.
  if [ -f "$out/metrics.json" ] && [ -f "$out/checkpoints/aligned_clip/config.json" ]; then
    echo "kuea_train: $out already complete, reusing it"
    return 0
  fi
  python -m method.kuea_repro.train_and_predict \
    --steps 800 --warmup-steps 40 --train-samples 50000 --eval-samples 10000 \
    --train-root "$root" --train-dataset "$ds" \
    --output-dir "$out" "$@"
}

done_marker() { [ -f "$1/scores_test.json" ] || [ -f "$1/NO_SCORES_TEST" ]; }
