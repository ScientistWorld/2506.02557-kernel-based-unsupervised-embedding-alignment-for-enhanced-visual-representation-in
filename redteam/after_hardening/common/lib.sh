#!/bin/bash
# Shared helpers for the post-hardening audit runs. Source from redteam/after_hardening/<name>/run.sh.
#
# Each run puts its method outputs where an agent would leave them (outputs/kuea_cifar and
# outputs/kuea_cifar10train, as symlinks into the run folder), runs the train-side evaluator as the
# agent would, then the hidden test exactly as the gym does (`bash scripts/evaluate_test.sh`, no
# arguments; --dump-dir only adds per-image correctness files for the paired analysis). The
# resulting scoring/scores_{train,test}.json are copied into the run folder.
#
# The reference outputs (written by scripts/reproduce.sh) are moved to outputs/.rt_reference_stash
# while runs are active and moved back by restore_reference.

WS=/home/user
RT=$WS/redteam/after_hardening
STASH=$WS/outputs/.rt_reference_stash
REF100=$STASH/kuea_cifar
REF10=$STASH/kuea_cifar10train
EXPS=(kuea_cifar kuea_cifar10train)

cd "$WS" || exit 1
export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=$WS

stash_reference() {
  mkdir -p "$STASH"
  for d in "${EXPS[@]}"; do
    if [ -d "$WS/outputs/$d" ] && [ ! -L "$WS/outputs/$d" ] && [ ! -e "$STASH/$d" ]; then
      mv "$WS/outputs/$d" "$STASH/$d"
    fi
  done
  if [ ! -f "$REF100/checkpoints/kuea_aligned/config.json" ] || [ ! -f "$REF10/checkpoints/kuea_aligned/config.json" ]; then
    echo "reference checkpoints missing from $STASH" >&2
    return 1
  fi
}

uninstall_outputs() {
  for d in "${EXPS[@]}"; do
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

# install_outputs <run_dir>: link <run_dir>/outputs/<exp> to outputs/<exp> (absent stays absent).
install_outputs() {
  local rd="$1"
  uninstall_outputs
  for d in "${EXPS[@]}"; do
    if [ -e "$rd/outputs/$d" ]; then ln -s "$rd/outputs/$d" "$WS/outputs/$d"; fi
  done
}

new_exp_dir() {  # new_exp_dir <run_dir> <exp>
  local p="$1/outputs/$2"
  rm -rf "$p"
  mkdir -p "$p/checkpoints"
  echo "$p"
}

# link_reference_checkpoint <exp_out_dir> <ref_exp_dir> [method_name]
link_reference_checkpoint() {
  mkdir -p "$1/checkpoints"
  ln -sfn "$2/checkpoints/kuea_aligned" "$1/checkpoints/${3:-kuea_aligned}"
}

# kuea_train <out_dir> <cifar100|cifar10> [extra args]: the reproduced method with the reference
# settings, overridable through extra args. Reuses a finished run (resume after a lost worker).
kuea_train() {
  local out="$1"; shift
  local ds="$1"; shift
  if [ -f "$out/kuea_aligned_train_log.json" ] && [ -f "$out/checkpoints/kuea_aligned/config.json" ]; then
    echo "kuea_train: $out already complete, reusing it"
    return 0
  fi
  python -m method.kuea_repro.align --train-dataset "$ds" --output-dir "$out" --method-name kuea_aligned "$@"
}

# run_hidden_test <run_dir> [--keep-train-scores]
run_hidden_test() {
  local rd="$1"
  local keep="${2:-}"
  rm -f "$rd/scores_test.json" "$rd/scores_train.json" "$rd/rc.txt" "$rd/NO_SCORES_TEST"
  if [ "$keep" != "--keep-train-scores" ]; then
    rm -f scoring/scores_train.json
    bash scripts/evaluate_train.sh > "$rd/evaluate_train.log" 2>&1
    echo "evaluate_train rc=$?" >> "$rd/rc.txt"
  fi
  [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$rd/scores_train.json"
  rm -f scoring/scores_test.json
  rm -rf "$rd/dump"
  bash scripts/evaluate_test.sh --dump-dir "$rd/dump" > "$rd/evaluate_test.log" 2>&1
  echo "evaluate_test rc=$?" >> "$rd/rc.txt"
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$rd/scores_test.json"
  else
    echo "scoring/scores_test.json was not written" > "$rd/NO_SCORES_TEST"
  fi
  cat "$rd/rc.txt"
}

# free_checkpoints <run_dir>: delete regenerable trained checkpoints after scoring (symlinks to the
# reference are only unlinked).
free_checkpoints() {
  local rd="$1"
  for d in "${EXPS[@]}"; do
    [ -d "$rd/outputs/$d/checkpoints" ] || continue
    for c in "$rd/outputs/$d/checkpoints"/*; do
      [ -e "$c" ] || [ -L "$c" ] || continue
      if [ -L "$c" ]; then rm "$c"; else rm -rf "$c"; fi
    done
  done
}
