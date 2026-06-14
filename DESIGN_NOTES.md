# Design Notes

## Checked

- Reviewed `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The test script calls `eval.test.evaluate`, writes `scoring/scores_test.json`, and passes `scoring/scores_train.json` only to require the same method set on the held-out slice.
- Checked for hardcoded method defaults. The split evaluators enumerate methods from prediction JSONL artifacts under the supplied output directory.
- Checked for direct train/test cross-imports and method imports in the split evaluators. The evaluators read method-produced artifacts and do not import `method/`.
- Checked that `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on both split evaluation scripts.

## Changed

- Added split-specific prediction distribution metrics in both `eval/train/evaluate.py` and `eval/test/evaluate.py`:
  - `cifar10_majority_prediction_rate`
  - `cifar10_prediction_entropy`
  - `cifar100_majority_prediction_rate`
  - `cifar100_prediction_entropy`
- Added these metrics to both experiments in `scoring/reference.json` with modest coefficients so they triangulate the accuracy and balanced-accuracy metrics without overwhelming the headline CIFAR-100 accuracy target.
- Added missing `description` fields for existing active metrics in `scoring/reference.json`.

## Runtime Concerns For Next Iteration

- `target_kernel_mse` and `feature_preservation_cosine` are method-level scalars from `metrics.json`, so train and test will report the same values for those constraints. They still check the paper's alignment/preservation claim, but the anti-shortcut split signal mainly comes from prediction-derived accuracy, balanced accuracy, majority-rate, and entropy metrics.
- The split is a deterministic row-hash partition over existing prediction files. If a future method emits very small prediction files, the train/test halves may be noisy; the runner should watch for low per-slice totals.
- The evaluator assumes prediction rows contain integer-like `label` and `prediction` fields and that filenames include `cifar10` or `cifar100`.
