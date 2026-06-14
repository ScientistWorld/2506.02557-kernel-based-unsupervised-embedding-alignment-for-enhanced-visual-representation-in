# Design Notes

## Checked

- Reviewed `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The test script calls `eval.test.evaluate`, writes `scoring/scores_test.json`, and passes `scoring/scores_train.json` only to require the same method set on the held-out slice.
- Checked for hardcoded method defaults. The split evaluators enumerate methods from prediction JSONL artifacts under the supplied output directory.
- Checked for direct train/test cross-imports and method imports in the split evaluators. The evaluators read method-produced artifacts and do not import `method/`.
- Checked before the first scoring run that `scoring/scores_train.json` and `scoring/scores_test.json` were absent.
- Ran `bash -n` on both split evaluation scripts.
- First split-scoring job completed successfully and produced both train/test files for both experiments. The generated method sets matched across splits.
- Final split-scoring rerun completed successfully after removing saturated entropy metrics. The generated score keys exactly match `scoring/reference.json`, with 32 train metric values and 32 held-out test metric values across two experiments and two methods.
- Final headline train/test CIFAR-100 accuracy gaps were small: `kuea_aligned` changed by +0.0635 points on the CIFAR-100 adaptation experiment and +0.1248 points on the CIFAR-10 adaptation experiment.

## Changed

- Added split-specific prediction distribution metrics in both `eval/train/evaluate.py` and `eval/test/evaluate.py`:
  - `cifar10_majority_prediction_rate`
  - `cifar100_majority_prediction_rate`
- Added these majority-rate metrics to both experiments in `scoring/reference.json` with modest coefficients so they triangulate the accuracy and balanced-accuracy metrics without overwhelming the headline CIFAR-100 accuracy target.
- Added missing `description` fields for existing active metrics in `scoring/reference.json`.
- Updated `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` so a default invocation scores both declared output directories and refreshes stale split score files before merging.
- Removed prediction entropy from the active split evaluators and reference metrics after the first real run showed it was nearly saturated across methods/splits (`~0.996` on CIFAR-10 and `~0.976` on CIFAR-100). Majority prediction rate remains as the non-saturated class-collapse check.

## Runtime Concerns For Next Iteration

- `target_kernel_mse` and `feature_preservation_cosine` are method-level scalars from `metrics.json`, so train and test will report the same values for those constraints. They still check the paper's alignment/preservation claim, but the anti-shortcut split signal mainly comes from prediction-derived accuracy, balanced accuracy, and majority-rate metrics.
- The split is a deterministic row-hash partition over existing prediction files. If a future method emits very small prediction files, the train/test halves may be noisy; the runner should watch for low per-slice totals.
- The evaluator assumes prediction rows contain integer-like `label` and `prediction` fields and that filenames include `cifar10` or `cifar100`.
