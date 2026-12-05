# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-12-05 21:00] - core_claim_plus
- Final hardening. Added the paper's Table 1 transfer suite as a scored metric (six more zero-shot datasets, hidden halves only in eval/test/).
- Removed the mean embedding offset before zero-shot scoring, which closes a closed-form centering shortcut that had outranked the reference.
- Restored the paper's warm-up (7%), the fitted CLIP-kernel init and the shared teacher view.
- Reran the reference alone (bit-exact rerun), 5 seeds, variants and shortcuts through the hidden test (redteam/final/, HARDENING.md).

### [2026-06-14 05:02] - core_claim_plus
- Completed final verification after evaluator hardening.
- Confirmed validation passes, download URLs resolve, train/test scoring is wired correctly, and method-agnostic evaluation documentation matches the current artifact contract.
- Left milestone at `core_claim_plus`.

### [2026-06-14 04:59] - core_claim_plus
- Reworked evaluation diagnostics so `target_kernel_mse` and `feature_preservation_cosine` are computed inside `eval/` from model checkpoint artifacts and probe data, not copied from method-written summaries.
- Prepared a GPU test evaluation job to regenerate score files and re-run `python validate.py --compare` with the stronger evaluator.

### [2026-06-14 04:52] - core_claim_plus
- Completed final verification of the gym structure, scoring files, download URLs, and train/test evaluator wiring.
- Cleaned method-agnostic documentation so from-scratch agents do not receive solution-specific implementation details.
- Removed generated job and trajectory artifacts from git tracking; root `README.md` and `manifest.json` remain filesystem-managed device files that could not be restored.

### [2026-06-14 04:46] - core_claim_plus
- Ran a final packaging audit with parallel code-review agents and `python validate.py --compare`.
- Fixed the default evaluator so `scoring/scores.json` includes balanced accuracy and majority-prediction constraint metrics for every completed experiment.
- Fixed `scripts/run.sh` to regenerate method outputs with `scripts/reproduce.sh` before running train/test scoring views.

### [2026-06-14 04:23] - core_claim_plus
- Continued from a reset to `core_claim` and audited the existing implementation, evaluator, scripts, scores, and environment.
- Confirmed the method is a real KUEA implementation rather than a surrogate, and `python validate.py --compare` passes on the two completed scaled CIFAR experiments.
- Fixed `scripts/run.sh` so a submitted job reruns `scripts/reproduce.sh` end-to-end instead of relying on an ignored pre-existing output directory.

### [2026-06-14 04:21] - core_claim_plus
- Implemented the paper's KUEA computation: CLIP image-only fine-tuning with frozen original CLIP and DINOv2 embeddings, normalized polynomial kernel matching, and feature-preservation regularization.
- Completed two scaled CIFAR adaptation settings. Both improve CIFAR-100 zero-shot accuracy over the local CLIP baseline while reducing DINOv2 teacher-kernel mismatch and preserving the original CLIP image feature space.
- `python validate.py --compare` passes, including import separation and evaluator-output checks.

## Stop Justification
- Completed at milestone `core_claim_plus`.
