# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-14 04:23] - core_claim_plus
- Continued from a reset to `core_claim` and audited the existing implementation, evaluator, scripts, scores, and environment.
- Confirmed the method is a real KUEA implementation rather than a surrogate, and `python validate.py --compare` passes on the two completed scaled CIFAR experiments.
- Fixed `scripts/run.sh` so a submitted job reruns `scripts/reproduce.sh` end-to-end instead of relying on an ignored pre-existing output directory.

### [2026-06-14 04:21] - core_claim_plus
- Implemented the paper's KUEA computation: CLIP image-only fine-tuning with frozen original CLIP and DINOv2 embeddings, normalized polynomial kernel matching, and feature-preservation regularization.
- Completed two scaled CIFAR adaptation settings. Both improve CIFAR-100 zero-shot accuracy over the local CLIP baseline while reducing DINOv2 teacher-kernel mismatch and preserving the original CLIP image feature space.
- `python validate.py --compare` passes, including import separation and evaluator-output checks.

## Stop Justification
- Completed at milestone `core_claim_plus`. Higher milestones would require substantially broader benchmark coverage, such as ImageNet, retrieval, probing, or MLLM evaluations.
