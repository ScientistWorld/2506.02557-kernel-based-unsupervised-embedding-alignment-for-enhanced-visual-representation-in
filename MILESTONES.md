# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-14 04:04] - core_claim
- Implemented the paper's KUEA objective at scaled public-benchmark size: frozen DINOv2 teacher features, trainable CLIP vision encoder, normalized degree-3 polynomial kernel matching, and feature-preservation regularization against the original CLIP encoder.
- Completed the scaled CIFAR reproduction job and validated results with `python validate.py --compare`.
- Reproduced the core claim on CIFAR-10/100: KUEA alignment improves zero-shot accuracy while reducing teacher-kernel MSE and preserving high CLIP feature compatibility.

### [2026-06-14 04:17] - core_claim_plus
- Added and completed a second KUEA adaptation setting using CIFAR-10 train images as the unlabeled alignment data.
- The second setting improved the primary CIFAR-100 metric from 63.10 to 63.29, reduced teacher-kernel MSE from 0.3086 to 0.2444, and kept feature-preservation cosine high at 0.9985.
- CIFAR-10 accuracy dipped slightly from 88.97 to 88.85 in this setting, so the additional result supports the primary recognition/constraint claim but is mixed on the secondary CIFAR-10 metric.

## Stop Justification
- Completed at milestone `core_claim_plus`. Higher milestones would require larger benchmark coverage such as ImageNet, retrieval, probing, or downstream MLLM evaluations.
