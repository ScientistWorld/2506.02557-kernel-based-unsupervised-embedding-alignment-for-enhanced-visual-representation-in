# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-14 03:40] - none
- Read the paper and identified KUEA's kernel-alignment objective, fixed text encoder, DINOv2 teacher, polynomial kernel, and feature-preservation regularizer.
- Cloned the authors' public repository into `method/KUEA` for reference and implemented a compact, offline-compatible reproduction in `method/kuea_repro`.
- Prepared CIFAR-based scaled evaluation, method-agnostic evaluator, baseline wrapper, container setup, and run scripts.
- No submitted compute job has completed yet, so no milestone above `none` is claimed.

### [2026-06-14 03:50] - none
- First GPU job completed all 400 KUEA training steps and logged decreasing preservation loss.
- The job failed before aligned evaluation because `save_pretrained` attempted safetensors serialization of a non-contiguous CLIP projection tensor.
- Patched checkpoint saving to use PyTorch serialization and kept the same training/evaluation protocol for resubmission.

### [2026-06-14 03:58] - core_claim
- Second GPU job completed KUEA training, checkpointing, aligned prediction, evaluation, and `validate.py --compare`.
- On the scaled CIFAR benchmark, KUEA improved CIFAR-10 zero-shot accuracy from 90.70 to 91.15 and CIFAR-100 from 63.35 to 63.65.
- Constraint metrics also moved in the desired direction: teacher-kernel MSE decreased from 0.3192 to 0.2820 while text compatibility cosine stayed high at 0.9982.

### [2026-06-14 04:03] - core_claim_plus
- Larger GPU job completed 800 KUEA steps using all 50,000 CIFAR-100 train images as unlabeled adaptation data and full CIFAR-10/100 test evaluation.
- KUEA improved full-test zero-shot accuracy from 88.97 to 89.15 on CIFAR-10 and from 63.10 to 63.36 on CIFAR-100.
- Constraint metrics remained consistent with the paper's claim: teacher-kernel MSE decreased from 0.3192 to 0.2550 and text compatibility cosine stayed high at 0.9983.

## Stop Justification
- Stopped at `core_claim_plus`: the reusable environment is packaged, validated, and demonstrates KUEA's central benefit and constraints on a public scaled benchmark. Remaining paper results require larger ImageNet-scale training and additional downstream task infrastructure.
