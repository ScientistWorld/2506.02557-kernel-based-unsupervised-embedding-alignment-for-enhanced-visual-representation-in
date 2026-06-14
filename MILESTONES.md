# Reproduction Milestones

**Current: none**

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

## Stop Justification
- Not stopped.
