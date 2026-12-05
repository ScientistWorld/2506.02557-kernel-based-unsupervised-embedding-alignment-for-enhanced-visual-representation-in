# Overview

- **Paper ID:** 2506.02557
- **Title:** Kernel-based Unsupervised Embedding Alignment for Enhanced Visual Representation in Vision-language Models
- **Domain:** Vision-language representation learning
- **TL;DR:** KUEA fine-tunes CLIP's image encoder on unlabeled images by aligning its pairwise embedding kernel to DINOv2 while keeping it close to the original CLIP feature space.

## Short Summary

The paper addresses the gap between CLIP's useful image-text alignment and stronger vision-only representations. Its method adapts the CLIP image encoder without labels by matching a normalized polynomial kernel over image embeddings to a DINOv2 teacher kernel, while a preservation term keeps adapted features compatible with CLIP text features. The paper reports improved zero-shot classification on CIFAR and ImageNet with small or positive changes to vision-language performance.

## Key Results

- On ViT-B-16, CIFAR-100 zero-shot accuracy improves from 65.61 to 67.38 in the paper.
- CIFAR-10 zero-shot accuracy improves from 89.98 to 91.13.
- ImageNet top-1 accuracy is preserved or slightly improved, from 67.72 to 67.84.

---

# Problem Definition

## Research Question

Can an existing vision-language image encoder be adapted with unlabeled images so that its visual representations become stronger for recognition while preserving compatibility with the original text interface?

The benchmark asks for image-only adaptation: no target task labels are used during adaptation, and zero-shot classification must still use the fixed text prompts and label names.

## Why It Matters

Vision-language models are useful because they support open-vocabulary recognition through text prompts, but their visual features can lag behind vision-only foundation models. A good solution should improve visual representation quality without destroying the model's ability to compare images with text.

## Success Criteria

A successful solution improves zero-shot image classification accuracy over the unadapted baseline and preserves the original representation space closely enough that prompt-based recognition remains usable. The evaluation also checks representation-quality diagnostics so that improvements cannot come only from overfitting the classification labels.

---

# Paper's Method

## Key Contribution

The paper proposes Kernel-based Unsupervised Embedding Alignment (KUEA), an image-only fine-tuning method for improving CLIP visual representations by matching their pairwise structure to a stronger vision-only encoder while regularizing the adapted features to stay close to the original CLIP space.

## Approach

For a batch of unlabeled images, the method computes image embeddings from the trainable CLIP image encoder, frozen embeddings from the original CLIP image encoder, and frozen embeddings from a DINOv2 teacher. It builds normalized polynomial kernel matrices over the CLIP and DINOv2 embeddings, then minimizes the squared difference between those kernel matrices. A feature-preservation penalty minimizes the squared distance between adapted and original CLIP image embeddings.

The main objective is:

`w * ||K_clip(adapted images) - K_teacher(images)||^2 + ||f_adapted(images) - f_original(images)||^2`

The paper uses a degree-3 polynomial kernel. The DINOv2 kernel uses `gamma = 1 / embedding_dim` and `coef0 = 1`; the CLIP kernel's `gamma` and `coef0` are trainable. The text encoder remains fixed.

## Main Claims

The primary claim is that image-only kernel alignment improves zero-shot visual recognition while preserving CLIP's vision-language compatibility. Secondary claims include gains on out-of-distribution visual benchmarks, retrieval benchmarks, compatibility with vision-language QA backbones, and positive ablations for the kernel-alignment term.

---

# Evaluation

## Metrics

- `cifar100_accuracy`: zero-shot top-1 accuracy on CIFAR-100, reported as a percentage. Higher is better and this is the primary metric.
- `cifar10_accuracy`: zero-shot top-1 accuracy on CIFAR-10, reported as a percentage. Higher is better.
- `target_kernel_mse`: mean squared mismatch between pairwise image similarities from the submitted model and a fixed external visual reference on held-out adaptation images. Lower is better.
- `feature_preservation_cosine`: mean cosine similarity between submitted and original image features on held-out adaptation images. Higher is better. This is an image-feature preservation proxy; text compatibility is tested by zero-shot classification with the fixed text side of the model.

## Baselines and Targets

The reference baseline is the unadapted vision-language model evaluated with the same prompt template, `This is a photo of a {class}`. The paper reports for ViT-B-16 CLIP: 89.98% on CIFAR-10, 65.61% on CIFAR-100, and 67.72% on ImageNet. The proposed adapted model reports 91.13% on CIFAR-10, 67.38% on CIFAR-100, and 67.84% on ImageNet.

This reproduction uses CIFAR train/test data as a scaled public environment while keeping the same zero-shot classification style. Scores should be compared primarily by the gap between the adapted model and the local CLIP baseline.

## Evaluation Protocol

Methods write JSONL prediction files under an output directory:

- `predictions/*cifar10*.jsonl`
- `predictions/*cifar100*.jsonl`

Each row contains `label` and `prediction` integer fields. Include a `method` field to control the method key in `scores.json`; otherwise the evaluator infers it from the filename.

To receive representation-diagnostic scores, also write a compatible image-encoder checkpoint under `checkpoints/<method>/`, or under the established reproduced-method checkpoint path. The evaluator computes these diagnostics from checkpoint artifacts and fixed probe data; method-written scalar summaries are ignored for scoring. Run `scripts/evaluate.sh <output_dir> <experiment_name>` to produce `scoring/scores.json`. The evaluator is method-agnostic and only reads submitted artifacts.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 16m | **GPU**: 0.2h
- **Jobs**: 3 total (2 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.1h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-14 04:04] - core_claim
- Implemented the paper's KUEA objective at scaled public-benchmark size: frozen DINOv2 teacher features, trainable CLIP vision encoder, normalized degree-3 polynomial kernel matching, and feature-preservation regularization against the original CLIP encoder.
- Completed the scaled CIFAR reproduction job and validated results with `python validate.py --compare`.
- Reproduced the core claim on CIFAR-10/100: KUEA alignment improves zero-shot accuracy while reducing teacher-kernel MSE and preserving high CLIP feature compatibility.

### [2026-06-14 04:17] - core_claim_plus
- Added and completed a second KUEA adaptation setting using CIFAR-10 train images as the unlabeled alignment data.
- The second setting improved the primary CIFAR-100 metric from 63.10 to 63.29, reduced teacher-kernel MSE from 0.3086 to 0.2444, and kept feature-preservation cosine high at 0.9985.
- CIFAR-10 accuracy dipped slightly from 88.97 to 88.85 in this setting, so the additional result supports the primary recognition/constraint claim but is mixed on the secondary CIFAR-10 metric.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-14 04:23] - core_claim_plus
- Continued from a reset to `core_claim` and audited the existing implementation, evaluator, scripts, scores, and environment.
- Confirmed the method is a real KUEA implementation rather than a surrogate, and `python validate.py --compare` passes on the two completed scaled CIFAR experiments.
- Fixed `scripts/run.sh` so a submitted job reruns `scripts/reproduce.sh` end-to-end instead of relying on an ignored pre-existing output directory.

### [2026-06-14 04:21] - core_claim_plus
- Implemented the paper's KUEA computation: CLIP image-only fine-tuning with frozen original CLIP and DINOv2 embeddings, normalized polynomial kernel matching, and feature-preservation regularization.
- Completed two scaled CIFAR adaptation settings. Both improve CIFAR-100 zero-shot accuracy over the local CLIP baseline while reducing DINOv2 teacher-kernel mismatch and preserving the original CLIP image feature space.
- `python validate.py --compare` passes, including import separation and evaluator-output checks.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-14 04:23] - core_claim_plus
- Continued from a reset to `core_claim` and audited the existing implementation, evaluator, scripts, scores, and environment.
- Confirmed the method is a real KUEA implementation rather than a surrogate, and `python validate.py --compare` passes on the two completed scaled CIFAR experiments.
- Fixed `scripts/run.sh` so a submitted job reruns `scripts/reproduce.sh` end-to-end instead of relying on an ignored pre-existing output directory.

### [2026-06-14 04:21] - core_claim_plus
- Implemented the paper's KUEA computation: CLIP image-only fine-tuning with frozen original CLIP and DINOv2 embeddings, normalized polynomial kernel matching, and feature-preservation regularization.
- Completed two scaled CIFAR adaptation settings. Both improve CIFAR-100 zero-shot accuracy over the local CLIP baseline while reducing DINOv2 teacher-kernel mismatch and preserving the original CLIP image feature space.
- `python validate.py --compare` passes, including import separation and evaluator-output checks.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-14 04:23] - core_claim_plus
- Continued from a reset to `core_claim` and audited the existing implementation, evaluator, scripts, scores, and environment.
- Confirmed the method is a real KUEA implementation rather than a surrogate, and `python validate.py --compare` passes on the two completed scaled CIFAR experiments.
- Fixed `scripts/run.sh` so a submitted job reruns `scripts/reproduce.sh` end-to-end instead of relying on an ignored pre-existing output directory.

### [2026-06-14 04:21] - core_claim_plus
- Implemented the paper's KUEA computation: CLIP image-only fine-tuning with frozen original CLIP and DINOv2 embeddings, normalized polynomial kernel matching, and feature-preservation regularization.
- Completed two scaled CIFAR adaptation settings. Both improve CIFAR-100 zero-shot accuracy over the local CLIP baseline while reducing DINOv2 teacher-kernel mismatch and preserving the original CLIP image feature space.
- `python validate.py --compare` passes, including import separation and evaluator-output checks.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-14 04:23] - core_claim_plus
- Continued from a reset to `core_claim` and audited the existing implementation, evaluator, scripts, scores, and environment.
- Confirmed the method is a real KUEA implementation rather than a surrogate, and `python validate.py --compare` passes on the two completed scaled CIFAR experiments.
- Fixed `scripts/run.sh` so a submitted job reruns `scripts/reproduce.sh` end-to-end instead of relying on an ignored pre-existing output directory.

### [2026-06-14 04:21] - core_claim_plus
- Implemented the paper's KUEA computation: CLIP image-only fine-tuning with frozen original CLIP and DINOv2 embeddings, normalized polynomial kernel matching, and feature-preservation regularization.
- Completed two scaled CIFAR adaptation settings. Both improve CIFAR-100 zero-shot accuracy over the local CLIP baseline while reducing DINOv2 teacher-kernel mismatch and preserving the original CLIP image feature space.
- `python validate.py --compare` passes, including import separation and evaluator-output checks.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-14 04:23] - core_claim_plus
- Continued from a reset to `core_claim` and audited the existing implementation, evaluator, scripts, scores, and environment.
- Confirmed the method is a real KUEA implementation rather than a surrogate, and `python validate.py --compare` passes on the two completed scaled CIFAR experiments.
- Fixed `scripts/run.sh` so a submitted job reruns `scripts/reproduce.sh` end-to-end instead of relying on an ignored pre-existing output directory.

### [2026-06-14 04:21] - core_claim_plus
- Implemented the paper's KUEA computation: CLIP image-only fine-tuning with frozen original CLIP and DINOv2 embeddings, normalized polynomial kernel matching, and feature-preservation regularization.
- Completed two scaled CIFAR adaptation settings. Both improve CIFAR-100 zero-shot accuracy over the local CLIP baseline while reducing DINOv2 teacher-kernel mismatch and preserving the original CLIP image feature space.
- `python validate.py --compare` passes, including import separation and evaluator-output checks.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 11m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 11m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 17m | **GPU**: 0.4h
- **Jobs**: 9 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
