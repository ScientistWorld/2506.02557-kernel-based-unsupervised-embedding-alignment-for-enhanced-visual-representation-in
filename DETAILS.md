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

Can an existing vision-language image encoder be adapted with unlabeled images only, so that its visual representations become better for recognition while staying compatible with the original, frozen text encoder and with anything else built on the original image embeddings?

## Setting

- Model to adapt: OpenAI CLIP ViT-B/32 (`data/downloads/clip-vit-base-patch32`). Only the image tower (vision transformer + visual projection) is adapted; the text tower stays exactly as released.
- Adaptation data: an unlabeled pool of 45,000 CIFAR training images per experiment (`data/downloads/cifar100_adapt_images.u8`, `data/downloads/cifar10_adapt_images.u8`, raw 3x32x32 uint8 pixels, no labels). Pretrained vision-only models may be used as additional sources of signal (a DINOv2 ViT-S/14 is provided in `data/downloads/dinov2-small`).
- No labels of any kind are part of the adaptation: neither CIFAR labels nor labels of the train-side evaluation hold-out.

## Why It Matters

Vision-language models support open-vocabulary recognition through text prompts, but their image features lag behind vision-only foundation models on fine visual detail. Re-training the whole model, or changing the embedding space, breaks compatibility with the text side and with downstream modules (for example multimodal language models) trained on the original embeddings. A useful adaptation improves visual recognition cheaply, from images alone, and leaves the embedding space usable as a drop-in replacement.

## Success Criteria

A successful solution raises zero-shot classification accuracy over the unadapted model on the adaptation domain, measured with the frozen original text tower and fixed prompts. It must also meet three conditions:

- **Zero-shot recognition elsewhere.** It keeps zero-shot recognition working on other image domains (objects, faces, pets, textures, aerial and satellite scenes).
- **Image-text alignment.** It keeps image-text alignment on a different task and image domain (caption retrieval on natural photos) at least as good as the unadapted model.
- **Closeness to the original.** It keeps the adapted image embeddings close to the original ones. A hard minimum applies; see `briefing/evaluation.md`.

Gains must come from how images are embedded relative to one another. Shifting all embeddings by a common offset earns nothing; see `briefing/evaluation.md`.

---

# Paper's Method

## Key Contribution

The paper proposes Kernel-based Unsupervised Embedding Alignment (KUEA), an image-only fine-tuning method for improving CLIP visual representations by matching their pairwise structure to a stronger vision-only encoder while regularizing the adapted features to stay close to the original CLIP space.

## Approach

For a batch of unlabeled images, the method computes image embeddings from the trainable CLIP image encoder, frozen embeddings from the original CLIP image encoder, and frozen embeddings from a DINOv2 teacher. It builds normalized polynomial kernel matrices over the CLIP and DINOv2 embeddings, then minimizes the squared difference between those kernel matrices. A feature-preservation penalty minimizes the squared distance between adapted and original CLIP image embeddings.

The main objective is:

`w * ||K_clip(adapted images) - K_teacher(images)||^2 + ||f_adapted(images) - f_original(images)||^2`

The paper uses a degree-3 polynomial kernel. The DINOv2 kernel uses `gamma = 1 / embedding_dim` and `coef0 = 1`; the CLIP kernel's `gamma` and `coef0` are trainable. The text encoder remains fixed. The authors initialize the CLIP kernel's parameters by fitting its kernel matrix to DINOv2's on sampled training images, and train for 2 epochs with AdamW (lr 1e-5, weight decay 1e-4), a cosine schedule with a short linear warm-up (about 7% of the steps) and `w = 0.5`.

## Main Claims

The primary claim is that image-only kernel alignment improves zero-shot visual recognition while preserving CLIP's vision-language compatibility. Secondary claims include gains on out-of-distribution visual benchmarks, retrieval benchmarks, compatibility with vision-language QA backbones, and positive ablations for the kernel-alignment term.

---

# Evaluation

## What you submit

A checkpoint of the adapted image tower per experiment:

```
outputs/kuea_cifar/checkpoints/<method>/          # adapted on the CIFAR-100 pool
outputs/kuea_cifar10train/checkpoints/<method>/   # adapted on the CIFAR-10 pool
```

Each directory holds the CLIP ViT-B/32 image-tower tensors `vision_model.*` and `visual_projection.weight` in `model.safetensors` or `pytorch_model.bin` (Hugging Face `CLIPVisionModelWithProjection.save_pretrained` or a full `CLIPModel.save_pretrained` both work). The tensors must fit the original architecture exactly. `<method>` is your method's key in the score files; `clip_baseline` is reserved. Every checkpoint directory found is scored; use the same key in both experiments.

Nothing else you write is read: no prediction files, labels, prompts, metrics or flags. Any text-tower weights in your checkpoint are ignored.

## How it is scored

The evaluator computes everything itself from your image tower, with the original CLIP text tower and its own labels. Images are preprocessed exactly as CLIP's image processor does (bicubic resize to 224, center crop, CLIP normalization).

- `cifar100_accuracy`, `cifar10_accuracy`: zero-shot top-1 accuracy (%) with the 18 CLIP-benchmark prompt templates per class (`a photo of a {c}.`, `a blurry photo of a {c}.`, ...).
- `transfer_zero_shot_accuracy`: zero-shot top-1 accuracy (%) averaged, unweighted, over six other zero-shot benchmarks: Caltech101, FER2013, Oxford-IIIT Pets, DTD, RESISC45 and EuroSAT (objects, faces, pets, textures, aerial and satellite scenes). It uses CLIP-benchmark's test splits, class names and templates (`eval/train/assets.json` lists them). It measures whether the adaptation keeps zero-shot recognition working outside the adaptation domain.
- `coco_retrieval_mean_recall`: zero-shot image-to-text and text-to-image retrieval on about 2,500 COCO val2017 photos with 5 captions each; the mean of Recall@1, @5 and @10 in both directions (%).
- `feature_preservation_cosine`: mean cosine similarity between your image embeddings and the original CLIP image embeddings (mean over the CIFAR-100, CIFAR-10 and COCO image sets).

**Mean offset.** Before zero-shot classification and retrieval, the evaluator removes, on each evaluation set, the average difference between your embeddings and the original CLIP embeddings of the same images (`f <- f - mean(f - f_original)`). Your encoder therefore contributes how it embeds each image *relative to the others*; a constant shift of all embeddings changes none of the accuracy or retrieval numbers. The unadapted model is scored exactly as under the standard protocol. `feature_preservation_cosine` uses the raw embeddings, so a shift still counts against preservation.

All five metrics are higher-is-better. The hidden test weighs them per experiment with coefficients 1.0 (`cifar100_accuracy`), 0.6 (`cifar10_accuracy`), 0.5 (`transfer_zero_shot_accuracy`), 0.5 (`coco_retrieval_mean_recall`) and 0.25 (`feature_preservation_cosine`). The two experiments weigh 0.5 each (`scoring/reference.json`).

**Failures.** A submission is scored as failed in an experiment when any of these holds:
- its checkpoint is missing for that experiment;
- the checkpoint cannot be loaded into the original architecture;
- it contains non-finite weights or produces non-finite embeddings;
- `feature_preservation_cosine` is below **0.98**.

A failed submission gets 0 for the four accuracy/recall metrics and -1 for the cosine.

## Train side and hidden test

- **Train side.** `bash scripts/evaluate_train.sh` (no arguments) scores every checkpoint on visible data and writes `scoring/scores_train.json`; `bash scripts/evaluate.sh` writes the same numbers to `scoring/scores.json`. The visible data is:
  - a labeled hold-out of the last 5,000 CIFAR-100 and 5,000 CIFAR-10 training images, never part of the adaptation pools;
  - one half of COCO val2017;
  - one half of each transfer dataset's test split.
- **Hidden test.** It runs the same measurement on data you do not receive: the full 10,000-image CIFAR-100 and CIFAR-10 test sets, the other half of COCO val2017, and the other half of each transfer test split (about 15k images). Only its scores count.
- Labels and images of the evaluation data (hold-out, COCO, transfer datasets, CIFAR test sets) must not be used for adaptation.

## Baselines and reference

`clip_baseline`, the unadapted CLIP ViT-B/32, is scored by the evaluator in every run. The reproduced reference method scores, on the hidden test:

| experiment | method | CIFAR-100 acc | CIFAR-10 acc | transfer acc | COCO mean recall | preservation cosine |
|---|---|---|---|---|---|---|
| CIFAR-100 pool | clip_baseline | 65.08 | 89.83 | 59.56 | 69.34 | 1.0000 |
| CIFAR-100 pool | reference | 66.18 | 89.97 | 58.86 | 69.93 | 0.9977 |
| CIFAR-10 pool | clip_baseline | 65.08 | 89.83 | 59.56 | 69.34 | 1.0000 |
| CIFAR-10 pool | reference | 65.72 | 90.56 | 59.11 | 69.72 | 0.9979 |

- **Seed and rerun noise.** Across five seeds, the reference's CIFAR accuracies vary by about 0.1 to 0.15 points (std), and its transfer accuracy by about 0.1. The stored reference is seed 0. Reruns with the same code and GPU type reproduce it exactly.
- **Trade-off.** The reference gains on CIFAR and COCO but loses about 0.5 to 0.7 transfer points against the unadapted model. Adapting on CIFAR images costs some zero-shot accuracy elsewhere.
- **Paper scale.** The source paper reports, for CLIP ViT-B/16 adapted on ImageNet: 89.98 → 91.13 (CIFAR-10), 65.61 → 67.38 (CIFAR-100), and 62.77 → 63.04 on the mean of the six transfer datasets. Those numbers are not on this benchmark's scale.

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 37m | **GPU**: 2.4h
- **Jobs**: 14 total (10 completed, 2 failed)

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 34m | **GPU**: 2.4h
- **Jobs**: 18 total (13 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
