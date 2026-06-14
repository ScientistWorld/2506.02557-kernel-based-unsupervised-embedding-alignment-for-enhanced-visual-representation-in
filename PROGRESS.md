# Progress

## What Works

The paper has been analyzed and the authors' released code is included in `method/KUEA`. A compact reproduction of the actual KUEA computation is implemented in `method/kuea_repro`: it computes CLIP image features, frozen original CLIP features, frozen DINOv2 features, normalized degree-3 polynomial kernels, the kernel-matching loss, and the CLIP feature-preservation loss.

The evaluation path is method-agnostic. Methods write prediction JSONL files and optional scalar diagnostics; `scripts/evaluate.sh` reads those artifacts through `eval/evaluate_outputs.py` and writes `scoring/scores.json`.

Continuation audit on 2026-06-14 confirmed the implementation is not a surrogate, the evaluator does not import from `method/`, and both completed score entries come from prediction artifacts produced by the method jobs. `scripts/run.sh` now calls `scripts/reproduce.sh` so a fresh submitted job reruns both scaled experiments end-to-end.

Final audit on 2026-06-14 04:46 UTC tightened the reusable scorer: the default `scoring/scores.json` now includes the balanced-accuracy and majority-prediction-rate constraint metrics declared in `scoring/reference.json`, not only the headline accuracies and alignment diagnostics. `python validate.py --compare` passes after this repair.

Follow-up audit on 2026-06-14 found that `feature_preservation_cosine` and `target_kernel_mse` were copied from method-written `metrics.json`. The evaluator has been changed to recompute those diagnostics from the submitted checkpoint artifact, frozen original CLIP, frozen DINOv2, and CIFAR probe images in `eval/probe_diagnostics.py`, so future methods cannot self-report those constraint metrics.

## Results

The completed compute jobs ran the scaled KUEA reproduction and wrote `scoring/scores.json`.

Primary scaled CIFAR reproduction, 800 steps with all 50,000 CIFAR-100 train images and full CIFAR-10/100 test sets:

- CLIP baseline: CIFAR-10 88.97, CIFAR-100 63.10, teacher-kernel MSE 0.3192, feature-preservation cosine 1.0000.
- KUEA aligned: CIFAR-10 89.15, CIFAR-100 63.36, teacher-kernel MSE 0.2550, feature-preservation cosine 0.9983.
- Full-split constraint checks: CIFAR-100 balanced accuracy improves from 63.10 to 63.36 and majority-prediction rate decreases from 2.91 to 2.86.

Additional adaptation setting, 800 steps with all 50,000 CIFAR-10 train images and full CIFAR-10/100 test sets:

- CLIP baseline: CIFAR-10 88.97, CIFAR-100 63.10, teacher-kernel MSE 0.3086, feature-preservation cosine 1.0000.
- KUEA aligned: CIFAR-10 88.85, CIFAR-100 63.29, teacher-kernel MSE 0.2444, feature-preservation cosine 0.9985.
- Full-split constraint checks: CIFAR-100 balanced accuracy improves from 63.10 to 63.29 and majority-prediction rate decreases from 2.91 to 2.87.

This supports `core_claim_plus`: the paper's actual kernel-alignment procedure improves the primary CIFAR-100 zero-shot metric in two adaptation settings while reducing teacher-kernel mismatch and preserving the original CLIP image-feature space. The CIFAR-10 metric is mixed in the second setting, with a small decrease, so the result should not be read as a uniform gain on every downstream dataset.

Reference paper results for ViT-B-16:

- CLIP baseline: CIFAR-10 89.98, CIFAR-100 65.61, ImageNet 67.72.
- KUEA aligned: CIFAR-10 91.13, CIFAR-100 67.38, ImageNet 67.84.

## Remaining

Higher milestones would require reproducing more of the paper's experiment matrix, especially ImageNet-1K, out-of-distribution and fine-grained perception benchmarks, retrieval, probing, and VLM downstream evaluations. The current environment is intentionally scoped to public, self-contained CIFAR benchmarks for reusable optimization.

## Issues

The original ImageNet training protocol is too large for an initial reproducible smoke test and ImageNet is not self-contained for a fresh public download. The first environment uses CIFAR-100 train images as the unlabeled adaptation set and evaluates on CIFAR-10/100.

The first GPU job failed at checkpoint saving: Transformers' safetensors path rejected a non-contiguous `visual_projection.weight`. The method had finished training, but aligned predictions were not written. The reproduction now saves the aligned CLIP checkpoint with PyTorch serialization. The second and third jobs completed successfully.

The evaluator originally trusted method-written scalar diagnostics for the kernel and feature-preservation probes. This has been fixed in code; a short GPU evaluation job is being submitted to regenerate `scoring/scores*.json` with evaluator-computed diagnostics.

## Deviations from Paper

- The paper trains on ImageNet-1K train. This reproduction starts with CIFAR-100 train images because they are public, small, and self-contained for `scripts/download.sh`.
- The paper reports CLIP ViT-B-16 with a larger DINOv2 teacher. This reproduction uses `openai/clip-vit-base-patch32` and `facebook/dinov2-small` to keep the first job within the budget and available offline.
- The paper trains for two ImageNet epochs with batch size 128 on two GPUs for ViT-B-16. This reproduction keeps the same optimization procedure but scales the number of steps, samples, and batch size for a one-GPU benchmark.
