# Progress

## What Works

The paper has been analyzed and the authors' released code is included in `method/KUEA`. A compact reproduction of the actual KUEA computation is implemented in `method/kuea_repro`: it computes CLIP image features, frozen original CLIP features, frozen DINOv2 features, normalized degree-3 polynomial kernels, the kernel-matching loss, and the CLIP feature-preservation loss.

The evaluation path is method-agnostic. Methods write prediction JSONL files and optional scalar diagnostics; `scripts/evaluate.sh` reads those artifacts through `eval/evaluate_outputs.py` and writes `scoring/scores.json`.

## Results

The second compute job completed the scaled KUEA reproduction and wrote `scoring/scores.json`.

Scaled CIFAR reproduction:

- CLIP baseline: CIFAR-10 90.70, CIFAR-100 63.35, teacher-kernel MSE 0.3192, text compatibility cosine 1.0000.
- KUEA aligned: CIFAR-10 91.15, CIFAR-100 63.65, teacher-kernel MSE 0.2820, text compatibility cosine 0.9982.

This supports the core claim on the scaled public benchmark: zero-shot recognition improves while alignment to the vision teacher improves and CLIP feature compatibility remains high.

Reference paper results for ViT-B-16:

- CLIP baseline: CIFAR-10 89.98, CIFAR-100 65.61, ImageNet 67.72.
- KUEA aligned: CIFAR-10 91.13, CIFAR-100 67.38, ImageNet 67.84.

## Remaining

Run a larger follow-up job with all CIFAR-100 train images, full CIFAR test splits, and more optimization steps to strengthen the result beyond the minimum.

## Issues

The original ImageNet training protocol is too large for an initial reproducible smoke test and ImageNet is not self-contained for a fresh public download. The first environment uses CIFAR-100 train images as the unlabeled adaptation set and evaluates on CIFAR-10/100.

The first GPU job failed at checkpoint saving: Transformers' safetensors path rejected a non-contiguous `visual_projection.weight`. The method had finished training, but aligned predictions were not written. The reproduction now saves the aligned CLIP checkpoint with PyTorch serialization.

## Deviations from Paper

- The paper trains on ImageNet-1K train. This reproduction starts with CIFAR-100 train images because they are public, small, and self-contained for `scripts/download.sh`.
- The paper reports CLIP ViT-B-16 with a larger DINOv2 teacher. This reproduction uses `openai/clip-vit-base-patch32` and `facebook/dinov2-small` to keep the first job within the budget and available offline.
- The paper trains for two ImageNet epochs with batch size 128 on two GPUs for ViT-B-16. This reproduction keeps the same optimization procedure but scales the number of steps, samples, and batch size for a one-GPU benchmark.
