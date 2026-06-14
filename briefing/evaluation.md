# Evaluation

## Metrics

- `cifar100_accuracy`: zero-shot top-1 accuracy on CIFAR-100, reported as a percentage. Higher is better and this is the primary metric.
- `cifar10_accuracy`: zero-shot top-1 accuracy on CIFAR-10, reported as a percentage. Higher is better.
- `target_kernel_mse`: mean squared mismatch between pairwise image similarities from the adapted model and a fixed vision-teacher target on held-out adaptation images. Lower is better.
- `feature_preservation_cosine`: mean cosine similarity between adapted and original image features on held-out adaptation images. Higher is better. This is an image-feature preservation proxy; text compatibility is tested by zero-shot classification with the frozen text encoder.

## Baselines and Targets

The reference baseline is the unadapted CLIP image/text model evaluated with the same prompt template, `This is a photo of a {class}`. The paper reports for ViT-B-16 CLIP: 89.98% on CIFAR-10, 65.61% on CIFAR-100, and 67.72% on ImageNet. The proposed adapted model reports 91.13% on CIFAR-10, 67.38% on CIFAR-100, and 67.84% on ImageNet.

This reproduction uses CIFAR train/test data as a scaled public environment while keeping the same zero-shot classification style. Scores should be compared primarily by the gap between the adapted model and the local CLIP baseline.

## Evaluation Protocol

Methods write JSONL prediction files under an output directory:

- `predictions/baseline_cifar10.jsonl`
- `predictions/baseline_cifar100.jsonl`
- `predictions/kuea_aligned_cifar10.jsonl`
- `predictions/kuea_aligned_cifar100.jsonl`

Each row contains `label` and `prediction` integer fields. Optional scalar diagnostics are written to `metrics.json`. Run `scripts/evaluate.sh <output_dir>` to produce `scoring/scores.json`. The evaluator is method-agnostic and only reads these artifacts.
