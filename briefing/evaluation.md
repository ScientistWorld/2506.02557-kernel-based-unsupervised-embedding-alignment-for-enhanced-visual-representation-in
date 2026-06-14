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
