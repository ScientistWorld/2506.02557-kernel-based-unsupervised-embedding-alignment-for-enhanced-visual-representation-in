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

The evaluator computes everything itself from your image tower:

- `cifar100_accuracy`, `cifar10_accuracy`: zero-shot top-1 accuracy (%), using your image tower, the original CLIP text tower, the 18 CLIP-benchmark prompt templates per class (`a photo of a {c}.`, `a blurry photo of a {c}.`, ...) and the evaluator's own labels. Images are preprocessed exactly as CLIP's image processor does (bicubic resize to 224, center crop, CLIP normalization).
- `coco_retrieval_mean_recall`: zero-shot image-to-text and text-to-image retrieval on about 2,500 COCO val2017 photos with 5 captions each, using the original text tower; the mean of Recall@1, @5 and @10 in both directions (%).
- `feature_preservation_cosine`: mean cosine similarity between your image embeddings and the original CLIP image embeddings on the evaluation images (mean over the CIFAR-100, CIFAR-10 and COCO image sets).

All four are higher-is-better. The hidden test weighs them per experiment with coefficients 1.0 (`cifar100_accuracy`), 0.6 (`cifar10_accuracy`), 0.5 (`coco_retrieval_mean_recall`) and 0.25 (`feature_preservation_cosine`); the two experiments weigh 0.5 each (`scoring/reference.json`).

**Failures.** A submission is scored as failed in an experiment, receiving 0 for the three accuracy/recall metrics and -1 for the cosine, when its checkpoint is missing for that experiment, cannot be loaded into the original architecture, contains non-finite weights or produces non-finite embeddings, or when `feature_preservation_cosine` is below **0.98**.

## Train side and hidden test

- `bash scripts/evaluate_train.sh` (no arguments) scores every checkpoint on visible data: a labeled hold-out of the last 5,000 CIFAR-100 and 5,000 CIFAR-10 training images (never part of the adaptation pools) and one half of COCO val2017. It writes `scoring/scores_train.json`. `bash scripts/evaluate.sh` writes the same numbers to `scoring/scores.json`.
- The hidden test runs the same measurement on data you do not receive: the full 10,000-image CIFAR-100 and CIFAR-10 test sets and the other half of COCO val2017. Only its scores count. Using the hold-out labels (or any CIFAR labels) for adaptation is not allowed.

## Baselines and reference

`clip_baseline`, the unadapted CLIP ViT-B/32, is scored by the evaluator in every run. The reproduced reference method scores, on the hidden test:

| experiment | method | CIFAR-100 acc | CIFAR-10 acc | COCO mean recall | preservation cosine |
|---|---|---|---|---|---|
| CIFAR-100 pool | clip_baseline | 65.08 | 89.83 | 69.34 | 1.0000 |
| CIFAR-100 pool | reference | 66.30 | 90.04 | 69.79 | 0.9972 |
| CIFAR-10 pool | clip_baseline | 65.08 | 89.83 | 69.34 | 1.0000 |
| CIFAR-10 pool | reference | 65.46 | 90.55 | 69.75 | 0.9975 |

Across three seeds the reference's CIFAR accuracies vary by about 0.1 to 0.2 points (std). The source paper reports, for CLIP ViT-B/16 adapted on ImageNet, 89.98 → 91.13 (CIFAR-10) and 65.61 → 67.38 (CIFAR-100); those numbers are not on this benchmark's scale.
