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
