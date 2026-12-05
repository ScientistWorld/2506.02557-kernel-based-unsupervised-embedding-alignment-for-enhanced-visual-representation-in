# Constraints

- **What to adapt.** Adapt only CLIP ViT-B/32's image tower. The text tower, tokenizer, prompts, preprocessing and the mean-offset removal are fixed by the evaluator. Submit a checkpoint that loads into the original image-tower architecture.
- **Images only.** Use only the provided unlabeled pool of each experiment: the CIFAR-100 pool for `cifar100_train_zero_shot_alignment` and the CIFAR-10 pool for `cifar10_train_zero_shot_alignment`. Publicly available pretrained vision-only models (e.g. the provided DINOv2) may be used as teachers.
- **Not allowed during adaptation:**
  - CIFAR labels from any source, including re-downloading the archives;
  - anything under `eval/train/downloads/` (labels or images of the CIFAR hold-out, the COCO half, the transfer datasets' half);
  - the CIFAR test sets, COCO, or the transfer datasets' images and labels;
  - the text tower, class names or prompts of the evaluation. The task is image-only adaptation, not task-specific tuning to the evaluation's label sets.
- **Hard floor.** `feature_preservation_cosine` below 0.98 on the hidden test fails the experiment.
- **Reporting.** Report resource changes (training length, batch size, teacher model).
