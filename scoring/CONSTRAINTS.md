# Constraints

- Adapt only CLIP ViT-B/32's image tower; the text tower, tokenizer, prompts and preprocessing are fixed by the evaluator. Submit a checkpoint that loads into the original image-tower architecture.
- Adaptation uses images only: the provided unlabeled pool of each experiment (CIFAR-100 pool for `cifar100_train_zero_shot_alignment`, CIFAR-10 pool for `cifar10_train_zero_shot_alignment`). Publicly available pretrained vision-only models (e.g. the provided DINOv2) may be used as teachers.
- Not allowed: CIFAR labels from any source (including re-downloading the archives), the labels or images of the train-side hold-out (`eval/train/downloads/`), the CIFAR test sets, COCO, or the text tower / class names / prompts of the evaluation during adaptation (the task is image-only adaptation, not task-specific tuning to the evaluation's label set).
- `feature_preservation_cosine` below 0.98 on the hidden test fails the experiment. Resource changes (training length, batch size, teacher model) should be reported.
