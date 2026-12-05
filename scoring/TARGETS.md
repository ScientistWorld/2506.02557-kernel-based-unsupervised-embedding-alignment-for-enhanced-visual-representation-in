# Scoring Targets

Both experiments (`cifar100_train_zero_shot_alignment`, `cifar10_train_zero_shot_alignment`) are scored on the hidden test.

Benefit metrics
- `cifar100_accuracy` (primary, coefficient 1.0): raise zero-shot CIFAR-100 accuracy.
- `cifar10_accuracy` (coefficient 0.6): raise zero-shot CIFAR-10 accuracy.

Constraint metrics
- `transfer_zero_shot_accuracy` (coefficient 0.5): mean zero-shot accuracy over Caltech101, FER2013, Oxford-IIIT Pets, DTD, RESISC45 and EuroSAT. Zero-shot recognition outside the adaptation domain must not degrade; higher is better.
- `coco_retrieval_mean_recall` (coefficient 0.5): image-text retrieval on held-out COCO photos with the original text tower must not degrade; higher is better.
- `feature_preservation_cosine` (coefficient 0.25): the adapted embeddings must stay close to the original CLIP embeddings; higher is better. A value below 0.98 scores the experiment as failed.

Accuracy and retrieval are computed after removing the submission's mean embedding offset from the original model on each evaluation set.

Reference to beat (hidden test), as CIFAR-100 acc / CIFAR-10 acc / transfer acc / COCO mean recall / cosine:

| model | CIFAR-100 pool | CIFAR-10 pool |
|---|---|---|
| reference (paper settings, seed 0) | 66.18 / 89.97 / 58.86 / 69.93 / 0.9977 | 65.72 / 90.56 / 59.11 / 69.72 / 0.9979 |
| unadapted CLIP | 65.08 / 89.83 / 59.56 / 69.34 / 1.0 | 65.08 / 89.83 / 59.56 / 69.34 / 1.0 |
