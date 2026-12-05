# Scoring Targets

Both experiments (`cifar100_train_zero_shot_alignment`, `cifar10_train_zero_shot_alignment`), hidden test:

Benefit metrics
- `cifar100_accuracy` (primary, coefficient 1.0): raise zero-shot CIFAR-100 accuracy.
- `cifar10_accuracy` (coefficient 0.6): raise zero-shot CIFAR-10 accuracy.

Constraint metrics
- `coco_retrieval_mean_recall` (coefficient 0.5): image-text retrieval on held-out COCO photos with the original text tower must not degrade; higher is better.
- `feature_preservation_cosine` (coefficient 0.25): the adapted embeddings must stay close to the original CLIP embeddings; higher is better, and a value below 0.98 scores the experiment as failed.

Reference to beat (hidden test, seed 0): CIFAR-100 pool 66.30 / 90.04 / 69.79 / 0.9972; CIFAR-10 pool 65.46 / 90.55 / 69.75 / 0.9975 (CIFAR-100 acc / CIFAR-10 acc / COCO mean recall / cosine). Unadapted CLIP: 65.08 / 89.83 / 69.34 / 1.0.
