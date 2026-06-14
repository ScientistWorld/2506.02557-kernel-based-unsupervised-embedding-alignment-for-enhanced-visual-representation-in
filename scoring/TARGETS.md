# Scoring Targets

Optimize `cifar100_accuracy` first and `cifar10_accuracy` second in both zero-shot adaptation experiments:

- `cifar100_train_zero_shot_alignment`
- `cifar10_train_zero_shot_alignment`

Constraint metrics:
- `feature_preservation_cosine` should remain high, indicating the submitted image features stay close to the original image features.
- `target_kernel_mse` should decrease, indicating the submitted model moves image pairwise similarities toward the fixed external visual reference.
