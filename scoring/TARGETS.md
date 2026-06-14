# Scoring Targets

Optimize `cifar100_accuracy` first and `cifar10_accuracy` second in both zero-shot alignment experiments:

- `cifar100_train_zero_shot_alignment`
- `cifar10_train_zero_shot_alignment`

Constraint metrics:
- `feature_preservation_cosine` should remain high, indicating the aligned image features stay close to the original CLIP image features.
- `target_kernel_mse` should decrease, indicating the method actually moves CLIP pairwise similarities toward the DINOv2 teacher kernel.
