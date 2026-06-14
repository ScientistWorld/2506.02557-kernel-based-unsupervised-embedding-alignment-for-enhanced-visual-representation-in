# Scoring Targets

Optimize `cifar100_accuracy` first and `cifar10_accuracy` second in the `cifar_zero_shot_alignment` experiment.

Constraint metrics:
- `text_compat_cosine` should remain high, indicating the aligned image features stay close to the original CLIP image features.
- `target_kernel_mse` should decrease, indicating the method actually moves CLIP pairwise similarities toward the DINOv2 teacher kernel.

