# Constraints

Future methods must use the same CIFAR train/test splits and the same zero-shot prompt format when reporting this benchmark.

The preservation constraint is measured as adapted-image-feature cosine against the original CLIP image encoder, not as a direct image-text score. Text compatibility is assessed indirectly by zero-shot classification with the frozen text encoder and fixed prompt format.

Resource scaling should be reported explicitly. Improvements should not come from replacing the task with supervised CIFAR label training, tuning text prompts on the test set, or evaluating on a different subset without documenting it.
