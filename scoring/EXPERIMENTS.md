# Experiments

## cifar100_train_zero_shot_alignment

This experiment checks whether image-only adaptation on CIFAR-100 training images improves zero-shot object recognition on CIFAR while preserving compatibility with the original vision-language model. The evaluator reads prediction files and, when checkpoint artifacts are available, computes representation diagnostics from fixed probe data; it does not train or regenerate method outputs.

## cifar10_train_zero_shot_alignment

This experiment repeats the same evaluation after adapting on CIFAR-10 training images. It tests whether the result remains useful when the unlabeled adaptation image distribution changes, using the same artifact-reading evaluation contract as the CIFAR-100 adaptation setting.
