# Experiments

## cifar100_train_zero_shot_alignment

This experiment checks whether an image-only alignment run on CIFAR-100 training images improves zero-shot object recognition on CIFAR while preserving compatibility with the original vision-language model. The evaluator reads prediction files and scalar metrics produced by a method run; it does not train or regenerate outputs.

## cifar10_train_zero_shot_alignment

This experiment repeats the same evaluation after adapting on CIFAR-10 training images. It tests whether the alignment procedure remains useful when the unlabeled adaptation image distribution changes.
