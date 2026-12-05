# Experiments

Both experiments score a submitted CLIP ViT-B/32 image tower on the hidden test with the same five metrics (see `briefing/evaluation.md`). Each is worth half of the rank.

## cifar100_train_zero_shot_alignment

This experiment establishes whether adapting the image encoder on unlabeled CIFAR-100 training images improves zero-shot object recognition. Recognition is measured with the untouched text encoder and fixed prompts, on held-out images of two distributions:
- the same distribution (CIFAR-100 test);
- a related one (CIFAR-10 test).

Its constraints check that the gain does not come at the cost of three things:
- **Zero-shot recognition elsewhere:** the mean accuracy over six zero-shot benchmarks from other image domains.
- **General image-text alignment:** caption retrieval on natural COCO photos.
- **The embedding space itself:** cosine to the original embeddings, with a hard minimum of 0.98.

Accuracy and retrieval are measured after removing each submission's average embedding offset from the original model on every evaluation set. Only changes in how images are embedded relative to one another count.

## cifar10_train_zero_shot_alignment

The same measurement after adapting on unlabeled CIFAR-10 training images instead. It checks that the result holds when the unlabeled adaptation distribution changes:
- CIFAR-10 is now the in-distribution test set.
- CIFAR-100 measures transfer to a broader label space than the adaptation images cover.
