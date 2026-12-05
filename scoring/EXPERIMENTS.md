# Experiments

Both experiments score a submitted CLIP ViT-B/32 image tower on the hidden test with the same four metrics (see `briefing/evaluation.md`). Each is worth half of the rank.

## cifar100_train_zero_shot_alignment

Establishes whether adapting the image encoder on unlabeled CIFAR-100 training images improves zero-shot object recognition on held-out images of the same distribution (CIFAR-100 test) and of a related one (CIFAR-10 test), measured with the untouched text encoder and fixed prompts. Its constraints check that the gain does not come at the cost of general image-text alignment (caption retrieval on natural COCO photos) or of the embedding space itself (cosine to the original embeddings, with a hard minimum of 0.98).

## cifar10_train_zero_shot_alignment

The same measurement after adapting on unlabeled CIFAR-10 training images instead. It checks that the result holds when the unlabeled adaptation distribution changes: the in-distribution test set is now CIFAR-10, and CIFAR-100 measures transfer to a broader label space than the adaptation images cover.
