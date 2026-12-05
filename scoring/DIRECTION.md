# Direction

Work within the paper's problem family: image-only adaptation of a vision-language image encoder from unlabeled images, so that zero-shot recognition improves while image-text compatibility and the embedding space are preserved.

Promising axes: the adaptation objective (what structure to transfer from a vision-only teacher, and how), the choice and use of teachers, how preservation is enforced, optimization and schedule, and use of the unlabeled pool (augmentation, sampling). Gains that come with more embedding drift are traded against the retrieval and preservation constraints.

Out of scope: supervised training on any labels, pseudo-labelling or prompt-based self-training with the evaluation's class names or text tower, and closed-form edits that only re-bias class scores (they move the embeddings without improving the representation and are limited by the preservation threshold).
