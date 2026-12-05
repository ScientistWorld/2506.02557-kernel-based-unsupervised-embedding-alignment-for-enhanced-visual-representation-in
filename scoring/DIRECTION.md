# Direction

Work within the paper's problem family: image-only adaptation of a vision-language image encoder from unlabeled images. Zero-shot recognition should improve while three things are preserved:
- image-text compatibility;
- zero-shot recognition on other image domains;
- the embedding space.

Promising axes:
- the adaptation objective: what structure to transfer from a vision-only teacher, and how;
- the choice and use of teachers;
- how preservation is enforced;
- optimization and schedule;
- use of the unlabeled pool (augmentation, sampling).

Gains that come with more embedding drift trade off against the retrieval, transfer and preservation constraints. On this benchmark the reference trades about 0.5 to 0.7 transfer-accuracy points for its CIFAR gains, so recovering transfer while keeping the CIFAR gains is open room.

Out of scope:
- supervised training on any labels;
- pseudo-labelling or prompt-based self-training with the evaluation's class names or text tower;
- edits that only move all embeddings by a common offset. The evaluator removes the mean offset, so they earn nothing and cost preservation.
