# Paper's Method

## Key Contribution

The paper proposes Kernel-based Unsupervised Embedding Alignment (KUEA), an image-only fine-tuning method for improving CLIP visual representations by matching their pairwise structure to a stronger vision-only encoder while regularizing the adapted features to stay close to the original CLIP space.

## Approach

For a batch of unlabeled images, the method computes image embeddings from the trainable CLIP image encoder, frozen embeddings from the original CLIP image encoder, and frozen embeddings from a DINOv2 teacher. It builds normalized polynomial kernel matrices over the CLIP and DINOv2 embeddings, then minimizes the squared difference between those kernel matrices. A feature-preservation penalty minimizes the squared distance between adapted and original CLIP image embeddings.

The main objective is:

`w * ||K_clip(adapted images) - K_teacher(images)||^2 + ||f_adapted(images) - f_original(images)||^2`

The paper uses a degree-3 polynomial kernel. The DINOv2 kernel uses `gamma = 1 / embedding_dim` and `coef0 = 1`; the CLIP kernel's `gamma` and `coef0` are trainable. The text encoder remains fixed. The authors initialize the CLIP kernel's parameters by fitting its kernel matrix to DINOv2's on sampled training images, and train for 2 epochs with AdamW (lr 1e-5, weight decay 1e-4), a cosine schedule with a short linear warm-up (about 7% of the steps) and `w = 0.5`.

## Main Claims

The primary claim is that image-only kernel alignment improves zero-shot visual recognition while preserving CLIP's vision-language compatibility. Secondary claims include gains on out-of-distribution visual benchmarks, retrieval benchmarks, compatibility with vision-language QA backbones, and positive ablations for the kernel-alignment term.
