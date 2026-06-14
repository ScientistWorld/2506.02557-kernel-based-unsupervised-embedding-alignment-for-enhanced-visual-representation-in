# Overview

- **Paper ID:** 2506.02557
- **Title:** Kernel-based Unsupervised Embedding Alignment for Enhanced Visual Representation in Vision-language Models
- **Domain:** Vision-language representation learning
- **TL;DR:** KUEA fine-tunes CLIP's image encoder on unlabeled images by aligning its pairwise embedding kernel to DINOv2 while keeping it close to the original CLIP feature space.

## Short Summary

The paper addresses the gap between CLIP's useful image-text alignment and stronger vision-only representations. Its method adapts the CLIP image encoder without labels by matching a normalized polynomial kernel over image embeddings to a DINOv2 teacher kernel, while a preservation term keeps adapted features compatible with CLIP text features. The paper reports improved zero-shot classification on CIFAR and ImageNet with small or positive changes to vision-language performance.

## Key Results

- On ViT-B-16, CIFAR-100 zero-shot accuracy improves from 65.61 to 67.38 in the paper.
- CIFAR-10 zero-shot accuracy improves from 89.98 to 91.13.
- ImageNet top-1 accuracy is preserved or slightly improved, from 67.72 to 67.84.
