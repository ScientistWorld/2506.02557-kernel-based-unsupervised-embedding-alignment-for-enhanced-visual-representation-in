# Kernel-based Unsupervised Embedding Alignment for Enhanced Visual Representation in Vision-language Models

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2506.02557"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2506.02557-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2506.02557](https://arxiv.org/abs/2506.02557) |
|:---|:---|
| **Domain** | Vision-language representation learning |
| **TL;DR** | KUEA fine-tunes CLIP's image encoder on unlabeled images by aligning its pairwise embedding kernel to DINOv2 while keeping it close to the original CLIP feature space. |

## Summary

The paper addresses the gap between CLIP's useful image-text alignment and stronger vision-only representations. Its method adapts the CLIP image encoder without labels by matching a normalized polynomial kernel over image embeddings to a DINOv2 teacher kernel, while a preservation term keeps adapted features compatible with CLIP text features. The paper reports improved zero-shot classification on CIFAR and ImageNet with small or positive changes to vision-language performance.

## Problem

Can an existing vision-language image encoder be adapted with unlabeled images so that its visual representations become stronger for recognition while preserving compatibility with the original text interface?

The benchmark asks for image-only adaptation: no target task labels are used during adaptation, and zero-shot classification must still use the fixed text prompts and label names.

## The paper's method

The paper proposes Kernel-based Unsupervised Embedding Alignment (KUEA), an image-only fine-tuning method for improving CLIP visual representations by matching their pairwise structure to a stronger vision-only encoder while regularizing the adapted features to stay close to the original CLIP space.

## Key results of the paper

- On ViT-B-16, CIFAR-100 zero-shot accuracy improves from 65.61 to 67.38 in the paper.
- CIFAR-10 zero-shot accuracy improves from 89.98 to 91.13.
- ImageNet top-1 accuracy is preserved or slightly improved, from 67.72 to 67.84.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.5-xhigh` | +169.4 |
| `gpt-5.6-sol-xhigh` | +163.2 |
| `gpt-5.6-luna-xhigh` | +80.1 |
| `gpt-5.6-terra-xhigh` | +41.7 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2506.02557 --mode innovate --agent claude-code
sw evaluate 2506.02557
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

