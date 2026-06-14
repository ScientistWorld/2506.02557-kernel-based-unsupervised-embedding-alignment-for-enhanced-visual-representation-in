# Problem Definition

## Research Question

Can an existing vision-language image encoder be adapted with unlabeled images so that its visual representations become stronger for recognition while preserving compatibility with the original text interface?

The benchmark asks for image-only adaptation: no target task labels are used during adaptation, and zero-shot classification must still use the fixed text prompts and label names.

## Why It Matters

Vision-language models are useful because they support open-vocabulary recognition through text prompts, but their visual features can lag behind vision-only foundation models. A good solution should improve visual representation quality without destroying the model's ability to compare images with text.

## Success Criteria

A successful solution improves zero-shot image classification accuracy over the unadapted baseline and preserves the original representation space closely enough that prompt-based recognition remains usable. The evaluation also checks representation-quality diagnostics so that improvements cannot come only from overfitting the classification labels.
