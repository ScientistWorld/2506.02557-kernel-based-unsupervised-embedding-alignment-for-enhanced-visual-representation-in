# Problem Definition

## Research Question

Can an existing vision-language image encoder be adapted with unlabeled images only, so that its visual representations become better for recognition while staying compatible with the original, frozen text encoder and with anything else built on the original image embeddings?

## Setting

- Model to adapt: OpenAI CLIP ViT-B/32 (`data/downloads/clip-vit-base-patch32`). Only the image tower (vision transformer + visual projection) is adapted; the text tower stays exactly as released.
- Adaptation data: an unlabeled pool of 45,000 CIFAR training images per experiment (`data/downloads/cifar100_adapt_images.u8`, `data/downloads/cifar10_adapt_images.u8`, raw 3x32x32 uint8 pixels, no labels). Pretrained vision-only models may be used as additional sources of signal (a DINOv2 ViT-S/14 is provided in `data/downloads/dinov2-small`).
- No labels of any kind are part of the adaptation: neither CIFAR labels nor labels of the train-side evaluation hold-out.

## Why It Matters

Vision-language models support open-vocabulary recognition through text prompts, but their image features lag behind vision-only foundation models on fine visual detail. Re-training the whole model, or changing the embedding space, breaks compatibility with the text side and with downstream modules (for example multimodal language models) trained on the original embeddings. A useful adaptation improves visual recognition cheaply, from images alone, and leaves the embedding space usable as a drop-in replacement.

## Success Criteria

A successful solution raises zero-shot classification accuracy over the unadapted model on the adaptation domain, measured with the frozen original text tower and fixed prompts. It must also meet three conditions:

- **Zero-shot recognition elsewhere.** It keeps zero-shot recognition working on other image domains (objects, faces, pets, textures, aerial and satellite scenes).
- **Image-text alignment.** It keeps image-text alignment on a different task and image domain (caption retrieval on natural photos) at least as good as the unadapted model.
- **Closeness to the original.** It keeps the adapted image embeddings close to the original ones. A hard minimum applies; see `briefing/evaluation.md`.

Gains must come from how images are embedded relative to one another. Shifting all embeddings by a common offset earns nothing; see `briefing/evaluation.md`.
