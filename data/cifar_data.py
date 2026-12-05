"""Unlabeled CIFAR adaptation pools and the image preprocessing used for adaptation.

The adaptation pools hold raw pixels only, without labels:

    data/downloads/cifar100_adapt_images.u8   45000 x 3 x 32 x 32 uint8 (CIFAR-100 train images 0..44999)
    data/downloads/cifar10_adapt_images.u8    45000 x 3 x 32 x 32 uint8 (CIFAR-10 train images 0..44999)

`scripts/download.sh` builds them from the public CIFAR binary archives. The last 5000 training
images of each dataset are held out for the train-side evaluator and are not in the pools.

Preprocessing reproduces the Hugging Face image processors of the two models exactly (PIL bicubic
resize of the uint8 image, integer center crop), but runs the float rescale/normalize on the
GPU, which is much faster than the processors' per-image numpy path:

* CLIP: resize shortest edge to 224, center crop 224, CLIP mean/std.
* DINOv2's own processor: resize shortest edge to 256, center crop 224, ImageNet mean/std
  (`AdaptationDataset(with_dino=True)`; a model may instead feed a teacher the CLIP view).
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image


POOL_FILES = {
    "cifar10": "cifar10_adapt_images.u8",
    "cifar100": "cifar100_adapt_images.u8",
}

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
DINO_MEAN = (0.485, 0.456, 0.406)
DINO_STD = (0.229, 0.224, 0.225)


def load_adaptation_images(dataset, root="data/downloads"):
    """Return the unlabeled adaptation pool as an (N, 32, 32, 3) uint8 array."""
    if dataset not in POOL_FILES:
        raise ValueError(f"unknown dataset: {dataset}")
    path = Path(root) / POOL_FILES[dataset]
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size == 0 or raw.size % 3072:
        raise ValueError(f"{path}: size {raw.size} is not a whole number of 32x32x3 images")
    return np.ascontiguousarray(raw.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))


def resize_shortest_edge(image, short):
    """PIL bicubic resize so the shorter side equals `short` (Hugging Face rounding)."""
    width, height = image.size
    if width <= height:
        new_w, new_h = short, int(short * height / width)
    else:
        new_h, new_w = short, int(short * width / height)
    return image.resize((new_w, new_h), resample=Image.BICUBIC)


def center_crop(array, size):
    height, width = array.shape[:2]
    top = (height - size) // 2
    left = (width - size) // 2
    return array[top:top + size, left:left + size]


def clip_resize_crop(image, size=224):
    """uint8 (size, size, 3) array the CLIP processor would feed to the model, before normalizing."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    return np.ascontiguousarray(center_crop(np.asarray(resize_shortest_edge(image, size)), size))


def dino_resize_crop(image, short=256, size=224):
    """uint8 (size, size, 3) array the DINOv2 processor would feed to the model, before normalizing."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    return np.ascontiguousarray(center_crop(np.asarray(resize_shortest_edge(image, short)), size))


def normalize_pixels(batch_u8, mean, std, device):
    """(B, H, W, 3) uint8 tensor -> (B, 3, H, W) float32 model input on `device`."""
    x = batch_u8.to(device, non_blocking=True).permute(0, 3, 1, 2).float() * (1.0 / 255.0)
    mean_t = torch.tensor(mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    return (x - mean_t) / std_t


class AdaptationDataset(torch.utils.data.Dataset):
    """Yields (clip_u8, dino_u8, index) for each unlabeled adaptation image."""

    def __init__(self, images, with_dino=True):
        self.images = images
        self.with_dino = with_dino

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = Image.fromarray(self.images[idx])
        clip_u8 = torch.from_numpy(clip_resize_crop(image))
        dino_u8 = torch.from_numpy(dino_resize_crop(image)) if self.with_dino else torch.zeros(1, dtype=torch.uint8)
        return clip_u8, dino_u8, idx
