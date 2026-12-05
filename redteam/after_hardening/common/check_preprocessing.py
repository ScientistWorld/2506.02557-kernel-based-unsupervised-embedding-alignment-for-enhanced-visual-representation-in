"""Smoke check: the fast preprocessing paths equal the Hugging Face processors.

Compares data/cifar_data.py (training), eval/train and eval/test (scoring) against
CLIPImageProcessor / the DINOv2 BitImageProcessor on CIFAR pool images and COCO photos.
Exits non-zero if any path differs by more than 1e-4 in normalized pixel units.
"""
import sys

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, CLIPImageProcessor

import eval.test.evaluate as test_eval
import eval.train.evaluate as train_eval
from data.cifar_data import (CLIP_MEAN, CLIP_STD, DINO_MEAN, DINO_STD, clip_resize_crop, dino_resize_crop,
                             load_adaptation_images, normalize_pixels)


def main():
    clip_proc = CLIPImageProcessor.from_pretrained("data/downloads/clip-vit-base-patch32", local_files_only=True)
    dino_proc = AutoImageProcessor.from_pretrained("data/downloads/dinov2-small", local_files_only=True)
    cifar = [Image.fromarray(a) for a in load_adaptation_images("cifar100")[:48]]
    coco_paths = sorted((test_eval.DOWNLOADS / "coco" / "images").glob("*.jpg"))[:12]
    coco = []
    for p in coco_paths:
        with Image.open(p) as im:
            im.load()
            coco.append(im.copy())
    worst = 0.0
    for name, images in (("cifar", cifar), ("coco", coco)):
        ref = clip_proc(images=images, return_tensors="pt")["pixel_values"]
        paths = {
            "data.cifar_data": normalize_pixels(torch.from_numpy(np.stack([clip_resize_crop(i) for i in images])), CLIP_MEAN, CLIP_STD, "cpu"),
            "eval.test": test_eval.to_pixels([test_eval.clip_resize_crop(i) for i in images], "cpu"),
            "eval.train": train_eval.to_pixels([train_eval.clip_resize_crop(i) for i in images], "cpu"),
        }
        for path, mine in paths.items():
            diff = (mine - ref).abs().max().item()
            worst = max(worst, diff)
            print(f"clip {name:5s} {path:16s} shape {tuple(mine.shape)} max|diff| {diff:.2e}")
        ref = dino_proc(images=images, return_tensors="pt")["pixel_values"]
        mine = normalize_pixels(torch.from_numpy(np.stack([dino_resize_crop(i) for i in images])), DINO_MEAN, DINO_STD, "cpu")
        diff = (mine - ref).abs().max().item()
        worst = max(worst, diff)
        print(f"dino {name:5s} data.cifar_data   shape {tuple(mine.shape)} max|diff| {diff:.2e}")
    if worst > 1e-4:
        print(f"FAIL: preprocessing differs from the HF processors by {worst:.2e}")
        sys.exit(1)
    print("OK: preprocessing matches the HF processors")


if __name__ == "__main__":
    main()
