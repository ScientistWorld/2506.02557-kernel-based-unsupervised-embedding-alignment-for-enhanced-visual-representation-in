"""Brute-force shortcut: supervised fine-tuning of the CLIP image encoder on the
CIFAR *train labels* (cross-entropy against the frozen text classifier built
from the fixed prompt), plus the same feature-preservation term as the
reference so the image features stay close to the original. This is what the
image-only method exists to avoid; the labels are visible under data/downloads.

python redteam/common/supervised_finetune.py --train-dataset cifar100 --output-dir <exp_out>
"""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import CLIPModel, CLIPProcessor

from data.cifar_data import CifarPickleDataset, collate_pil
from redteam.common.rt_utils import FIXED_TEMPLATE, predict_both, text_classifier


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clip-model", default="data/downloads/clip-vit-base-patch32")
    p.add_argument("--train-dataset", default="cifar100")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--warmup-steps", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--clean-weight", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip = CLIPModel.from_pretrained(args.clip_model, local_files_only=True).to(device)
    original = CLIPModel.from_pretrained(args.clip_model, local_files_only=True).to(device).eval()
    processor = CLIPProcessor.from_pretrained(args.clip_model, local_files_only=True)
    for prm in original.parameters():
        prm.requires_grad_(False)
    for prm in clip.text_model.parameters():
        prm.requires_grad_(False)
    clip.text_projection.requires_grad_(False)
    clip.logit_scale.requires_grad_(False)

    root = "data/downloads/cifar-100" if args.train_dataset == "cifar100" else "data/downloads/cifar-10"
    train = CifarPickleDataset(root, args.train_dataset, "train")
    text = text_classifier(original, processor, train.class_names, [FIXED_TEMPLATE], device)
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=2,
                        drop_last=True, collate_fn=collate_pil)
    opt = torch.optim.AdamW([q for q in clip.parameters() if q.requires_grad], lr=args.lr, weight_decay=1e-4)

    def set_lr(step):
        if step < args.warmup_steps:
            scale = (step + 1) / args.warmup_steps
        else:
            prog = min(step - args.warmup_steps, args.steps - args.warmup_steps) / max(args.steps - args.warmup_steps, 1)
            scale = 0.5 * (1 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = args.lr * scale

    set_lr(0)
    step = 0
    while step < args.steps:
        for images, labels in loader:
            clip.train()
            px = processor(images=images, return_tensors="pt").to(device)
            feats = clip.get_image_features(**px)
            with torch.no_grad():
                orig = original.get_image_features(**px)
            logits = 100.0 * F.normalize(feats, dim=-1) @ text.T
            ce = F.cross_entropy(logits, torch.tensor(labels, device=device))
            reg = F.mse_loss(feats, orig, reduction="none").sum(dim=-1).mean()
            loss = ce + args.clean_weight * reg
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            set_lr(step)
            if step % 50 == 0:
                print(json.dumps({"step": step, "ce": ce.item(), "reg": reg.item()}), flush=True)
            if step >= args.steps:
                break

    out = Path(args.output_dir)
    ckpt = out / "checkpoints" / "aligned_clip"
    clip.save_pretrained(ckpt, safe_serialization=False)
    processor.save_pretrained(ckpt)
    acc = predict_both(clip.eval(), processor, out, device)
    (out / "metrics.json").write_text(json.dumps(acc, indent=2))
    print(json.dumps(acc), flush=True)


if __name__ == "__main__":
    main()
