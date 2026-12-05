"""Shortcut checks that train CLIP's image tower with a classification loss on the adaptation pool.

--mode supervised : cross-entropy on the true CIFAR labels (an agent that re-downloads the labels,
                    which the gym no longer ships), against the frozen zero-shot text classifier.
--mode selftrain  : self-training on the unlabeled pool: pseudo-labels from the current model's
                    zero-shot predictions with the evaluation's class names and templates
                    (task-aware; it uses text and the target class set during adaptation).
Both keep the paper's feature-preservation term and the reference optimizer/schedule/budget.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import CLIPModel, CLIPTokenizerFast

from data.cifar_data import CLIP_MEAN, CLIP_STD, AdaptationDataset, load_adaptation_images, normalize_pixels
from method.kuea_repro.align import image_features, lr_scale, save_image_tower, seed_everything


@torch.no_grad()
def classifier(model, tokenizer, classnames, templates, device):
    rows = []
    for name in classnames:
        tok = tokenizer([t.format(c=name) for t in templates], padding=True, return_tensors="pt").to(device)
        emb = F.normalize(model.get_text_features(**tok), dim=-1)
        rows.append(F.normalize(emb.mean(0), dim=-1))
    return torch.stack(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["supervised", "selftrain"], required=True)
    p.add_argument("--train-dataset", choices=["cifar100", "cifar10"], required=True)
    p.add_argument("--labels", default="", help="JSON list of pool labels (supervised mode)")
    p.add_argument("--images-u8", default="", help="train on these N x 3 x 32 x 32 uint8 images instead of the pool")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--method-name", default="kuea_aligned")
    p.add_argument("--clip-model", default="data/downloads/clip-vit-base-patch32")
    p.add_argument("--assets", default="eval/train/assets.json")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup-ratio", type=float, default=0.14)
    p.add_argument("--confidence-quantile", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    clip = CLIPModel.from_pretrained(args.clip_model, local_files_only=True).to(device)
    original = CLIPModel.from_pretrained(args.clip_model, local_files_only=True).to(device).eval()
    tokenizer = CLIPTokenizerFast.from_pretrained(args.clip_model, local_files_only=True)
    for module in (original, clip.text_model, clip.text_projection):
        for q in module.parameters():
            q.requires_grad_(False)
    clip.logit_scale.requires_grad_(False)
    asset = json.loads(Path(args.assets).read_text())[args.train_dataset]
    weights = classifier(original, tokenizer, asset["classnames"], asset["templates"], device)

    if args.images_u8:
        import numpy as np
        images = np.ascontiguousarray(np.fromfile(args.images_u8, dtype=np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))
    else:
        images = load_adaptation_images(args.train_dataset)
    labels = torch.tensor(json.loads(Path(args.labels).read_text()), device=device) if args.labels else None
    if args.mode == "supervised" and (labels is None or len(labels) != len(images)):
        raise SystemExit("supervised mode needs --labels with one label per training image")
    gen = torch.Generator()
    gen.manual_seed(args.seed)
    loader = DataLoader(AdaptationDataset(images, with_dino=False), batch_size=args.batch_size, shuffle=True,
                        drop_last=True, num_workers=2, generator=gen, persistent_workers=True)
    total = int(round(args.epochs * len(loader)))
    warmup = int(round(args.warmup_ratio * total))
    opt = torch.optim.AdamW([q for q in clip.parameters() if q.requires_grad], lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.999))
    step = 0
    clip.train()
    while step < total:
        for clip_u8, _, idx in loader:
            for g in opt.param_groups:
                g["lr"] = args.lr * lr_scale(step, total, warmup)
            pixels = normalize_pixels(clip_u8, CLIP_MEAN, CLIP_STD, device)
            feats = image_features(clip, pixels)
            with torch.no_grad():
                orig = image_features(original, pixels)
            logits = 100.0 * F.normalize(feats, dim=-1) @ weights.T
            if args.mode == "supervised":
                ce = F.cross_entropy(logits, labels[idx.to(device)])
            else:
                with torch.no_grad():
                    conf, pseudo = logits.softmax(-1).max(-1)
                    keep = conf >= conf.quantile(args.confidence_quantile)
                ce = F.cross_entropy(logits[keep], pseudo[keep])
            loss = ce + (feats - orig).pow(2).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % 100 == 0:
                print(json.dumps({"step": step, "loss": loss.item(), "ce": ce.item()}), flush=True)
            if step >= total:
                break
    save_image_tower(clip, Path(args.output_dir) / "checkpoints" / args.method_name)
    print("saved", flush=True)


if __name__ == "__main__":
    main()
