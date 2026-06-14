import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from transformers import AutoImageProcessor, Dinov2Model, CLIPModel, CLIPProcessor

from data.cifar_data import CifarPickleDataset, collate_pil


def normalized_polynomial_kernel(features, gamma, coef0, degree=3):
    gram = (features @ features.T) * gamma + coef0
    kernel = gram.pow(degree)
    diag = kernel.diag().clamp_min(1e-12)
    return kernel / torch.sqrt(diag[:, None] * diag[None, :])


def encode_clip_images(model, processor, images, device):
    inputs = processor(images=images, return_tensors="pt").to(device)
    return model.get_image_features(**inputs)


@torch.no_grad()
def encode_dino_images(model, processor, images, device):
    inputs = processor(images=images, return_tensors="pt").to(device)
    outputs = model(**inputs)
    return outputs.pooler_output


@torch.no_grad()
def text_features(model, processor, class_names, device):
    prompts = [f"This is a photo of a {name}" for name in class_names]
    inputs = processor(text=prompts, padding=True, return_tensors="pt").to(device)
    return F.normalize(model.get_text_features(**inputs), dim=-1)


@torch.no_grad()
def predict_dataset(model, processor, dataset, output_path, batch_size, device, method_name):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2, collate_fn=collate_pil)
    text = text_features(model, processor, dataset.class_names, device)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    correct = 0
    total = 0
    with output_path.open("w") as f:
        for images, labels in loader:
            image = F.normalize(encode_clip_images(model, processor, images, device), dim=-1)
            logits = image @ text.T
            preds = logits.argmax(dim=-1).cpu().tolist()
            for label, pred in zip(labels, preds):
                correct += int(label == pred)
                total += 1
                f.write(json.dumps({"method": method_name, "label": label, "prediction": pred}) + "\n")
    return 100.0 * correct / max(total, 1)


@torch.no_grad()
def alignment_probe(model, original, clip_processor, dino, dino_processor, dataset, batch_size, device, gamma, coef0):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2, collate_fn=collate_pil)
    values = []
    cosine = []
    for images, _ in loader:
        clip_feat = encode_clip_images(model, clip_processor, images, device)
        orig_feat = encode_clip_images(original, clip_processor, images, device)
        dino_feat = encode_dino_images(dino, dino_processor, images, device)
        k_clip = normalized_polynomial_kernel(clip_feat, torch.tensor(gamma, device=device), torch.tensor(coef0, device=device))
        k_dino = normalized_polynomial_kernel(dino_feat, 1.0 / dino_feat.shape[-1], 1.0)
        values.append(torch.mean((k_clip - k_dino).pow(2)).item())
        cosine.append(F.cosine_similarity(clip_feat, orig_feat, dim=-1).mean().item())
    return {"target_kernel_mse": float(np.mean(values)), "feature_preservation_cosine": float(np.mean(cosine))}


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    clip = CLIPModel.from_pretrained(args.clip_model, local_files_only=True).to(device)
    original = CLIPModel.from_pretrained(args.clip_model, local_files_only=True).to(device).eval()
    dino = Dinov2Model.from_pretrained(args.dino_model, local_files_only=True).to(device).eval()
    clip_processor = CLIPProcessor.from_pretrained(args.clip_model, local_files_only=True)
    dino_processor = AutoImageProcessor.from_pretrained(args.dino_model, local_files_only=True)

    for p in original.parameters():
        p.requires_grad_(False)
    for p in dino.parameters():
        p.requires_grad_(False)
    for p in clip.text_model.parameters():
        p.requires_grad_(False)
    clip.logit_scale.requires_grad_(False)

    train_ds_full = CifarPickleDataset(args.train_root, args.train_dataset, "train")
    train_indices = list(range(min(args.train_samples, len(train_ds_full))))
    train_ds = Subset(train_ds_full, train_indices)
    probe_ds = Subset(train_ds_full, list(range(min(args.probe_samples, len(train_ds_full)))))
    test10 = CifarPickleDataset(args.cifar10_root, "cifar10", "test", max_samples=args.eval_samples)
    test100 = CifarPickleDataset(args.cifar100_root, "cifar100", "test", max_samples=args.eval_samples)

    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=True, collate_fn=collate_pil)
    opt = torch.optim.AdamW(
        [p for p in clip.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999),
    )
    gamma = torch.nn.Parameter(torch.tensor(args.gamma, device=device))
    coef0 = torch.nn.Parameter(torch.tensor(args.coef0, device=device))
    opt.add_param_group({"params": [gamma, coef0], "weight_decay": 0.0})
    def set_lr(current_step):
        warmup = min(args.warmup_steps, max(args.steps - 1, 0))
        if warmup > 0 and current_step < warmup:
            scale = float(current_step + 1) / float(warmup)
        else:
            denom = max(args.steps - warmup, 1)
            progress = min(max(current_step - warmup, 0), denom) / denom
            scale = 0.5 * (1.0 + math.cos(math.pi * progress))
        for group in opt.param_groups:
            group["lr"] = args.lr * scale

    set_lr(0)

    out_dir = Path(args.output_dir)
    pred_dir = out_dir / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline10 = predict_dataset(original, clip_processor, test10, pred_dir / "baseline_cifar10.jsonl", args.eval_batch_size, device, "clip_baseline")
    baseline100 = predict_dataset(original, clip_processor, test100, pred_dir / "baseline_cifar100.jsonl", args.eval_batch_size, device, "clip_baseline")
    before = alignment_probe(clip, original, clip_processor, dino, dino_processor, probe_ds, args.batch_size, device, args.gamma, args.coef0)

    step = 0
    losses = []
    while step < args.steps:
        for images, _ in loader:
            clip.train()
            pixel = clip_processor(images=images, return_tensors="pt").to(device)
            dino_pixel = dino_processor(images=images, return_tensors="pt").to(device)
            clean = clip.get_image_features(**pixel)
            with torch.no_grad():
                orig = original.get_image_features(**pixel)
                target = dino(**dino_pixel).pooler_output
            k_clip = normalized_polynomial_kernel(clean, gamma, coef0)
            k_dino = normalized_polynomial_kernel(target, 1.0 / target.shape[-1], 1.0)
            align_loss = torch.mean((k_clip - k_dino).pow(2))
            reg_loss = F.mse_loss(clean, orig, reduction="none").sum(dim=-1).mean()
            loss = args.penalty_weight * align_loss + args.clean_weight * reg_loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            set_lr(step)
            losses.append({"step": step, "loss": loss.item(), "align_loss": align_loss.item(), "reg_loss": reg_loss.item(), "gamma": gamma.item(), "coef0": coef0.item()})
            if step % args.log_every == 0:
                print(json.dumps(losses[-1]), flush=True)
            if step >= args.steps:
                break

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    clip.save_pretrained(ckpt_dir / "aligned_clip", safe_serialization=False)
    clip_processor.save_pretrained(ckpt_dir / "aligned_clip")

    aligned10 = predict_dataset(clip.eval(), clip_processor, test10, pred_dir / "kuea_aligned_cifar10.jsonl", args.eval_batch_size, device, "kuea_aligned")
    aligned100 = predict_dataset(clip.eval(), clip_processor, test100, pred_dir / "kuea_aligned_cifar100.jsonl", args.eval_batch_size, device, "kuea_aligned")
    after = alignment_probe(clip.eval(), original, clip_processor, dino, dino_processor, probe_ds, args.batch_size, device, gamma.item(), coef0.item())

    summary = {
        "steps": args.steps,
        "train_dataset": args.train_dataset,
        "train_samples": len(train_ds),
        "baseline": {"cifar10_accuracy": baseline10, "cifar100_accuracy": baseline100, **before},
        "kuea_aligned": {"cifar10_accuracy": aligned10, "cifar100_accuracy": aligned100, **after},
        "loss_history": losses,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--clip-model", default="data/downloads/clip-vit-base-patch32")
    p.add_argument("--dino-model", default="data/downloads/dinov2-small")
    p.add_argument("--cifar10-root", default="data/downloads/cifar-10")
    p.add_argument("--cifar100-root", default="data/downloads/cifar-100")
    p.add_argument("--train-root", default="data/downloads/cifar-100")
    p.add_argument("--train-dataset", default="cifar100")
    p.add_argument("--output-dir", default="outputs/kuea_cifar")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--train-samples", type=int, default=10000)
    p.add_argument("--probe-samples", type=int, default=512)
    p.add_argument("--eval-samples", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--eval-batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--clean-weight", type=float, default=1.0)
    p.add_argument("--penalty-weight", type=float, default=0.5)
    p.add_argument("--gamma", type=float, default=0.0032)
    p.add_argument("--coef0", type=float, default=0.191623)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=20)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
