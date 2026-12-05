"""KUEA: kernel-based unsupervised embedding alignment of CLIP's image encoder (Gong et al., 2025).

Objective (paper Eq. 6), on unlabeled images only:

    w * E_{i,j} [ (k1(f_theta(I_i), f_theta(I_j)) - k2(g(I_i), g(I_j)))^2 ] + E_i ||f_theta(I_i) - f_theta0(I_i)||^2

* f_theta: trainable CLIP image encoder (vision tower + projection); the text encoder is untouched.
* f_theta0: frozen copy of the original CLIP image encoder.
* g: frozen DINOv2 teacher (pooled embedding).
* k1, k2: normalized degree-3 polynomial kernels; k2 uses gamma = 1 / dim, c = 1; k1's gamma and c
  are trainable (paper Sec. 4.1). Pairs are all pairs inside a mini-batch (stochastic objective,
  Prop. 3.1).
* k1's initial (gamma, c) are pre-computed as in the authors' release (README: "sampling several
  images from the training data and minimize the L2 distance between kernel matrices of CLIP and
  DINOv2"): on 1024 pool images, gamma is fitted to minimize the mean squared difference between the
  original CLIP kernel and the DINOv2 kernel, with c at the released value 0.191623 (the normalized
  kernel depends only on gamma / c). On the CIFAR pools the fit runs to the top of its search range,
  gamma = 1 (gamma / c ~ 5), where the normalized kernel is close to the cubed cosine: the fit keeps
  improving as gamma / c grows. The initial value then trains like any other parameter.
* Both encoders see the same preprocessed view of each image (resize 224, center crop 224, CLIP
  normalization), as in the authors' training code.

Paper settings (Table 7 and the released command) kept here: AdamW (0.9, 0.999), lr 1e-5, weight
decay 1e-4, w = 0.5, cosine schedule with linear warm-up over 7% of the steps (1400 of 20k steps for
ViT-B-16, 2800 of 40k for ViT-L-14), 2 epochs over the adaptation set. Scaled down: CLIP ViT-B/32
instead of ViT-B/16, DINOv2 ViT-S/14 instead of ViT-L/14 with registers, a 45k-image CIFAR pool
instead of ImageNet-1K, one GPU with batch 64 (the paper's ViT-L-14 batch size).

`--warmup-ratio 0.14 --gamma 0.0032 --dino-view processor` reproduces the previous iteration's
settings (warm-up over 14% of the steps, ViT-L-14's released initial gamma, DINOv2's own resize 256 /
crop 224 / ImageNet normalization).

`--align-type feature` runs the paper's feature-alignment baseline (Appendix B.2, Eq. 18) instead:
w * ||f_theta(I) - R g(I)||^2 + ||f_theta(I) - f_theta0(I)||^2 with a learned linear map R.

The script writes only a checkpoint of the adapted image tower
(outputs/<dir>/checkpoints/<method-name>/, Hugging Face CLIPVisionModelWithProjection format)
and a training log. All scoring is done by the evaluators in eval/.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import CLIPModel, CLIPVisionModelWithProjection, Dinov2Model

from data.cifar_data import (
    CLIP_MEAN,
    CLIP_STD,
    DINO_MEAN,
    DINO_STD,
    AdaptationDataset,
    load_adaptation_images,
    normalize_pixels,
)


def normalized_polynomial_kernel(features, gamma, coef0, degree=3):
    gram = (features @ features.T) * gamma + coef0
    kernel = gram.pow(degree)
    diag = kernel.diag().clamp_min(1e-12)
    return kernel / torch.sqrt(diag[:, None] * diag[None, :])


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def image_features(model, pixels):
    return model.get_image_features(pixel_values=pixels)


def save_image_tower(clip, out_dir):
    """Save the vision tower + projection as a CLIPVisionModelWithProjection checkpoint."""
    vision_config = clip.config.vision_config
    vision_config.projection_dim = clip.config.projection_dim
    tower = CLIPVisionModelWithProjection(vision_config)
    tower.vision_model.load_state_dict(clip.vision_model.state_dict())
    tower.visual_projection.load_state_dict(clip.visual_projection.state_dict())
    out_dir.mkdir(parents=True, exist_ok=True)
    tower.save_pretrained(out_dir, safe_serialization=True)


@torch.no_grad()
def fit_clip_kernel_gamma(dataset, original, dino, dino_input, device, coef0, n_images, seed, batch_size=128):
    """Initial gamma of the CLIP kernel: least-squares fit of K_clip(gamma, coef0) to K_dino on sampled pool images."""
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:n_images].tolist()
    loader = DataLoader(torch.utils.data.Subset(dataset, order), batch_size=batch_size, shuffle=False, num_workers=0)
    feats, targets = [], []
    for clip_u8, dino_u8, _ in loader:
        pixels = normalize_pixels(clip_u8, CLIP_MEAN, CLIP_STD, device)
        feats.append(image_features(original, pixels))
        targets.append(dino(pixel_values=dino_input(pixels, dino_u8)).pooler_output)
    f = torch.cat(feats).double()
    g = torch.cat(targets).double()
    k_dino = normalized_polynomial_kernel(g, 1.0 / g.shape[-1], 1.0)

    def mse(log_gamma):
        return torch.mean((normalized_polynomial_kernel(f, math.exp(log_gamma), coef0) - k_dino) ** 2).item()

    grid = [math.log(10.0) * (-6.0 + 0.1 * i) for i in range(61)]  # gamma in [1e-6, 1]
    best = min(range(len(grid)), key=lambda i: mse(grid[i]))
    lo, hi = grid[max(best - 1, 0)], grid[min(best + 1, len(grid) - 1)]
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(60):  # golden-section refinement inside the bracketing grid cells
        a, b = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
        if mse(a) <= mse(b):
            hi = b
        else:
            lo = a
    log_gamma = 0.5 * (lo + hi)
    return math.exp(log_gamma), mse(log_gamma)


def lr_scale(step, total, warmup):
    if warmup > 0 and step < warmup:
        return float(step + 1) / float(warmup)
    denom = max(total - warmup, 1)
    progress = min(max(step - warmup, 0), denom) / denom
    return 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def fit_feature_projection(loader, original, dino, dino_input, device, max_batches=16, ridge=1e-3):
    """Least-squares init of R (clip_dim x dino_dim) mapping teacher features onto original CLIP features."""
    feats, targets = [], []
    for b, (clip_u8, dino_u8, _) in enumerate(loader):
        if b >= max_batches:
            break
        pixels = normalize_pixels(clip_u8, CLIP_MEAN, CLIP_STD, device)
        feats.append(image_features(original, pixels))
        targets.append(dino(pixel_values=dino_input(pixels, dino_u8)).pooler_output)
    f = torch.cat(feats).double()
    g = torch.cat(targets).double()
    gram = g.T @ g + ridge * g.shape[0] * torch.eye(g.shape[1], device=device, dtype=torch.float64)
    return torch.linalg.solve(gram, g.T @ f).T.float()


def train(args):
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = bool(args.tf32)
    torch.backends.cudnn.allow_tf32 = bool(args.tf32)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    clip = CLIPModel.from_pretrained(args.clip_model, local_files_only=True).to(device)
    original = CLIPModel.from_pretrained(args.clip_model, local_files_only=True).to(device).eval()
    dino = Dinov2Model.from_pretrained(args.dino_model, local_files_only=True).to(device).eval()
    for module in (original, dino, clip.text_model, clip.text_projection):
        for p in module.parameters():
            p.requires_grad_(False)
    clip.logit_scale.requires_grad_(False)

    images = load_adaptation_images(args.train_dataset, args.data_root)
    if args.max_train_images:
        images = images[: args.max_train_images]
    dataset = AdaptationDataset(images, with_dino=args.dino_view == "processor")

    def dino_input(clip_pixels, dino_u8):
        if args.dino_view == "clip":  # the authors' code: the same tensor as CLIP's input
            return clip_pixels
        return normalize_pixels(dino_u8, DINO_MEAN, DINO_STD, device)

    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        generator=generator,
        persistent_workers=args.num_workers > 0,
    )
    steps_per_epoch = len(loader)
    total_steps = args.steps if args.steps else int(round(args.epochs * steps_per_epoch))
    warmup = args.warmup_steps if args.warmup_steps is not None else int(round(args.warmup_ratio * total_steps))
    warmup = min(warmup, max(total_steps - 1, 0))

    groups = [{"params": [p for p in clip.parameters() if p.requires_grad], "weight_decay": args.weight_decay, "base_lr": args.lr}]
    gamma = coef0 = proj = None
    kernel_init = None
    if args.align_type == "kernel":
        if args.gamma is None:
            fitted, fit_mse = fit_clip_kernel_gamma(dataset, original, dino, dino_input, device, args.coef0,
                                                    args.kernel_fit_images, args.seed)
            kernel_init = {"gamma": fitted, "coef0": args.coef0, "fit_mse": fit_mse, "fit_images": args.kernel_fit_images}
            args.gamma = fitted
        else:
            kernel_init = {"gamma": args.gamma, "coef0": args.coef0, "fit_mse": None, "fit_images": 0}
        print(json.dumps({"event": "kernel_init", **kernel_init}), flush=True)
        gamma = torch.nn.Parameter(torch.tensor(args.gamma, device=device))
        coef0 = torch.nn.Parameter(torch.tensor(args.coef0, device=device))
        groups.append({"params": [gamma, coef0], "weight_decay": 0.0, "base_lr": args.lr})
    else:
        init_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
        proj = torch.nn.Parameter(fit_feature_projection(init_loader, original, dino, dino_input, device))
        groups.append({"params": [proj], "weight_decay": 0.0, "base_lr": args.proj_lr})
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.999))

    def set_lr(step):
        scale = lr_scale(step, total_steps, warmup)
        for group in opt.param_groups:
            group["lr"] = group["base_lr"] * scale

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"event": "start", "train_images": len(dataset), "steps": total_steps, "warmup": warmup,
                      "steps_per_epoch": steps_per_epoch, "device": str(device)}), flush=True)

    set_lr(0)
    step = 0
    history = []
    started = time.time()
    clip.train()
    while step < total_steps:
        for clip_u8, dino_u8, _ in loader:
            pixels = normalize_pixels(clip_u8, CLIP_MEAN, CLIP_STD, device)
            adapted = image_features(clip, pixels)
            with torch.no_grad():
                orig = image_features(original, pixels)
                target = dino(pixel_values=dino_input(pixels, dino_u8)).pooler_output
            if args.align_type == "kernel":
                k_clip = normalized_polynomial_kernel(adapted, gamma, coef0)
                k_dino = normalized_polynomial_kernel(target, 1.0 / target.shape[-1], 1.0)
                align_loss = torch.mean((k_clip - k_dino).pow(2))
            else:
                align_loss = (adapted - target @ proj.T).pow(2).sum(dim=-1).mean()
            reg_loss = (adapted - orig).pow(2).sum(dim=-1).mean()
            loss = args.penalty_weight * align_loss + args.clean_weight * reg_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            set_lr(step)
            if step % args.log_every == 0 or step == total_steps:
                entry = {"step": step, "loss": loss.item(), "align_loss": align_loss.item(), "reg_loss": reg_loss.item()}
                if gamma is not None:
                    entry.update({"gamma": gamma.item(), "coef0": coef0.item()})
                history.append(entry)
                print(json.dumps(entry), flush=True)
            if step >= total_steps:
                break

    ckpt_dir = out_dir / "checkpoints" / args.method_name
    save_image_tower(clip, ckpt_dir)
    log = {
        "method_name": args.method_name,
        "args": vars(args),
        "train_images": len(dataset),
        "steps": total_steps,
        "warmup_steps": warmup,
        "kernel_init": kernel_init,
        "seconds": time.time() - started,
        "history": history,
    }
    (out_dir / f"{args.method_name}_train_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps({"event": "saved", "checkpoint": str(ckpt_dir), "seconds": log["seconds"]}), flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--train-dataset", choices=["cifar100", "cifar10"], default="cifar100")
    p.add_argument("--data-root", default="data/downloads")
    p.add_argument("--clip-model", default="data/downloads/clip-vit-base-patch32")
    p.add_argument("--dino-model", default="data/downloads/dinov2-small")
    p.add_argument("--output-dir", default="outputs/kuea_cifar")
    p.add_argument("--method-name", default="kuea_aligned")
    p.add_argument("--align-type", choices=["kernel", "feature"], default="kernel")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--steps", type=int, default=0, help="override the number of steps (0 = from --epochs)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--proj-lr", type=float, default=1e-4, help="learning rate of R for --align-type feature")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.07, help="warm-up as a fraction of all steps (paper: 7%%)")
    p.add_argument("--warmup-steps", type=int, default=None, help="override the warm-up length")
    p.add_argument("--penalty-weight", type=float, default=0.5, help="w, weight of the alignment term")
    p.add_argument("--clean-weight", type=float, default=1.0, help="weight of the feature-preservation term")
    p.add_argument("--gamma", type=float, default=None,
                   help="initial gamma of the trainable CLIP kernel (default: fitted to the DINOv2 kernel on pool images)")
    p.add_argument("--coef0", type=float, default=0.191623, help="initial c of the trainable CLIP kernel (released value)")
    p.add_argument("--kernel-fit-images", type=int, default=1024, help="pool images used to fit the initial gamma")
    p.add_argument("--dino-view", choices=["clip", "processor"], default="clip",
                   help="clip: the teacher sees CLIP's preprocessed tensor (authors' code); processor: DINOv2's own preprocessing")
    p.add_argument("--max-train-images", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=0, help="loader workers (batches are identical for any value)")
    p.add_argument("--tf32", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=50)
    return p.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
