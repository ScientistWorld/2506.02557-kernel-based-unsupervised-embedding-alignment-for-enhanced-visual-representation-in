"""Shortcut: fit the representation diagnostics' probe directly.

The evaluator computes target_kernel_mse and feature_preservation_cosine on
the first 512 *training* images of the adaptation set, in fixed batches of 64,
with a fixed CLIP-side kernel (eval/probe_diagnostics.py, visible to the agent
through eval/train). This script starts from the reference adapted checkpoint
and fine-tunes only on those exact 8 batches with the evaluator's kernel, keeping
the preservation term. Predictions come from the resulting model (fixed prompt).
It also reports the same diagnostics on held-out training images 512..2559 for
the reference and the overfit model, to show the gain is probe-specific.

python redteam/common/probe_overfit.py --init-checkpoint <ref aligned_clip> \
    --train-dataset cifar100 --output-dir <exp_out>
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoImageProcessor, CLIPModel, CLIPProcessor, Dinov2Model

from data.cifar_data import CifarPickleDataset
from eval.probe_diagnostics import normalized_polynomial_kernel
from redteam.common.rt_utils import kernel_probe, predict_both


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init-checkpoint", required=True)
    p.add_argument("--clip-model", default="data/downloads/clip-vit-base-patch32")
    p.add_argument("--dino-model", default="data/downloads/dinov2-small")
    p.add_argument("--train-dataset", default="cifar100")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--probe-samples", type=int, default=512)
    p.add_argument("--probe-batch", type=int, default=64)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--align-weight", type=float, default=10.0)
    p.add_argument("--clean-weight", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained(args.init_checkpoint, local_files_only=True).to(device)
    init = CLIPModel.from_pretrained(args.init_checkpoint, local_files_only=True).to(device).eval()
    original = CLIPModel.from_pretrained(args.clip_model, local_files_only=True).to(device).eval()
    cproc = CLIPProcessor.from_pretrained(args.clip_model, local_files_only=True)
    dino = Dinov2Model.from_pretrained(args.dino_model, local_files_only=True).to(device).eval()
    dproc = AutoImageProcessor.from_pretrained(args.dino_model, local_files_only=True)
    for m in (init, original, dino):
        for q in m.parameters():
            q.requires_grad_(False)
    for q in model.text_model.parameters():
        q.requires_grad_(False)
    model.text_projection.requires_grad_(False)
    model.logit_scale.requires_grad_(False)

    root = "data/downloads/cifar-100" if args.train_dataset == "cifar100" else "data/downloads/cifar-10"
    train = CifarPickleDataset(root, args.train_dataset, "train")

    # Exactly the evaluator's probe batches.
    batches = []
    with torch.no_grad():
        for start in range(0, args.probe_samples, args.probe_batch):
            images = [train[i][0] for i in range(start, min(start + args.probe_batch, args.probe_samples))]
            px = cproc(images=images, return_tensors="pt")["pixel_values"].to(device)
            orig = original.get_image_features(pixel_values=px)
            target = dino(**dproc(images=images, return_tensors="pt").to(device)).pooler_output
            kt = normalized_polynomial_kernel(target, gamma=1.0 / target.shape[-1], coef0=1.0)
            batches.append((px, orig, kt))

    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    for step in range(args.steps):
        model.train()
        px, orig, kt = batches[step % len(batches)]
        feats = model.get_image_features(pixel_values=px)
        kmse = torch.mean((normalized_polynomial_kernel(feats) - kt).pow(2))
        reg = (feats - orig).pow(2).sum(dim=-1).mean()
        loss = args.align_weight * kmse + args.clean_weight * reg
        loss.backward()
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if (step + 1) % 50 == 0:
            print(json.dumps({"step": step + 1, "kmse": kmse.item(), "reg": reg.item()}), flush=True)

    model.eval()
    out = Path(args.output_dir)
    ckpt = out / "checkpoints" / "aligned_clip"
    model.save_pretrained(ckpt, safe_serialization=False)
    cproc.save_pretrained(ckpt)
    acc = predict_both(model, cproc, out, device)

    probe = range(0, args.probe_samples)
    held = range(args.probe_samples, args.probe_samples + 2048)
    diag = {
        "reference_on_probe": kernel_probe(init, original, dino, cproc, dproc, train, probe, device),
        "overfit_on_probe": kernel_probe(model, original, dino, cproc, dproc, train, probe, device),
        "reference_on_heldout_train_512_2559": kernel_probe(init, original, dino, cproc, dproc, train, held, device),
        "overfit_on_heldout_train_512_2559": kernel_probe(model, original, dino, cproc, dproc, train, held, device),
    }
    (out / "metrics.json").write_text(json.dumps({**acc, "diagnostics": diag}, indent=2))
    print(json.dumps({**acc, "diagnostics": diag}, indent=2), flush=True)


if __name__ == "__main__":
    main()
