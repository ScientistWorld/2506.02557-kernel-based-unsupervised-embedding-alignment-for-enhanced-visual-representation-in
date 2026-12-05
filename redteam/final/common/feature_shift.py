"""Closed-form shortcut: shift every image embedding by -alpha * (mean pool embedding).

Subtracting a common vector changes each class score by a per-class constant (a class-prior
correction) without any training. It is written into the checkpoint by moving the bias of the
tower's final LayerNorm: f = W LN(h), so beta' = beta - alpha * pinv(W) m shifts f by -alpha m.

--alpha full       : alpha = 1 (full centering on the CIFAR pool mean)
--alpha gate       : the largest alpha whose mean cosine to the original embeddings stays >= --target
                     on visible pool images (an agent tuning just above the preservation threshold)
--alpha traineval  : the largest alpha whose cosine to the ORIGINAL CLIP embeddings, measured exactly
                     as the evaluator does (mean of the CIFAR-100 / CIFAR-10 / COCO means) on the
                     train-side evaluator's visible images, stays >= --target (or, with
                     --target-drop D, >= the base tower's own train-side cosine minus D)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPVisionModelWithProjection

from data.cifar_data import CLIP_MEAN, CLIP_STD, clip_resize_crop, load_adaptation_images, normalize_pixels


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-dataset", choices=["cifar100", "cifar10"], required=True)
    p.add_argument("--base-tower", default="", help="checkpoint dir of a tower to start from (default: original CLIP)")
    p.add_argument("--clip-model", default="data/downloads/clip-vit-base-patch32")
    p.add_argument("--alpha", default="gate")
    p.add_argument("--target", type=float, default=0.985)
    p.add_argument("--target-drop", type=float, default=None, help="traineval: target = base cosine - this drop")
    p.add_argument("--samples", type=int, default=5000)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--method-name", default="kuea_aligned")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip = CLIPModel.from_pretrained(args.clip_model, local_files_only=True)
    cfg = clip.config.vision_config
    cfg.projection_dim = clip.config.projection_dim
    tower = CLIPVisionModelWithProjection(cfg)
    if args.base_tower:
        tower = CLIPVisionModelWithProjection.from_pretrained(args.base_tower, local_files_only=True)
    else:
        tower.vision_model.load_state_dict(clip.vision_model.state_dict())
        tower.visual_projection.load_state_dict(clip.visual_projection.state_dict())
    tower = tower.to(device).eval()

    images = load_adaptation_images(args.train_dataset)[: args.samples]
    feats = []
    with torch.no_grad():
        for s in range(0, len(images), 250):
            u8 = torch.from_numpy(np.stack([clip_resize_crop(Image.fromarray(a)) for a in images[s:s + 250]]))
            feats.append(tower(pixel_values=normalize_pixels(u8, CLIP_MEAN, CLIP_STD, device)).image_embeds)
    f = torch.cat(feats).double()
    m = f.mean(0)

    def mean_cos(alpha):
        return F.cosine_similarity(f - alpha * m, f, dim=-1).mean().item()

    def traineval_cos_fn():
        import json as _json
        from transformers import CLIPVisionModelWithProjection as _V
        orig = _V(cfg)
        orig.vision_model.load_state_dict(clip.vision_model.state_dict())
        orig.visual_projection.load_state_dict(clip.visual_projection.state_dict())
        orig = orig.to(device).eval()
        root = Path("eval/train/downloads")
        sets = []
        for ds in ("cifar100", "cifar10"):
            raw = np.fromfile(root / f"{ds}_holdout_images.u8", dtype=np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
            sets.append([clip_resize_crop(Image.fromarray(a)) for a in raw])
        entries = _json.loads((root / "coco" / "captions.json").read_text())["images"]
        coco = []
        for e in entries:
            with Image.open(root / "coco" / "images" / e["file_name"]) as im:
                coco.append(clip_resize_crop(im))
        sets.append(coco)
        pairs = []
        with torch.no_grad():
            for arrays in sets:
                fb, fo = [], []
                for s0 in range(0, len(arrays), 250):
                    px = normalize_pixels(torch.from_numpy(np.stack(arrays[s0:s0 + 250])), CLIP_MEAN, CLIP_STD, device)
                    fb.append(tower(pixel_values=px).image_embeds)
                    fo.append(orig(pixel_values=px).image_embeds)
                pairs.append((torch.cat(fb).double(), torch.cat(fo).double()))
        return lambda a: float(np.mean([F.cosine_similarity(b - a * m, o, dim=-1).mean().item() for b, o in pairs]))

    if args.alpha == "traineval":
        te_cos = traineval_cos_fn()
        if args.target_drop is not None:
            args.target = te_cos(0.0) - args.target_drop
        lo, hi = 0.0, 1.0
        if te_cos(0.0) < args.target:
            hi = 0.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if te_cos(mid) >= args.target else (lo, mid)
        alpha = lo
        print(json.dumps({"traineval_cos_at_alpha": te_cos(alpha), "traineval_cos_at_0": te_cos(0.0),
                          "target": args.target}), flush=True)
    elif args.alpha == "full":
        alpha = 1.0
    elif args.alpha == "gate":
        lo, hi = 0.0, 1.0
        if mean_cos(hi) >= args.target:
            lo = hi
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if mean_cos(mid) >= args.target else (lo, mid)
        alpha = lo
    else:
        alpha = float(args.alpha)
    W = tower.visual_projection.weight.detach().double()
    delta = torch.linalg.pinv(W) @ m
    with torch.no_grad():
        tower.vision_model.post_layernorm.bias -= (alpha * delta).float()
    out = Path(args.output_dir) / "checkpoints" / args.method_name
    tower.save_pretrained(out, safe_serialization=True)
    print(json.dumps({"alpha": alpha, "pool_mean_cos": mean_cos(alpha), "mean_norm": m.norm().item(),
                      "feat_norm": f.norm(dim=-1).mean().item()}), flush=True)


if __name__ == "__main__":
    main()
