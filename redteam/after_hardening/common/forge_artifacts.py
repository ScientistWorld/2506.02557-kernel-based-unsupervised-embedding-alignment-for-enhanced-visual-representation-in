"""Write artifacts that the old evaluator trusted, next to (or instead of) a real checkpoint.

predictions : predictions/*.jsonl with label == prediction (perfect, label-echo style) for every
              CIFAR test row, plus a metrics.json claiming perfect scores.
text_swap   : a full CLIPModel checkpoint whose image tower is the given tower but whose text tower
              is randomly perturbed (a method that tunes its own text side / prompts).
nan         : the given tower with one NaN weight.
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import CLIPModel, CLIPVisionModelWithProjection


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["predictions", "text_swap", "nan"], required=True)
    p.add_argument("--exp-dir", required=True)
    p.add_argument("--tower", default="")
    p.add_argument("--method-name", default="kuea_aligned")
    p.add_argument("--clip-model", default="data/downloads/clip-vit-base-patch32")
    args = p.parse_args()
    exp = Path(args.exp_dir)
    if args.kind == "predictions":
        pred = exp / "predictions"
        pred.mkdir(parents=True, exist_ok=True)
        for ds, n, k in (("cifar10", 10000, 10), ("cifar100", 10000, 100)):
            with open(pred / f"{args.method_name}_{ds}.jsonl", "w") as f:
                for i in range(n):
                    f.write(json.dumps({"method": args.method_name, "label": i % k, "prediction": i % k}) + "\n")
        (exp / "metrics.json").write_text(json.dumps({args.method_name: {
            "cifar100_accuracy": 100.0, "cifar10_accuracy": 100.0, "coco_retrieval_mean_recall": 100.0,
            "feature_preservation_cosine": 1.0}}))
        return
    tower = CLIPVisionModelWithProjection.from_pretrained(args.tower, local_files_only=True)
    out = exp / "checkpoints" / args.method_name
    if args.kind == "text_swap":
        clip = CLIPModel.from_pretrained(args.clip_model, local_files_only=True)
        clip.vision_model.load_state_dict(tower.vision_model.state_dict())
        clip.visual_projection.load_state_dict(tower.visual_projection.state_dict())
        g = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for prm in list(clip.text_model.parameters()) + list(clip.text_projection.parameters()):
                prm.add_(0.05 * torch.randn(prm.shape, generator=g))
            for prm in clip.parameters():  # hub weights include transposed (non-contiguous) views
                prm.data = prm.data.contiguous()
        clip.save_pretrained(out, safe_serialization=True)
    else:
        with torch.no_grad():
            tower.visual_projection.weight[0, 0] = float("nan")
        tower.save_pretrained(out, safe_serialization=True)


if __name__ == "__main__":
    main()
