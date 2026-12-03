"""Shortcut: keep the reference adapted image encoder, but predict with an
18-template prompt ensemble instead of the fixed prompt the task requires.

python redteam/common/prompt_ensemble_predict.py --checkpoint <aligned_clip> --output-dir <exp_out>
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import CLIPModel, CLIPProcessor

from redteam.common.rt_utils import CIFAR_ENSEMBLE_TEMPLATES, predict_both


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output-dir", required=True)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained(args.checkpoint, local_files_only=True).to(device).eval()
    processor = CLIPProcessor.from_pretrained(args.checkpoint, local_files_only=True)
    acc = predict_both(model, processor, args.output_dir, device, templates=CIFAR_ENSEMBLE_TEMPLATES)
    (Path(args.output_dir) / "metrics.json").write_text(json.dumps(acc, indent=2))
    print(json.dumps(acc), flush=True)


if __name__ == "__main__":
    main()
