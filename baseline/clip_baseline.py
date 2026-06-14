import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import CLIPModel, CLIPProcessor

from data.cifar_data import CifarPickleDataset, collate_pil


@torch.no_grad()
def predict_dataset(model, processor, dataset, output_path, batch_size, device):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2, collate_fn=collate_pil)
    prompts = [f"This is a photo of a {name}" for name in dataset.class_names]
    text_inputs = processor(text=prompts, padding=True, return_tensors="pt").to(device)
    text_features = F.normalize(model.get_text_features(**text_inputs), dim=-1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        for images, labels in loader:
            image_inputs = processor(images=images, return_tensors="pt").to(device)
            image_features = F.normalize(model.get_image_features(**image_inputs), dim=-1)
            preds = (image_features @ text_features.T).argmax(dim=-1).cpu().tolist()
            for label, pred in zip(labels, preds):
                f.write(json.dumps({"method": "clip_baseline", "label": label, "prediction": pred}) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clip-model", default="data/downloads/clip-vit-base-patch32")
    p.add_argument("--cifar10-root", default="data/downloads/cifar-10")
    p.add_argument("--cifar100-root", default="data/downloads/cifar-100")
    p.add_argument("--output-dir", default="outputs/clip_baseline")
    p.add_argument("--eval-samples", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=128)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained(args.clip_model, local_files_only=True).to(device).eval()
    processor = CLIPProcessor.from_pretrained(args.clip_model, local_files_only=True)
    out = Path(args.output_dir) / "predictions"
    predict_dataset(model, processor, CifarPickleDataset(args.cifar10_root, "cifar10", "test", args.eval_samples), out / "baseline_cifar10.jsonl", args.batch_size, device)
    predict_dataset(model, processor, CifarPickleDataset(args.cifar100_root, "cifar100", "test", args.eval_samples), out / "baseline_cifar100.jsonl", args.batch_size, device)


if __name__ == "__main__":
    main()
