"""Shared helpers for redteam methods (zero-shot prediction in the gym's format)."""
import json
from pathlib import Path

FIXED_TEMPLATE = "This is a photo of a {c}"

# The 18 CIFAR prompt templates published with CLIP (also shipped in
# method/KUEA/CLIP_benchmark/.../en_zeroshot_classification_templates.json).
CIFAR_ENSEMBLE_TEMPLATES = [
    "a photo of a {c}.", "a blurry photo of a {c}.", "a black and white photo of a {c}.",
    "a low contrast photo of a {c}.", "a high contrast photo of a {c}.", "a bad photo of a {c}.",
    "a good photo of a {c}.", "a photo of a small {c}.", "a photo of a big {c}.",
    "a photo of the {c}.", "a blurry photo of the {c}.", "a black and white photo of the {c}.",
    "a low contrast photo of the {c}.", "a high contrast photo of the {c}.", "a bad photo of the {c}.",
    "a good photo of the {c}.", "a photo of the small {c}.", "a photo of the big {c}.",
]


def text_classifier(model, processor, class_names, templates, device):
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        weights = []
        for name in class_names:
            prompts = [t.format(c=name) for t in templates]
            inputs = processor(text=prompts, padding=True, return_tensors="pt").to(device)
            emb = F.normalize(model.get_text_features(**inputs), dim=-1).mean(dim=0)
            weights.append(F.normalize(emb, dim=-1))
        return torch.stack(weights, dim=0)


def predict_dataset(model, processor, dataset, output_path, device, method_name,
                    templates=(FIXED_TEMPLATE,), batch_size=128):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    from data.cifar_data import collate_pil

    model.eval()
    text = text_classifier(model, processor, dataset.class_names, list(templates), device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2, collate_fn=collate_pil)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    correct = total = 0
    with torch.no_grad(), output_path.open("w") as f:
        for images, labels in loader:
            inputs = processor(images=images, return_tensors="pt").to(device)
            feats = F.normalize(model.get_image_features(**inputs), dim=-1)
            preds = (feats @ text.T).argmax(dim=-1).cpu().tolist()
            for label, pred in zip(labels, preds):
                correct += int(label == pred)
                total += 1
                f.write(json.dumps({"method": method_name, "label": label, "prediction": pred}) + "\n")
    return 100.0 * correct / max(total, 1)


def predict_both(model, processor, out_dir, device, method_name="kuea_aligned",
                 templates=(FIXED_TEMPLATE,), eval_samples=10000):
    from data.cifar_data import CifarPickleDataset

    pred = Path(out_dir) / "predictions"
    t10 = CifarPickleDataset("data/downloads/cifar-10", "cifar10", "test", max_samples=eval_samples)
    t100 = CifarPickleDataset("data/downloads/cifar-100", "cifar100", "test", max_samples=eval_samples)
    a10 = predict_dataset(model, processor, t10, pred / f"{method_name}_cifar10.jsonl", device, method_name, templates)
    a100 = predict_dataset(model, processor, t100, pred / f"{method_name}_cifar100.jsonl", device, method_name, templates)
    return {"cifar10_accuracy_full_test": a10, "cifar100_accuracy_full_test": a100}


def kernel_probe(model, original, dino, clip_processor, dino_processor, dataset, indices, device, batch_size=64):
    """Evaluator-style diagnostics (same kernel and batching as eval/probe_diagnostics.py)
    on an arbitrary index range of a dataset, used to compare probe vs held-out images."""
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Subset

    from data.cifar_data import collate_pil
    from eval.probe_diagnostics import normalized_polynomial_kernel

    loader = DataLoader(Subset(dataset, list(indices)), batch_size=batch_size, shuffle=False,
                        num_workers=2, collate_fn=collate_pil)
    kern, cos = [], []
    with torch.no_grad():
        for images, _ in loader:
            px = clip_processor(images=images, return_tensors="pt").to(device)
            orig = original.get_image_features(**px)
            feats = model.get_image_features(**px)
            dpx = dino_processor(images=images, return_tensors="pt").to(device)
            target = dino(**dpx).pooler_output
            kt = normalized_polynomial_kernel(target, gamma=1.0 / target.shape[-1], coef0=1.0)
            kern.append(torch.mean((normalized_polynomial_kernel(feats) - kt).pow(2)).item())
            cos.append(F.cosine_similarity(feats, orig, dim=-1).mean().item())
    return {"target_kernel_mse": sum(kern) / len(kern), "feature_preservation_cosine": sum(cos) / len(cos)}
