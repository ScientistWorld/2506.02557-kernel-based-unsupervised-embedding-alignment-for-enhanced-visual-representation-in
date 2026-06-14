from pathlib import Path


DEFAULT_CLIP_MODEL = "data/downloads/clip-vit-base-patch32"
DEFAULT_DINO_MODEL = "data/downloads/dinov2-small"
DEFAULT_GAMMA = 0.0032
DEFAULT_COEF0 = 0.191623


def normalized_polynomial_kernel(features, gamma=DEFAULT_GAMMA, coef0=DEFAULT_COEF0, degree=3):
    import torch

    gram = (features @ features.T) * gamma + coef0
    kernel = gram.pow(degree)
    diag = kernel.diag().clamp_min(1e-12)
    return kernel / torch.sqrt(diag[:, None] * diag[None, :])


def infer_probe_dataset(experiment_name):
    if experiment_name.startswith("cifar10"):
        return "cifar10", "data/downloads/cifar-10"
    return "cifar100", "data/downloads/cifar-100"


def checkpoint_for_method(input_dir, method):
    root = Path(input_dir)
    candidates = [
        root / "checkpoints" / method,
        root / "checkpoints" / f"{method}_clip",
    ]
    if method == "kuea_aligned":
        candidates.insert(0, root / "checkpoints" / "aligned_clip")
    for path in candidates:
        if (path / "config.json").exists():
            return str(path)
    return None


def _image_features(model, processor, images, device):
    inputs = processor(images=images, return_tensors="pt").to(device)
    return model.get_image_features(**inputs)


def _dino_features(model, processor, images, device):
    inputs = processor(images=images, return_tensors="pt").to(device)
    return model(**inputs).pooler_output


def compute_probe_diagnostics(
    input_dir,
    experiment_name,
    methods,
    probe_samples=512,
    batch_size=64,
    clip_model=DEFAULT_CLIP_MODEL,
    dino_model=DEFAULT_DINO_MODEL,
):
    dataset_name, dataset_root = infer_probe_dataset(experiment_name)
    if probe_samples <= 0:
        return {}
    if not Path(dataset_root).exists() or not Path(clip_model).exists() or not Path(dino_model).exists():
        return {}

    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Subset
    from transformers import AutoImageProcessor, CLIPModel, CLIPProcessor, Dinov2Model

    from data.cifar_data import CifarPickleDataset, collate_pil

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    original = CLIPModel.from_pretrained(clip_model, local_files_only=True).to(device).eval()
    clip_processor = CLIPProcessor.from_pretrained(clip_model, local_files_only=True)
    dino = Dinov2Model.from_pretrained(dino_model, local_files_only=True).to(device).eval()
    dino_processor = AutoImageProcessor.from_pretrained(dino_model, local_files_only=True)

    dataset_full = CifarPickleDataset(dataset_root, dataset_name, "train")
    dataset = Subset(dataset_full, list(range(min(probe_samples, len(dataset_full)))))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2, collate_fn=collate_pil)

    loaded = {}
    for method in methods:
        if method == "clip_baseline":
            loaded[method] = original
            continue
        checkpoint = checkpoint_for_method(input_dir, method)
        if checkpoint is not None:
            loaded[method] = CLIPModel.from_pretrained(checkpoint, local_files_only=True).to(device).eval()

    totals = {method: {"kernel": [], "cosine": []} for method in loaded}
    with torch.no_grad():
        for images, _ in loader:
            original_features = _image_features(original, clip_processor, images, device)
            target_features = _dino_features(dino, dino_processor, images, device)
            target_kernel = normalized_polynomial_kernel(
                target_features,
                gamma=1.0 / target_features.shape[-1],
                coef0=1.0,
            )
            for method, model in loaded.items():
                features = original_features if method == "clip_baseline" else _image_features(model, clip_processor, images, device)
                kernel = normalized_polynomial_kernel(features)
                totals[method]["kernel"].append(torch.mean((kernel - target_kernel).pow(2)).item())
                totals[method]["cosine"].append(F.cosine_similarity(features, original_features, dim=-1).mean().item())

    return {
        method: {
            "target_kernel_mse": float(sum(values["kernel"]) / len(values["kernel"])),
            "feature_preservation_cosine": float(sum(values["cosine"]) / len(values["cosine"])),
        }
        for method, values in totals.items()
        if values["kernel"] and values["cosine"]
    }
