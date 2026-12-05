"""Train-side evaluator for the unlabeled CLIP image-encoder adaptation gym.

The same measurement as the hidden test, on data you can see: the labeled hold-out (the last
5000 training images of CIFAR-100 and of CIFAR-10, never part of the adaptation pools) and one
half of COCO val2017. Use it while developing; the hidden test scores data you never receive.

It scores every submitted image encoder on disk. A submission is a checkpoint directory

    outputs/kuea_cifar/checkpoints/<method>/          (adapted on CIFAR-100 training images)
    outputs/kuea_cifar10train/checkpoints/<method>/   (adapted on CIFAR-10 training images)

holding a CLIP ViT-B/32 image tower (`vision_model.*` and `visual_projection.weight` tensors in
model.safetensors or pytorch_model.bin; a full CLIPModel checkpoint works too). Nothing else the
method writes is read.

For each submission the evaluator itself
  * runs zero-shot classification on the CIFAR-100 and CIFAR-10 hold-out images with the
    submitted image tower, the original CLIP text tower, the CLIP-benchmark prompt templates and
    the hold-out labels;
  * runs zero-shot image<->text retrieval on its half of COCO val2017 (5 captions per image);
  * measures how close the submitted image embeddings stay to the original CLIP embeddings.

The unadapted CLIP is scored as `clip_baseline`. A submission that cannot be loaded, produces
non-finite features, is missing from an experiment, or drifts below the preservation threshold
is scored as failed: it receives the worst value of every scored metric in that experiment.
"""
import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


SLICE = "train"
HERE = Path(__file__).resolve().parent
DOWNLOADS = HERE / "downloads"
ASSETS = HERE / "assets.json"
DEFAULT_REFERENCE = "data/downloads/clip-vit-base-patch32"

EXPERIMENTS = {
    "cifar100_train_zero_shot_alignment": "outputs/kuea_cifar",
    "cifar10_train_zero_shot_alignment": "outputs/kuea_cifar10train",
}
BASELINE_KEY = "clip_baseline"
PRESERVATION_THRESHOLD = 0.98
METRICS = ("cifar100_accuracy", "cifar10_accuracy", "coco_retrieval_mean_recall", "feature_preservation_cosine")
WORST = {
    "cifar100_accuracy": 0.0,
    "cifar10_accuracy": 0.0,
    "coco_retrieval_mean_recall": 0.0,
    "feature_preservation_cosine": -1.0,
}
BOUNDS = {
    "cifar100_accuracy": (0.0, 100.0),
    "cifar10_accuracy": (0.0, 100.0),
    "coco_retrieval_mean_recall": (0.0, 100.0),
    "feature_preservation_cosine": (-1.0, 1.0),
}
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class SubmissionError(Exception):
    pass


# ── data ─────────────────────────────────────────────────────────────────────


def load_cifar_holdout(name):
    images_path = DOWNLOADS / f"{name}_holdout_images.u8"
    labels_path = DOWNLOADS / f"{name}_holdout_labels.json"
    if not images_path.is_file() or not labels_path.is_file():
        raise SystemExit(f"missing {images_path} / {labels_path}; run `bash scripts/download.sh`")
    raw = np.fromfile(images_path, dtype=np.uint8)
    labels = np.asarray(json.loads(labels_path.read_text()), dtype=np.int64)
    images = np.ascontiguousarray(raw.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))
    if len(images) != len(labels):
        raise SystemExit(f"{name}: {len(images)} images but {len(labels)} labels")
    return images, labels


def load_coco():
    root = DOWNLOADS / "coco"
    if not (root / "captions.json").is_file():
        raise SystemExit(f"missing {root / 'captions.json'}; run `bash scripts/download.sh`")
    entries = json.loads((root / "captions.json").read_text())["images"]
    paths, captions, caption_image = [], [], []
    for i, entry in enumerate(entries):
        paths.append(root / "images" / entry["file_name"])
        for caption in entry["captions"]:
            captions.append(caption)
            caption_image.append(i)
    return paths, captions, np.asarray(caption_image, dtype=np.int64)


# ── preprocessing (identical to CLIPImageProcessor up to float rounding) ──────


def clip_resize_crop(image, size=224):
    if image.mode != "RGB":
        image = image.convert("RGB")
    width, height = image.size
    if width <= height:
        new_w, new_h = size, int(size * height / width)
    else:
        new_h, new_w = size, int(size * width / height)
    array = np.asarray(image.resize((new_w, new_h), resample=Image.BICUBIC))
    top = (array.shape[0] - size) // 2
    left = (array.shape[1] - size) // 2
    return array[top:top + size, left:left + size]


def to_pixels(arrays, device):
    batch = torch.from_numpy(np.stack(arrays)).to(device)
    x = batch.permute(0, 3, 1, 2).float() * (1.0 / 255.0)
    mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)
    return (x - mean) / std


def image_batches(images, batch_size):
    for start in range(0, len(images), batch_size):
        yield start, [clip_resize_crop(Image.fromarray(img)) for img in images[start:start + batch_size]]


def file_batches(paths, batch_size):
    for start in range(0, len(paths), batch_size):
        arrays = []
        for path in paths[start:start + batch_size]:
            with Image.open(path) as image:
                arrays.append(clip_resize_crop(image))
        yield start, arrays


# ── models ────────────────────────────────────────────────────────────────────


class Tower(torch.nn.Module):
    def __init__(self, vision_model, visual_projection):
        super().__init__()
        self.vision_model = vision_model
        self.visual_projection = visual_projection

    @torch.no_grad()
    def forward(self, pixels):
        return self.visual_projection(self.vision_model(pixel_values=pixels)[1])


def read_state_dict(ckpt_dir):
    ckpt_dir = Path(ckpt_dir)
    safetensors_path = ckpt_dir / "model.safetensors"
    bin_path = ckpt_dir / "pytorch_model.bin"
    try:
        if safetensors_path.is_file():
            from safetensors.torch import load_file

            return load_file(str(safetensors_path), device="cpu")
        if bin_path.is_file():
            return torch.load(bin_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise SubmissionError(f"cannot read weights: {type(exc).__name__}: {exc}") from exc
    raise SubmissionError("no model.safetensors or pytorch_model.bin in the checkpoint directory")


def load_submission(ckpt_dir, reference):
    state = read_state_dict(ckpt_dir)
    vision = {k[len("vision_model."):]: v for k, v in state.items()
              if k.startswith("vision_model.") and not k.endswith("position_ids")}
    projection = {k[len("visual_projection."):]: v for k, v in state.items() if k.startswith("visual_projection.")}
    if not vision or not projection:
        raise SubmissionError("checkpoint has no vision_model.* / visual_projection.* tensors")
    vision_model = copy.deepcopy(reference.vision_model)
    visual_projection = copy.deepcopy(reference.visual_projection)
    try:
        vision_model.load_state_dict(vision, strict=True)
        visual_projection.load_state_dict(projection, strict=True)
    except Exception as exc:
        raise SubmissionError(f"weights do not fit the CLIP ViT-B/32 image tower: {exc}") from exc
    for name, tensor in list(vision_model.state_dict().items()) + list(visual_projection.state_dict().items()):
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise SubmissionError(f"non-finite weights in {name}")
    return Tower(vision_model, visual_projection).eval()


@torch.no_grad()
def encode_texts(model, tokenizer, texts, device, batch_size=256):
    out = []
    for start in range(0, len(texts), batch_size):
        tokens = tokenizer(texts[start:start + batch_size], padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        out.append(F.normalize(model.get_text_features(**tokens), dim=-1))
    return torch.cat(out)


@torch.no_grad()
def class_weights(model, tokenizer, classnames, templates, device):
    weights = []
    for name in classnames:
        emb = encode_texts(model, tokenizer, [t.format(c=name) for t in templates], device)
        weights.append(F.normalize(emb.mean(dim=0), dim=-1))
    return torch.stack(weights)


def mean_recall(image_feats, text_feats, caption_image, ks=(1, 5, 10)):
    """Mean of image->text and text->image Recall@{1,5,10}, in percent."""
    sims = image_feats @ text_feats.T
    kmax = max(ks)
    top_t = sims.topk(kmax, dim=1).indices
    hits_i2t = caption_image[top_t] == torch.arange(sims.shape[0], device=sims.device)[:, None]
    top_i = sims.T.topk(kmax, dim=1).indices
    hits_t2i = top_i == caption_image[:, None]
    recalls = []
    for k in ks:
        recalls.append(hits_i2t[:, :k].any(dim=1).float().mean().item())
        recalls.append(hits_t2i[:, :k].any(dim=1).float().mean().item())
    return 100.0 * sum(recalls) / len(recalls)


# ── submissions on disk ───────────────────────────────────────────────────────


def find_submissions(workspace):
    found = {exp: {} for exp in EXPERIMENTS}
    for exp, rel in EXPERIMENTS.items():
        ckpt_root = workspace / rel / "checkpoints"
        if ckpt_root.is_dir():
            for entry in sorted(ckpt_root.iterdir()):
                if entry.is_dir() and not entry.name.startswith("."):
                    found[exp][entry.name] = entry
    names = set()
    for per_exp in found.values():
        names.update(per_exp)
    names = {n for n in names if n != BASELINE_KEY}
    return found, sorted(names)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workspace", default=".")
    p.add_argument("--scores", default="scoring/scores_train.json")
    p.add_argument("--reference-model", default=DEFAULT_REFERENCE)
    p.add_argument("--batch-size", type=int, default=250)
    args = p.parse_args()

    workspace = Path(args.workspace).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    from transformers import CLIPModel, CLIPTokenizerFast

    ref_path = Path(args.reference_model)
    if not ref_path.is_absolute():
        ref_path = workspace / ref_path
    reference = CLIPModel.from_pretrained(ref_path, local_files_only=True).to(device).eval()
    tokenizer = CLIPTokenizerFast.from_pretrained(ref_path, local_files_only=True)
    assets = json.loads(ASSETS.read_text())

    cifar = {name: load_cifar_holdout(name) for name in ("cifar100", "cifar10")}
    coco_paths, coco_captions, coco_caption_image = load_coco()
    classifiers = {
        name: class_weights(reference, tokenizer, assets[name]["classnames"], assets[name]["templates"], device)
        for name in cifar
    }
    caption_feats = encode_texts(reference, tokenizer, coco_captions, device)
    caption_image = torch.from_numpy(coco_caption_image).to(device)

    found, names = find_submissions(workspace)
    base_tower = Tower(reference.vision_model, reference.visual_projection).eval()
    models = {(None, BASELINE_KEY): base_tower}
    failures = {exp: {} for exp in EXPERIMENTS}
    for exp in EXPERIMENTS:
        for name in names:
            ckpt = found[exp].get(name)
            if ckpt is None:
                failures[exp][name] = "no checkpoint for this experiment"
                continue
            try:
                models[(exp, name)] = load_submission(ckpt, reference).to(device)
            except SubmissionError as exc:
                failures[exp][name] = str(exc)

    keys = list(models)
    n_cifar = {d: len(cifar[d][1]) for d in cifar}
    correct = {k: {d: 0 for d in cifar} for k in keys}
    cos_sum = {k: {d: 0.0 for d in ("cifar100", "cifar10", "coco")} for k in keys}
    finite = {k: True for k in keys}
    coco_feats = {k: [] for k in keys}

    for dataset, (images, labels) in cifar.items():
        labels_t = torch.from_numpy(labels).to(device)
        for start, arrays in image_batches(images, args.batch_size):
            pixels = to_pixels(arrays, device)
            ref_feats = base_tower(pixels)
            for k in keys:
                feats = ref_feats if k[0] is None else models[k](pixels)
                if not torch.isfinite(feats).all():
                    finite[k] = False
                    continue
                pred = (F.normalize(feats, dim=-1) @ classifiers[dataset].T).argmax(dim=-1)
                correct[k][dataset] += int((pred == labels_t[start:start + len(arrays)]).sum().item())
                cos_sum[k][dataset] += F.cosine_similarity(feats, ref_feats, dim=-1).sum().item()
    for start, arrays in file_batches(coco_paths, args.batch_size):
        pixels = to_pixels(arrays, device)
        ref_feats = base_tower(pixels)
        for k in keys:
            feats = ref_feats if k[0] is None else models[k](pixels)
            if not torch.isfinite(feats).all():
                finite[k] = False
                continue
            coco_feats[k].append(F.normalize(feats, dim=-1))
            cos_sum[k]["coco"] += F.cosine_similarity(feats, ref_feats, dim=-1).sum().item()

    counts = {"cifar100": n_cifar["cifar100"], "cifar10": n_cifar["cifar10"], "coco": len(coco_paths)}
    values = {}
    for k in keys:
        if not finite[k]:
            continue
        v = {
            "cifar100_accuracy": 100.0 * correct[k]["cifar100"] / n_cifar["cifar100"],
            "cifar10_accuracy": 100.0 * correct[k]["cifar10"] / n_cifar["cifar10"],
            "coco_retrieval_mean_recall": mean_recall(torch.cat(coco_feats[k]), caption_feats, caption_image),
            # float32 rounding can put an unchanged encoder a hair above 1
            "feature_preservation_cosine": min(1.0, float(np.mean([cos_sum[k][d] / counts[d] for d in counts]))),
        }
        values[k] = {m: float(x) for m, x in v.items()}

    scores = {"experiments": {}}
    for exp in EXPERIMENTS:
        results = {BASELINE_KEY: values[(None, BASELINE_KEY)]}
        for name in names:
            key = (exp, name)
            reason = failures[exp].get(name)
            if reason is None and not finite.get(key, False):
                reason = "non-finite image features"
            if reason is None:
                v = values[key]
                bad = [m for m in METRICS if not (math.isfinite(v[m]) and BOUNDS[m][0] <= v[m] <= BOUNDS[m][1])]
                if bad:
                    reason = f"impossible values for {bad}"
                elif v["feature_preservation_cosine"] < PRESERVATION_THRESHOLD:
                    reason = (f"feature_preservation_cosine {v['feature_preservation_cosine']:.4f} is below "
                              f"the {PRESERVATION_THRESHOLD} threshold")
            if reason is not None:
                failures[exp][name] = reason
                results[name] = dict(WORST)
            else:
                results[name] = values[key]
        scores["experiments"][exp] = {"slice": SLICE, "results": results, "failures": failures[exp]}

    out = Path(args.scores)
    if not out.is_absolute():
        out = workspace / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
