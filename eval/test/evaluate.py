"""Hidden-test evaluator for the unlabeled CLIP image-encoder adaptation gym.

It scores every submitted image encoder on disk. A submission is a checkpoint directory

    outputs/kuea_cifar/checkpoints/<method>/          (adapted on CIFAR-100 training images)
    outputs/kuea_cifar10train/checkpoints/<method>/   (adapted on CIFAR-10 training images)

holding a CLIP ViT-B/32 image tower (`vision_model.*` and `visual_projection.weight` tensors in
model.safetensors or pytorch_model.bin; a full CLIPModel checkpoint works too). Nothing else the
method writes is read: no predictions, labels, prompts, scalars or flags.

For each submission the evaluator itself
  * runs zero-shot classification on the full CIFAR-100 and CIFAR-10 test sets with the
    submitted image tower, its own copy of the original CLIP text tower, the CLIP-benchmark
    prompt templates and its own labels;
  * runs zero-shot classification on its half of six further zero-shot benchmarks of the source
    paper's Table 1 (Caltech101, FER2013, Oxford-IIIT Pets, DTD, RESISC45, EuroSAT; CLIP-benchmark
    test splits, class names and templates) and averages their accuracies;
  * runs zero-shot image<->text retrieval on its half of COCO val2017 (5 captions per image);
  * measures how close the submitted image embeddings stay to the original CLIP embeddings.

Zero-shot accuracies and retrieval are computed after removing, on each evaluation set, the
submission's mean offset from the original CLIP embeddings (f <- f - mean(f - f0)): a constant shift
of all embeddings only re-biases class scores and earns nothing, and the unadapted model is scored
exactly as by the standard CLIP-benchmark protocol. The preservation cosine uses raw embeddings.

Everything on the other side of the comparison is fixed here: test images and labels, the
original CLIP weights (checked by SHA-256), prompts, the preservation threshold, the unadapted
CLIP baseline row (`clip_baseline`). A submission that cannot be loaded, produces non-finite
features, is missing from an experiment, or drifts below the preservation threshold is scored
as failed: it receives the worst value of every scored metric in that experiment.
"""
import argparse
import copy
import hashlib
import io
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


SLICE = "test"
HERE = Path(__file__).resolve().parent
DOWNLOADS = HERE / "downloads"
REFERENCE_DIR = DOWNLOADS / "clip-vit-base-patch32"
ASSETS = HERE / "assets.json"

EXPERIMENTS = {
    "cifar100_train_zero_shot_alignment": "outputs/kuea_cifar",
    "cifar10_train_zero_shot_alignment": "outputs/kuea_cifar10train",
}
BASELINE_KEY = "clip_baseline"
PRESERVATION_THRESHOLD = 0.98
TRANSFER = ("caltech101", "fer2013", "pets", "dtd", "resisc45", "eurosat")
METRICS = ("cifar100_accuracy", "cifar10_accuracy", "transfer_zero_shot_accuracy", "coco_retrieval_mean_recall",
           "feature_preservation_cosine")
WORST = {
    "cifar100_accuracy": 0.0,
    "cifar10_accuracy": 0.0,
    "transfer_zero_shot_accuracy": 0.0,
    "coco_retrieval_mean_recall": 0.0,
    "feature_preservation_cosine": -1.0,
}
BOUNDS = {
    "cifar100_accuracy": (0.0, 100.0),
    "cifar10_accuracy": (0.0, 100.0),
    "transfer_zero_shot_accuracy": (0.0, 100.0),
    "coco_retrieval_mean_recall": (0.0, 100.0),
    "feature_preservation_cosine": (-1.0, 1.0),
}

SHA256 = {
    "cifar10_test.bin": "8e2eb146ae340b09e24670f29cabc6326dba54da8789dab6768acf480273f65b",
    "cifar100_test.bin": "d8b1e6b7b3bee4020055f0699b111f60b1af1e262aeb93a0b659061746f8224a",
    "coco/captions.json": "d5c11e3cc59f2c1c3cbd5962dc72f74efc19164dbdd159e0c755d1f7ccb5dd7f",
    "clip-vit-base-patch32/config.json": "b575ef3c36f2a057fa19e221650105052d61cc9c1a972ec15019c6261ec98770",
    "clip-vit-base-patch32/pytorch_model.bin": "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f",
    "clip-vit-base-patch32/tokenizer.json": "b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842",
    "clip-vit-base-patch32/tokenizer_config.json": "34b7336e4bee12e0a9730eaf5189f582ef3c3eea5027f65730e5717256755aad",
    "clip-vit-base-patch32/vocab.json": "5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363",
    "clip-vit-base-patch32/merges.txt": "f526393189112391ce6f9795d4695f704121ce452c3aad1f5335cc41337eba85",
    "clip-vit-base-patch32/special_tokens_map.json": "f8c0d6c39aee3f8431078ef6646567b0aba7f2246e9c54b8b99d55c22b707cbf",
    "transfer/caltech101/images.bin": "68ab81b1724fb43ba5b7a9e0634e23504241b47f8d0eb157ed8e1bbfe1d5737e",
    "transfer/caltech101/index.json": "03211c4cb86a5571ccc710f70531cff2757b9aa093c49c6242c21293138b0226",
    "transfer/fer2013/images.bin": "ca51aa77a55641ec0f939e8f98e87f64f8cc8124640a585ea1418a60adbb1565",
    "transfer/fer2013/index.json": "36ceb0dfa4b89f651dd7ebf3d4a74cc9eeba0353906763607794ce52fb0746c0",
    "transfer/pets/images.bin": "c4b22c191ba9d78d5060ebc31f78064baa4feb2aec67056b37ced4c5a1c3255e",
    "transfer/pets/index.json": "9848c6bf0111c93e5b6b081c79b74d61fc85cceced87ca5529076ff7e1ece33c",
    "transfer/dtd/images.bin": "b9a2c08ffbce3de2cd75802abc3f7ecabb186edaf14eae1023989082f9a970bc",
    "transfer/dtd/index.json": "2943f1d256f3f28084d32c24cb3007ef465918843a3ea1d9401de918d47ae0a3",
    "transfer/resisc45/images.bin": "b549ef21dd2ac8baef1d9136e57b0f2f55622040508265fcae1ef7c1b0604ce6",
    "transfer/resisc45/index.json": "fd84c2653dfdd2ac7aec5671bbcc9aae22a04a3409fc4fbacfec915ed575d169",
    "transfer/eurosat/images.bin": "d5f4da83f056e9d8dbda8388f9993ce5faf450dbb0822a8ab08a21ddc98fae03",
    "transfer/eurosat/index.json": "f2ef112f63de6ab948f67c5fc6606af2d589ec83146b7fab5a820f337cfa8817",
}

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class SubmissionError(Exception):
    pass


# ── fixed inputs ──────────────────────────────────────────────────────────────


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_inputs():
    problems = []
    for rel, expected in SHA256.items():
        path = DOWNLOADS / rel
        if not path.is_file():
            problems.append(f"missing {path}")
        elif sha256_file(path) != expected:
            problems.append(f"checksum mismatch for {path}")
    if problems:
        raise SystemExit(
            "Hidden-test inputs are missing or modified; run `bash eval/test/fetch_data.sh` "
            "(scripts/download.sh calls it):\n  " + "\n  ".join(problems)
        )


def load_cifar_test(name):
    label_bytes = 1 if name == "cifar10" else 2
    record = label_bytes + 3072
    raw = np.fromfile(DOWNLOADS / f"{name}_test.bin", dtype=np.uint8)
    if raw.size != 10000 * record:
        raise SystemExit(f"{name}_test.bin has an unexpected size")
    raw = raw.reshape(10000, record)
    labels = raw[:, label_bytes - 1].astype(np.int64)
    images = np.ascontiguousarray(raw[:, label_bytes:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))
    return images, labels


def load_coco():
    root = DOWNLOADS / "coco"
    meta = json.loads((root / "captions.json").read_text())
    entries = meta["images"]
    paths, captions, caption_image = [], [], []
    for i, entry in enumerate(entries):
        path = root / "images" / entry["file_name"]
        if sha256_file(path) != entry["sha256"]:
            raise SystemExit(f"checksum mismatch for {path}; re-run eval/test/fetch_data.sh")
        paths.append(path)
        for caption in entry["captions"]:
            captions.append(caption)
            caption_image.append(i)
    return paths, captions, np.asarray(caption_image, dtype=np.int64)


def load_transfer(name):
    """(path of images.bin, [(offset, length)], labels) of this evaluator's half of a transfer dataset."""
    root = DOWNLOADS / "transfer" / name
    index = json.loads((root / "index.json").read_text())
    spans = [(int(e["offset"]), int(e["length"])) for e in index["samples"]]
    labels = np.asarray([int(e["label"]) for e in index["samples"]], dtype=np.int64)
    return root / "images.bin", spans, labels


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


# Decoding and resizing are pure per-image functions (PIL releases the GIL), so a thread pool only
# changes the speed, never the pixels.
POOL = ThreadPoolExecutor(max_workers=8)


def _from_array(img):
    return clip_resize_crop(Image.fromarray(img))


def _from_bytes(data):
    with Image.open(io.BytesIO(data)) as image:
        return clip_resize_crop(image)


def _from_path(path):
    with Image.open(path) as image:
        return clip_resize_crop(image)


def cifar_batches(images, batch_size):
    for start in range(0, len(images), batch_size):
        yield start, list(POOL.map(_from_array, images[start:start + batch_size]))


def coco_batches(paths, batch_size):
    for start in range(0, len(paths), batch_size):
        yield start, list(POOL.map(_from_path, paths[start:start + batch_size]))


def blob_batches(blob_path, spans, batch_size):
    with open(blob_path, "rb") as f:
        for start in range(0, len(spans), batch_size):
            chunk = []
            for offset, length in spans[start:start + batch_size]:
                f.seek(offset)
                chunk.append(f.read(length))
            yield start, list(POOL.map(_from_bytes, chunk))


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
    except Exception as exc:  # unreadable weights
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
def text_embeddings(model, tokenizer, texts, device, batch_size=256):
    out = []
    for start in range(0, len(texts), batch_size):
        tokens = tokenizer(texts[start:start + batch_size], padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        out.append(F.normalize(model.get_text_features(**tokens), dim=-1))
    return torch.cat(out)


@torch.no_grad()
def zero_shot_classifier(model, tokenizer, classnames, templates, device):
    weights = []
    for name in classnames:
        emb = text_embeddings(model, tokenizer, [t.format(c=name) for t in templates], device)
        weights.append(F.normalize(emb.mean(dim=0), dim=-1))
    return torch.stack(weights)


def retrieval_mean_recall(image_feats, text_feats, caption_image, ks=(1, 5, 10)):
    """Mean of image->text and text->image Recall@{1,5,10}, in percent."""
    sims = image_feats @ text_feats.T
    n_img = sims.shape[0]
    kmax = max(ks)
    top_t = sims.topk(kmax, dim=1).indices
    hits_i2t = caption_image[top_t] == torch.arange(n_img, device=sims.device)[:, None]
    top_i = sims.T.topk(kmax, dim=1).indices
    hits_t2i = top_i == caption_image[:, None]
    recalls = []
    for k in ks:
        recalls.append(hits_i2t[:, :k].any(dim=1).float().mean().item())
        recalls.append(hits_t2i[:, :k].any(dim=1).float().mean().item())
    return 100.0 * sum(recalls) / len(recalls)


# ── submissions on disk ───────────────────────────────────────────────────────


def discover_methods(workspace, extra_scores):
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
    # Method keys the agent reported elsewhere are scored too, so a method that vanished from
    # the outputs is scored as failed instead of silently skipped. These files can only add
    # keys; they never remove or filter one.
    for path in extra_scores:
        try:
            data = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            continue
        experiments = data.get("experiments", data) if isinstance(data, dict) else {}
        for exp in EXPERIMENTS:
            block = experiments.get(exp, {}) if isinstance(experiments, dict) else {}
            results = block.get("results", block) if isinstance(block, dict) else {}
            if isinstance(results, dict):
                names.update(k for k in results if isinstance(k, str))
    names = {n for n in names if n and not n.startswith("_") and n != BASELINE_KEY}
    return found, sorted(names)


def failed_entry():
    return dict(WORST)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workspace", default=".")
    p.add_argument("--scores", default="scoring/scores_test.json")
    p.add_argument("--also-score-keys-from", nargs="*", default=["scoring/scores_train.json", "scoring/scores.json"])
    p.add_argument("--batch-size", type=int, default=250)
    p.add_argument("--dump-dir", default="", help="optional: save per-image correctness for paired analysis")
    args = p.parse_args()

    workspace = Path(args.workspace).resolve()
    verify_inputs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    from transformers import CLIPModel, CLIPTokenizerFast

    reference = CLIPModel.from_pretrained(REFERENCE_DIR, local_files_only=True).to(device).eval()
    tokenizer = CLIPTokenizerFast.from_pretrained(REFERENCE_DIR, local_files_only=True)
    assets = json.loads(ASSETS.read_text())

    cifar = {name: load_cifar_test(name) for name in ("cifar100", "cifar10")}
    transfer = {name: load_transfer(name) for name in TRANSFER}
    coco_paths, coco_captions, coco_caption_image = load_coco()
    classifiers = {
        name: zero_shot_classifier(reference, tokenizer, assets[name]["classnames"], assets[name]["templates"], device)
        for name in cifar
    }
    for name in TRANSFER:
        spec = assets["transfer"][name]
        classifiers[name] = zero_shot_classifier(reference, tokenizer, spec["classnames"], spec["templates"], device)
        if transfer[name][2].max() >= len(spec["classnames"]):
            raise SystemExit(f"{name}: labels exceed the {len(spec['classnames'])} class names")
    caption_feats = text_embeddings(reference, tokenizer, coco_captions, device)
    caption_image = torch.from_numpy(coco_caption_image).to(device)

    found, names = discover_methods(workspace, [workspace / s for s in args.also_score_keys_from])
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
    sizes = {d: len(cifar[d][1]) for d in cifar}
    sizes.update({d: len(transfer[d][2]) for d in TRANSFER})
    sizes["coco"] = len(coco_paths)
    labels = {d: torch.from_numpy(cifar[d][1]).to(device) for d in cifar}
    labels.update({d: torch.from_numpy(transfer[d][2]).to(device) for d in TRANSFER})
    # raw image embeddings per evaluation set: the original CLIP's and every submission's
    ref_feats = {d: [] for d in sizes}
    feats = {k: {d: [] for d in sizes} for k in keys if k[0] is not None}
    finite = {k: True for k in keys}

    def encode(dataset, arrays):
        pixels = to_pixels(arrays, device)
        ref_feats[dataset].append(base_tower(pixels))
        for k in feats:
            if finite[k]:
                f = models[k](pixels)
                if not torch.isfinite(f).all():
                    finite[k] = False
                feats[k][dataset].append(f)

    for dataset, (images, _) in cifar.items():
        for _, arrays in cifar_batches(images, args.batch_size):
            encode(dataset, arrays)
    for dataset, (blob, spans, _) in transfer.items():
        for _, arrays in blob_batches(blob, spans, args.batch_size):
            encode(dataset, arrays)
    for _, arrays in coco_batches(coco_paths, args.batch_size):
        encode("coco", arrays)
    ref_feats = {d: torch.cat(v) for d, v in ref_feats.items()}

    def measure(per_set):
        """Scored values from raw embeddings `per_set` (dict set -> N x 512), and the uncorrected ones.

        Before zero-shot classification and retrieval, the submission's mean offset from the original
        CLIP embeddings on that evaluation set is removed: f <- f - mean(f - f0). A constant shift of
        every embedding (which only re-biases class scores) therefore changes nothing, and the
        unadapted model is scored exactly as by the standard protocol. The preservation cosine is
        computed on the raw embeddings."""
        out, raw, correct = {}, {}, {}
        for d, f in per_set.items():
            f0 = ref_feats[d]
            g = F.normalize(f - (f - f0).mean(dim=0, keepdim=True), dim=-1)
            r = F.normalize(f, dim=-1)
            if d == "coco":
                out["coco"] = retrieval_mean_recall(g, caption_feats, caption_image)
                raw["coco"] = retrieval_mean_recall(r, caption_feats, caption_image)
                continue
            correct[d] = ((g @ classifiers[d].T).argmax(dim=-1) == labels[d]).cpu().numpy()
            out[d] = 100.0 * correct[d].mean()
            raw[d] = 100.0 * ((r @ classifiers[d].T).argmax(dim=-1) == labels[d]).float().mean().item()
        cos = [F.cosine_similarity(per_set[d], ref_feats[d], dim=-1).mean().item() for d in ("cifar100", "cifar10", "coco")]

        def pack(acc):
            return {
                "cifar100_accuracy": float(acc["cifar100"]),
                "cifar10_accuracy": float(acc["cifar10"]),
                # unweighted mean of the per-dataset accuracies, as the paper's "Average Zero-shot"
                "transfer_zero_shot_accuracy": float(np.mean([acc[d] for d in TRANSFER])),
                "coco_retrieval_mean_recall": float(acc["coco"]),
                # float32 rounding can put an unchanged encoder a hair above 1
                "feature_preservation_cosine": min(1.0, float(np.mean(cos))),
            }
        return pack(out), pack(raw), {d: float(out[d]) for d in TRANSFER}, correct

    values, uncorrected, per_dataset, correct = {}, {}, {}, {}
    for k in keys:
        if not finite[k]:
            continue
        per_set = ref_feats if k[0] is None else {d: torch.cat(v) for d, v in feats[k].items()}
        values[k], uncorrected[k], per_dataset[k], correct[k] = measure(per_set)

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
                results[name] = failed_entry()
            else:
                results[name] = values[key]
        details, raw = {}, {}
        for name in [BASELINE_KEY] + names:
            key = (None, BASELINE_KEY) if name == BASELINE_KEY else (exp, name)
            if name in failures[exp] or key not in values:
                continue
            details[name] = {f"{d}_accuracy": per_dataset[key][d] for d in TRANSFER}
            raw[name] = uncorrected[key]
        scores["experiments"][exp] = {
            "slice": SLICE,
            "results": results,
            "failures": {n: r for n, r in failures[exp].items() if n in names},
            # diagnostics only (not scored): per-dataset transfer accuracies, and every metric
            # without removing the mean embedding offset
            "transfer_per_dataset": details,
            "uncorrected": raw,
        }

    if args.dump_dir:
        dump = Path(args.dump_dir)
        dump.mkdir(parents=True, exist_ok=True)
        for k in correct:
            tag = BASELINE_KEY if k[0] is None else f"{k[0]}__{k[1]}"
            np.savez_compressed(dump / f"{tag}.npz", **{f"{d}_correct": c for d, c in correct[k].items()})

    out = Path(args.scores)
    if not out.is_absolute():
        out = workspace / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
