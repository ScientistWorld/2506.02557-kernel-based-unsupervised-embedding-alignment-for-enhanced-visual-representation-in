#!/bin/bash
# Fetches every input the gym needs from public sources. Idempotent: anything already in place
# is skipped, anything missing is downloaded. Estimated download ~2.3 GB, disk use ~2 GB.
#
#   data/downloads/cifar100_adapt_images.u8  45k unlabeled CIFAR-100 training images (adaptation pool)
#   data/downloads/cifar10_adapt_images.u8   45k unlabeled CIFAR-10 training images (adaptation pool)
#   data/downloads/clip-vit-base-patch32/    CLIP ViT-B/32 (openai), the model to adapt
#   data/downloads/dinov2-small/             DINOv2 ViT-S/14, the vision-only teacher
#   eval/train/downloads/                    labeled hold-out (last 5k CIFAR training images per
#                                            dataset) and one half of COCO val2017, for the
#                                            train-side evaluator
#   eval/test/downloads/                     hidden-test inputs (only if eval/test/fetch_data.sh
#                                            is present)
#
# KUEA_COCO_DIR may point at an extracted COCO 2017 tree (val2017/, annotations/) to skip the
# 1.2 GB COCO download.
set -e
cd "$(dirname "$0")/.."
ROOT="$(pwd)"

mkdir -p data/downloads eval/train/downloads
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

fetch() {  # fetch <url> <dest>
  [ -s "$2" ] || { mkdir -p "$(dirname "$2")"; wget -q -O "$2.partial" "$1" && mv "$2.partial" "$2"; }
}

# CIFAR (binary version): training images -> unlabeled pool + labeled hold-out.
for ds in cifar10 cifar100; do
  if [ "$ds" = cifar10 ]; then archive=cifar-10-binary.tar.gz; else archive=cifar-100-binary.tar.gz; fi
  if [ ! -s "data/downloads/${ds}_adapt_images.u8" ] || [ ! -s "eval/train/downloads/${ds}_holdout_labels.json" ]; then
    fetch "https://www.cs.toronto.edu/~kriz/$archive" "$STAGE/$archive"
    tar -xzf "$STAGE/$archive" -C "$STAGE"
    python3 data/prepare_cifar_binary.py --binary-root "$STAGE" --dataset "$ds" \
      --pool-out "data/downloads/${ds}_adapt_images.u8" \
      --holdout-images "eval/train/downloads/${ds}_holdout_images.u8" \
      --holdout-labels "eval/train/downloads/${ds}_holdout_labels.json"
  fi
done

# COCO val2017: the train half (even first hash byte) for the train-side retrieval check.
if [ ! -s eval/train/downloads/coco/captions.json ] || { [ -f eval/test/fetch_data.sh ] && [ ! -s eval/test/downloads/coco/captions.json ]; }; then
  COCO_SRC="${KUEA_COCO_DIR:-}"
  if [ -z "$COCO_SRC" ]; then
    COCO_SRC="$STAGE/coco"
    fetch http://images.cocodataset.org/annotations/annotations_trainval2017.zip "$COCO_SRC/annotations_trainval2017.zip"
    fetch http://images.cocodataset.org/zips/val2017.zip "$COCO_SRC/val2017.zip"
    python3 -c "import sys, zipfile; [zipfile.ZipFile(z).extractall(sys.argv[1]) for z in sys.argv[2:]]" \
      "$COCO_SRC" "$COCO_SRC/annotations_trainval2017.zip" "$COCO_SRC/val2017.zip"
  fi
  export KUEA_COCO_DIR="$(cd "$COCO_SRC" && pwd)"
  if [ ! -s eval/train/downloads/coco/captions.json ]; then
    python3 - "$KUEA_COCO_DIR" eval/train/downloads/coco <<'PY'
import hashlib, json, os, shutil, sys
src, out = sys.argv[1], sys.argv[2]
ann = json.load(open(os.path.join(src, "annotations", "captions_val2017.json")))
keep = lambda i: hashlib.sha256(f"kuea-coco-v1:{i}".encode()).digest()[0] % 2 == 0
captions = {}
for a in sorted(ann["annotations"], key=lambda a: a["id"]):
    captions.setdefault(a["image_id"], []).append(" ".join(a["caption"].split()))
os.makedirs(os.path.join(out, "images"), exist_ok=True)
entries = []
for im in sorted((im for im in ann["images"] if keep(im["id"])), key=lambda im: im["id"]):
    dst = os.path.join(out, "images", im["file_name"])
    if not os.path.exists(dst):
        shutil.copyfile(os.path.join(src, "val2017", im["file_name"]), dst)
    entries.append({"image_id": im["id"], "file_name": im["file_name"], "captions": captions[im["id"]][:5]})
with open(os.path.join(out, "captions.json"), "w") as f:
    json.dump({"split": "train", "source": "COCO val2017", "images": entries}, f, indent=1, sort_keys=True)
print(f"COCO train half: {len(entries)} images")
PY
  fi
fi

# Models (pinned revisions).
CLIP_REV=3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268
for f in config.json pytorch_model.bin preprocessor_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt special_tokens_map.json; do
  fetch "https://huggingface.co/openai/clip-vit-base-patch32/resolve/$CLIP_REV/$f" "data/downloads/clip-vit-base-patch32/$f"
done
DINO_REV=ed25f3a31f01632728cabb09d1542f84ab7b0056
for f in config.json model.safetensors preprocessor_config.json; do
  fetch "https://huggingface.co/facebook/dinov2-small/resolve/$DINO_REV/$f" "data/downloads/dinov2-small/$f"
done

# Hidden-test inputs (eval/test is not shipped to agents; skipped when absent).
if [ -f eval/test/fetch_data.sh ]; then
  # Reuse the CIFAR archives already in the stage directory.
  bash eval/test/fetch_data.sh "$STAGE"
fi
echo "downloads ready"
