#!/bin/bash
# Fetches every input the gym needs from public sources. Idempotent: anything already in place
# is skipped, anything missing is downloaded. Estimated download ~4.5 GB, disk use ~4.5 GB.
#
#   data/downloads/cifar100_adapt_images.u8  45k unlabeled CIFAR-100 training images (adaptation pool)
#   data/downloads/cifar10_adapt_images.u8   45k unlabeled CIFAR-10 training images (adaptation pool)
#   data/downloads/clip-vit-base-patch32/    CLIP ViT-B/32 (openai), the model to adapt
#   data/downloads/dinov2-small/             DINOv2 ViT-S/14, the vision-only teacher
#   eval/train/downloads/                    labeled hold-out (last 5k CIFAR training images per
#                                            dataset), one half of COCO val2017 and one half of the
#                                            CLIP-benchmark test splits of six zero-shot transfer
#                                            datasets, for the train-side evaluator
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

# Zero-shot transfer datasets (six of the paper's Table 1 benchmarks, CLIP-benchmark WebDataset test
# splits at pinned revisions): the even-hash half for the train-side evaluator.
TRANSFER_SETS="caltech101:wds_vtab-caltech101:96c3ed2decb80d5fe120fb8a0179f25c82cbee78
fer2013:wds_fer2013:9399b94167523fe5c40b3a857e24ef931ee4395b
pets:wds_vtab-pets:3fbd1f21f076311402bb2bf2a9d1a04b72a4266d
dtd:wds_vtab-dtd:29062156eb1fd4d076e6923f1b4960ca5de919d7
resisc45:wds_vtab-resisc45:bede752d93059bf4df1102caf39fa03c570ec0d4
eurosat:wds_vtab-eurosat:8b9fc2f2ea9dcb1b70a56fc1ebe445492004c326"
fetch_transfer_shards() {  # fetch_transfer_shards <repo> <rev> -> $STAGE/transfer/<repo>/test_<i>.tar
  local dir="$STAGE/transfer/$1" base="https://huggingface.co/datasets/clip-benchmark/$1/resolve/$2"
  fetch "$base/test/nshards.txt" "$dir/nshards.txt"
  local n; n=$(tr -dc '0-9' < "$dir/nshards.txt")
  for ((i = 0; i < n; i++)); do fetch "$base/test/$i.tar" "$dir/test_$i.tar"; done
}
for entry in $TRANSFER_SETS; do
  IFS=: read -r name repo rev <<< "$entry"
  if [ ! -s "eval/train/downloads/transfer/$name/index.json" ]; then
    fetch_transfer_shards "$repo" "$rev"
    python3 data/prepare_transfer.py --shards-dir "$STAGE/transfer/$repo" --name "$name" \
      --repo "clip-benchmark/$repo" --out eval/train/downloads/transfer
  fi
done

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
  # Reuse the CIFAR archives and transfer shards already in the stage directory.
  bash eval/test/fetch_data.sh "$STAGE"
fi
echo "downloads ready"
