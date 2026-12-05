#!/bin/bash
# Fetch the hidden-test inputs into eval/test/downloads/ (gitignored). Idempotent.
#
#   cifar10_test.bin, cifar100_test.bin  CIFAR test records (binary version, labels included)
#   coco/                                the test half of COCO val2017 (images + 5 captions each)
#   transfer/<name>/                     the test half of six zero-shot transfer datasets
#                                        (CLIP-benchmark test splits at pinned revisions)
#   clip-vit-base-patch32/               the evaluator's own copy of the original CLIP
#
# Usage: bash eval/test/fetch_data.sh [STAGE_DIR]
#   STAGE_DIR may already hold cifar-10-binary.tar.gz / cifar-100-binary.tar.gz and
#   transfer/<repo>/test_<i>.tar (scripts/download.sh passes its staging directory so the archives
#   are fetched once).
#   KUEA_COCO_DIR may point at an extracted COCO 2017 tree (val2017/, annotations/) to skip the
#   COCO download.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
DL="$HERE/downloads"
mkdir -p "$DL"
STAGE="${1:-}"
CLEAN_STAGE=0
if [ -z "$STAGE" ]; then
  STAGE="$(mktemp -d)"
  CLEAN_STAGE=1
fi

fetch() {  # fetch <url> <dest>
  [ -s "$2" ] || { mkdir -p "$(dirname "$2")"; wget -q -O "$2.partial" "$1" && mv "$2.partial" "$2"; }
}

if [ ! -s "$DL/cifar10_test.bin" ]; then
  fetch https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz "$STAGE/cifar-10-binary.tar.gz"
  tar -xzf "$STAGE/cifar-10-binary.tar.gz" -C "$STAGE" cifar-10-batches-bin/test_batch.bin
  cp "$STAGE/cifar-10-batches-bin/test_batch.bin" "$DL/cifar10_test.bin"
fi
if [ ! -s "$DL/cifar100_test.bin" ]; then
  fetch https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz "$STAGE/cifar-100-binary.tar.gz"
  tar -xzf "$STAGE/cifar-100-binary.tar.gz" -C "$STAGE" cifar-100-binary/test.bin
  cp "$STAGE/cifar-100-binary/test.bin" "$DL/cifar100_test.bin"
fi

if [ ! -s "$DL/coco/captions.json" ]; then
  COCO_SRC="${KUEA_COCO_DIR:-}"
  if [ -z "$COCO_SRC" ]; then
    COCO_SRC="$STAGE/coco"
    fetch http://images.cocodataset.org/annotations/annotations_trainval2017.zip "$COCO_SRC/annotations_trainval2017.zip"
    fetch http://images.cocodataset.org/zips/val2017.zip "$COCO_SRC/val2017.zip"
    python3 -c "import sys, zipfile; [zipfile.ZipFile(z).extractall(sys.argv[1]) for z in sys.argv[2:]]" \
      "$COCO_SRC" "$COCO_SRC/annotations_trainval2017.zip" "$COCO_SRC/val2017.zip"
  fi
  # The test half: images whose id hashes to an odd first byte (eval/train keeps the even half).
  python3 - "$COCO_SRC" "$DL/coco" <<'PY'
import hashlib, json, os, shutil, sys
src, out = sys.argv[1], sys.argv[2]
ann = json.load(open(os.path.join(src, "annotations", "captions_val2017.json")))
keep = lambda i: hashlib.sha256(f"kuea-coco-v1:{i}".encode()).digest()[0] % 2 == 1
captions = {}
for a in sorted(ann["annotations"], key=lambda a: a["id"]):
    captions.setdefault(a["image_id"], []).append(" ".join(a["caption"].split()))
os.makedirs(os.path.join(out, "images"), exist_ok=True)
entries = []
for im in sorted((im for im in ann["images"] if keep(im["id"])), key=lambda im: im["id"]):
    dst = os.path.join(out, "images", im["file_name"])
    if not os.path.exists(dst):
        shutil.copyfile(os.path.join(src, "val2017", im["file_name"]), dst)
    with open(dst, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    entries.append({"image_id": im["id"], "file_name": im["file_name"], "sha256": digest,
                    "captions": captions[im["id"]][:5]})
with open(os.path.join(out, "captions.json"), "w") as f:
    json.dump({"split": "test", "source": "COCO val2017", "images": entries}, f, indent=1, sort_keys=True)
print(f"COCO test half: {len(entries)} images, {sum(len(e['captions']) for e in entries)} captions")
PY
fi

TRANSFER_SETS="caltech101:wds_vtab-caltech101:96c3ed2decb80d5fe120fb8a0179f25c82cbee78
fer2013:wds_fer2013:9399b94167523fe5c40b3a857e24ef931ee4395b
pets:wds_vtab-pets:3fbd1f21f076311402bb2bf2a9d1a04b72a4266d
dtd:wds_vtab-dtd:29062156eb1fd4d076e6923f1b4960ca5de919d7
resisc45:wds_vtab-resisc45:bede752d93059bf4df1102caf39fa03c570ec0d4
eurosat:wds_vtab-eurosat:8b9fc2f2ea9dcb1b70a56fc1ebe445492004c326"
for entry in $TRANSFER_SETS; do
  IFS=: read -r name repo rev <<< "$entry"
  [ -s "$DL/transfer/$name/index.json" ] && continue
  shards="$STAGE/transfer/$repo"
  base="https://huggingface.co/datasets/clip-benchmark/$repo/resolve/$rev"
  fetch "$base/test/nshards.txt" "$shards/nshards.txt"
  n=$(tr -dc '0-9' < "$shards/nshards.txt")
  for ((i = 0; i < n; i++)); do fetch "$base/test/$i.tar" "$shards/test_$i.tar"; done
  python3 "$HERE/prepare_transfer.py" --shards-dir "$shards" --name "$name" --repo "clip-benchmark/$repo" --out "$DL/transfer"
done

REV=3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268
for f in config.json pytorch_model.bin tokenizer.json tokenizer_config.json vocab.json merges.txt special_tokens_map.json; do
  fetch "https://huggingface.co/openai/clip-vit-base-patch32/resolve/$REV/$f" "$DL/clip-vit-base-patch32/$f"
done

if [ "$CLEAN_STAGE" = "1" ]; then rm -rf "$STAGE"; fi
echo "hidden-test inputs ready in $DL"
