"""Split the CIFAR binary training records into an unlabeled pool and a labeled hold-out.

Python standard library only: scripts/download.sh runs it on nodes without numpy.

Record layouts (https://www.cs.toronto.edu/~kriz/cifar.html, binary version):
  CIFAR-10:  <1 byte label><3072 bytes pixels>             files data_batch_1..5.bin
  CIFAR-100: <1 byte coarse><1 byte fine><3072 bytes pixels> file train.bin
Pixels are 1024 red, 1024 green, 1024 blue values, row-major.

Outputs:
  --pool-out         first N-num_val images, pixels only (no labels)
  --holdout-images   last num_val images, pixels only
  --holdout-labels   JSON list of their (fine) labels
"""
import argparse
import json
import os


LABEL_BYTES = {"cifar10": 1, "cifar100": 2}
TRAIN_FILES = {
    "cifar10": [os.path.join("cifar-10-batches-bin", f"data_batch_{i}.bin") for i in range(1, 6)],
    "cifar100": [os.path.join("cifar-100-binary", "train.bin")],
}
PIXELS = 3072


def read_records(binary_root, dataset):
    label_bytes = LABEL_BYTES[dataset]
    record = label_bytes + PIXELS
    pixels, labels = [], []
    for rel in TRAIN_FILES[dataset]:
        with open(os.path.join(binary_root, rel), "rb") as f:
            blob = f.read()
        if len(blob) % record:
            raise SystemExit(f"{rel}: size {len(blob)} is not a multiple of {record}")
        for start in range(0, len(blob), record):
            labels.append(blob[start + label_bytes - 1])
            pixels.append(blob[start + label_bytes:start + record])
    return pixels, labels


def write_atomic(path, data, mode="wb"):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".partial"
    with open(tmp, mode) as f:
        f.write(data)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--binary-root", required=True, help="directory holding the extracted binary archive")
    p.add_argument("--dataset", choices=sorted(LABEL_BYTES), required=True)
    p.add_argument("--num-holdout", type=int, default=5000)
    p.add_argument("--pool-out", required=True)
    p.add_argument("--holdout-images", required=True)
    p.add_argument("--holdout-labels", required=True)
    args = p.parse_args()

    pixels, labels = read_records(args.binary_root, args.dataset)
    if len(pixels) != 50000:
        raise SystemExit(f"expected 50000 training images, found {len(pixels)}")
    split = len(pixels) - args.num_holdout
    write_atomic(args.pool_out, b"".join(pixels[:split]))
    write_atomic(args.holdout_images, b"".join(pixels[split:]))
    write_atomic(args.holdout_labels, json.dumps(list(labels[split:])), mode="w")
    print(f"{args.dataset}: pool {split} unlabeled images -> {args.pool_out}; "
          f"hold-out {len(pixels) - split} labeled images -> {args.holdout_images}")


if __name__ == "__main__":
    main()
