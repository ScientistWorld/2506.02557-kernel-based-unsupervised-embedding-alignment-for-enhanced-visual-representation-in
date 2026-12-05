"""Build the hidden-test half of the zero-shot transfer suite from CLIP-benchmark test shards.

Python standard library only (eval/test/fetch_data.sh runs it before any package is installed).

The six datasets are zero-shot benchmarks from the source paper's Table 1, in the WebDataset form
the CLIP-benchmark pipeline publishes (https://huggingface.co/clip-benchmark): each sample is
`<key>.<webp|jpg|png>` plus `<key>.cls` (the class index as text). Every test sample goes to one of
two halves by a hash of its key: the odd half is the hidden test's (written by this script), the
even half is the train-side evaluator's visible data (written by data/prepare_transfer.py).

Output, per dataset, in --out/<name>/:
  images.bin   the encoded image files of the half, concatenated (bytes unchanged)
  index.json   {"dataset", "source", "split", "samples": [{"key", "offset", "length", "label", "sha256"}]}

Usage: python3 eval/test/prepare_transfer.py --shards-dir DIR --name NAME --repo REPO --out DIR
"""
import argparse
import hashlib
import json
import os
import tarfile

IMAGE_EXTS = ("webp", "jpg", "jpeg", "png")
PARITY = 1  # hidden-test half
SPLIT = "test"


def in_half(name, key):
    return hashlib.sha256(f"kuea-transfer-v1:{name}:{key}".encode()).digest()[0] % 2 == PARITY


def read_samples(shards_dir):
    shards = sorted((f for f in os.listdir(shards_dir) if f.startswith("test_") and f.endswith(".tar")),
                    key=lambda f: int(f[len("test_"):-len(".tar")]))
    if not shards:
        raise SystemExit(f"no test_<i>.tar shards in {shards_dir}")
    samples = {}
    for shard in shards:
        with tarfile.open(os.path.join(shards_dir, shard)) as tar:
            for member in tar:
                if not member.isfile():
                    continue
                key, _, ext = os.path.basename(member.name).partition(".")
                entry = samples.setdefault(key, {})
                data = tar.extractfile(member).read()
                if ext == "cls":
                    if "label" in entry:
                        raise SystemExit(f"duplicate label for sample {key}")
                    entry["label"] = int(data.decode().strip())
                elif ext.lower() in IMAGE_EXTS:
                    if "image" in entry:
                        raise SystemExit(f"duplicate image for sample {key}")
                    entry["image"] = data
    missing = [k for k, v in samples.items() if "label" not in v or "image" not in v]
    if missing:
        raise SystemExit(f"{len(missing)} samples lack an image or a label (e.g. {missing[:3]})")
    return samples


def write_half(samples, name, repo, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    entries, offset = [], 0
    tmp_bin = os.path.join(out_dir, "images.bin.partial")
    with open(tmp_bin, "wb") as f:
        for key in sorted(samples):
            if not in_half(name, key):
                continue
            data = samples[key]["image"]
            f.write(data)
            entries.append({"key": key, "offset": offset, "length": len(data), "label": samples[key]["label"],
                            "sha256": hashlib.sha256(data).hexdigest()})
            offset += len(data)
    index = {"dataset": name, "source": f"https://huggingface.co/datasets/{repo} (test split)", "split": SPLIT,
             "samples": entries}
    tmp_index = os.path.join(out_dir, "index.json.partial")
    with open(tmp_index, "w") as f:
        json.dump(index, f, indent=1, sort_keys=True)
    os.replace(tmp_bin, os.path.join(out_dir, "images.bin"))
    os.replace(tmp_index, os.path.join(out_dir, "index.json"))
    return len(entries)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shards-dir", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--repo", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    samples = read_samples(args.shards_dir)
    n = write_half(samples, args.name, args.repo, os.path.join(args.out, args.name))
    print(f"{args.name}: {n} of {len(samples)} test samples in the {SPLIT} half")


if __name__ == "__main__":
    main()
