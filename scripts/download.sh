#!/bin/bash
# Estimated total download size: ~2.1 GB.
# Estimated disk usage after extraction: ~2.2 GB.

set -e
cd "$(dirname "$0")/.."

mkdir -p data/downloads

if [ ! -e data/downloads/cifar-10/test_batch ]; then
  mkdir -p data/downloads/cifar-10
  tmpdir="$(mktemp -d)"
  wget -O "$tmpdir/cifar-10-python.tar.gz" https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
  tar -xzf "$tmpdir/cifar-10-python.tar.gz" -C "$tmpdir"
  cp -a "$tmpdir/cifar-10-batches-py/." data/downloads/cifar-10/
  rm -rf "$tmpdir"
fi

if [ ! -e data/downloads/cifar-100/test ]; then
  mkdir -p data/downloads/cifar-100
  tmpdir="$(mktemp -d)"
  wget -O "$tmpdir/cifar-100-python.tar.gz" https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz
  tar -xzf "$tmpdir/cifar-100-python.tar.gz" -C "$tmpdir"
  cp -a "$tmpdir/cifar-100-python/." data/downloads/cifar-100/
  rm -rf "$tmpdir"
fi

if [ ! -e data/downloads/clip-vit-base-patch32/config.json ]; then
  huggingface-cli download openai/clip-vit-base-patch32 --local-dir data/downloads/clip-vit-base-patch32
fi

if [ ! -e data/downloads/dinov2-small/config.json ]; then
  huggingface-cli download facebook/dinov2-small --local-dir data/downloads/dinov2-small
fi
