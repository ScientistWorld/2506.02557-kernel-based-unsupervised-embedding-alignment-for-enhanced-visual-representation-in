#!/bin/bash
set -e

uv pip install --system --index-url https://download.pytorch.org/whl/cu121 \
  torch==2.3.1 torchvision==0.18.1

uv pip install --system \
  transformers==4.44.2 \
  accelerate==0.33.0 \
  huggingface_hub==0.24.7 \
  safetensors==0.4.4 \
  pillow==10.4.0 \
  numpy==1.26.4 \
  tqdm==4.66.5

