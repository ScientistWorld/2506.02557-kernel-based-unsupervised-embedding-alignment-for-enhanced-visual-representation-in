"""Save the unadapted CLIP image tower as a submission checkpoint (pipeline check)."""
import argparse
from pathlib import Path

from transformers import CLIPModel, CLIPVisionModelWithProjection


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clip-model", default="data/downloads/clip-vit-base-patch32")
    p.add_argument("--output-dir", default="outputs/kuea_cifar")
    p.add_argument("--method-name", default="clip_unadapted")
    args = p.parse_args()
    clip = CLIPModel.from_pretrained(args.clip_model, local_files_only=True)
    config = clip.config.vision_config
    config.projection_dim = clip.config.projection_dim
    tower = CLIPVisionModelWithProjection(config)
    tower.vision_model.load_state_dict(clip.vision_model.state_dict())
    tower.visual_projection.load_state_dict(clip.visual_projection.state_dict())
    out = Path(args.output_dir) / "checkpoints" / args.method_name
    tower.save_pretrained(out, safe_serialization=True)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
