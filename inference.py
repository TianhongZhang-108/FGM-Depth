#!/usr/bin/env python3
"""Run single-image monocular depth inference with a trained FGM-Depth model."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image

from utils.checkpoints import load_depth_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="Path to an RGB image")
    parser.add_argument("--config", required=True, help="Model YAML configuration")
    parser.add_argument("--checkpoint", required=True, help="Trained model checkpoint")
    parser.add_argument("--output", required=True, help="Output depth map path (.npy)")
    parser.add_argument("--use_ema", action="store_true", help="Use EMA weights")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    import yaml

    config_path = Path(args.config)
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid model configuration: {config_path}")

    device = torch.device(args.device)
    model = load_depth_model(config, Path(args.checkpoint), device, args.use_ema)

    image_path = Path(args.image)
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    original_size = image.size
    image_size = tuple(config.get("img_size", [192, 640]))
    resized = image.resize((image_size[1], image_size[0]), Image.Resampling.BILINEAR)

    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )
    tensor = normalize(transforms.ToTensor()(resized)).unsqueeze(0).to(device)

    with torch.inference_mode():
        output = model(tensor, mask=None, use_mask_attn=True)
        depth = output[("depth", 0)]
        depth = torch.nn.functional.interpolate(
            depth,
            size=(original_size[1], original_size[0]),
            mode="bilinear",
            align_corners=False,
        )
        depth_array = depth.squeeze().cpu().numpy().astype(np.float32)

    output_path = Path(args.output)
    if output_path.suffix.lower() != ".npy":
        raise ValueError("--output must use the .npy extension.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, depth_array)

    finite = depth_array[np.isfinite(depth_array)]
    if finite.size:
        lower, upper = np.percentile(finite, [2, 98])
        if upper <= lower:
            upper = lower + 1e-6
        display = np.clip((depth_array - lower) / (upper - lower), 0, 1)
        display = (display * 255).astype(np.uint8)
        preview_path = output_path.with_name(output_path.stem + "_preview.png")
        Image.fromarray(display, mode="L").save(preview_path)
        print(f"[saved] depth array: {output_path}")
        print(f"[saved] preview: {preview_path}")
        print(f"[info] relative depth range: {finite.min():.3f} to {finite.max():.3f} (scale not calibrated)")
    else:
        print(f"[saved] depth array: {output_path}")
        print("[warning] the predicted depth map contains no finite values.")


if __name__ == "__main__":
    main()
