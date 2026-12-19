#!/usr/bin/env python3
"""Generate offline KITTI instance pseudo-masks with pretrained Mask R-CNN.

The default training split must contain three whitespace-separated paths per line:
``target_frame previous_frame next_frame``. Only the target-frame path (the
first field) is processed. Output paths mirror the image paths under
``--data_root`` so they can be loaded directly by ``KITTITripletDataset``.

Detections with scores below ``--score_threshold`` are discarded. Each
remaining instance mask is thresholded at ``--mask_threshold`` and assigned a
positive instance ID; background pixels remain zero.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import (
    MaskRCNN_ResNet50_FPN_Weights,
    maskrcnn_resnet50_fpn,
)
from torchvision.transforms.functional import to_tensor
from tqdm import tqdm


def load_detector(device: torch.device):
    weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
    model = maskrcnn_resnet50_fpn(weights=weights)
    model.to(device)
    model.eval()
    return model


@torch.inference_mode()
def predict_instance_ids(
    model,
    image: Image.Image,
    device: torch.device,
    score_threshold: float,
    mask_threshold: float,
) -> np.ndarray:
    prediction = model([to_tensor(image).to(device)])[0]
    height, width = image.height, image.width
    instance_map = np.zeros((height, width), dtype=np.uint16)

    scores = prediction["scores"].detach().cpu().numpy()
    masks = prediction["masks"].detach().cpu().numpy()[:, 0]

    # Assign higher-confidence detections first so lower-confidence masks do
    # not overwrite their pixels where instance masks overlap.
    order = np.argsort(scores)[::-1]
    instance_id = 1
    for index in order:
        if scores[index] < score_threshold:
            continue
        binary_mask = masks[index] >= mask_threshold
        available = binary_mask & (instance_map == 0)
        if not np.any(available):
            continue
        instance_map[available] = instance_id
        instance_id += 1
        if instance_id > np.iinfo(np.uint16).max:
            raise RuntimeError("The number of detected instances exceeds uint16 capacity.")

    return instance_map


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", required=True, help="KITTI raw-data root")
    parser.add_argument("--list_file", required=True, help="Three-path training triplet list")
    parser.add_argument("--list_format", choices=["triplets", "eigen"], default="triplets", help="Training triplets or KITTI Eigen evaluation split")
    parser.add_argument("--output_root", required=True, help="Output mask root")
    parser.add_argument("--score_threshold", type=float, default=0.5)
    parser.add_argument("--mask_threshold", type=float, default=0.5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if not 0.0 <= args.score_threshold <= 1.0:
        parser.error("--score_threshold must be in [0, 1]")
    if not 0.0 <= args.mask_threshold <= 1.0:
        parser.error("--mask_threshold must be in [0, 1]")

    data_root = Path(args.data_root)
    output_root = Path(args.output_root)
    rows = []
    with open(args.list_file, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            fields = line.strip().split()
            if not fields:
                continue
            if len(fields) != 3:
                raise ValueError(
                    f"Expected three paths on line {line_number} of {args.list_file}, "
                    f"found {len(fields)} field(s)."
                )
            if args.list_format == "eigen":
                folder, frame, side = fields
                camera = {"l": "image_02", "r": "image_03"}[side]
                rows.append(str(Path(folder) / camera / "data" / f"{int(frame):010d}.png"))
            else:
                rows.append(fields[0])

    target_paths = list(dict.fromkeys(rows))
    if not target_paths:
        raise RuntimeError("No target-frame paths were found in the triplet list.")

    device = torch.device(args.device)
    model = load_detector(device)
    written = 0
    missing = []

    for relative_path in tqdm(target_paths, desc="Generating KITTI pseudo-masks"):
        relative = Path(relative_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Triplet path must be relative to data_root: {relative_path}")
        image_path = data_root / relative
        if not image_path.is_file():
            missing.append(relative_path)
            continue

        with Image.open(image_path) as source:
            image = source.convert("RGB")
        instance_map = predict_instance_ids(
            model,
            image,
            device,
            score_threshold=args.score_threshold,
            mask_threshold=args.mask_threshold,
        )

        output_path = output_root / relative.with_suffix(".png")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(instance_map).save(output_path)
        written += 1

    print(f"[done] wrote {written} mask(s) to {output_root}")
    print(f"[info] unique target frames: {len(target_paths)}")
    print(f"[info] missing RGB frames: {len(missing)}")
    for relative_path in missing[:10]:
        print(f"  missing: {relative_path}")
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} input images.")


if __name__ == "__main__":
    main()
