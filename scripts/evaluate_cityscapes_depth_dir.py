#!/usr/bin/env python3
from __future__ import absolute_import, division, print_function

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from evaluate_cityscapes import evaluate_depth, aggregate_metrics

EVAL_MIN_DEPTH = 1e-3
EVAL_MAX_DEPTH = 80.0

try:
    BILINEAR = Image.Resampling.BILINEAR
    NEAREST = Image.Resampling.NEAREST
except AttributeError:
    BILINEAR = Image.BILINEAR
    NEAREST = Image.NEAREST


def resolve_roots(root):
    root = Path(root)
    candidates = {
        "left": [root / "leftImg8bit", root / "leftImg8bit_trainvaltest" / "leftImg8bit"],
        "disp": [root / "disparity", root / "disparity_trainvaltest" / "disparity"],
        "camera": [root / "camera", root / "camera_trainvaltest" / "camera"],
    }
    resolved = {}
    for key, paths in candidates.items():
        resolved[key] = next((p for p in paths if p.is_dir()), paths[0])
    return resolved


def load_gt_depth(disparity_path, camera_path):
    raw = np.asarray(Image.open(disparity_path), dtype=np.float32)
    disparity = np.zeros_like(raw, dtype=np.float32)
    valid = raw > 0
    disparity[valid] = (raw[valid] - 1.0) / 256.0

    with open(camera_path, "r", encoding="utf-8") as f:
        camera = json.load(f)
    fx = float(camera["intrinsic"]["fx"])
    baseline = abs(float(camera["extrinsic"]["baseline"]))

    depth = np.zeros_like(disparity, dtype=np.float32)
    nz = disparity > 0
    depth[nz] = baseline * fx / disparity[nz]
    return depth


def load_mask(mask_root, split, city, stem, original_shape):
    candidates = [
        Path(mask_root) / split / city / f"{stem}_gtFine_labelIds.png",
        Path(mask_root) / city / f"{stem}_gtFine_labelIds.png",
        Path(mask_root) / split / city / f"{stem}.png",
        Path(mask_root) / city / f"{stem}.png",
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        return None

    mask = np.asarray(Image.open(path))
    if mask.ndim == 3:
        mask = mask[..., 0]
    mask = (mask > 0).astype(np.uint8)

    if mask.shape != original_shape:
        mask = np.asarray(
            Image.fromarray(mask).resize((original_shape[1], original_shape[0]), NEAREST),
            dtype=np.uint8,
        )
    return (mask > 0).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description="Unified Cityscapes depth-directory evaluation")
    parser.add_argument("--depth_dir", required=True)
    parser.add_argument("--cityscapes_root", required=True)
    parser.add_argument("--split", default="val", choices=["val"])
    parser.add_argument("--mask_root", required=True)
    parser.add_argument("--boundary_width", type=int, choices=[3], default=3)
    parser.add_argument("--agg_mode", choices=["frame"], default="frame")
    parser.add_argument("--txt_out", required=True)
    parser.add_argument("--strict_500", action="store_true")
    args = parser.parse_args()

    if args.boundary_width <= 0 or args.boundary_width % 2 == 0:
        raise ValueError("--boundary_width must be a positive odd integer")

    roots = resolve_roots(args.cityscapes_root)
    rgb_root = roots["left"] / args.split
    rgb_files = sorted(rgb_root.glob("*/*_leftImg8bit.png"))
    if args.strict_500 and args.split == "val" and len(rgb_files) != 500:
        raise RuntimeError(f"Expected 500 val images, found {len(rgb_files)}")
    print(f"[info] Found {len(rgb_files)} RGB files")

    depth_dir = Path(args.depth_dir)
    global_list, boundary_list, foreground_list = [], [], []
    missing_depth = missing_gt = missing_mask = failed = 0

    for index, rgb_path in enumerate(rgb_files):
        city = rgb_path.parent.name
        stem = rgb_path.name.replace("_leftImg8bit.png", "")
        depth_path = depth_dir / f"{stem}_depth.npy"
        gt_disp_path = roots["disp"] / args.split / city / f"{stem}_disparity.png"
        camera_path = roots["camera"] / args.split / city / f"{stem}_camera.json"

        if not depth_path.exists():
            missing_depth += 1
            continue
        if not gt_disp_path.exists() or not camera_path.exists():
            missing_gt += 1
            continue

        gt = load_gt_depth(gt_disp_path, camera_path)
        mask = load_mask(args.mask_root, args.split, city, stem, gt.shape)
        if mask is None:
            missing_mask += 1

        try:
            pred = np.load(depth_path)
            gm, bm, fm = evaluate_depth(pred, gt, mask, args.boundary_width)
        except Exception as exc:
            failed += 1
            print(f"[warning] failed {stem}: {exc}")
            continue

        global_list.append(gm)
        boundary_list.append(bm)
        foreground_list.append(fm)

    if args.strict_500 and args.split == "val" and (missing_depth or missing_gt or missing_mask or failed or sum(x is not None for x in global_list) != 500):
        raise RuntimeError("Incomplete Cityscapes validation evaluation; check predictions, masks and GT.")

    result = {
        "metadata": {
            "images_found": len(rgb_files),
            "evaluated_global_frames": sum(x is not None for x in global_list),
            "evaluated_boundary_frames": sum(x is not None for x in boundary_list),
            "evaluated_foreground_frames": sum(x is not None for x in foreground_list),
            "missing_depth": missing_depth,
            "missing_gt": missing_gt,
            "missing_mask": missing_mask,
            "failed": failed,
            "aggregation": args.agg_mode,
            "boundary_width": args.boundary_width,
        },
        "GLOBAL": aggregate_metrics(global_list, args.agg_mode),
        "BOUNDARY": aggregate_metrics(boundary_list, args.agg_mode),
        "FOREGROUND": aggregate_metrics(foreground_list, args.agg_mode),
    }

    print(json.dumps(result, indent=2, ensure_ascii=False))
    out_path = Path(args.txt_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
