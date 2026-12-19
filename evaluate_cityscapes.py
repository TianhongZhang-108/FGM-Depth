#!/usr/bin/env python3
"""
Direct FGM-Depth inference and zero-shot evaluation on Cityscapes.

Modes:
  1) Export disparity predictions.
  2) Export predictions and evaluate GLOBAL / BOUNDARY / FOREGROUND metrics.

Spatial evaluation protocol:
  - Use the 500-image Cityscapes validation split.
  - Convert official stereo disparity to metric depth with baseline * fx / disparity.
  - Keep the top 75% of each original frame.
  - Apply crop [256:, 192:1856].
  - Compute median scaling once on the full valid region.
  - Reuse the same scale for full-image, boundary, and foreground metrics.
  - Apply exactly the same cropping to GT, prediction, and foreground mask.

The mask-alignment fix in this version crops the full-resolution mask to the
top 75%; it never resizes the full 1024-pixel mask directly to the final
512-pixel evaluation height.
"""

import argparse
import glob
import json
import os
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torchvision.transforms as T
import yaml
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion

from utils.checkpoints import load_depth_model
from utils.cityscapes_paths import cityscapes_roots


TRAIN_MIN_DEPTH, TRAIN_MAX_DEPTH = 0.1, 100.0
EVAL_MIN_DEPTH, EVAL_MAX_DEPTH = 1e-3, 80.0

CITYSCAPES_TOP_RATIO = 0.75
CITYSCAPES_CROP_TOP = 256
CITYSCAPES_CROP_LEFT = 192
CITYSCAPES_CROP_RIGHT = 1856

try:
    _RESAMPLING = Image.Resampling
except AttributeError:  # Pillow < 9.1
    _RESAMPLING = Image


def disp_to_depth(disp: np.ndarray) -> np.ndarray:
    """Convert normalized model disparity to depth."""
    disp = np.asarray(disp, dtype=np.float32)
    return 1.0 / (
        1.0 / TRAIN_MAX_DEPTH
        + (1.0 / TRAIN_MIN_DEPTH - 1.0 / TRAIN_MAX_DEPTH) * disp
    )


def load_cityscapes_depth(disparity_path: str, camera_path: str) -> np.ndarray:
    """Convert official Cityscapes disparity and camera metadata to metric depth."""
    disp_raw = np.asarray(Image.open(disparity_path), dtype=np.float32)
    disp = np.zeros_like(disp_raw, dtype=np.float32)

    encoded_valid = disp_raw > 0
    disp[encoded_valid] = (disp_raw[encoded_valid] - 1.0) / 256.0

    with open(camera_path, "r", encoding="utf-8") as file:
        camera = json.load(file)

    focal_x = float(camera["intrinsic"]["fx"])
    baseline = abs(float(camera["extrinsic"]["baseline"]))

    depth = np.zeros_like(disp, dtype=np.float32)
    valid_disp = disp > 0
    depth[valid_disp] = baseline * focal_x / disp[valid_disp]
    return depth


def resize_float_to(array: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """Resize a floating-point map to (H, W) with bilinear interpolation."""
    array = np.asarray(array, dtype=np.float32)
    if array.shape == shape:
        return array

    return np.asarray(
        Image.fromarray(array).resize(
            (shape[1], shape[0]),
            _RESAMPLING.BILINEAR,
        ),
        dtype=np.float32,
    )


def resize_mask_to(array: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """Resize a binary mask to (H, W) with nearest-neighbor interpolation."""
    array = np.asarray(array, dtype=np.uint8)
    if array.shape == shape:
        return (array > 0).astype(np.uint8)

    resized = np.asarray(
        Image.fromarray(array).resize(
            (shape[1], shape[0]),
            _RESAMPLING.NEAREST,
        ),
        dtype=np.uint8,
    )
    return (resized > 0).astype(np.uint8)


def load_mask(
    mask_root: Optional[str],
    rel_path: str,
    original_shape: Tuple[int, int],
    split: str,
    mask_ext: str = ".png",
) -> Optional[np.ndarray]:
    """
    Load the full-resolution Cityscapes foreground mask.

    Supported layouts:
      <mask_root>/<split>/<city>/<stem>_gtFine_labelIds.png
      <mask_root>/<split>/<city>/<stem>.png
      <mask_root>/<city>/<stem>_gtFine_labelIds.png
      <mask_root>/<city>/<stem>.png
    """
    if mask_root is None:
        return None

    relative_path = Path(rel_path)
    stem = relative_path.name.replace("_leftImg8bit.png", "")
    city = (
        relative_path.parts[-2]
        if len(relative_path.parts) >= 2
        else relative_path.parent.name
    )

    candidates = [
        Path(mask_root) / split / city / f"{stem}_gtFine_labelIds.png",
        Path(mask_root) / split / city / f"{stem}{mask_ext}",
        Path(mask_root) / city / f"{stem}_gtFine_labelIds.png",
        Path(mask_root) / city / f"{stem}{mask_ext}",
    ]
    mask_path = next((path for path in candidates if path.is_file()), None)
    if mask_path is None:
        return None

    mask = np.asarray(Image.open(mask_path))
    if mask.ndim == 3:
        mask = mask[..., 0]
    mask = (mask > 0).astype(np.uint8)

    if mask.shape != original_shape:
        mask = resize_mask_to(mask, original_shape)
    return mask


def align_cityscapes_evaluation(
    gt_depth: np.ndarray,
    pred_depth: np.ndarray,
    foreground_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Apply identical spatial cropping to GT, prediction, and foreground mask.

    Standard Cityscapes:
      1024x2048
        -> top 75%: 768x2048
        -> [256:768, 192:1856]
        -> 512x1664
    """
    gt_depth = np.asarray(gt_depth, dtype=np.float32)
    pred_depth = np.asarray(pred_depth, dtype=np.float32).squeeze()

    if gt_depth.ndim != 2:
        raise ValueError(f"GT depth must be 2-D, got shape {gt_depth.shape}")
    if pred_depth.ndim != 2:
        raise ValueError(f"Predicted depth must be 2-D, got shape {pred_depth.shape}")

    original_shape = gt_depth.shape
    original_h, original_w = original_shape
    crop_h = int(round(original_h * CITYSCAPES_TOP_RATIO))

    if crop_h <= CITYSCAPES_CROP_TOP:
        raise ValueError(
            f"Invalid Cityscapes height {original_h}: top-75% height "
            f"{crop_h} is not larger than crop top {CITYSCAPES_CROP_TOP}."
        )
    if original_w < CITYSCAPES_CROP_RIGHT:
        raise ValueError(
            f"Invalid Cityscapes width {original_w}: expected at least "
            f"{CITYSCAPES_CROP_RIGHT} columns."
        )

    if foreground_mask is not None:
        foreground_mask = np.asarray(foreground_mask, dtype=np.uint8)
        if foreground_mask.ndim == 3:
            foreground_mask = foreground_mask[..., 0]
        if foreground_mask.shape != original_shape:
            foreground_mask = resize_mask_to(foreground_mask, original_shape)

    gt_top = gt_depth[:crop_h, :]
    pred_top = resize_float_to(pred_depth, gt_top.shape)
    mask_top = (
        foreground_mask[:crop_h, :]
        if foreground_mask is not None
        else None
    )

    row_slice = slice(CITYSCAPES_CROP_TOP, crop_h)
    col_slice = slice(CITYSCAPES_CROP_LEFT, CITYSCAPES_CROP_RIGHT)

    gt_eval = gt_top[row_slice, col_slice]
    pred_eval = pred_top[row_slice, col_slice]
    mask_eval = (
        mask_top[row_slice, col_slice]
        if mask_top is not None
        else None
    )

    if gt_eval.shape != pred_eval.shape:
        raise ValueError(
            f"GT shape {gt_eval.shape} does not match prediction shape "
            f"{pred_eval.shape} after evaluation cropping."
        )
    if mask_eval is not None and mask_eval.shape != gt_eval.shape:
        raise ValueError(
            f"Mask shape {mask_eval.shape} does not match evaluation shape "
            f"{gt_eval.shape}."
        )

    return gt_eval, pred_eval, mask_eval


def boundary_mask(foreground: Optional[np.ndarray], width: int = 3) -> Optional[np.ndarray]:
    """Return dilation(foreground) - erosion(foreground)."""
    if foreground is None or foreground.sum() == 0:
        return None
    if width < 1:
        raise ValueError(f"boundary_width must be >= 1, got {width}")

    structure = np.ones((width, width), dtype=bool)
    dilated = binary_dilation(foreground > 0, structure=structure)
    eroded = binary_erosion(foreground > 0, structure=structure)
    return np.logical_and(dilated, np.logical_not(eroded))


def evaluate_depth(
    pred_depth: np.ndarray,
    gt_depth: np.ndarray,
    foreground_mask: Optional[np.ndarray],
    boundary_width: int = 3,
) -> Tuple[Optional[dict], Optional[dict], Optional[dict]]:
    """Compute per-frame full-image, boundary, and foreground metrics."""
    gt_eval, pred_eval, mask_eval = align_cityscapes_evaluation(
        gt_depth=gt_depth,
        pred_depth=pred_depth,
        foreground_mask=foreground_mask,
    )

    valid = (
        np.isfinite(gt_eval)
        & np.isfinite(pred_eval)
        & (gt_eval > EVAL_MIN_DEPTH)
        & (gt_eval < EVAL_MAX_DEPTH)
        & (pred_eval > 0)
    )
    if valid.sum() == 0:
        return None, None, None

    pred_median = float(np.median(pred_eval[valid]))
    gt_median = float(np.median(gt_eval[valid]))
    if (
        pred_median <= 0
        or not np.isfinite(pred_median)
        or not np.isfinite(gt_median)
    ):
        return None, None, None

    scale = gt_median / pred_median
    pred_scaled = np.clip(
        pred_eval * scale,
        EVAL_MIN_DEPTH,
        EVAL_MAX_DEPTH,
    )

    def metrics_on_region(region: Optional[np.ndarray]) -> Optional[dict]:
        if region is None:
            return None

        region = np.asarray(region, dtype=bool) & valid
        if region.sum() == 0:
            return None

        prediction = pred_scaled[region]
        target = gt_eval[region]
        ratio = np.maximum(target / prediction, prediction / target)

        return {
            "abs_rel": float(np.mean(np.abs(target - prediction) / target)),
            "sq_rel": float(np.mean(((target - prediction) ** 2) / target)),
            "rmse": float(np.sqrt(np.mean((target - prediction) ** 2))),
            "rmse_log": float(
                np.sqrt(np.mean((np.log(target) - np.log(prediction)) ** 2))
            ),
            "d1": float(np.mean(ratio < 1.25)),
            "d2": float(np.mean(ratio < 1.25 ** 2)),
            "d3": float(np.mean(ratio < 1.25 ** 3)),
            "count": int(region.sum()),
        }

    global_metrics = metrics_on_region(valid)
    boundary_metrics = None
    foreground_metrics = None

    if mask_eval is not None and mask_eval.sum() > 0:
        foreground_metrics = metrics_on_region(mask_eval > 0)
        boundary = boundary_mask(mask_eval, boundary_width)
        boundary_metrics = metrics_on_region(boundary)

    return global_metrics, boundary_metrics, foreground_metrics


def aggregate_metrics(metrics_list: Sequence[Optional[dict]], mode: str = "frame") -> dict:
    """Paper protocol: average metric dictionaries over valid frames."""
    if mode != "frame":
        raise ValueError("The paper uses frame-wise aggregation.")
    valid_metrics = [metrics for metrics in metrics_list if metrics is not None]
    if not valid_metrics:
        return {}
    keys = ["abs_rel", "sq_rel", "rmse", "rmse_log", "d1", "d2", "d3"]
    return {key: float(np.mean([metrics[key] for metrics in valid_metrics])) for key in keys}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run FGM-Depth inference and zero-shot Cityscapes evaluation."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--cityscapes_root", required=True)
    parser.add_argument("--split", default="val", choices=["val"])
    parser.add_argument("--use_ema", action="store_true")
    parser.add_argument(
        "--export_disp_dir",
        default=None,
        help="If set, export disparity predictions to this directory.",
    )
    parser.add_argument(
        "--eval_three_metrics",
        action="store_true",
        help="Evaluate GLOBAL, BOUNDARY, and FOREGROUND metrics.",
    )
    parser.add_argument("--mask_root", default=None)
    parser.add_argument("--mask_ext", default=".png")
    parser.add_argument("--boundary_width", type=int, choices=[3], default=3)
    parser.add_argument(
        "--agg_mode",
        choices=["frame"],
        default="frame",
    )
    parser.add_argument("--txt_out", default=None)
    parser.add_argument("--verbose_missing", action="store_true")
    parser.add_argument("--strict_500", action="store_true", help="Require all 500 validation images, GT and requested masks.")
    args = parser.parse_args()

    if args.boundary_width < 1 or args.boundary_width % 2 == 0:
        parser.error("--boundary_width must be a positive odd integer")
    if args.eval_three_metrics and args.mask_root is None:
        parser.error("--mask_root is required with --eval_three_metrics")

    with open(args.config, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_size = tuple(config.get("img_size", [192, 640]))

    model = load_depth_model(config, args.checkpoint, device, args.use_ema)
    print(f"[load] selected {'EMA' if args.use_ema else 'default/raw'} weights")
    print(f"[info] aggregation: {args.agg_mode}")
    print(f"[info] boundary_width: {args.boundary_width}")
    print(
        "[info] model config: "
        f"mask_bias={config.get('mask_bias', 0.5)}, "
        f"mask_suppress_cross={config.get('mask_suppress_cross', False)}"
    )

    normalize = T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )

    roots = cityscapes_roots(args.cityscapes_root)
    rgb_root = roots["leftImg8bit"] / args.split
    gt_disp_root = roots["disparity"] / args.split
    camera_root = roots["camera"] / args.split

    rgb_files = sorted(
        glob.glob(os.path.join(str(rgb_root), "*", "*_leftImg8bit.png"))
    )
    print(f"[info] Found {len(rgb_files)} RGB files in {args.split} split")
    if args.split == "val" and len(rgb_files) != 500:
        if args.strict_500:
            raise RuntimeError(f"Expected 500 val images, found {len(rgb_files)}")
        print(
            f"[warning] Standard Cityscapes val contains 500 images, "
            f"but {len(rgb_files)} were found."
        )

    export_dir = Path(args.export_disp_dir) if args.export_disp_dir else None
    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)

    global_list: List[Optional[dict]] = []
    boundary_list: List[Optional[dict]] = []
    foreground_list: List[Optional[dict]] = []

    processed = 0
    missing_gt = 0
    missing_mask = 0
    failed_metric = 0

    with torch.no_grad():
        for index, rgb_path_string in enumerate(rgb_files):
            rgb_path = Path(rgb_path_string)
            city = rgb_path.parent.name
            stem = rgb_path.name.replace("_leftImg8bit.png", "")
            gt_disp_path = gt_disp_root / city / f"{stem}_disparity.png"
            camera_path = camera_root / city / f"{stem}_camera.json"

            if not (gt_disp_path.is_file() and camera_path.is_file()):
                missing_gt += 1
                if args.verbose_missing:
                    print(f"[missing_gt] index={index} rgb={rgb_path}")
                continue

            image = Image.open(rgb_path).convert("RGB")
            original_width, original_height = image.size
            crop_height = int(round(original_height * CITYSCAPES_TOP_RATIO))
            image_top = image.crop((0, 0, original_width, crop_height))
            image_resized = image_top.resize(
                (image_size[1], image_size[0]),
                _RESAMPLING.BILINEAR,
            )
            tensor = normalize(T.ToTensor()(image_resized)).unsqueeze(0).to(device)

            output = model(
                tensor,
                mask=None,
                use_mask_attn=True,
            )
            disparity_tensor = output[("disp", 0)]

            disparity = disparity_tensor.squeeze().cpu().numpy()
            if export_dir is not None:
                np.save(export_dir / f"{index:04d}_disp.npy", disparity)

            processed += 1
            if not args.eval_three_metrics:
                continue

            try:
                gt_depth = load_cityscapes_depth(
                    str(gt_disp_path),
                    str(camera_path),
                )
                rgb_rel_path = str(rgb_path.relative_to(rgb_root))
                foreground_mask = load_mask(
                    mask_root=args.mask_root,
                    rel_path=rgb_rel_path,
                    original_shape=gt_depth.shape,
                    split=args.split,
                    mask_ext=args.mask_ext,
                )
                if foreground_mask is None:
                    missing_mask += 1
                    if args.verbose_missing:
                        print(f"[missing_mask] index={index} rgb={rgb_rel_path}")

                pred_depth = disp_to_depth(disparity)
                global_metrics, boundary_metrics, foreground_metrics = evaluate_depth(
                    pred_depth=pred_depth,
                    gt_depth=gt_depth,
                    foreground_mask=foreground_mask,
                    boundary_width=args.boundary_width,
                )
            except Exception as error:
                failed_metric += 1
                if args.verbose_missing:
                    print(
                        f"[failed_metric] index={index}: "
                        f"{type(error).__name__}: {error}"
                    )
                continue

            if global_metrics is None:
                failed_metric += 1
                continue

            global_list.append(global_metrics)
            boundary_list.append(boundary_metrics)
            foreground_list.append(foreground_metrics)

    if export_dir is not None:
        print(f"[info] exported disparity predictions to: {export_dir}")

    print(
        f"[info] processed={processed}, "
        f"missing_gt={missing_gt}, "
        f"missing_mask={missing_mask}, "
        f"failed_metric={failed_metric}"
    )

    if args.strict_500 and args.split == "val":
        if missing_gt or processed != 500 or (args.eval_three_metrics and (failed_metric or missing_mask or sum(item is not None for item in global_list) != 500)):
            raise RuntimeError("Incomplete Cityscapes validation evaluation.")

    if args.eval_three_metrics:
        valid_boundary_frames = sum(item is not None for item in boundary_list)
        valid_foreground_frames = sum(item is not None for item in foreground_list)
        print(
            f"[info] valid_boundary_frames={valid_boundary_frames}, "
            f"valid_foreground_frames={valid_foreground_frames}"
        )

        output = {
            "GLOBAL": aggregate_metrics(global_list, args.agg_mode),
            "BOUNDARY": aggregate_metrics(boundary_list, args.agg_mode),
            "FOREGROUND": aggregate_metrics(foreground_list, args.agg_mode),
        }
        print(json.dumps(output, indent=2, ensure_ascii=False))

        if args.txt_out:
            output_path = Path(args.txt_out)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(output, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(f"[info] Saved results to: {output_path}")


if __name__ == "__main__":
    main()
