#!/usr/bin/env python3
"""Unified depth evaluation: Global / Boundary / Foreground metrics.

Computes three complementary metric sets in one pass:
  - GLOBAL:     standard depth metrics over the full valid region
  - BOUNDARY:   metrics restricted to the boundary band around foreground objects
  - FOREGROUND: metrics restricted to foreground (instance mask > 0) pixels

Input protocol (KITTI Eigen):
- disp_dir(s) contain per-frame disparity numpy files
- gt_depths is a KITTI Eigen gt_depths.npz file
- split_file is the Eigen test split file
- mask_root contains instance masks (Mask R-CNN output) in the KITTI folder layout
- boundary_width controls the fg-mask boundary band width

Accepts native sigmoid disparity (FGM-Depth) or scaled inverse depth (external baselines).
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

EVAL_MIN, EVAL_MAX = 1e-3, 80.0
TRAIN_MIN_DEPTH, TRAIN_MAX_DEPTH = 0.1, 100.0


def eigen_crop_mask(shape):
    h, w = shape
    m = np.zeros(shape, dtype=bool)
    r0 = int(h * 153 / 375)
    r1 = int(h * 371 / 375)
    c0 = int(w * 44 / 1242)
    c1 = int(w * 1197 / 1242)
    m[r0:r1, c0:c1] = True
    return m


def disp_to_depth(disp):
    return 1.0 / (
        1.0 / TRAIN_MAX_DEPTH
        + (1.0 / TRAIN_MIN_DEPTH - 1.0 / TRAIN_MAX_DEPTH) * disp
    )


def resize_to(arr, shape):
    h, w = shape
    if arr.shape == shape:
        return arr
    return np.array(
        Image.fromarray(arr.astype(np.float32)).resize((w, h), Image.BILINEAR)
    )


def load_mask(mask_root, row, target_shape):
    parts = row.strip().split()
    folder, frame_id, side = parts[:3]
    cam = 'image_02' if side == 'l' else 'image_03'
    name = f'{int(frame_id):010d}.png'
    path = os.path.join(mask_root, folder, cam, 'data', name)
    if not os.path.exists(path):
        return None
    m = np.array(Image.open(path))
    if m.ndim == 3:
        m = m[..., 0]
    m = (m > 0).astype(np.uint8)
    if m.shape != target_shape:
        m = np.array(
            Image.fromarray(m).resize((target_shape[1], target_shape[0]), Image.NEAREST)
        )
    return m


def boundary_mask(fg, width=3):
    """Boundary band = dilate(fg) - erode(fg)."""
    if fg is None or fg.sum() == 0:
        return np.zeros_like(fg, dtype=bool) if fg is not None else None
    from scipy.ndimage import binary_dilation, binary_erosion

    k = np.ones((width, width), bool)
    d = binary_dilation(fg, structure=k).astype(np.uint8)
    e = binary_erosion(fg, structure=k).astype(np.uint8)
    return (d - e).astype(bool)


def compute_metrics(disp, gt, mask_fg, boundary_w, scaled=False):
    """Compute global, boundary, and foreground depth metrics for one frame.

    Returns (global_m, boundary_m, foreground_m) — each is a dict or None.
    """
    depth = (1.0 / np.maximum(disp, 1e-8) if scaled else disp_to_depth(disp)).squeeze()
    depth = resize_to(depth, gt.shape)

    valid = (gt > EVAL_MIN) & (gt < EVAL_MAX) & eigen_crop_mask(gt.shape)
    if valid.sum() == 0:
        return None, None, None

    # Median scaling (computed once on full valid region, reused for all subsets)
    scale = np.median(gt[valid]) / np.median(depth[valid])
    depth_scaled = np.clip(depth * scale, EVAL_MIN, EVAL_MAX)

    def _metrics_on_mask(region_mask):
        """Helper: compute 7 standard metrics on a boolean mask."""
        if region_mask is None or region_mask.sum() == 0:
            return None
        pred_r = depth_scaled[region_mask]
        target_r = gt[region_mask]
        thresh_r = np.maximum(target_r / pred_r, pred_r / target_r)
        return dict(
            abs_rel=float((np.abs(target_r - pred_r) / target_r).mean()),
            sq_rel=float((((target_r - pred_r) ** 2) / target_r).mean()),
            rmse=float(np.sqrt(((target_r - pred_r) ** 2).mean())),
            rmse_log=float(np.sqrt(((np.log(target_r) - np.log(pred_r)) ** 2).mean())),
            delta1=float((thresh_r < 1.25).mean()),
            delta2=float((thresh_r < 1.25**2).mean()),
            delta3=float((thresh_r < 1.25**3).mean()),
            count=int(region_mask.sum()),
        )

    # 1) Global
    global_m = _metrics_on_mask(valid)

    # 2) Boundary
    boundary_m = None
    if mask_fg is not None and mask_fg.sum() > 0:
        bmask = boundary_mask(mask_fg, boundary_w)
        if bmask is not None:
            boundary_m = _metrics_on_mask(valid & bmask)

    # 3) Foreground
    foreground_m = None
    if mask_fg is not None and mask_fg.sum() > 0:
        fg_valid = valid & (mask_fg > 0)
        foreground_m = _metrics_on_mask(fg_valid)

    return global_m, boundary_m, foreground_m


def aggregate_metrics(metrics_list, mode='frame'):
    """Paper protocol: compute a metric per frame, then average valid frames."""
    if mode != 'frame':
        raise ValueError("The paper uses frame-wise aggregation.")
    keys = ['abs_rel', 'sq_rel', 'rmse', 'rmse_log', 'delta1', 'delta2', 'delta3']
    valid = [m for m in metrics_list if m is not None]
    return {k: float(np.mean([m[k] for m in valid])) for k in keys} if valid else {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ours_disp_dir', required=True)
    parser.add_argument('--baseline_disp_dir', default=None,
                        help='optional baseline disp dir for comparison')
    parser.add_argument('--gt_depths', required=True)
    parser.add_argument('--split_file', required=True)
    parser.add_argument('--mask_root', required=True)
    parser.add_argument('--boundary_width', type=int, choices=[3], default=3)
    parser.add_argument('--agg_mode', choices=['frame'], default='frame',
                        help='Per-frame mean (paper protocol)')
    parser.add_argument('--txt_out', default=None,
                        help='optional text output path for aggregated results')
    parser.add_argument('--ours_scaled', action='store_true', help='Input is scaled inverse depth, not sigmoid disparity.')
    parser.add_argument('--baseline_scaled', action='store_true', help='Baseline input is scaled inverse depth.')
    args = parser.parse_args()
    if args.boundary_width < 1 or args.boundary_width % 2 == 0:
        parser.error("--boundary_width must be a positive odd integer")

    with open(args.split_file) as f:
        split_rows = [l for l in f if l.strip()]

    gt_depths = np.load(args.gt_depths, allow_pickle=True)['gt_depths']
    assert len(gt_depths) == len(split_rows)

    ours_dir = Path(args.ours_disp_dir)
    base_dir = Path(args.baseline_disp_dir) if args.baseline_disp_dir else None

    ours_global, ours_boundary, ours_foreground = [], [], []
    base_global, base_boundary, base_foreground = [], [], []

    print(f'[info] Evaluating {len(split_rows)} frames with boundary_width={args.boundary_width}...')

    for idx, (gt, row) in enumerate(zip(gt_depths, split_rows)):
        mask_fg = load_mask(args.mask_root, row, gt.shape)

        f_ours = ours_dir / f'{idx:04d}_disp.npy'
        if not f_ours.is_file() or mask_fg is None:
            raise FileNotFoundError(f"Missing prediction or mask for split row {idx}: {row.strip()}")
        if f_ours is not None:
            gm, bm, fm = compute_metrics(np.load(f_ours), gt, mask_fg, args.boundary_width, args.ours_scaled)
            ours_global.append(gm)
            ours_boundary.append(bm)
            ours_foreground.append(fm)

        if base_dir is not None:
            f_base = base_dir / f'{idx:04d}_disp.npy'
            if not f_base.is_file():
                raise FileNotFoundError(f_base)
            if f_base is not None:
                gm, bm, fm = compute_metrics(np.load(f_base), gt, mask_fg, args.boundary_width, args.baseline_scaled)
                base_global.append(gm)
                base_boundary.append(bm)
                base_foreground.append(fm)

    ours_g_avg = aggregate_metrics(ours_global, mode=args.agg_mode)
    ours_b_avg = aggregate_metrics(ours_boundary, mode=args.agg_mode)
    ours_f_avg = aggregate_metrics(ours_foreground, mode=args.agg_mode)
    base_g_avg = aggregate_metrics(base_global, mode=args.agg_mode)
    base_b_avg = aggregate_metrics(base_boundary, mode=args.agg_mode)
    base_f_avg = aggregate_metrics(base_foreground, mode=args.agg_mode)

    out = {'Ours': {'GLOBAL': ours_g_avg, 'BOUNDARY': ours_b_avg, 'FOREGROUND': ours_f_avg}}
    if base_dir is not None:
        out['Baseline'] = {'GLOBAL': base_g_avg, 'BOUNDARY': base_b_avg, 'FOREGROUND': base_f_avg}

    print('\n' + '=' * 60)
    print('          EVALUATION RESULTS (Global / Boundary / Foreground)')
    print('=' * 60)
    print(json.dumps(out, indent=2))
    print('=' * 60)

    if args.txt_out:
        lines = []
        lines.append(f'agg_mode: {args.agg_mode}')
        lines.append(f'boundary_width: {args.boundary_width}')
        lines.append('')
        lines.append('=== Ours ===')
        lines.append('GLOBAL:     ' + json.dumps(ours_g_avg, ensure_ascii=False))
        lines.append('BOUNDARY:   ' + json.dumps(ours_b_avg, ensure_ascii=False))
        lines.append('FOREGROUND: ' + json.dumps(ours_f_avg, ensure_ascii=False))
        if base_dir is not None:
            lines.append('')
            lines.append('=== Baseline ===')
            lines.append('GLOBAL:     ' + json.dumps(base_g_avg, ensure_ascii=False))
            lines.append('BOUNDARY:   ' + json.dumps(base_b_avg, ensure_ascii=False))
            lines.append('FOREGROUND: ' + json.dumps(base_f_avg, ensure_ascii=False))
        with open(args.txt_out, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
        print(f'[info] Saved text summary to {args.txt_out}')


if __name__ == '__main__':
    main()
