#!/usr/bin/env python3
"""
KITTI Eigen-split evaluation.
Metrics: AbsRel, SqRel, RMSE, RMSElog, delta<1.25/1.25^2/1.25^3

See README.md for the paper evaluation protocol.
"""

import argparse, os
from pathlib import Path
import yaml
import numpy as np
import torch
from PIL import Image
import torchvision.transforms as T

from utils.checkpoints import load_depth_model

# Disparity-to-depth conversion range — MUST match training-time range used in
# losses/photometric.py and models/depth_net.py. Mismatch produces a ~100x
# nonlinear distortion of the depth map that median scaling cannot correct
# (median scaling is a uniform multiplicative correction; the bias here is
# in the inverse-disparity nonlinearity itself).
TRAIN_MIN_DEPTH, TRAIN_MAX_DEPTH = 0.1, 100.0

# KITTI Eigen evaluation standard: GT valid range and output clip range.
EVAL_MIN_DEPTH, EVAL_MAX_DEPTH = 1e-3, 80.0


def compute_errors(gt, pred):
    thresh = np.maximum(gt / pred, pred / gt)
    return dict(
        abs_rel = (np.abs(gt - pred) / gt).mean(),
        sq_rel  = (((gt - pred) ** 2) / gt).mean(),
        rmse    = np.sqrt(((gt - pred) ** 2).mean()),
        rmse_log= np.sqrt(((np.log(gt) - np.log(pred)) ** 2).mean()),
        d1      = (thresh < 1.25   ).mean(),
        d2      = (thresh < 1.25**2).mean(),
        d3      = (thresh < 1.25**3).mean(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',     required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--gt_path',    required=True,
                        help='numpy file of GT depths [N,H,W]')
    parser.add_argument('--list_file',  required=True,
                        help='Eigen split rows: <folder> <frame_id> <side>')
    parser.add_argument('--data_root',  required=True)
    parser.add_argument('--use_ema', action='store_true',
                        help='Select EMA weights from a training checkpoint.')
    parser.add_argument('--export_dir', type=Path, default=None,
                        help='Save native-resolution sigmoid disparity arrays in split order.')
    args = parser.parse_args()
    if args.export_dir is not None:
        args.export_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    img_size = tuple(cfg.get('img_size', [192, 640]))

    model = load_depth_model(cfg, args.checkpoint, device, args.use_ema)
    print(f"[load] selected {'EMA' if args.use_ema else 'default/raw'} weights")

    normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    with open(args.list_file) as f:
        paths = [l.strip() for l in f if l.strip()]
        
    gt_depths = np.load(args.gt_path, allow_pickle=True)["gt_depths"]
    assert len(paths) == len(gt_depths), \
        f"List ({len(paths)}) vs GT ({len(gt_depths)}) length mismatch"

    all_errors = []
    with torch.no_grad():
        for idx, (path, gt) in enumerate(zip(paths, gt_depths)):
        
            folder, frame_id, side = path.split()
        
            side_map = {
                "l": "image_02",
                "r": "image_03"
            }
        
            img_path = os.path.join(
                args.data_root,
                folder,
                side_map[side],
                "data",
                f"{int(frame_id):010d}.png"
            )
        
            img = Image.open(img_path).convert('RGB')
            img = img.resize((img_size[1], img_size[0]), Image.BILINEAR)
            x   = normalize(T.ToTensor()(img)).unsqueeze(0).to(device)

            out  = model(x, mask=None, use_mask_attn=True)
            disp = out[('disp', 0)]

            if args.export_dir is not None:
                np.save(args.export_dir / f'{idx:04d}_disp.npy', disp.squeeze().cpu().numpy().astype(np.float32))

            # disp→depth uses TRAIN_* range (consistency with training).
            depth = 1.0 / (1.0/TRAIN_MAX_DEPTH + (1.0/TRAIN_MIN_DEPTH - 1.0/TRAIN_MAX_DEPTH) * disp)
            depth = depth.squeeze().cpu().numpy()

            gt_h, gt_w = gt.shape
            if depth.shape != (gt_h, gt_w):
                depth = np.array(
                    Image.fromarray(depth).resize((gt_w, gt_h), Image.BILINEAR))

            # Garg/Eigen crop
            crop_mask = np.zeros((gt_h, gt_w), dtype=bool)
            r0 = int(gt_h * 153 / 375); r1 = int(gt_h * 371 / 375)
            c0 = int(gt_w *  44 / 1242); c1 = int(gt_w * 1197 / 1242)
            crop_mask[r0:r1, c0:c1] = True

            # GT valid mask + output clip use EVAL_* range (KITTI Eigen standard).
            valid = (gt > EVAL_MIN_DEPTH) & (gt < EVAL_MAX_DEPTH) & crop_mask
            if valid.sum() == 0:
                continue

            pred   = depth[valid]
            target = gt[valid]
            # median scaling (standard for self-supervised methods)
            pred  *= np.median(target) / np.median(pred)
            pred   = np.clip(pred, EVAL_MIN_DEPTH, EVAL_MAX_DEPTH)
            all_errors.append(compute_errors(target, pred))

    keys = ['abs_rel', 'sq_rel', 'rmse', 'rmse_log', 'd1', 'd2', 'd3']
    if not all_errors:
        raise RuntimeError('No valid KITTI frames were evaluated; check the split, GT file, and data root.')
    means = {k: np.mean([e[k] for e in all_errors]) for k in keys}

    tag_w = "EMA" if args.use_ema else "raw"
    print(f"\nEvaluated {len(all_errors)} frames  [{tag_w} | no post-processing]")
    print("  ".join(f"{k:>10}" for k in keys))
    print("  ".join(f"{means[k]:10.4f}" for k in keys))


if __name__ == '__main__':
    main()
