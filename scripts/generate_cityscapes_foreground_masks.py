#!/usr/bin/env python3
"""Generate Cityscapes foreground masks from gtFine labelIds.

The output layout is intentionally compatible with the evaluation scripts
in this project:

  <output_root>/val/<city>/<stem>_gtFine_labelIds.png

Foreground classes follow the common Cityscapes instance-ish set used for
boundary/foreground metrics:
  person, rider, car, truck, bus, train, motorcycle, bicycle
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.cityscapes_paths import cityscapes_roots


DEFAULT_FOREGROUND_IDS = [24, 25, 26, 27, 28, 31, 32, 33]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--split', default='val', choices=['val', 'test'])
    ap.add_argument('--output_root', required=True)
    ap.add_argument('--foreground_ids', nargs='+', type=int, default=DEFAULT_FOREGROUND_IDS)
    ap.add_argument('--binary_value', type=int, default=255,
                    help='foreground pixels are written as this value')
    args = ap.parse_args()

    root = Path(args.root)
    out_root = Path(args.output_root)
    roots = cityscapes_roots(root)
    left_root = roots['leftImg8bit'] / args.split
    gt_root = roots['gtFine'] / args.split
    fg_ids = np.asarray(args.foreground_ids, dtype=np.int32)

    n_written = 0
    n_missing = 0
    fg_fracs = []

    for rgb_path in sorted(left_root.glob('*/*_leftImg8bit.png')):
        city = rgb_path.parent.name
        stem = rgb_path.name.replace('_leftImg8bit.png', '')
        gt_path = gt_root / city / f'{stem}_gtFine_labelIds.png'
        if not gt_path.is_file():
            n_missing += 1
            continue

        label = np.asarray(Image.open(gt_path), dtype=np.int32)
        mask = np.isin(label, fg_ids).astype(np.uint8) * int(args.binary_value)
        out_path = out_root / args.split / city / f'{stem}_gtFine_labelIds.png'
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask, mode='L').save(out_path)
        n_written += 1
        fg_fracs.append(float((mask > 0).mean()))

    print(f'[saved] masks under: {out_root}')
    print(f'[info] split: {args.split}')
    print(f'[info] foreground labelIds: {args.foreground_ids}')
    print(f'[info] written: {n_written}')
    print(f'[info] missing gtFine: {n_missing}')
    if fg_fracs:
        print(f'[info] mean foreground fraction: {np.mean(fg_fracs):.4f}')
        print(f'[info] min/max foreground fraction: {np.min(fg_fracs):.4f} / {np.max(fg_fracs):.4f}')


if __name__ == '__main__':
    main()
