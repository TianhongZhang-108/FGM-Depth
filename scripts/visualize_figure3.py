#!/usr/bin/env python3
"""Render Figure 3-style KITTI comparisons from explicitly selected split indices."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('data_root', 'split_file', 'monodepth2_dir', 'litemono_dir', 'ours_dir', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--indices', type=int, nargs='+', required=True)
    args = p.parse_args()
    rows = args.split_file.read_text().splitlines()
    rows = [r for r in rows if r.strip()]
    fig, axes = plt.subplots(len(args.indices), 4, squeeze=False, figsize=(14, 2.5*len(args.indices)))
    for i, idx in enumerate(args.indices):
        if not 0 <= idx < len(rows):
            raise ValueError(f'Invalid split index: {idx}')
        folder, frame, side = rows[idx].split()[:3]
        camera = {'l':'image_02', 'r':'image_03'}[side]
        path = args.data_root / folder / camera / 'data' / f'{int(frame):010d}.png'
        with Image.open(path) as im:
            image = im.convert('RGB')
        axes[i,0].imshow(image)
        for j, directory in enumerate((args.monodepth2_dir,args.litemono_dir,args.ours_dir),1):
            arr = np.load(directory / f'{idx:04d}_disp.npy').squeeze().astype(np.float32)
            if j == 3:
                arr = 0.01 + 9.99*arr  # sigmoid disparity -> scaled inverse depth
            arr = np.asarray(Image.fromarray(arr).resize(image.size, Image.Resampling.BILINEAR))
            valid = np.isfinite(arr) & (arr > 0)
            if not valid.any():
                raise ValueError(f'No valid disparity pixels: {directory}, {idx}')
            lo, hi = np.percentile(arr[valid], [2,98])
            axes[i,j].imshow(arr, cmap='magma', vmin=lo, vmax=max(hi,lo+1e-6))
        for ax in axes[i]:
            ax.axis('off')
    for ax, name in zip(axes[0], ('Input','Monodepth2','Lite-Mono','FGM-Depth')):
        ax.set_title(name)
    fig.subplots_adjust(wspace=0.02,hspace=0.03)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output, dpi=200,bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
