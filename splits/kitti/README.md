# KITTI split files

The supplied source archive did not contain the KITTI training triplet list or Eigen evaluation files. Add them locally; do not commit dataset-specific files unless their redistribution terms permit it.

## Training triplet list

The path configured by `configs/kitti/fgm_depth_192x640.yaml` is `splits/kitti/train_triplets.txt`.
Each non-empty line must contain exactly three paths relative to `data/kitti/raw`:

```text
<target-frame-relative-path> <previous-frame-relative-path> <next-frame-relative-path>
```

The first path is the target frame. The pseudo-mask generator creates a mask for each unique target frame and mirrors its relative directory structure under `data/kitti/foreground_masks`.

## Eigen evaluation files

Place the Eigen test split and depth ground-truth archive under `data/kitti/eigen/`, for example:

- `data/kitti/eigen/test_files.txt` (rows: `<folder> <frame_id> <side>`)
- `data/kitti/eigen/gt_depths.npz` (contains the `gt_depths` array)
