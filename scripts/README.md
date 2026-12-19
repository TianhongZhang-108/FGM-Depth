# Paper support scripts

- `generate_kitti_masks.py`, `generate_cityscapes_foreground_masks.py`: mask preparation.
- `compare_mha_gqa_efficiency.py`: Table 8 parameter and attention MAC comparison.
- `infer_sota_baselines.py`: external Monodepth2/Lite-Mono inference adapter.
- `evaluate_cityscapes_depth_dir.py`: shared evaluation of externally generated depth arrays for Table 3.
- `visualize_figure3.py`: explicit-index qualitative comparison renderer for Figure 3.

See `../PAPER_EXPERIMENTS.md`.

- `export_weights.py`: validate and export a tensor-only depth state dictionary for public inference; see [weight preparation](../docs/WEIGHTS.md).
