# Paper experiment map and reproduction commands

Scope: Sections 3 and 4 of *Foreground-guided cross-scale grouped-query attention for self-supervised monocular depth estimation*. Run commands from the repository root. Install `requirements.txt` first; use the exact original datasets, split files, masks and weights when available. Paths in examples are local placeholders, not original server paths.

## Section 3 — method implementation

| Section | Implementation |
|---|---|
| 3.1 Overall framework | `models/depth_net.py`, `models/backbone.py`, `models/pose_net.py` |
| 3.2 SGFP | `models/depth_net.py` (mask head), `train.py` (weighted BCE + Dice), `scripts/generate_kitti_masks.py` |
| 3.3 FG-MGQA | `models/attention.py` |
| 3.4 Foreground-only bias | `models/attention.py` (`build_mask_attn_bias`) |
| 3.5 Depth decoder | `models/decoder.py`, `models/depth_net.py` |
| 3.6 Training objective | `losses/photometric.py`, `utils/geometry.py`, `train.py` |

## Section 4 — experiment map

| Paper item | Configuration / entry point |
|---|---|
| Table 1, KITTI 192 x 640 | `configs/kitti/fgm_depth_192x640.yaml`, `evaluate.py` |
| Table 2, KITTI 320 x 1024 | `configs/kitti/fgm_depth_320x1024.yaml`, `evaluate.py` |
| Table 3, Cityscapes zero-shot | KITTI checkpoint, `evaluate_cityscapes.py`, `scripts/evaluate_cityscapes_depth_dir.py` |
| Table 4, GQA w/o FG Guidance | `configs/ablations/gqa_no_foreground_prior.yaml` |
| Table 4, SGFP w/o FG Bias | `configs/ablations/foreground_supervision_no_bias.yaml` |
| Table 5, Conv Bottleneck | `configs/ablations/no_attention.yaml` |
| Table 6, MHA Variant | `configs/ablations/mha.yaml` |
| Table 7, Two-Sided FG Bias | `configs/ablations/two_sided_foreground_bias.yaml` |
| Tables 4–7, full model | standard-resolution main config; `evaluate.py` and `boundary_eval.py` for all variants |
| Table 8, parameter and attention MACs | `scripts/compare_mha_gqa_efficiency.py` |
| Figure 3, KITTI qualitative comparison | `evaluate.py --export_dir`, `scripts/infer_sota_baselines.py`, `scripts/visualize_figure3.py` |

## Training

Both full models use two processes with effective batch 12. Four ablations have single-process batch 12; the two-sided ablation uses two processes and accumulation. Preserve these original configuration values unless deliberately conducting a new experiment.

```bash
torchrun --standalone --nproc_per_node=2 train.py --config configs/kitti/fgm_depth_192x640.yaml
torchrun --standalone --nproc_per_node=2 train.py --config configs/kitti/fgm_depth_320x1024.yaml
python train.py --config configs/ablations/gqa_no_foreground_prior.yaml
python train.py --config configs/ablations/foreground_supervision_no_bias.yaml
python train.py --config configs/ablations/no_attention.yaml
python train.py --config configs/ablations/mha.yaml
torchrun --standalone --nproc_per_node=2 train.py --config configs/ablations/two_sided_foreground_bias.yaml
```

## KITTI evaluation and export (Tables 1, 2, 4–7)

Generate evaluation masks for the Eigen test images separately from the training masks if the original evaluation masks are unavailable. The included generator follows the manuscript's stated Mask R-CNN confidence threshold (0.5); verify original detector weights and preprocessing before claiming exact results.

```bash
python scripts/generate_kitti_masks.py \
  --data_root data/kitti/raw --list_file data/kitti/eigen/test_files.txt \
  --list_format eigen --output_root data/kitti/eval_masks --score_threshold 0.5
```

For each configuration, use its matching best checkpoint and a unique prediction directory. This example uses the standard-resolution full model. The paper reports the best checkpoint without post-processing. The evaluator defaults to raw weights; use `--use_ema` only when the selected checkpoint and documented protocol require EMA.

```bash
python evaluate.py --config configs/kitti/fgm_depth_192x640.yaml \
  --checkpoint checkpoints/fgm_depth_192x640/best.pth \
  --gt_path data/kitti/eigen/gt_depths.npz \
  --list_file data/kitti/eigen/test_files.txt --data_root data/kitti/raw \
  --export_dir outputs/kitti/fgm_depth
python boundary_eval.py --ours_disp_dir outputs/kitti/fgm_depth \
  --gt_depths data/kitti/eigen/gt_depths.npz \
  --split_file data/kitti/eigen/test_files.txt --mask_root data/kitti/eval_masks \
  --boundary_width 3 --agg_mode frame --txt_out outputs/kitti/fgm_depth_metrics.txt
```

`evaluate.py --export_dir` saves native sigmoid disparity (`0000_disp.npy`, etc.) in Eigen split order. The regional evaluator converts this to depth, resizes to GT, applies the Eigen crop and valid range 1e-3 to 80 m, and computes one median scale per image reused for all regions. It rejects missing masks/predictions rather than silently substituting another frame. For external scaled inverse-depth arrays use `--ours_scaled` (or `--baseline_scaled` for the second input). Do not mix these two disparity conventions.

Tables 1 and 2 also report other methods' results; their training code and official checkpoints are not bundled. Use their published results or official inference pipelines according to the manuscript's comparison protocol. The above commands evaluate this repository's checkpoints.

## Cityscapes zero-shot (Table 3)

Use KITTI-trained weights only. Generate binary gtFine masks and evaluate the official validation images:

```bash
python scripts/generate_cityscapes_foreground_masks.py --root data/cityscapes \
  --split val --output_root data/cityscapes/foreground_masks
python evaluate_cityscapes.py --config configs/kitti/fgm_depth_192x640.yaml \
  --checkpoint checkpoints/fgm_depth_192x640/best.pth \
  --cityscapes_root data/cityscapes --split val --eval_three_metrics \
  --mask_root data/cityscapes/foreground_masks --agg_mode frame --boundary_width 3 \
  --strict_500 --txt_out outputs/cityscapes/fgm_depth.json
```

For RT-MonoDepth, PackNet-SfM, HR-Depth, SGDepth and FSRE-Depth, use each method's official checkpoint and inference pipeline at its associated resolution. Export positive, unscaled depth predictions covering the top 75% of the original image (before the final evaluation crop), named `<cityscapes_stem>_depth.npy`. Then apply the same metric implementation:

```bash
python scripts/evaluate_cityscapes_depth_dir.py \
  --depth_dir outputs/cityscapes/external_method/depth \
  --cityscapes_root data/cityscapes --split val \
  --mask_root data/cityscapes/foreground_masks --boundary_width 3 \
  --agg_mode frame --strict_500 --txt_out outputs/cityscapes/external_method.json
```

The evaluator handles the final 512 x 1664 crop, full-valid-region per-frame median scaling, and 3 x 3 foreground boundary operation. External inference adapters for these five methods were not included in the uploaded source, so their model-specific preprocessing and exact weight selection must be supplied separately. No Cityscapes training split or fine-tuning code is required.

## Efficiency (Table 8)

```bash
python scripts/compare_mha_gqa_efficiency.py --device cpu \
  --config configs/kitti/fgm_depth_192x640.yaml
```

No checkpoint or pretrained encoder download is required for counting parameters and analytical attention MACs. The manuscript reports the following values (millions):

| | Total parameters | Bottleneck parameters | Q/K/V/O parameters | Attention MACs |
|---|---:|---:|---:|---:|
| MHA | 35.001 | 5.560 | 1.579 | 371.589 |
| GQA | 34.409 | 4.968 | 0.987 | 230.031 |

## Qualitative comparison (Figure 3)

Install `requirements-optional.txt`. Obtain official Monodepth2 and Lite-Mono repositories and the exact checkpoints used for the figure; store them locally under `external/` (ignored by Git). The adapter takes these paths as CLI arguments. Example:

```bash
python scripts/infer_sota_baselines.py --method monodepth2 \
  --repo_root external/monodepth2 --weights_dir external/monodepth2/models/mono_640x192 \
  --data_root data/kitti/raw --split_file data/kitti/eigen/test_files.txt \
  --output_dir outputs/kitti/monodepth2
python scripts/infer_sota_baselines.py --method litemono \
  --repo_root external/Lite-Mono --weights_dir external/Lite-Mono/weights/lite-mono_640x192 \
  --data_root data/kitti/raw --split_file data/kitti/eigen/test_files.txt \
  --output_dir outputs/kitti/litemono
```

These checkpoint folder names are examples, not confirmation of the exact historical checkpoints. After exporting the full model with `evaluate.py`, provide the actual zero-based Eigen split indices used in Figure 3. The example `0 1 2` is for testing only.

```bash
python scripts/visualize_figure3.py --data_root data/kitti/raw \
  --split_file data/kitti/eigen/test_files.txt \
  --monodepth2_dir outputs/kitti/monodepth2/disp \
  --litemono_dir outputs/kitti/litemono/disp --ours_dir outputs/kitti/fgm_depth \
  --indices 0 1 2 --output outputs/figure3.png
```

The renderer shows Input, Monodepth2, Lite-Mono, FGM-Depth in the manuscript's column order. The exact Figure 3 indices and visualization settings are not present in the supplied archive; this is a reproducible rendering entry point, not a pixel-identical reconstruction of the paper figure.
