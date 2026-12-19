# FGM-Depth

[English](README.md) | [简体中文](README_zh.md)

**Foreground-Guided Cross-Scale Grouped-Query Attention for Self-Supervised Monocular Depth Estimation**

FGM-Depth is a self-supervised monocular depth-estimation framework designed to improve feature aggregation in foreground regions affected by moving objects, occlusions, and depth discontinuities.

## Method overview

<p align="center">
  <img src="assets/architecture.png" alt="FGM-Depth overall architecture" width="100%">
</p>

*Figure 1. Overall architecture of FGM-Depth (from the paper).*

The model consists of four main components:

1. **ResNet encoder** extracts multi-scale image features.
2. **Self-Generated Foreground Prior (SGFP)** predicts a foreground probability map from an intermediate encoder feature. During training, offline pseudo-foreground masks supervise this prediction head.
3. **Foreground-Guided Cross-Scale Memory Grouped-Query Attention (FG-MGQA)** uses the deepest encoder feature as queries and a shared Key/Value memory formed from deep and intermediate features. The foreground prior supplies an additive attention bias.
4. **Attention-gated decoder** predicts multi-scale disparity maps.

The proposed foreground-only bias adds a positive bias to foreground--foreground token pairs. Other token pairs remain unbiased; foreground--background interactions are not explicitly suppressed. The model predicts its own foreground prior at inference and therefore does not require an external segmentation model at test time.

During self-supervised training, a pose network estimates relative camera motion and differentiable view synthesis provides photometric supervision. At inference, only a single RGB image and the depth network are required.

### FG-MGQA architecture

<p align="center">
  <img src="assets/fg-mgqa.png" alt="FG-MGQA architecture" width="100%">
</p>

*Figure 2. Detailed architecture of FG-MGQA (from the paper).*

## Repository layout

```text
FGM-Depth/
├── assets/                    # Paper figures
├── configs/
│   ├── kitti/                 # Main and high-resolution training settings
│   └── ablations/             # Attention and foreground-prior ablations
├── datasets/                  # KITTI training dataset
├── losses/                    # Photometric and smoothness losses
├── models/                    # Encoder, FG-MGQA, SGFP, decoder, pose network
├── scripts/                   # Mask preparation, paper analyses, figures, weight export
├── splits/                    # Split-file instructions
├── tests/                     # Unit tests for core operations
├── docs/                      # Results, implementation notes and weight export
├── train.py                   # Main training entry point
├── evaluate.py                # KITTI Eigen evaluation
├── evaluate_cityscapes.py     # Zero-shot Cityscapes evaluation
├── boundary_eval.py           # KITTI boundary/foreground evaluation
└── inference.py               # Single-image depth inference
```

## Installation

Python 3.10 or later is recommended. Install the core dependencies:

```bash
python -m pip install -r requirements.txt
```

Optional visualization scripts may require:

```bash
python -m pip install -r requirements-optional.txt
```

The encoder uses torchvision ImageNet weights during training. The KITTI pseudo-mask preparation script uses the pretrained torchvision Mask R-CNN weights. These weights may be downloaded automatically on first use and cached by torchvision.

## Data preparation

The datasets and their ground-truth files are not included. Obtain [KITTI](https://www.cvlibs.net/datasets/kitti/) and [Cityscapes](https://www.cityscapes-dataset.com/) from their official sources and follow their respective terms of use.

### KITTI

Place the raw KITTI data under `data/kitti/raw/`. The main configuration expects a training triplet list at `splits/kitti/train_triplets.txt`. Provide the original training list separately; it is not distributed with the repository.

Each non-empty line in the training list must contain three image paths relative to `data/kitti/raw/`:

```text
<target-frame> <previous-frame> <next-frame>
```

Generate offline instance pseudo-masks for the target frames:

```bash
python scripts/generate_kitti_masks.py \
  --data_root data/kitti/raw \
  --list_file splits/kitti/train_triplets.txt \
  --output_root data/kitti/foreground_masks \
  --score_threshold 0.5
```

The generated mask directory mirrors the image directory structure. Background pixels are zero and each retained instance receives a positive integer ID. The default detector confidence threshold is 0.5.

The KITTI Eigen test split and depth ground-truth archive must be placed under `data/kitti/eigen/` for evaluation. See `splits/kitti/README.md` for the expected filenames and formats.

### Cityscapes

Place the Cityscapes dataset under `data/cityscapes/`. The zero-shot evaluation script reads RGB images, stereo disparity maps, and camera metadata from the standard Cityscapes directory layout.

For foreground-region evaluation, create binary masks from the `gtFine` labels:

```bash
python scripts/generate_cityscapes_foreground_masks.py \
  --root data/cityscapes \
  --split val \
  --output_root data/cityscapes/foreground_masks
```

The default foreground classes are person, rider, car, truck, bus, train, motorcycle, and bicycle.

For data availability and the original preprocessing qualifications, see [implementation notes](docs/IMPLEMENTATION_NOTES.md). All paths in the examples are relative to the repository root. Do not commit local data or checkpoints.

## Training

### Main model at 192 x 640

The main configuration is designed for two-GPU Distributed Data Parallel training. `batch_size` is the per-process batch size:

```bash
torchrun --standalone --nproc_per_node=2 train.py \
  --config configs/kitti/fgm_depth_192x640.yaml
```

With batch size 3 per GPU and two accumulation steps, the effective batch size is 12.

### High-resolution model at 320 x 1024

```bash
torchrun --standalone --nproc_per_node=2 train.py \
  --config configs/kitti/fgm_depth_320x1024.yaml
```

The supplied high-resolution numeric configuration uses batch size 6 per process and no accumulation. This gives an effective batch size of 12 with two GPUs. Check GPU memory before running; the high-resolution attention and decoder activations are substantially larger.

### Ablations

The five ablation configurations use the main training entry point. The single-GPU configurations use batch size 12; the two-sided bias configuration uses two GPUs with batch size 3 and two accumulation steps.

```bash
python train.py --config configs/ablations/mha.yaml
```

See `PAPER_EXPERIMENTS.md` for all five variants and the exact table-to-command mapping.

## Evaluation

The paper reports best checkpoints without post-processing. The evaluation entry points do not expose TTA or inference-only foreground-ablation switches. The default checkpoint selection is raw; use `--use_ema` only if the selected checkpoint/protocol requires it.

### KITTI Eigen split

```bash
python evaluate.py \
  --config configs/kitti/fgm_depth_192x640.yaml \
  --checkpoint checkpoints/fgm_depth_192x640/best.pth \
  --gt_path data/kitti/eigen/gt_depths.npz \
  --list_file data/kitti/eigen/test_files.txt \
  --data_root data/kitti/raw
```

The Eigen split rows must contain `<folder> <frame_id> <side>`. The evaluator reports AbsRel, SqRel, RMSE, RMSElog, and the three standard threshold accuracies. Median scaling and the Eigen crop are applied.

### Zero-shot Cityscapes

```bash
python evaluate_cityscapes.py \
  --config configs/kitti/fgm_depth_192x640.yaml \
  --checkpoint checkpoints/fgm_depth_192x640/best.pth \
  --cityscapes_root data/cityscapes \
  --split val \
  --eval_three_metrics \
  --mask_root data/cityscapes/foreground_masks \
  --agg_mode frame --strict_500
```

The evaluator reports global, foreground, and foreground-boundary metrics. The same spatial crop is applied to the ground truth, prediction, and foreground mask. The default aggregation is the per-frame mean. Use `--strict_500` to reject incomplete validation runs.

## Single-image inference

```bash
python inference.py \
  --image path/to/image.png \
  --config configs/kitti/fgm_depth_192x640.yaml \
  --checkpoint checkpoints/fgm_depth_192x640/best.pth \
  --output outputs/prediction/depth.npy
```

The script saves a floating-point relative-depth map (`.npy`) at the input image resolution and a normalized grayscale preview. Monocular self-supervised predictions have an unknown absolute scale; they are not calibrated metric distances. Use `--use_ema` only for training checkpoints with explicit EMA weights. See [weight preparation](docs/WEIGHTS.md).

## Paper experiment guide

See [PAPER_EXPERIMENTS.md](PAPER_EXPERIMENTS.md) for Tables 1–8 and Figure 3, including regional KITTI evaluation and external-baseline inputs.

## Reported KITTI results

The following values are transcribed from Tables 1–2 of the manuscript. They are reported results, not newly generated measurements.

| Input resolution | AbsRel ↓ | SqRel ↓ | RMSE ↓ | RMSElog ↓ | δ < 1.25 ↑ | δ < 1.25² ↑ | δ < 1.25³ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 192 x 640 | 0.095 | 0.664 | 4.225 | 0.171 | 0.908 | 0.967 | 0.984 |
| 320 x 1024 | 0.091 | 0.637 | 4.094 | 0.168 | 0.914 | 0.969 | 0.984 |

## Reported regional results

The manuscript reports the following full-model values (Tables 3–7). The complete ablation comparison is in [paper results](docs/PAPER_RESULTS.md).

| Dataset | Region | AbsRel ↓ | RMSE ↓ | δ1 ↑ |
|---|---|---:|---:|---:|
| KITTI | Foreground boundary | 0.262 | 10.494 | 0.627 |
| KITTI | Foreground | 0.179 | 7.305 | 0.774 |
| Cityscapes (zero-shot) | Full image | 0.156 | 9.073 | 0.765 |
| Cityscapes (zero-shot) | Foreground boundary | 0.229 | 12.775 | 0.591 |
| Cityscapes (zero-shot) | Foreground | 0.173 | 8.447 | 0.729 |

## Qualitative results on KITTI

<p align="center">
  <img src="assets/qualitative-kitti.png" alt="KITTI qualitative comparison" width="100%">
</p>

*Figure 3. Qualitative comparison on KITTI: input, Monodepth2, Lite-Mono and FGM-Depth (from the paper).*

## Paper and citation

Tianhong Zhang, Qingbei Guo, and Wenxin Zhang, *Foreground-guided cross-scale grouped-query attention for self-supervised monocular depth estimation*. Citation metadata is provided in [CITATION.cff](CITATION.cff). Publication venue, year and DOI are not specified in the supplied manuscript.

## Tests

Run the included CPU-compatible unit and smoke tests with:

```bash
python -m unittest discover -s tests -v
```

## Important notes

- The training split, Eigen ground truth, datasets, checkpoints, and generated masks are not bundled.
- The paper's Cityscapes result is a zero-shot cross-dataset evaluation; Cityscapes fine-tuning configurations from the original experiment workspace are not part of the main release.
- External baseline networks and checkpoints are not bundled. A KITTI adapter for Monodepth2/Lite-Mono and a shared Cityscapes depth evaluator are provided; use official inference pipelines for the other Table 3 methods.
- No license has been assigned in this source package. Redistribution and reuse require authorization from the rights holders.
- See [implementation notes](docs/IMPLEMENTATION_NOTES.md) and [weight preparation](docs/WEIGHTS.md).
