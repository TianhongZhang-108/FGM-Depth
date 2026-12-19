# Implementation and release notes

This repository contains the implementation of Sections 3–4 of the FGM-Depth manuscript. It is a source-code release, not a new experimental study. The reported results in the README and experiment tables are taken from the manuscript; the original training runs and evaluation outputs are not redistributed.

## Implementation details

- The seven experiment configurations retain the numerical settings of their corresponding supplied training configurations. The main method uses ResNet-50, a 256-channel bottleneck, six blocks, eight query heads, two KV heads, foreground-only bias, and SGFP supervision. The bias is enabled from epoch 3. The five ablations are separately trained architectures/configurations, not inference-time switches.
- The high-resolution YAML specifies `batch_size: 6`, `accum_steps: 1`. These are the numeric source values, rather than the contradictory comments in the historical configuration. Two processes give effective batch size 12; actual launch settings and GPU memory requirements are not independently verified.
- The original PoseNet ResNet-18 implementation includes an additional ReLU before the residual addition in its BasicBlock. This implementation is retained rather than replaced by a canonical torchvision block. The retained architecture and loss computation are not redesigned in this release.
- Training uses the supplied optimizer parameter-group settings, EMA, frozen encoder batch normalization, gradient accumulation, and full precision in the released YAML files. Resume support is retained; unrelated warm-start and fine-tuning entry points are not included.
- The KITTI mask generator is a standalone implementation of the manuscript's pseudo-label procedure. It uses torchvision Mask R-CNN, confidence threshold 0.5, mask threshold 0.5 and descending-score overlap assignment. Exact historical detector weights and pixel-overlap settings are not available in the source package; existing original masks may be used instead. All positive instance IDs are foreground.
- KITTI regional evaluation uses a **3 × 3** structuring element (`--boundary_width 3`), per-frame averaging, and one full-valid-region median scale shared by all regions. Cityscapes uses the original-coordinate crop specified in Section 4.1 and the eight gtFine foreground classes.
- Public evaluation excludes test-time augmentation and inference-only attention toggles; regional CLI evaluation fixes the structuring element to 3 × 3 and aggregation to per-frame means. EMA selection is retained for compatibility with training checkpoints. The paper reports best checkpoints without post-processing; raw vs. EMA provenance of every manuscript row is not conclusively established by the supplied logs.
- Single-image inference produces relative depth, not calibrated metric depth. A separate scale reference is necessary for metric distances.

## Required external assets

The original KITTI training list, Eigen test list, GT archive, generated masks and checkpoints exist in the research environment but their contents were not supplied with the code archive. They are not redistributed here. Follow the dataset terms and place files at the relative paths in the README. The exact original split list and weights should be used when available.

Table 3 uses five third-party methods in addition to FGM-Depth. Their official repositories, checkpoints, and exact preprocessing are external dependencies; the shared evaluation adapter accepts their depth predictions. Figure 3 uses Monodepth2 and Lite-Mono; the provided renderer needs explicit frame indices. Original figure indices and exact visual settings are not included.

The dependency list specifies supported minimum versions, not the exact historical environment. The source package includes CPU-compatible unit tests; these do not establish dataset-level reproduction. See [paper experiment mapping](../PAPER_EXPERIMENTS.md) for commands and [weight distribution](WEIGHTS.md) for checkpoint preparation.
