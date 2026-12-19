# FGM-Depth

[English](README.md) | [简体中文](README_zh.md)

**Foreground-guided cross-scale grouped-query attention for self-supervised monocular depth estimation**

前景引导的跨尺度分组查询注意力自监督单目深度估计方法。本仓库对应论文第 3 节方法与第 4 节实验，提供核心网络、训练、单图推理、KITTI 与 Cityscapes 评估、五种正式消融、参数量与注意力 MACs 统计以及定性对比入口。

## 方法概述

<p align="center">
  <img src="assets/architecture.png" alt="FGM-Depth overall architecture" width="100%">
</p>

*图 1. FGM-Depth 整体网络架构（论文原图）。*

1. **多尺度编码器：** ResNet-50 提取从 1/2 至 1/32 输入分辨率的特征。
2. **自生成前景先验（SGFP）：** 以 x4 为输入，通过轻量预测头获得前景概率。训练期间使用离线 Mask R-CNN 伪掩码监督，预测概率经阈值 0.5 二值化并停止梯度。
3. **前景引导跨尺度记忆分组查询注意力（FG-MGQA）：** 从 x5 构建 Query，将 x5 和对齐后的 x4 构建共享 Key/Value 记忆；默认 8 个 Query 头、2 个 KV 头、6 个 Transformer Block、特征维度 256。
4. **前景注意力偏置与解码器：** 仅增强前景–前景交互，不显式抑制前景–背景交互；注意力门控解码器生成多尺度视差。

训练期间利用 PoseNet 和可微视图合成构建光度监督，结合平滑损失及前景辅助损失。前两轮不启用前景注意力偏置，从第 3 轮启用。推理时只需要单张 RGB 图像，不需要源帧、PoseNet 或外部分割网络。

### FG-MGQA 核心模块

<p align="center">
  <img src="assets/fg-mgqa.png" alt="FG-MGQA architecture" width="100%">
</p>

*图 2. FG-MGQA 核心模块结构（论文原图）。*

## 仓库结构

```text
FGM-Depth/
├── assets/                    # 论文原图
├── configs/             # 两种主模型与五种消融配置
├── datasets/            # KITTI 训练数据集
├── losses/              # 自监督损失
├── models/              # 编码器、FG-MGQA、SGFP、解码器、PoseNet
├── utils/               # 几何、权重读取与 Cityscapes 路径工具
├── scripts/             # 掩码准备、论文分析、权重导出
├── splits/              # 数据划分格式说明
├── tests/               # CPU 单元测试
├── docs/                # 实验结果、实现细节与权重发布说明
├── train.py             # 训练
├── inference.py         # 单图推理
├── evaluate.py          # KITTI Eigen 全局评估
├── boundary_eval.py     # KITTI 前景与边界评估
└── evaluate_cityscapes.py # Cityscapes 零样本评估
```

## 环境安装

建议 Python 3.10 或更新版本。根据实际设备安装匹配的 PyTorch/torchvision，再安装依赖：

```bash
python -m pip install -r requirements.txt
```

Figure 3 可视化还需要可选依赖：

```bash
python -m pip install -r requirements-optional.txt
```

训练默认使用 ImageNet 预训练编码器；掩码生成使用 torchvision Mask R-CNN，首次调用可能下载相应权重。依赖文件是最低版本要求，不代表原始训练环境的完整锁定版本。

## 数据准备

请按数据集使用许可从官方渠道获取 [KITTI](https://www.cvlibs.net/datasets/kitti/) 和 [Cityscapes](https://www.cityscapes-dataset.com/) 数据。本仓库不包含数据集、GT、原始划分、伪掩码或模型权重。示例路径均相对仓库根目录。

### KITTI

```text
data/kitti/
├── raw/                 # KITTI Raw RGB
├── foreground_masks/    # 训练目标帧实例 ID 掩码
├── eval_masks/          # Eigen 测试帧实例 ID 掩码
└── eigen/
    ├── test_files.txt
    └── gt_depths.npz
splits/kitti/train_triplets.txt
```

训练列表每行三列，分别为目标帧、前一帧和后一帧相对于 `data/kitti/raw/` 的路径。测试列表每行是 `<folder> <frame_id> <side>`；GT 文件包含 `gt_depths` 数组，顺序必须和测试列表一致。详见 [划分说明](splits/kitti/README.md)。

已有原始训练掩码可以直接使用。如需准备新掩码：

```bash
python scripts/generate_kitti_masks.py \
  --data_root data/kitti/raw \
  --list_file splits/kitti/train_triplets.txt \
  --output_root data/kitti/foreground_masks \
  --score_threshold 0.5
```

背景 ID 为 0，前景实例为正整数。生成器遵循论文置信度阈值 0.5；历史检测器权重和重叠处理细节不在源码包中，严格使用原实验预处理时优先采用原始掩码。

### Cityscapes

将 `leftImg8bit`、`disparity`、`camera` 和 `gtFine` 放在 `data/cityscapes/` 对应标准目录。前景掩码由 gtFine 的 person、rider、car、truck、bus、train、motorcycle、bicycle 八类生成：

```bash
python scripts/generate_cityscapes_foreground_masks.py \
  --root data/cityscapes --split val \
  --output_root data/cityscapes/foreground_masks
```

## 训练

标准分辨率 192×640，双 GPU，每卡 batch size 为 3，累积 2 步，有效 batch size 为 12：

```bash
torchrun --standalone --nproc_per_node=2 train.py \
  --config configs/kitti/fgm_depth_192x640.yaml
```

高分辨率 320×1024：

```bash
torchrun --standalone --nproc_per_node=2 train.py \
  --config configs/kitti/fgm_depth_320x1024.yaml
```

高分辨率 YAML 保留原始实际数值（每卡 6，累积 1 步），有效 batch size 同为 12；请注意显存需求。原始配置注释与数值存在差异，未擅自调整。两组训练均为 30 epochs，AdamW，初始学习率 1e-4，权重衰减 0.01，梯度裁剪 1.0，5,000 步 warm-up，最低学习率 1e-6。完整设置见 YAML。

### 正式消融实验

| 论文实验 | 配置 |
|---|---|
| GQA w/o FG Guidance | `configs/ablations/gqa_no_foreground_prior.yaml` |
| SGFP w/o FG Bias | `configs/ablations/foreground_supervision_no_bias.yaml` |
| Conv Bottleneck | `configs/ablations/no_attention.yaml` |
| MHA Variant | `configs/ablations/mha.yaml` |
| Two-Sided FG Bias | `configs/ablations/two_sided_foreground_bias.yaml` |

前四组使用原单进程 batch size 12 的配置；Two-Sided FG Bias 使用双进程、每卡 3、累积 2 步。各组均调用 `train.py`，完整命令见 [PAPER_EXPERIMENTS.md](PAPER_EXPERIMENTS.md)。

## 单图推理

```bash
python inference.py \
  --image path/to/image.png \
  --config configs/kitti/fgm_depth_192x640.yaml \
  --checkpoint checkpoints/fgm_depth_192x640/best.pth \
  --output outputs/prediction/depth.npy
```

输出原始图像尺寸的浮点相对深度图和归一化灰度预览。自监督单目深度存在绝对尺度不确定性，不能直接作为标定后的米制距离。使用对应训练权重，或根据 [权重发布说明](docs/WEIGHTS.md) 导出的纯 DepthNet 权重。

## 评估

论文报告 best checkpoint，无后处理。公开评估入口不包含 TTA 或临时关闭前景偏置的实验开关。默认读取 Raw 权重（若存在），只有明确采用 EMA 的训练 checkpoint 才使用 `--use_ema`。

### KITTI Eigen（Tables 1–2）

```bash
python evaluate.py \
  --config configs/kitti/fgm_depth_192x640.yaml \
  --checkpoint checkpoints/fgm_depth_192x640/best.pth \
  --gt_path data/kitti/eigen/gt_depths.npz \
  --list_file data/kitti/eigen/test_files.txt \
  --data_root data/kitti/raw \
  --export_dir outputs/kitti/fgm_depth
```

评估采用 Eigen crop、1e-3–80 m 有效深度范围和逐帧 median scaling。输出七项标准指标。

### KITTI 前景与边界（Tables 4–7）

```bash
python boundary_eval.py \
  --ours_disp_dir outputs/kitti/fgm_depth \
  --gt_depths data/kitti/eigen/gt_depths.npz \
  --split_file data/kitti/eigen/test_files.txt \
  --mask_root data/kitti/eval_masks \
  --boundary_width 3 --agg_mode frame \
  --txt_out outputs/kitti/fgm_depth_metrics.txt
```

`--boundary_width 3` 表示 3×3 结构元素。全局有效区域计算一次尺度并用于所有区域，按帧求均值，缺少有效区域像素的帧不计入该区域平均。训练及测试掩码准备命令见 [PAPER_EXPERIMENTS.md](PAPER_EXPERIMENTS.md)。

### Cityscapes 零样本（Table 3）

```bash
python evaluate_cityscapes.py \
  --config configs/kitti/fgm_depth_192x640.yaml \
  --checkpoint checkpoints/fgm_depth_192x640/best.pth \
  --cityscapes_root data/cityscapes --split val \
  --eval_three_metrics --mask_root data/cityscapes/foreground_masks \
  --boundary_width 3 --agg_mode frame --strict_500
```

使用 KITTI 训练权重，不在 Cityscapes 微调。原图先保留上方 75%，再统一采用原图坐标行 [256,768)、列 [192,1856)，有效评估区域为 512×1664。`--strict_500` 检查验证集完整性。五种外部方法采用其官方权重和推理流程，再通过 `scripts/evaluate_cityscapes_depth_dir.py` 统一评估；外部权重及代码不随仓库分发。

### 参数量和注意力 MACs（Table 8）

```bash
python scripts/compare_mha_gqa_efficiency.py \
  --config configs/kitti/fgm_depth_192x640.yaml --device cpu
```

计算模型参数、瓶颈参数、Q/K/V/O 投影参数及六个 Transformer Block 的注意力 MACs，不包含论文未报告的延迟、FPS 或显存测试。

### 定性对比（Figure 3）

通过 `scripts/infer_sota_baselines.py` 使用 Monodepth2、Lite-Mono 官方模型，通过 `scripts/visualize_figure3.py` 生成 Input / Monodepth2 / Lite-Mono / FGM-Depth 四列图。需要指定实际样本索引，原图索引和精确可视化设置不在源码包内。使用示例见 [PAPER_EXPERIMENTS.md](PAPER_EXPERIMENTS.md)。

## KITTI 深度估计可视化

<p align="center">
  <img src="assets/qualitative-kitti.png" alt="KITTI qualitative comparison" width="100%">
</p>

*图 3. KITTI 定性对比：输入图像、Monodepth2、Lite-Mono 和 FGM-Depth（论文原图）。*

## 论文报告结果

以下为论文表格原文数值，不是本次代码整理重新生成的结果。

| 输入分辨率 | AbsRel ↓ | SqRel ↓ | RMSE ↓ | RMSElog ↓ | δ1 ↑ | δ2 ↑ | δ3 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 192×640 | 0.095 | 0.664 | 4.225 | 0.171 | 0.908 | 0.967 | 0.984 |
| 320×1024 | 0.091 | 0.637 | 4.094 | 0.168 | 0.914 | 0.969 | 0.984 |

| 数据集 | 区域 | AbsRel ↓ | RMSE ↓ | δ1 ↑ |
|---|---|---:|---:|---:|
| KITTI | 前景边界 | 0.262 | 10.494 | 0.627 |
| KITTI | 前景 | 0.179 | 7.305 | 0.774 |
| Cityscapes | 全局 | 0.156 | 9.073 | 0.765 |
| Cityscapes | 前景边界 | 0.229 | 12.775 | 0.591 |
| Cityscapes | 前景 | 0.173 | 8.447 | 0.729 |

| 注意力 | 总参数量 | 瓶颈参数 | Q/K/V/O 参数 | 注意力 MACs |
|---|---:|---:|---:|---:|
| MHA | 35.001M | 5.560M | 1.579M | 371.589M |
| GQA | 34.409M | 4.968M | 0.987M | 230.031M |

完整区域消融和跨域表格见 [论文结果](docs/PAPER_RESULTS.md)。完整模型强调前景区域性能，并非所有全局指标均优于消融版本；所有正式消融均保留。

## 代码测试与权重发布

```bash
python -m unittest discover -s tests -v
```

测试使用合成输入，无需数据集及预训练权重。它们验证基本代码接口与功能，不代表重新复现论文指标。公开权重需从匹配的原始 Checkpoint 中提取纯 DepthNet 张量，避免把训练配置、优化器状态或本地路径一起分发。详见 [WEIGHTS.md](docs/WEIGHTS.md)。

## 论文引用与许可

Tianhong Zhang, Qingbei Guo, and Wenxin Zhang. *Foreground-guided cross-scale grouped-query attention for self-supervised monocular depth estimation*. 引用元数据见 [CITATION.cff](CITATION.cff)。当前提供的论文未明确期刊、出版年份或 DOI，不添加未经确认的书目信息。

本源码包尚未指定许可证；分发与再利用需获得权利人授权。实现细节、外部依赖及历史设置限制见 [IMPLEMENTATION_NOTES.md](docs/IMPLEMENTATION_NOTES.md)。
