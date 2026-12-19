# Checkpoints and public weight distribution

No weights are bundled. Training writes checkpoints under `checkpoints/` with model, optimizer and configuration metadata. Do not distribute a complete training checkpoint without reviewing its contents: its configuration may include machine-specific paths.

For normal inference, a compatible training checkpoint or a tensor-only depth state dictionary is accepted. The default selects raw weights when available. Use `--use_ema` only with a training checkpoint that explicitly contains EMA weights. For an already exported EMA state dictionary, omit this flag; the file itself contains the selected tensors.

To prepare a public inference checkpoint, first select the correct original experiment checkpoint and its matching YAML. The utility checks the exact parameter keys and shapes and exports only depth-network tensors, without training paths, optimizer state, PoseNet or configuration metadata. It never overwrites an existing file.

```bash
python scripts/export_weights.py \
  --config configs/kitti/fgm_depth_192x640.yaml \
  --checkpoint checkpoints/fgm_depth_192x640/best.pth \
  --output weights/fgm_depth_192x640.pth
```

To explicitly export EMA, append `--use_ema` when supported by the source checkpoint. The default restricted tensor loader rejects arbitrary pickled objects. Only for a legacy checkpoint that you created and trust, the exporter has an explicit `--trusted_legacy_checkpoint` option. Never use this option on a downloaded or untrusted file. Release only weights whose distribution you are authorized to permit.

Suggested filenames:

| Configuration | Weight file |
|---|---|
| `configs/kitti/fgm_depth_192x640.yaml` | `weights/fgm_depth_192x640.pth` |
| `configs/kitti/fgm_depth_320x1024.yaml` | `weights/fgm_depth_320x1024.pth` |
| `configs/ablations/gqa_no_foreground_prior.yaml` | `weights/gqa_no_foreground_prior.pth` |
| `configs/ablations/foreground_supervision_no_bias.yaml` | `weights/foreground_supervision_no_bias.pth` |
| `configs/ablations/no_attention.yaml` | `weights/no_attention.pth` |
| `configs/ablations/mha.yaml` | `weights/mha.pth` |
| `configs/ablations/two_sided_foreground_bias.yaml` | `weights/two_sided_foreground_bias.pth` |

The filenames are conventions, not download links. The `weights/` directory and checkpoint extensions are ignored by Git. If the authors choose to distribute them, attach reviewed files to a GitHub Release (or another approved repository), document the checkpoint type, and provide checksums.
