# Manuscript reference results

Values below are transcribed from the supplied manuscript, not from new experiments. The full-model rows for Tables 1–2 are in the [README](../README.md). No values are substituted from historical log files.

## Table 3 — Cityscapes zero-shot

All methods are KITTI-trained; metrics are AbsRel / RMSE / δ1 in each region.

| Method | Full image | Foreground boundary | Foreground |
|---|---|---|---|
| RT-MonoDepth | 0.185 / 9.638 / 0.711 | 0.257 / 13.381 / 0.557 | 0.209 / 9.293 / 0.676 |
| PackNet-SfM | 0.160 / 8.523 / 0.767 | 0.248 / 12.386 / 0.587 | 0.198 / 8.550 / 0.703 |
| HR-Depth | 0.161 / 8.758 / 0.759 | 0.242 / 12.836 / 0.573 | 0.184 / 8.805 / 0.710 |
| SGDepth | 0.167 / 9.004 / 0.749 | 0.251 / 13.550 / 0.555 | 0.194 / 9.244 / 0.685 |
| FSRE-Depth | 0.154 / 8.851 / 0.765 | 0.231 / 12.706 / 0.578 | 0.172 / 8.494 / 0.712 |
| FGM-Depth | 0.156 / 9.073 / 0.765 | 0.229 / 12.775 / 0.591 | 0.173 / 8.447 / 0.729 |

## Tables 4–7 — KITTI ablations

Full image: AbsRel / δ1; regional metrics: AbsRel / RMSE / δ1. The repeated full-model rows are consolidated into one row here.

| Paper table | Variant | Full image | Foreground boundary | Foreground |
|---|---|---|---|---|
| 4 | GQA w/o FG Guidance | 0.093 / 0.913 | 0.321 / 12.087 / 0.587 | 0.294 / 10.280 / 0.698 |
| 4 | SGFP w/o FG Bias | 0.091 / 0.912 | 0.263 / 10.625 / 0.626 | 0.184 / 7.510 / 0.762 |
| 5 | Conv Bottleneck | 0.090 / 0.914 | 0.275 / 10.927 / 0.619 | 0.209 / 8.036 / 0.727 |
| 6 | MHA Variant | 0.092 / 0.913 | 0.267 / 10.676 / 0.624 | 0.187 / 7.539 / 0.761 |
| 7 | Two-Sided FG Bias | 0.095 / 0.907 | 0.261 / 10.531 / 0.623 | 0.183 / 7.374 / 0.764 |
| 4–7 | FGM-Depth (Full) | 0.095 / 0.908 | 0.262 / 10.494 / 0.627 | 0.179 / 7.305 / 0.774 |

## Table 8 — Efficiency

| Attention | Total parameters | Bottleneck parameters | Q/K/V/O parameters | Attention MACs |
|---|---:|---:|---:|---:|
| MHA | 35.001M | 5.560M | 1.579M | 371.589M |
| GQA | 34.409M | 4.968M | 0.987M | 230.031M |

Attention MACs include Q/K/V/O projections and QKᵀ/AV matrix multiplications across all six blocks. They are not end-to-end model MACs.
