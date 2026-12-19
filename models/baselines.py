"""Residual convolutional bottleneck for the Table 5 ablation."""

import torch
import torch.nn as nn


class _ConvResBlock(nn.Module):
    """
    Residual block with two 3x3 convolutions, GroupNorm and GELU.
    """

    def __init__(self, dim, groups=8):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(groups, dim)
        self.conv2 = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(groups, dim)
        self.act = nn.GELU()

    def forward(self, x):
        identity = x
        x = self.act(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return self.act(x + identity)


class NoAttnBottleneck(nn.Module):
    """
    Pure convolutional bottleneck with no attention of any kind. Serves as
    the strict "no-attention" reference: any improvement of the attention
    variants over this baseline is a direct measure of the value added by
    the attention mechanism itself, controlling for capacity.
    """

    def __init__(self, in_ch_q, in_ch_kv, dim=256, num_blocks=6, **kwargs):
        super().__init__()
        self.q_proj = nn.Conv2d(in_ch_q, dim, 1)
        self.blocks = nn.ModuleList([
            _ConvResBlock(dim) for _ in range(num_blocks)
        ])
        self.register_buffer('bias_scale', torch.zeros(1))

    def forward(self, x_q, x_kv, mask=None):
        with torch.autocast(device_type='cuda', enabled=False):
            x = self.q_proj(x_q.float())
            for blk in self.blocks:
                x = blk(x)
            return x


__all__ = ['NoAttnBottleneck']
