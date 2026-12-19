import torch
import torch.nn as nn
import torch.nn.functional as F


def _norm(norm_type, ch):
    if norm_type == 'bn':
        return nn.BatchNorm2d(ch)
    g = min(16, ch // 4)
    return nn.GroupNorm(g, ch)


class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g  = nn.Conv2d(F_g, F_int, 1)
        self.W_x  = nn.Conv2d(F_l, F_int, 1)
        self.psi  = nn.Sequential(nn.Conv2d(F_int, 1, 1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=False)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, x1.shape[2:], mode='bilinear', align_corners=False)
        return x * self.psi(self.relu(g1 + x1))


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, norm='gn'):
        super().__init__()
        self.up  = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        self.att = AttentionGate(out_ch, skip_ch, out_ch // 2)
        self.conv = nn.Sequential(
            nn.Conv2d(out_ch + skip_ch, out_ch, 3, padding=1),
            _norm(norm, out_ch), nn.ReLU(inplace=False),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            _norm(norm, out_ch), nn.ReLU(inplace=False),
        )

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, skip.shape[2:], mode='bilinear', align_corners=True)
        return self.conv(torch.cat([x, self.att(g=x, x=skip)], dim=1))


class FinalUpBlock(nn.Module):
    def __init__(self, in_ch, out_ch, norm='gn'):
        super().__init__()
        self.up   = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            _norm(norm, out_ch), nn.ReLU(inplace=False),
        )

    def forward(self, x):
        return self.conv(self.up(x))


class DepthDecoder(nn.Module):
    """
    U-Net decoder with attention gates.
    Inputs: bottleneck feature (from BottleneckAttention) + skip features [x4..x1].
    Outputs: multi-scale disparity maps at scales 0-3.
    """

    def __init__(self, gqa_dim, enc_channels, norm='gn'):
        super().__init__()
        c1, c2, c3, c4 = enc_channels[0], enc_channels[1], enc_channels[2], enc_channels[3]
        # bottleneck is at 1/32; x4=1/16, x3=1/8, x2=1/4, x1=1/2
        self.up5 = UpBlock(gqa_dim, c4, 256, norm)   # 1/32 → 1/16, skip=x4
        self.up4 = UpBlock(256,     c3, 128, norm)   # 1/16 → 1/8,  skip=x3
        self.up3 = UpBlock(128,     c2,  64, norm)   # 1/8  → 1/4,  skip=x2
        self.up2 = UpBlock( 64,     c1,  32, norm)   # 1/4  → 1/2,  skip=x1
        self.up1 = FinalUpBlock(32, 16, norm)         # 1/2  → full res

        self.disp_heads = nn.ModuleList([
            nn.Conv2d(16, 1, 3, padding=1),   # scale 0 (full res)
            nn.Conv2d(32, 1, 3, padding=1),   # scale 1 (1/2)
            nn.Conv2d(64, 1, 3, padding=1),   # scale 2 (1/4)
            nn.Conv2d(128, 1, 3, padding=1),  # scale 3 (1/8)
        ])
        self._init_disp_heads()

    def _init_disp_heads(self):
        for h in self.disp_heads:
            nn.init.xavier_uniform_(h.weight, gain=0.1)
            nn.init.constant_(h.bias, -1.5)  # sigmoid(-1.5)≈0.18 → ~5m initial depth

    def forward(self, bottleneck, x4, x3, x2, x1):
        d4 = self.up5(bottleneck, x4)  # 1/32 → 1/16
        d3 = self.up4(d4, x3)          # 1/16 → 1/8
        d2 = self.up3(d3, x2)          # 1/8  → 1/4
        d1 = self.up2(d2, x1)          # 1/4  → 1/2
        d0 = self.up1(d1)              # 1/2  → full res

        return [
            torch.sigmoid(self.disp_heads[0](d0)),
            torch.sigmoid(self.disp_heads[1](d1)),
            torch.sigmoid(self.disp_heads[2](d2)),
            torch.sigmoid(self.disp_heads[3](d3)),
        ]
