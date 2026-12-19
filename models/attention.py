import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Attention bias builders
# ---------------------------------------------------------------------------

def build_mask_attn_bias(group_q, group_kv, bias_value: float,
                         suppress_cross: bool = True):
    """
    Build the additive foreground-only attention prior or its two-sided
    ablation. A positive bias is assigned to foreground--foreground pairs.
    When ``suppress_cross`` is enabled, foreground--background pairs also
    receive a negative bias; otherwise they remain unbiased.
    """
    if bias_value <= 0:
        return None
    fq = (group_q != 0).float().unsqueeze(2)   # [B, Nq, 1]
    fk = (group_kv != 0).float().unsqueeze(1)  # [B, 1, Nkv]
    both_fg = fq * fk
    if suppress_cross:
        cross = fq + fk - 2 * both_fg          # XOR: exactly one is fg
        bias = (both_fg - cross) * bias_value  # +bv / -bv / 0
    else:
        bias = both_fg * bias_value            # +bv / 0 / 0
    return bias.unsqueeze(1)                   # [B, 1, Nq, Nkv]



# ---------------------------------------------------------------------------
# GQA cross-attention block
# ---------------------------------------------------------------------------

class GroupedQueryCrossAttention(nn.Module):
    def __init__(self, dim, num_heads=8, num_kv_heads=2, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        if dim % num_heads != 0 or num_heads % num_kv_heads != 0:
            raise ValueError('dim must be divisible by num_heads, and num_heads by num_kv_heads')
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(dim, dim)
        kv_dim = num_kv_heads * self.head_dim
        self.k_proj = nn.Linear(dim, kv_dim)
        self.v_proj = nn.Linear(dim, kv_dim)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, q_in, kv_in, attn_bias=None):
        B, Nq, C = q_in.shape
        Nkv = kv_in.shape[1]
        q = self.q_proj(q_in).reshape(B, Nq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).reshape(B, Nkv, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).reshape(B, Nkv, self.num_kv_heads, self.head_dim).transpose(1, 2)
        rep = self.num_heads // self.num_kv_heads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        if attn_bias is not None:
            attn = attn + attn_bias
        attn = self.attn_drop(attn.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(B, Nq, C)
        return self.proj_drop(self.proj(out))


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, num_kv_heads, mlp_ratio=4.0, drop=0.1, attn_drop=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.attn = GroupedQueryCrossAttention(dim, num_heads, num_kv_heads, attn_drop, drop)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Dropout(drop),
            nn.Linear(int(dim * mlp_ratio), dim), nn.Dropout(drop),
        )

    def forward(self, x, kv, attn_bias=None):
        x = x + self.attn(self.norm1(x), self.kv_norm(kv), attn_bias)
        return x + self.mlp(self.norm2(x))


# ---------------------------------------------------------------------------
# Bottleneck attention module
# ---------------------------------------------------------------------------

class BottleneckAttention(nn.Module):
    """
    Foreground-guided grouped-query cross-attention at the encoder bottleneck.
    Queries are projected from x5; the shared Key/Value memory concatenates
    x5 tokens and resized x4 tokens. ``use_mha`` selects the MHA ablation.
    """

    def __init__(self, in_ch_q, in_ch_kv, dim=256, num_blocks=6,
                 num_heads=8, num_kv_heads=2, mask_bias=3.0,
                 mask_suppress_cross=True,
                 img_size=(192, 640), use_mha=False):
        super().__init__()
        self.mask_bias = float(mask_bias)
        self.mask_suppress_cross = bool(mask_suppress_cross)

        self.q_proj  = nn.Conv2d(in_ch_q,  dim, 1)
        self.kv_proj = nn.Conv2d(in_ch_kv, dim, 1)

        ph, pw = img_size[0] // 32, img_size[1] // 32
        self.pos_embed = nn.Parameter(torch.zeros(1, dim, ph, pw))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.type_embed = nn.Parameter(torch.zeros(1, 2, dim))
        nn.init.trunc_normal_(self.type_embed, std=0.02)

        # Soft-gated bias scale — init at 0.1 to break the cold-start trap
        # (init=0 with all-bg mask gives zero gradient, locking scale at 0).
        # No tanh (its zero-gradient peak at 0 reinforces the trap); instead
        # forward-time clamp(max=3.0) bounds effective bias to a safe range.
        # Per-head learnable so each head can independently weight mask prior.
        self.bias_scale = nn.Parameter(torch.ones(num_heads, 1, 1) * 0.1)

        kv_h = num_heads if use_mha else num_kv_heads
        self.blocks = nn.ModuleList([
            TransformerBlock(dim, num_heads, kv_h) for _ in range(num_blocks)
        ])
        self.norm = nn.LayerNorm(dim)

    def _mask_to_groups(self, mask, H, W):
        if mask is None:
            return None
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        if mask.shape[2:] != (H, W):
            mask = F.interpolate(mask.float(), (H, W), mode='nearest')
        return mask[:, 0].long()

    def forward(self, x_q, x_kv, mask=None):
        # Keep attention logits, additive bias, and softmax in fp32 for
        # numerical stability when mixed precision is enabled elsewhere.
        with torch.autocast(device_type='cuda', enabled=False):
            x_q = x_q.float()
            x_kv = x_kv.float()

            B, _, H, W = x_q.shape
            pos = F.interpolate(self.pos_embed.float(), (H, W),
                                mode='bilinear', align_corners=False)

            q_feat  = self.q_proj(x_q)  + pos
            kv_feat = self.kv_proj(x_kv)
            kv_feat = F.interpolate(kv_feat, (H, W),
                                    mode='bilinear', align_corners=False) + pos

            q_tok  = q_feat.flatten(2).transpose(1, 2)  + self.type_embed[:, 0].float()
            kv_tok = kv_feat.flatten(2).transpose(1, 2) + self.type_embed[:, 1].float()
            kv = torch.cat([q_tok, kv_tok], dim=1)  # self+cross KV

            # Construct the foreground prior once and share it across blocks.
            attn_bias = None
            g = self._mask_to_groups(mask, H, W)
            if g is not None and self.mask_bias > 0:
                gf = g.flatten(1)
                raw_bias = build_mask_attn_bias(
                    gf, torch.cat([gf, gf], dim=1), self.mask_bias,
                    suppress_cross=self.mask_suppress_cross)
                if raw_bias is not None:
                    scale = torch.clamp(self.bias_scale, max=3.0).float()  # [H, 1, 1]
                    attn_bias = raw_bias.float() * scale.unsqueeze(0)      # [B, H, Nq, Nkv]

            x = q_tok
            for blk in self.blocks:
                x = blk(x, kv, attn_bias)
            x = self.norm(x)
            return x.transpose(1, 2).reshape(B, -1, H, W)
