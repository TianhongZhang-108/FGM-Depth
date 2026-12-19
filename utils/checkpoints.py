"""Shared inference model construction and tensor-only checkpoint loading."""

from collections.abc import Mapping

import torch

from models.depth_net import DepthNet


def build_depth_model(config):
    """Construct the configured depth network without downloading encoder weights."""
    return DepthNet(
        pretrained=False,
        encoder=config.get("encoder", "resnet50"),
        gqa_dim=config.get("gqa_dim", 256),
        num_blocks=config.get("num_blocks", 6),
        num_heads=config.get("num_heads", 8),
        num_kv_heads=config.get("num_kv_heads", 2),
        mask_bias=config.get("mask_bias", 0.5),
        mask_suppress_cross=config.get("mask_suppress_cross", False),
        use_mask_head=config.get("use_mask_head", True),
        img_size=tuple(config.get("img_size", [192, 640])),
        norm=config.get("norm", "gn"),
        use_mha=config.get("use_mha", False),
        attn_type=config.get("attn_type", "gqa"),
    )


def select_depth_state(checkpoint, use_ema=False):
    """Select full depth weights; strip only a leading DDP module prefix."""
    if not isinstance(checkpoint, Mapping):
        raise TypeError("Expected a checkpoint mapping.")
    if use_ema:
        if "raw_depth_sd" in checkpoint:
            state = checkpoint.get("depth_net_state_dict")
        elif "ema_shadow" in checkpoint:
            # Legacy checkpoints may store only trainable EMA parameters.
            base = checkpoint.get("depth_net_state_dict", {})
            state = {**base, **checkpoint["ema_shadow"]}
        else:
            raise ValueError("No explicit EMA state found; omit --use_ema for exported weights.")
    else:
        state = checkpoint.get("raw_depth_sd", checkpoint.get("depth_net_state_dict", checkpoint))
    if not isinstance(state, Mapping) or not state:
        raise TypeError("Expected a nonempty depth state dictionary.")
    result = {}
    for key, value in state.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise TypeError("Depth state dictionary must contain only named tensors.")
        name = key.removeprefix("module.")
        if name in result:
            raise ValueError(f"Duplicate parameter name after DDP prefix removal: {name}")
        result[name] = value
    return result


def load_depth_model(config, checkpoint_path, device, use_ema=False):
    """Load a tensor-only or compatible training checkpoint with exact key matching."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = build_depth_model(config)
    model.load_state_dict(select_depth_state(checkpoint, use_ema), strict=True)
    return model.to(device).eval()
