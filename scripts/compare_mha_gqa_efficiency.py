#!/usr/bin/env python3
"""Table 8: MHA/GQA parameter counts and analytical attention MACs."""

import argparse
import copy
import gc
import json
import math
from collections import OrderedDict
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import yaml

from models.depth_net import DepthNet

MODEL_MATCH_KEYS = (
    "encoder", "gqa_dim", "num_blocks", "num_heads", "use_mask_head",
    "img_size", "norm", "mask_bias", "mask_suppress_cross",
)

MAJOR_PREFIXES = OrderedDict([
    ("encoder", ("encoder.",)),
    ("bottleneck", ("bottleneck.",)),
    ("decoder", ("decoder.",)),
    ("mask_head", ("mask_head.",)),
])

PROJECTION_ALIASES = {
    "q": ("q_proj", "to_q", "query"),
    "k": ("k_proj", "to_k", "key"),
    "v": ("v_proj", "to_v", "value"),
    "o": ("out_proj", "o_proj", "proj", "to_out"),
}


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must contain a mapping: {path}")
    return cfg


def build_model(cfg, variant):
    if variant not in ("gqa", "mha"):
        raise ValueError(f"Unknown variant: {variant}")

    num_heads = int(cfg.get("num_heads", 8))
    if variant == "mha":
        use_mha = True
        attn_type = "mha"
        num_kv_heads = num_heads
    else:
        use_mha = False
        attn_type = "gqa"
        num_kv_heads = int(cfg.get("num_kv_heads", 2))

    return DepthNet(
        pretrained=False,
        encoder=cfg.get("encoder", "resnet50"),
        gqa_dim=int(cfg.get("gqa_dim", 256)),
        num_blocks=int(cfg.get("num_blocks", 6)),
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        mask_bias=float(cfg.get("mask_bias", 3.0)),
        mask_suppress_cross=bool(cfg.get("mask_suppress_cross", True)),
        use_mask_head=bool(cfg.get("use_mask_head", True)),
        img_size=tuple(cfg.get("img_size", [192, 640])),
        norm=cfg.get("norm", "gn"),
        use_mha=use_mha,
        attn_type=attn_type,
    )


def validate_configs(gqa_cfg, mha_cfg):
    diffs = []
    for key in MODEL_MATCH_KEYS:
        gv = gqa_cfg.get(key)
        mv = mha_cfg.get(key, gv)
        if gv != mv:
            diffs.append((key, gv, mv))
    if diffs:
        lines = ["MHA and GQA configs differ in architecture-affecting fields:"]
        lines += [f"  - {k}: GQA={g!r}, MHA={m!r}" for k, g, m in diffs]
        raise ValueError("\n".join(lines))


def count_unique_params(parameters):
    seen, total, trainable = set(), 0, 0
    for p in parameters:
        if id(p) in seen:
            continue
        seen.add(id(p))
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
    return total, trainable


def summarize_major_groups(model):
    total, total_trainable = count_unique_params(model.parameters())
    groups, assigned_ids = OrderedDict(), set()

    for group, prefixes in MAJOR_PREFIXES.items():
        params = []
        for name, p in model.named_parameters():
            if any(name.startswith(prefix) for prefix in prefixes):
                params.append(p)
                assigned_ids.add(id(p))
        n, nt = count_unique_params(params)
        groups[group] = {
            "params": n,
            "trainable_params": nt,
            "params_m": n / 1e6,
            "share_percent": 100.0 * n / total if total else 0.0,
        }

    other_params = [p for p in model.parameters() if id(p) not in assigned_ids]
    n, nt = count_unique_params(other_params)
    groups["others"] = {
        "params": n,
        "trainable_params": nt,
        "params_m": n / 1e6,
        "share_percent": 100.0 * n / total if total else 0.0,
    }
    groups["total"] = {
        "params": total,
        "trainable_params": total_trainable,
        "params_m": total / 1e6,
        "share_percent": 100.0,
    }
    groups["non_encoder"] = {
        "params": total - groups["encoder"]["params"],
        "trainable_params": total_trainable - groups["encoder"]["trainable_params"],
        "params_m": (total - groups["encoder"]["params"]) / 1e6,
        "share_percent": 100.0 * (total - groups["encoder"]["params"]) / total,
    }
    return groups


def get_child_module_by_alias(module, aliases):
    for attr in aliases:
        child = getattr(module, attr, None)
        if isinstance(child, nn.Module) and any(True for _ in child.parameters(recurse=True)):
            return attr, child
    return None, None


def discover_attention_projections(model):
    discovered, used_ids = [], set()
    for module_name, module in model.named_modules():
        q_name, q_mod = get_child_module_by_alias(module, PROJECTION_ALIASES["q"])
        k_name, k_mod = get_child_module_by_alias(module, PROJECTION_ALIASES["k"])
        v_name, v_mod = get_child_module_by_alias(module, PROJECTION_ALIASES["v"])
        if not (q_mod and k_mod and v_mod):
            continue
        o_name, o_mod = get_child_module_by_alias(module, PROJECTION_ALIASES["o"])

        candidate_ids = {
            id(p)
            for sub in (q_mod, k_mod, v_mod, o_mod)
            if sub is not None
            for p in sub.parameters(recurse=True)
        }
        if not candidate_ids or candidate_ids.issubset(used_ids):
            continue

        row = {
            "module": module_name or "<root>",
            "q_attr": q_name, "k_attr": k_name,
            "v_attr": v_name, "o_attr": o_name,
        }
        for key, sub in (("q", q_mod), ("k", k_mod), ("v", v_mod), ("o", o_mod)):
            row[f"{key}_params"] = 0 if sub is None else count_unique_params(sub.parameters())[0]
        row["total_params"] = sum(row[f"{k}_params"] for k in ("q", "k", "v", "o"))
        discovered.append(row)
        used_ids.update(candidate_ids)

    return {
        "num_attention_modules": len(discovered),
        "q_params": sum(x["q_params"] for x in discovered),
        "k_params": sum(x["k_params"] for x in discovered),
        "v_params": sum(x["v_params"] for x in discovered),
        "o_params": sum(x["o_params"] for x in discovered),
        "total_params": sum(x["total_params"] for x in discovered),
        "modules": discovered,
    }


def analytical_attention_cost(cfg, variant):
    height, width = map(int, cfg.get("img_size", [192, 640]))
    dim = int(cfg.get("gqa_dim", 256))
    num_heads = int(cfg.get("num_heads", 8))
    num_blocks = int(cfg.get("num_blocks", 6))
    num_kv_heads = num_heads if variant == "mha" else int(cfg.get("num_kv_heads", 2))
    if dim % num_heads != 0:
        raise ValueError("gqa_dim must be divisible by num_heads")

    h32, w32 = math.ceil(height / 32), math.ceil(width / 32)
    nq, nkv = h32 * w32, 2 * h32 * w32
    head_dim = dim // num_heads
    kv_dim = num_kv_heads * head_dim

    q_macs = nq * dim * dim
    k_macs = nkv * dim * kv_dim
    v_macs = nkv * dim * kv_dim
    o_macs = nq * dim * dim
    projection_macs = q_macs + k_macs + v_macs + o_macs

    # Same for MHA and this GQA implementation because K/V are expanded
    # before QK^T and AV.
    qk_macs = num_heads * nq * nkv * head_dim
    av_macs = num_heads * nq * nkv * head_dim
    matmul_macs = qk_macs + av_macs

    return {
        "img_size": [height, width], "h32": h32, "w32": w32,
        "nq": nq, "nkv": nkv, "dim": dim,
        "num_heads": num_heads, "num_kv_heads": num_kv_heads,
        "head_dim": head_dim, "kv_dim": kv_dim, "num_blocks": num_blocks,
        "per_block": {
            "q_projection_macs": q_macs,
            "k_projection_macs": k_macs,
            "v_projection_macs": v_macs,
            "o_projection_macs": o_macs,
            "projection_macs": projection_macs,
            "qk_matmul_macs": qk_macs,
            "av_matmul_macs": av_macs,
            "attention_matmul_macs": matmul_macs,
            "projection_plus_matmul_macs": projection_macs + matmul_macs,
        },
        "all_blocks": {
            "projection_macs": projection_macs * num_blocks,
            "attention_matmul_macs": matmul_macs * num_blocks,
            "projection_plus_matmul_macs": (projection_macs + matmul_macs) * num_blocks,
        },
    }


def percent_reduction(gqa, mha):
    return None if mha == 0 else 100.0 * (mha - gqa) / mha


def print_major_param_table(mha_groups, gqa_groups):
    print("\n[params] MHA vs GQA")
    header = f"{'Group':<18}{'MHA Params':>14}{'GQA Params':>14}{'Saved':>14}{'Reduction':>12}"
    print(header)
    print("-" * len(header))
    for group in ("total", "encoder", "non_encoder", "bottleneck", "decoder", "mask_head", "others"):
        mha, gqa = mha_groups[group]["params"], gqa_groups[group]["params"]
        reduction = percent_reduction(gqa, mha) or 0.0
        print(f"{group:<18}{mha/1e6:>13.3f}M{gqa/1e6:>13.3f}M{(mha-gqa)/1e6:>13.3f}M{reduction:>11.2f}%")


def print_projection_summary(mha_proj, gqa_proj):
    print("\n[params] Dynamically discovered attention projections")
    if mha_proj["num_attention_modules"] == 0 or gqa_proj["num_attention_modules"] == 0:
        print("WARNING: Q/K/V modules were not discovered. Extend PROJECTION_ALIASES after inspecting model.named_modules().")
        return
    header = f"{'Projection':<12}{'MHA':>14}{'GQA':>14}{'Saved':>14}{'Reduction':>12}"
    print(header)
    print("-" * len(header))
    for key, label in (("q_params", "Q"), ("k_params", "K"), ("v_params", "V"),
                       ("o_params", "O"), ("total_params", "Q/K/V/O")):
        mha, gqa = mha_proj[key], gqa_proj[key]
        reduction = percent_reduction(gqa, mha) or 0.0
        print(f"{label:<12}{mha:>14,}{gqa:>14,}{mha-gqa:>14,}{reduction:>11.2f}%")
    print(f"Discovered MHA attention modules: {mha_proj['num_attention_modules']}")
    print(f"Discovered GQA attention modules: {gqa_proj['num_attention_modules']}")


def print_compute_summary(mha_cost, gqa_cost):
    print("\n[compute] Analytical attention MACs")
    header = f"{'Item':<34}{'MHA':>14}{'GQA':>14}{'Reduction':>12}"
    print(header)
    print("-" * len(header))
    rows = [
        ("Projection MACs / block", mha_cost["per_block"]["projection_macs"], gqa_cost["per_block"]["projection_macs"]),
        ("Attention matmul MACs / block", mha_cost["per_block"]["attention_matmul_macs"], gqa_cost["per_block"]["attention_matmul_macs"]),
        ("Projection + matmul / block", mha_cost["per_block"]["projection_plus_matmul_macs"], gqa_cost["per_block"]["projection_plus_matmul_macs"]),
        ("Projection MACs / all blocks", mha_cost["all_blocks"]["projection_macs"], gqa_cost["all_blocks"]["projection_macs"]),
        ("Projection + matmul / all blocks", mha_cost["all_blocks"]["projection_plus_matmul_macs"], gqa_cost["all_blocks"]["projection_plus_matmul_macs"]),
    ]
    for label, mha, gqa in rows:
        reduction = percent_reduction(gqa, mha) or 0.0
        print(f"{label:<34}{mha/1e6:>13.3f}M{gqa/1e6:>13.3f}M{reduction:>11.2f}%")
    print("Note: QK^T and AV MACs are identical because K/V heads are expanded before the attention matmuls.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/kitti/fgm_depth_192x640.yaml")
    p.add_argument("--mha_config", default=None)
    p.add_argument("--json_out", default=None)
    p.add_argument("--device", choices=["cpu"], default="cpu",
                   help="Parameter counts and analytical MACs are computed on CPU.")
    args = p.parse_args()

    gqa_cfg = load_yaml(args.config)
    mha_cfg = load_yaml(args.mha_config) if args.mha_config else copy.deepcopy(gqa_cfg)
    validate_configs(gqa_cfg, mha_cfg)

    img_size = tuple(gqa_cfg.get("img_size", [192, 640]))
    print(f"[config] GQA: {args.config}")
    print(f"[config] MHA: {args.mha_config or 'derived from GQA config'}")
    print(f"[config] img_size={img_size}, dim={gqa_cfg.get('gqa_dim', 256)}, blocks={gqa_cfg.get('num_blocks', 6)}, Hq={gqa_cfg.get('num_heads', 8)}, Hkv={gqa_cfg.get('num_kv_heads', 2)}")

    gqa_model, mha_model = build_model(gqa_cfg, "gqa"), build_model(mha_cfg, "mha")
    gqa_groups, mha_groups = summarize_major_groups(gqa_model), summarize_major_groups(mha_model)
    gqa_proj, mha_proj = discover_attention_projections(gqa_model), discover_attention_projections(mha_model)

    print_major_param_table(mha_groups, gqa_groups)
    print_projection_summary(mha_proj, gqa_proj)
    gqa_cost, mha_cost = analytical_attention_cost(gqa_cfg, "gqa"), analytical_attention_cost(mha_cfg, "mha")
    print_compute_summary(mha_cost, gqa_cost)

    del gqa_model, mha_model
    gc.collect()

    result = {
        "config": {
            "gqa_path": args.config, "mha_path": args.mha_config,
            "img_size": list(img_size),
            "gqa_dim": int(gqa_cfg.get("gqa_dim", 256)),
            "num_blocks": int(gqa_cfg.get("num_blocks", 6)),
            "num_heads": int(gqa_cfg.get("num_heads", 8)),
            "num_kv_heads_gqa": int(gqa_cfg.get("num_kv_heads", 2)),
            "num_kv_heads_mha": int(mha_cfg.get("num_heads", 8)),
        },
        "params": {
            "mha_major_groups": mha_groups, "gqa_major_groups": gqa_groups,
            "mha_attention_projections": mha_proj,
            "gqa_attention_projections": gqa_proj,
        },
        "compute": {"mha": mha_cost, "gqa": gqa_cost},
    }
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[info] wrote JSON result to {out}")


if __name__ == "__main__":
    main()
