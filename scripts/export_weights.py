#!/usr/bin/env python3
"""Export only depth-network tensors for distribution; no training metadata."""
import argparse
from pathlib import Path
import sys

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.checkpoints import build_depth_model, select_depth_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--use_ema", action="store_true", help="Select explicitly stored EMA weights")
    parser.add_argument("--trusted_legacy_checkpoint", action="store_true",
                        help="Allow pickle for a legacy checkpoint you created and trust")
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve() == args.checkpoint.resolve():
        parser.error("Choose a new output path; existing files are never overwritten.")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    checkpoint = torch.load(args.checkpoint, map_location="cpu",
                            weights_only=not args.trusted_legacy_checkpoint)
    model = build_depth_model(config)
    state = select_depth_state(checkpoint, args.use_ema)
    model.load_state_dict(state, strict=True)
    # Clone the selected tensors (not model.state_dict()) to avoid extra metadata,
    # shared storage, and dtype conversion. No configuration or path is serialized.
    output = {key: tensor.detach().cpu().clone() for key, tensor in state.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as file:
        torch.save(output, file)
    print(f"Exported {len(output)} tensors to {args.output}")


if __name__ == "__main__":
    main()
