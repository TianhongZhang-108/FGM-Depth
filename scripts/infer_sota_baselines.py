#!/usr/bin/env python3
"""Run inference on KITTI Eigen test split using public SOTA baselines.

Supports two methods via official released weights:
    1. Monodepth2  (Godard et al. ICCV 2019)
    2. Lite-Mono   (Zhang et al. CVPR 2023)

Output layout (per method):
    {output_dir}/
        disp/
            0000_disp.npy   # original-image-resolution disparity (H_orig, W_orig), float32
            0001_disp.npy
            ...
            0696_disp.npy
        metadata.json       # method, weight, feed_w, feed_h, count, frame_list_md5, ...

Design notes:
- Both Monodepth2 and Lite-Mono official inference do NOT apply ImageNet
  normalization. We follow their pipeline exactly (PIL.ToTensor -> [0,1]).
- The disparity is interpolated to original image resolution (1242x375 typical)
  via bilinear, then disp_to_depth uses min_depth=0.1, max_depth=100 (their
  default). We save the raw (scaled) disparity; downstream evaluation will
  invert to depth and apply median scaling.
- Output disparity is "scaled_disp" in [1/100, 1/0.1] range; depth = 1 / disp.
  Same convention as Monodepth2 evaluate_depth.py.

Usage from the repository root:
    # Step 0: clone official repos (one-time) and download weights.
    #   git clone https://github.com/nianticlabs/monodepth2.git external/monodepth2
    #   git clone https://github.com/noahzn/Lite-Mono.git    external/Lite-Mono
    #   Place Monodepth2 weights (encoder.pth + depth.pth) in:
    #       external/monodepth2/models/mono_640x192/
    #   Place Lite-Mono weights (encoder.pth + depth.pth) in:
    #       external/Lite-Mono/weights/lite-mono_640x192/

    # Step 1: run Monodepth2
    python scripts/infer_sota_baselines.py \
        --method monodepth2 \
        --repo_root external/monodepth2 \
        --weights_dir external/monodepth2/models/mono_640x192 \
        --data_root data/kitti/raw \
        --split_file data/kitti/eigen/test_files.txt \
        --output_dir outputs/sota_disp/monodepth2

    # Step 2: run Lite-Mono
    python scripts/infer_sota_baselines.py \
        --method litemono \
        --model_variant lite-mono \
        --repo_root external/Lite-Mono \
        --weights_dir external/Lite-Mono/weights/lite-mono_640x192 \
        --data_root data/kitti/raw \
        --split_file data/kitti/eigen/test_files.txt \
        --output_dir outputs/sota_disp/litemono
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

# Match Monodepth2 / Lite-Mono official convention.
SOTA_MIN_DEPTH, SOTA_MAX_DEPTH = 0.1, 100.0


def disp_to_scaled(disp, min_depth=SOTA_MIN_DEPTH, max_depth=SOTA_MAX_DEPTH):
    """Monodepth2 disp_to_depth: maps sigmoid(disp) to scaled_disp."""
    min_disp = 1.0 / max_depth
    max_disp = 1.0 / min_depth
    return min_disp + (max_disp - min_disp) * disp


def parse_split_line(row, data_root):
    parts = row.strip().split()
    folder, frame_id, side = parts[:3]
    cam = 'image_02' if side == 'l' else 'image_03'
    img_path = os.path.join(
        data_root, folder, cam, 'data', f'{int(frame_id):010d}.png'
    )
    if not os.path.exists(img_path):
        alt = img_path[:-4] + '.jpg'
        if os.path.exists(alt):
            return alt
    return img_path


def file_md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 16), b''):
            h.update(chunk)
    return h.hexdigest()


# ------------------------- Monodepth2 adapter ------------------------- #

def load_monodepth2(repo_root, weights_dir, device):
    """Load Monodepth2 ResnetEncoder + DepthDecoder from official repo.

    Expects {weights_dir}/encoder.pth and {weights_dir}/depth.pth.
    Returns (encoder, decoder, feed_h, feed_w).
    """
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from networks.resnet_encoder import ResnetEncoder  # type: ignore
    from networks.depth_decoder import DepthDecoder    # type: ignore

    encoder_path = os.path.join(weights_dir, 'encoder.pth')
    decoder_path = os.path.join(weights_dir, 'depth.pth')
    enc_state = torch.load(encoder_path, map_location=device, weights_only=True)
    feed_h = int(enc_state.get('height', 192))
    feed_w = int(enc_state.get('width', 640))
    num_layers = int(enc_state.get('num_layers', 18))

    encoder = ResnetEncoder(num_layers, pretrained=False)
    enc_filtered = {k: v for k, v in enc_state.items() if k in encoder.state_dict()}
    encoder.load_state_dict(enc_filtered, strict=False)

    decoder = DepthDecoder(num_ch_enc=encoder.num_ch_enc, scales=range(4))
    dec_state = torch.load(decoder_path, map_location=device, weights_only=True)
    decoder.load_state_dict(dec_state)

    encoder.to(device).eval()
    decoder.to(device).eval()
    return ('monodepth2', encoder, decoder, feed_h, feed_w)


def run_monodepth2(model_tuple, pil_img, device):
    _, encoder, decoder, feed_h, feed_w = model_tuple
    orig_w, orig_h = pil_img.size
    img = pil_img.resize((feed_w, feed_h), Image.LANCZOS)
    x = transforms.ToTensor()(img).unsqueeze(0).to(device)  # NO ImageNet norm
    with torch.no_grad():
        feats = encoder(x)
        out = decoder(feats)
        disp = out[('disp', 0)]                              # in [0,1] (sigmoid)
        disp = F.interpolate(disp, size=(orig_h, orig_w),
                             mode='bilinear', align_corners=False)
    scaled_disp = disp_to_scaled(disp[0, 0]).cpu().numpy().astype(np.float32)
    return scaled_disp


# ------------------------- Lite-Mono adapter ------------------------- #

def load_litemono(repo_root, weights_dir, device, model_variant='lite-mono'):
    """Load Lite-Mono encoder + decoder from official repo.

    Expects {weights_dir}/encoder.pth and {weights_dir}/depth.pth.
    model_variant must match training: 'lite-mono', 'lite-mono-small',
    'lite-mono-tiny', 'lite-mono-8m'.
    """
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    # Official Lite-Mono layout: networks/depth_encoder.py defines the
    # LiteMono encoder (not litemono.py despite the name); networks/depth_decoder.py
    # defines DepthDecoder. Some forks rename the file. Try both.
    LiteMono = None
    DepthDecoder = None
    import_errors = []
    for enc_mod_name in ('networks.depth_encoder', 'networks.litemono'):
        try:
            mod = __import__(enc_mod_name, fromlist=['LiteMono'])
            LiteMono = getattr(mod, 'LiteMono')
            break
        except (ImportError, AttributeError) as e:
            import_errors.append(f'{enc_mod_name}: {e}')
    if LiteMono is None:
        try:
            from networks import LiteMono   # last-resort
        except ImportError as e:
            import_errors.append(f'networks: {e}')
            raise ImportError(
                'Could not locate LiteMono encoder class. Tried: '
                + ' | '.join(import_errors)
            )
    try:
        from networks.depth_decoder import DepthDecoder   # type: ignore
    except ImportError:
        from networks import DepthDecoder                 # type: ignore

    encoder_path = os.path.join(weights_dir, 'encoder.pth')
    decoder_path = os.path.join(weights_dir, 'depth.pth')
    enc_state = torch.load(encoder_path, map_location=device, weights_only=True)
    feed_h = int(enc_state.get('height', 192))
    feed_w = int(enc_state.get('width', 640))

    # Lite-Mono official weights are saved AFTER calling thop.profile(...) which
    # registers `total_ops` and `total_params` buffers on every module. Strip
    # them before loading or strict load will explode.
    def _strip_thop(sd):
        return {k: v for k, v in sd.items()
                if not k.endswith('.total_ops')
                and not k.endswith('.total_params')
                and k not in ('total_ops', 'total_params',
                              'height', 'width', 'use_stereo', 'frame_ids')}

    enc_state = _strip_thop(enc_state)

    encoder = LiteMono(model=model_variant, height=feed_h, width=feed_w)
    enc_filtered = {k: v for k, v in enc_state.items() if k in encoder.state_dict()}
    encoder.load_state_dict(enc_filtered, strict=False)

    decoder = DepthDecoder(num_ch_enc=encoder.num_ch_enc, scales=range(3))
    dec_state = torch.load(decoder_path, map_location=device, weights_only=True)
    dec_state = _strip_thop(dec_state)
    decoder.load_state_dict(dec_state, strict=False)

    encoder.to(device).eval()
    decoder.to(device).eval()
    return ('litemono', encoder, decoder, feed_h, feed_w)


def run_litemono(model_tuple, pil_img, device):
    _, encoder, decoder, feed_h, feed_w = model_tuple
    orig_w, orig_h = pil_img.size
    img = pil_img.resize((feed_w, feed_h), Image.LANCZOS)
    x = transforms.ToTensor()(img).unsqueeze(0).to(device)  # NO ImageNet norm
    with torch.no_grad():
        feats = encoder(x)
        out = decoder(feats)
        disp = out[('disp', 0)]
        disp = F.interpolate(disp, size=(orig_h, orig_w),
                             mode='bilinear', align_corners=False)
    scaled_disp = disp_to_scaled(disp[0, 0]).cpu().numpy().astype(np.float32)
    return scaled_disp


# ------------------------- main loop ------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True, choices=['monodepth2', 'litemono'])
    ap.add_argument('--repo_root', required=True,
                    help='Path to cloned official repo (added to sys.path).')
    ap.add_argument('--weights_dir', required=True,
                    help='Directory containing encoder.pth and depth.pth.')
    ap.add_argument('--model_variant', default='lite-mono',
                    help='Lite-Mono only: lite-mono | lite-mono-small | '
                         'lite-mono-tiny | lite-mono-8m.')
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--split_file', required=True)
    ap.add_argument('--output_dir', required=True)
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(os.path.join(args.output_dir, 'disp'), exist_ok=True)

    if args.method == 'monodepth2':
        model = load_monodepth2(args.repo_root, args.weights_dir, device)
        run_fn = run_monodepth2
    else:
        model = load_litemono(args.repo_root, args.weights_dir, device,
                              model_variant=args.model_variant)
        run_fn = run_litemono
    method, _, _, feed_h, feed_w = model
    print(f'[load] {method} feed={feed_w}x{feed_h} on {device}')

    with open(args.split_file) as f:
        rows = [l.strip() for l in f if l.strip()]
    print(f'[info] processing {len(rows)} frames')

    t0 = time.time()
    n_ok, n_missing = 0, 0
    for idx, row in enumerate(rows):
        img_path = parse_split_line(row, args.data_root)
        if not os.path.exists(img_path):
            print(f'[skip] missing image: {img_path}')
            n_missing += 1
            continue
        pil_img = Image.open(img_path).convert('RGB')
        disp = run_fn(model, pil_img, device)
        np.save(os.path.join(args.output_dir, 'disp', f'{idx:04d}_disp.npy'), disp)
        n_ok += 1
        if (idx + 1) % 50 == 0 or (idx + 1) == len(rows):
            elapsed = time.time() - t0
            print(f'[{idx + 1}/{len(rows)}] elapsed={elapsed:.1f}s '
                  f'speed={(idx + 1) / max(elapsed, 1e-6):.2f} fps')

    meta = {
        'method': args.method,
        'model_variant': args.model_variant if args.method == 'litemono' else None,
        'repo_root': args.repo_root,
        'weights_dir': args.weights_dir,
        'encoder_md5': file_md5(os.path.join(args.weights_dir, 'encoder.pth')),
        'decoder_md5': file_md5(os.path.join(args.weights_dir, 'depth.pth')),
        'feed_h': feed_h,
        'feed_w': feed_w,
        'min_depth': SOTA_MIN_DEPTH,
        'max_depth': SOTA_MAX_DEPTH,
        'imagenet_normalize': False,
        'split_file': args.split_file,
        'data_root': args.data_root,
        'n_frames_total': len(rows),
        'n_frames_saved': n_ok,
        'n_frames_missing': n_missing,
        'note': 'disparity saved is scaled_disp in [1/100, 1/0.1]; depth = 1/disp.',
    }
    with open(os.path.join(args.output_dir, 'metadata.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    print(f'[done] saved {n_ok} disp.npy files in {args.output_dir}/disp/')
    print(f'[done] metadata: {args.output_dir}/metadata.json')


if __name__ == '__main__':
    main()
