#!/usr/bin/env python3
"""Train FGM-Depth with self-supervised photometric supervision.

Supports single-process training and DistributedDataParallel (torchrun),
gradient accumulation, optional automatic mixed precision, EMA, and cosine
learning-rate scheduling with warm-up.

Examples:
  Single GPU:  python train.py --config configs/kitti/fgm_depth_192x640.yaml
  Two GPUs:    torchrun --standalone --nproc_per_node=2 train.py \
                   --config configs/kitti/fgm_depth_192x640.yaml
"""

import os, time, argparse, random, math, contextlib
import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.amp import autocast, GradScaler
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # TensorBoard logging is optional for training.
    SummaryWriter = None
from tqdm import tqdm

from datasets.kitti import KITTITripletDataset
from models.depth_net import DepthNet
from models.pose_net import PoseNet
from losses.photometric import SSIM, compute_photometric_loss


def dice_loss(logits, targets, eps=1.0):
    """Binary Dice loss with Laplace smoothing in full precision."""
    with torch.autocast(device_type='cuda', enabled=False):
        logits = logits.float()
        targets = targets.float()
        probs = torch.sigmoid(logits)
        inter = (probs * targets).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
        dice = (2.0 * inter + eps) / (union + eps)
        return (1.0 - dice).mean()


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------

def make_optimizer(models, lr, weight_decay, bias_scale_lr_mult=10.0):
    """Exclude bias, norm, and embedding params from weight decay.
    bias_scale gets its own param group with higher LR (single sensitive scalar
    per head; main LR is too slow for it to escape init=0.1 neighbourhood).
    """
    decay, no_decay, scale_params = [], [], []
    for m in models:
        for name, p in m.named_parameters():
            if not p.requires_grad:
                continue
            if 'bias_scale' in name:
                scale_params.append(p)
            elif any(k in name for k in ('bias', 'norm', 'bn', 'LayerNorm',
                                          'pos_embed', 'type_embed')):
                no_decay.append(p)
            else:
                decay.append(p)
    groups = [
        {'params': decay,    'weight_decay': weight_decay, 'lr_scale': 1.0},
        {'params': no_decay, 'weight_decay': 0.0,          'lr_scale': 1.0},
    ]
    if scale_params:
        groups.append({'params': scale_params, 'weight_decay': 0.0,
                       'lr_scale': float(bias_scale_lr_mult)})
    return torch.optim.AdamW(groups, lr=lr)


# ---------------------------------------------------------------------------
# LR schedule
# ---------------------------------------------------------------------------

def cosine_lr(step, warmup, total, min_lr, base_lr):
    if step < warmup:
        return base_lr * step / max(1, warmup)
    t = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * t))


def set_lr(optimizer, lr):
    """Respect per-group lr_scale (used to give bias_scale a higher LR)."""
    for g in optimizer.param_groups:
        g['lr'] = lr * g.get('lr_scale', 1.0)


# ---------------------------------------------------------------------------
# EMA
# ---------------------------------------------------------------------------

class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {n: p.data.clone() for n, p in model.named_parameters() if p.requires_grad}

    def update(self, model):
        for n, p in model.named_parameters():
            if p.requires_grad and n in self.shadow:
                self.shadow[n] = (1 - self.decay) * p.data + self.decay * self.shadow[n]


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def _make_sync_ctx(depth_net, pose_net, is_last_micro):
    """Return a context that suppresses DDP gradient all-reduce on
    intermediate micro-steps of gradient accumulation. On the boundary step,
    gradients are synchronized normally. Falls back to nullcontext for
    non-DDP models so the same call site works on single-GPU runs.
    """
    if is_last_micro:
        return contextlib.nullcontext()
    stack = contextlib.ExitStack()
    for net in (depth_net, pose_net):
        if hasattr(net, 'no_sync'):
            stack.enter_context(net.no_sync())
    return stack


def _all_ranks_finite(value, device):
    """Return True only when every distributed worker reports finite values."""
    finite = torch.isfinite(value.detach()).all().to(device=device, dtype=torch.int32)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    return bool(finite.item())


def _zero_loss_from_outputs(outputs, *extra_tensors):
    """Build a finite zero loss connected to every model output.

    DDP expects a backward pass after each synchronized forward. If a loss is
    rejected, this zero-valued backward completes the reducer safely before
    the current accumulation cycle is discarded.
    """
    terms = []
    tensors = list(outputs.values()) + list(extra_tensors)
    for tensor in tensors:
        if torch.is_tensor(tensor) and tensor.requires_grad and tensor.numel() > 0:
            finite_values = torch.where(
                torch.isfinite(tensor), tensor, torch.zeros_like(tensor)
            )
            terms.append(finite_values.reshape(-1)[0] * 0.0)
    if not terms:
        return None
    return torch.stack(terms).sum()


def train_one_epoch(depth_net, pose_net, optimizer, scaler, dataloader,
                    device, epoch, cfg, writer, ssim, global_step, ema=None):
    """One training epoch with optional gradient accumulation.

    global_step counts *effective optimizer steps* (one per accum_steps
    micro-batches), so LR schedule, EMA cadence and TensorBoard x-axis stay
    invariant under accumulation — i.e. accum_steps=1 reproduces the
    pre-accumulation behaviour byte-for-byte, and accum_steps=N makes one
    effective step equivalent to a single forward at N x batch_size.

    Under fp32 (amp=false) the GradScaler is a no-op pass-through, so we
    keep the same call structure for both AMP and fp32 paths; explicit
    isfinite checks on loss and grad_norm replace the implicit NaN
    detection that the AMP scaler used to provide.
    """
    depth_net.train()
    pose_net.train()

    steps_per_epoch = len(dataloader)
    accum_steps = max(1, int(cfg.get('accum_steps', 1)))
    # Use floor: this matches the actual number of optimizer steps taken per
    # epoch (the trailing partial cycle is dropped via zero_grad at the next
    # epoch's first batch). ceil would overcount by up to accum_steps-1 per
    # epoch and slightly stretch the cosine LR schedule.
    effective_steps_per_epoch = steps_per_epoch // accum_steps
    total_effective_steps = cfg['epochs'] * effective_steps_per_epoch
    is_main = cfg.get('rank', 0) == 0
    log_freq = cfg.get('log_freq', 100)
    amp_enabled = bool(cfg.get('amp', True) and device.type == 'cuda')
    max_grad_norm = float(cfg.get('grad_clip', 1.0))

    it = tqdm(dataloader, desc=f"E{epoch}", leave=False) if is_main else dataloader

    totals = dict(loss=0, photo=0, smooth=0, mask=0)
    micro_step = 0
    cur_lr = cfg['lr']
    optimizer.zero_grad(set_to_none=True)

    for batch_idx, data in enumerate(it):
        # LR is updated on the *entry* of each accumulation cycle so it
        # applies uniformly to all micro-batches that contribute to one
        # optimizer step.
        if micro_step == 0:
            cur_lr = cosine_lr(global_step, cfg['warmup_steps'],
                               total_effective_steps,
                               cfg.get('min_lr', 1e-6), cfg['lr'])
            set_lr(optimizer, cur_lr)

        batch = [
            d.to(device) if isinstance(d, torch.Tensor) else d for d in data
        ]
        if len(batch) == 5:
            prev, ref, nxt, do_flip, ref_mask = batch
            intrinsics = None
        elif len(batch) == 6:
            prev, ref, nxt, do_flip, ref_mask, intrinsics = batch
        else:
            raise ValueError(f"Unexpected training batch length: {len(batch)}")

        # accum_steps=1 → every batch is a boundary (drops into the legacy
        # per-batch step path). Otherwise, only every accum_steps-th batch
        # triggers the optimizer step + DDP gradient sync.
        is_last_micro = (micro_step + 1) == accum_steps

        with _make_sync_ctx(depth_net, pose_net, is_last_micro):
            with autocast('cuda', enabled=amp_enabled):
                # Attention warm-up: mask head trains from epoch 1 via BCE loss,
                # but its predictions don't influence attention until mask_warmup_epochs.
                # This prevents noisy early masks from corrupting attention routing.
                use_mask_attn = (epoch >= cfg.get('mask_warmup_epochs', 5))
                outputs = depth_net(ref, mask=None, use_mask_attn=use_mask_attn)
                pose_prev = pose_net(ref, prev)
                pose_next = pose_net(ref, nxt)

                loss_photo, loss_smooth = compute_photometric_loss(
                    outputs, ref, prev, nxt, pose_prev, pose_next, ssim,
                    do_flip=do_flip, intrinsics=intrinsics)
                loss = loss_photo + cfg['smooth_weight'] * loss_smooth

                # Mask head auxiliary loss — weighted BCE + Dice.
                mask_loss = torch.tensor(0.0, device=device)
                if cfg.get('use_mask_head') and ('mask_logits', 0) in outputs:
                    logits = outputs[('mask_logits', 0)]
                    gt = F.interpolate((ref_mask > 0).float(),
                                       logits.shape[2:], mode='nearest')
                    pw = torch.tensor(cfg.get('mask_pos_weight', 10.0),
                                      device=device)
                    bce = F.binary_cross_entropy_with_logits(logits, gt,
                                                             pos_weight=pw)
                    dl = dice_loss(logits, gt)
                    dice_w = cfg.get('mask_dice_weight', 1.0)
                    mask_loss = cfg['mask_weight'] * (bce + dice_w * dl)
                    loss = loss + mask_loss

                # Scale by 1/accum_steps so that summing gradients across
                # accum_steps micro-batches is mathematically equivalent to
                # averaging gradients of a single forward at the larger
                # effective batch (BN is frozen, so this equivalence is exact).
                loss_for_backward = loss / accum_steps

            # Defensive NaN/Inf guard with detailed diagnostics. We discard
            # the entire accumulation cycle (zero grads, reset counter) on
            # any non-finite micro-step rather than risk a partially-poisoned
            # gradient survive to the optimizer step.
            if not _all_ranks_finite(loss_for_backward, device):
                if is_main:
                    diag_msgs = []
                    for k in (('disp', 0), ('disp', 1), ('disp', 2), ('disp', 3)):
                        if k in outputs:
                            v = outputs[k]
                            nan_frac = (~torch.isfinite(v)).float().mean().item()
                            if nan_frac > 0:
                                diag_msgs.append(
                                    f"{k}:nan_frac={nan_frac:.2%},"
                                    f"min={v.float().min().item():.2e},"
                                    f"max={v.float().max().item():.2e}")
                    if ('mask_logits', 0) in outputs:
                        v = outputs[('mask_logits', 0)]
                        if not torch.isfinite(v).all():
                            diag_msgs.append(
                                f"mask_logits:nan_frac="
                                f"{(~torch.isfinite(v)).float().mean().item():.2%}")
                    if not torch.isfinite(pose_prev).all():
                        diag_msgs.append("pose_prev:nan")
                    if not torch.isfinite(pose_next).all():
                        diag_msgs.append("pose_next:nan")
                    diag_str = " | ".join(diag_msgs) if diag_msgs \
                        else "no upstream NaN found (issue is in loss math)"
                    print(f"  [warn] non-finite loss at step {global_step} "
                          f"micro={micro_step} "
                          f"(photo={loss_photo.item():.4f}, "
                          f"smooth={loss_smooth.item():.4f}, "
                          f"mask={mask_loss.item():.4f}); "
                          f"resetting accumulation cycle")
                    print(f"    [diag] {diag_str}")
                # Complete the DDP reducer's forward/backward lifecycle with
                # a finite zero gradient before discarding the accumulation
                # cycle. This prevents the next DDP forward from seeing an
                # unfinished reduction after a rejected batch.
                zero_loss = _zero_loss_from_outputs(
                    outputs, pose_prev, pose_next
                )
                if zero_loss is not None:
                    zero_loss.backward()
                optimizer.zero_grad(set_to_none=True)
                # Do NOT advance global_step here: a NaN-loss skip is a
                # *mid-cycle abort* (no full accumulation cycle was processed
                # and no optimizer step happened), so it must NOT advance the
                # cosine LR schedule. The grad_norm skip path below is
                # different: it fires at the accumulation boundary after a
                # full cycle of micro-steps, so advancing global_step there
                # correctly represents a "step happened, update rejected"
                # event. Mixing the two would systematically run the LR
                # ahead of actual training progress on NaN-heavy epochs.
                micro_step = 0
                continue

            # Backward. Under amp=false the scaler is a disabled no-op, but
            # routing both paths through scaler.scale keeps AMP behaviour
            # bit-identical to the pre-accumulation baseline.
            if amp_enabled:
                scaler.scale(loss_for_backward).backward()
            else:
                loss_for_backward.backward()

        # Accumulate metrics on the *un-scaled* loss values, so logged
        # numbers remain comparable across different accum_steps settings.
        for k, v in (('loss', loss), ('photo', loss_photo),
                     ('smooth', loss_smooth), ('mask', mask_loss)):
            totals[k] += v.item()

        if not is_last_micro:
            micro_step += 1
            continue

        # === Optimizer step at the accumulation boundary ===
        if amp_enabled:
            scaler.unscale_(optimizer)
        grad_norm = nn.utils.clip_grad_norm_(
            list(depth_net.parameters()) + list(pose_net.parameters()),
            max_grad_norm)

        # Explicit non-finite gradient check. With amp=true the scaler's
        # internal infcheck already handles this; with amp=false we must
        # check ourselves or risk poisoning the optimizer's running moments.
        # In either case, if we skip optimizer.step, we must still call
        # scaler.update() (PyTorch convention) so the loss scale decays.
        if not torch.isfinite(grad_norm):
            if is_main:
                print(f"  [warn] non-finite grad_norm at step {global_step}; "
                      f"skipping optimizer step")
            if amp_enabled:
                scaler.update()
            optimizer.zero_grad(set_to_none=True)
            micro_step = 0
            global_step += 1
            continue

        if amp_enabled:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        # EMA decay=0.999 is calibrated per optimizer step. Updating once
        # per *effective* step (not per micro-step) keeps the EMA trajectory
        # identical to a true bs=N*accum run.
        if ema is not None:
            _dm = depth_net.module if hasattr(depth_net, 'module') else depth_net
            ema.update(_dm)

        # Per-effective-step logging. global_step has not yet been
        # incremented for this step, so the x-axis is contiguous.
        if is_main and global_step % log_freq == 0 and writer:
            writer.add_scalar('train/loss',      loss.item(),         global_step)
            writer.add_scalar('train/photo',     loss_photo.item(),   global_step)
            writer.add_scalar('train/smooth',    loss_smooth.item(),  global_step)
            writer.add_scalar('train/mask',      mask_loss.item(),    global_step)
            writer.add_scalar('train/lr',        cur_lr,              global_step)
            writer.add_scalar('train/grad_norm', grad_norm.item(),    global_step)

            # Diagnostics: bias_scale growth and fg_fraction — the two key
            # signals for whether mask guidance is actually engaging.
            _dnet = depth_net.module if hasattr(depth_net, 'module') else depth_net
            if hasattr(_dnet, 'bottleneck') and hasattr(_dnet.bottleneck, 'bias_scale'):
                bs = _dnet.bottleneck.bias_scale.detach()
                writer.add_scalar('diag/bias_scale_mean', bs.mean().item(), global_step)
                writer.add_scalar('diag/bias_scale_max',  bs.max().item(),  global_step)
                writer.add_scalar('diag/bias_scale_min',  bs.min().item(),  global_step)
            if cfg.get('use_mask_head') and ('mask_logits', 0) in outputs:
                with torch.no_grad():
                    fg = (torch.sigmoid(outputs[('mask_logits', 0)]) > 0.5).float().mean()
                writer.add_scalar('diag/fg_fraction', fg.item(), global_step)

        global_step += 1
        micro_step = 0

    # Drop any trailing partial-accumulation cycle from the epoch tail
    # (its gradients have been zeroed at the start of the next epoch's
    # first batch via the unconditional zero_grad at loop entry).
    metric_values = torch.tensor(
        [totals['loss'], totals['photo'], totals['smooth'], totals['mask']],
        dtype=torch.float64,
        device=device,
    )
    sample_count = float(max(1, len(dataloader)))
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(metric_values, op=dist.ReduceOp.SUM)
        sample_count *= dist.get_world_size()
    averaged = (metric_values / sample_count).cpu().tolist()
    metrics = dict(zip(('loss', 'photo', 'smooth', 'mask'), averaged))
    return metrics, global_step


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--local_rank', '--local-rank', type=int, default=-1)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # DDP setup
    if 'LOCAL_RANK' in os.environ:
        args.local_rank = int(os.environ['LOCAL_RANK'])
    ddp = args.local_rank != -1
    if ddp:
        torch.cuda.set_device(args.local_rank)
        dist.init_process_group('nccl')
        device = torch.device(f'cuda:{args.local_rank}')
        cfg['rank'] = dist.get_rank()
        cfg['world_size'] = dist.get_world_size()
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        cfg['rank'] = 0

    is_main = cfg['rank'] == 0
    if is_main:
        os.makedirs(cfg['save_dir'], exist_ok=True)
        os.makedirs(cfg.get('log_dir', './runs'), exist_ok=True)

    # Seed
    seed = cfg.get('seed', 42)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    # Dataset
    img_size = tuple(cfg.get('img_size', [192, 640]))
    dataset_name = cfg.get('dataset', 'kitti').lower()
    if dataset_name != 'kitti':
        raise ValueError("The paper release trains on KITTI only.")
    dataset = KITTITripletDataset(
        cfg['data_root'], cfg['list_file'], img_size=img_size,
        mask_root=cfg.get('mask_root'), mask_ext=cfg.get('mask_ext'),
        strict_mask=cfg.get('strict_mask', False),
    )
    sampler = DistributedSampler(dataset, shuffle=True) if ddp else None
    loader = DataLoader(
        dataset, batch_size=cfg['batch_size'],
        sampler=sampler, shuffle=(sampler is None),
        num_workers=cfg.get('num_workers', 4),
        drop_last=True, pin_memory=True,
    )

    # Models
    depth_net = DepthNet(
        encoder=cfg.get('encoder', 'resnet50'),
        gqa_dim=cfg.get('gqa_dim', 256),
        num_blocks=cfg.get('num_blocks', 6),
        num_heads=cfg.get('num_heads', 8),
        num_kv_heads=cfg.get('num_kv_heads', 2),
        mask_bias=cfg.get('mask_bias', 3.0),
        mask_suppress_cross=cfg.get('mask_suppress_cross', True),
        use_mask_head=cfg.get('use_mask_head', True),
        img_size=img_size,
        norm=cfg.get('norm', 'gn'),
        use_mha=cfg.get('use_mha', False),   # ablation: True = standard MHA
        attn_type=cfg.get('attn_type', 'gqa'),  # ablation: gqa|mha|none
    ).to(device)
    pose_net = PoseNet().to(device)

    # Disable any remaining inplace ops
    for m in list(depth_net.modules()) + list(pose_net.modules()):
        if hasattr(m, 'inplace'):
            m.inplace = False

    # Freeze BatchNorm everywhere (DDP and single-GPU) — both weights AND
    # running statistics. Two reasons:
    #   1. NaN safety: even with weights frozen via requires_grad_(False),
    #      BN.running_mean/var are updated in forward() whenever module.training
    #      is True. A single NaN-laced forward (e.g. from a transient Dice
    #      blow-up) permanently poisons running stats and the model never
    #      recovers. Setting m.eval() disables this update.
    #   2. ImageNet-pretrained encoder fidelity: bs=4–6 on 192x640 KITTI is
    #      far too small to reliably re-estimate BN stats; keeping the
    #      ImageNet ones is empirically equal-or-better in self-supervised
    #      depth (Monodepth2 / SC-Depth standard practice).
    # train.py also calls model.train() at every epoch start, which would
    # re-enable BN running-stats update — so we monkey-patch each BN's
    # .train() to be a no-op (returning self), making the eval lock permanent.
    def _freeze_bn(m):
        if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            m.train = lambda mode=True: m  # permanent eval lock
    depth_net.apply(_freeze_bn)
    pose_net.apply(_freeze_bn)

    if ddp:

        # Convert only decoder/head GroupNorm to contiguous layout to avoid
        # grad-strides mismatch warning in DDP all-reduce.
        for attr in ('decoder', 'mask_head', 'bottleneck'):
            mod = getattr(depth_net, attr, None)
            if mod is not None:
                for p in mod.parameters():
                    if p.data.is_contiguous():
                        continue
                    p.data = p.data.contiguous()

        depth_net = DDP(depth_net, device_ids=[args.local_rank],
                        find_unused_parameters=True, broadcast_buffers=False)
        pose_net  = DDP(pose_net,  device_ids=[args.local_rank],
                        find_unused_parameters=True, broadcast_buffers=False)
    elif torch.cuda.device_count() > 1:
        depth_net = nn.DataParallel(depth_net)
        pose_net  = nn.DataParallel(pose_net)

    # Optimizer + AMP
    _depth = depth_net.module if hasattr(depth_net, 'module') else depth_net
    _pose  = pose_net.module  if hasattr(pose_net,  'module') else pose_net
    optimizer = make_optimizer(
        [_depth, _pose], cfg['lr'], cfg.get('weight_decay', 0.01),
        bias_scale_lr_mult=cfg.get('bias_scale_lr_mult', 10.0))
    amp_enabled = bool(cfg.get('amp', True) and device.type == 'cuda')
    scaler = GradScaler('cuda', enabled=amp_enabled)

    # Optional resume from a training checkpoint
    start_epoch = 1
    best_metric_value = float('inf')
    best_metric_name = cfg.get('best_metric', 'photo')
    _pending_ema_shadow = None  # populated only on resume w/ saved EMA
    if cfg.get('resume_from'):
        chk = torch.load(cfg['resume_from'], map_location=device, weights_only=True)
        depth_state = chk['raw_depth_sd'] if 'raw_depth_sd' in chk else chk['depth_net_state_dict']
        pose_state = chk['raw_pose_sd'] if 'raw_pose_sd' in chk else chk['pose_net_state_dict']
        depth_incompatible = _depth.load_state_dict(depth_state, strict=False)
        pose_incompatible = _pose.load_state_dict(pose_state, strict=False)
        if depth_incompatible.missing_keys or depth_incompatible.unexpected_keys or pose_incompatible.missing_keys or pose_incompatible.unexpected_keys:
            raise RuntimeError('Resume checkpoint does not match the current depth/pose model definitions.')
        optimizer.load_state_dict(chk['optimizer_state_dict'])
        start_epoch = chk.get('epoch', 0) + 1
        best_metric_value = chk.get('best_metric_value', float('inf'))
        if 'best_metric_value' not in chk and is_main:
            print('[warn] checkpoint predates best_metric_value; best-checkpoint tracking restarts for the selected metric.')
        # Restore EMA shadow if present (checkpoint already saves it via
        # save_dict['ema_shadow'] when use_ema=true). Without this, resuming
        # would silently restart the EMA trajectory from the current params,
        # losing the smoothed history accumulated over completed epochs.
        _pending_ema_shadow = chk.get('ema_shadow', None)
        if is_main:
            print(f"Resumed from epoch {start_epoch - 1}, best_{best_metric_name}={best_metric_value:.4f}"
                  + (f" + EMA shadow restored" if _pending_ema_shadow is not None else ""))
    # EMA
    ema = EMA(_depth, decay=cfg.get('ema_decay', 0.999)) if cfg.get('use_ema') else None
    if ema is not None and _pending_ema_shadow is not None:
        # EMA shadow must be loaded *after* EMA construction (which reads
        # current depth_net parameters as the initial shadow). Overwriting
        # with the saved shadow restores the smoothed trajectory exactly.
        ema.shadow = _pending_ema_shadow

    ssim   = SSIM().to(device)
    writer = SummaryWriter(cfg.get('log_dir', './runs')) if is_main and SummaryWriter is not None else None
    if is_main and SummaryWriter is None:
        print('[warn] TensorBoard is not installed; scalar logging is disabled.')

    # global_step counts *effective optimizer steps* (post-accumulation).
    # Use floor (same as train_one_epoch) so resume aligns exactly with the
    # number of optimizer steps actually taken in completed epochs.
    _accum = max(1, int(cfg.get('accum_steps', 1)))
    assert len(loader) >= _accum, (
        f"DataLoader has {len(loader)} batches but accum_steps={_accum}; "
        f"need at least {_accum} batches per epoch to take one optimizer step.")
    _eff_per_epoch = len(loader) // _accum
    global_step = (start_epoch - 1) * _eff_per_epoch

    for epoch in range(start_epoch, cfg['epochs'] + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)

        t0 = time.time()
        metrics, global_step = train_one_epoch(
            depth_net, pose_net, optimizer, scaler, loader,
            device, epoch, cfg, writer, ssim, global_step, ema=ema)

        if is_main:
            elapsed = time.time() - t0
            print(f"Epoch {epoch}/{cfg['epochs']} | {elapsed:.0f}s | "
                  + " | ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

            current_metric = metrics.get(best_metric_name, metrics['loss'])
            is_new_best = current_metric > 1e-6 and current_metric < best_metric_value
            if is_new_best:
                best_metric_value = current_metric

            raw_depth_sd = _depth.state_dict()
            raw_pose_sd = _pose.state_dict()
            save_depth_sd = (
                {key: ema.shadow.get(key, value) for key, value in raw_depth_sd.items()}
                if ema else raw_depth_sd
            )
            save_dict = {
                'epoch': epoch,
                'depth_net_state_dict': save_depth_sd,
                'pose_net_state_dict': raw_pose_sd,
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': metrics['loss'],
                'best_metric': best_metric_name,
                'best_metric_value': best_metric_value,
                'best_loss': best_metric_value,  # legacy field retained for older tooling
                'cfg': cfg,
            }
            if ema:
                save_dict['raw_depth_sd'] = raw_depth_sd
                save_dict['ema_shadow'] = ema.shadow

            if epoch % cfg.get('save_freq', 5) == 0:
                torch.save(save_dict, os.path.join(cfg['save_dir'], f'epoch{epoch:03d}.pth'))

            if is_new_best:
                torch.save(save_dict, os.path.join(cfg['save_dir'], 'best.pth'))
                print(f"  -> new best ({best_metric_name}): {best_metric_value:.4f}")
            elif current_metric <= 1e-6:
                print(
                    f"  [warn] degenerate epoch (metric={current_metric:.6f}); "
                    "best checkpoint was not updated."
                )

    if writer:
        writer.close()
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
