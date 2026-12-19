import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.geometry import get_kitti_intrinsics_batch, projective_inverse_warp


class SSIM(nn.Module):
    def __init__(self):
        super().__init__()
        self.C1, self.C2 = 0.01 ** 2, 0.03 ** 2
        self.pool = nn.AvgPool2d(3, 1, padding=1)

    def forward(self, x, y):
        mx, my = self.pool(x), self.pool(y)
        sx = self.pool(x ** 2) - mx ** 2
        sy = self.pool(y ** 2) - my ** 2
        sxy = self.pool(x * y) - mx * my
        num = (2 * mx * my + self.C1) * (2 * sxy + self.C2)
        den = (mx ** 2 + my ** 2 + self.C1) * (sx + sy + self.C2)
        return torch.clamp((1 - num / den) / 2, 0, 1)


def reprojection_loss(pred, target, ssim: SSIM, alpha=0.85):
    l1 = torch.abs(pred - target).mean(1, keepdim=True)
    s = ssim(pred, target).mean(1, keepdim=True)
    return alpha * s + (1 - alpha) * l1


def smooth_loss(disp, img):
    """Compute edge-aware first-order disparity smoothness in fp32."""
    with torch.autocast(device_type='cuda', enabled=False):
        disp = disp.float()
        img = img.float()
        gx = torch.abs(disp[:, :, :, :-1] - disp[:, :, :, 1:])
        gy = torch.abs(disp[:, :, :-1, :] - disp[:, :, 1:, :])
        wx = torch.exp(-torch.abs(img[:, :, :, :-1] - img[:, :, :, 1:]).mean(1, keepdim=True))
        wy = torch.exp(-torch.abs(img[:, :, :-1, :] - img[:, :, 1:, :]).mean(1, keepdim=True))
        return (gx * wx).mean() + (gy * wy).mean()


_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]


def _denorm(x):
    mean = torch.tensor(_IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std  = torch.tensor(_IMAGENET_STD,  device=x.device).view(1, 3, 1, 1)
    return x * std + mean


def _flip_cx(K, W, mask):
    K = K.clone()
    K[mask, 0, 2] = (W - 1) - K[mask, 0, 2]
    return K


def compute_photometric_loss(outputs, ref, prev, nxt, pose_prev, pose_next,
                              ssim: SSIM, do_flip=None, num_scales=4,
                              intrinsics=None):
    """
    Monodepth2-style multi-scale photometric loss with auto-masking.
    All computation at full resolution (upsampled disp) for cleaner gradients.
    Returns (loss_photo, loss_smooth).
    """
    B, _, H, W = ref.shape
    ref_img  = _denorm(ref)
    prev_img = _denorm(prev)
    nxt_img  = _denorm(nxt)

    def _K(h, w):
        if intrinsics is None:
            K, Ki = get_kitti_intrinsics_batch(B, h, w, ref.device)
        else:
            K = intrinsics.to(ref.device).float().clone()
            Ki = torch.inverse(K)
        if do_flip is not None:
            if isinstance(do_flip, torch.Tensor):
                mask = do_flip.view(-1).bool()
                if mask.any():
                    K = _flip_cx(K, w, mask)
                    Ki = torch.inverse(K)
            elif bool(do_flip):
                K = _flip_cx(K, w, torch.ones(B, dtype=torch.bool, device=ref.device))
                Ki = torch.inverse(K)
        return K, Ki

    K_full, Ki_full = _K(H, W)
    photo_sum, smooth_sum = 0.0, 0.0

    for s in range(num_scales):
        disp = outputs[('disp', s)]
        # upsample to full res for photometric loss
        if disp.shape[2:] != (H, W):
            disp_full = F.interpolate(disp, (H, W), mode='bilinear', align_corners=False)
        else:
            disp_full = disp

        min_d, max_d = 1.0 / 100.0, 1.0 / 0.1
        depth = 1.0 / (min_d + (max_d - min_d) * disp_full + 1e-7)

        pw, _ = projective_inverse_warp(prev_img, depth, pose_prev, K_full, Ki_full)
        nw, _ = projective_inverse_warp(nxt_img,  depth, pose_next, K_full, Ki_full)

        rp = reprojection_loss(pw, ref_img, ssim)
        rn = reprojection_loss(nw, ref_img, ssim)

        # auto-mask: identity reprojection
        ip = reprojection_loss(prev_img, ref_img, ssim) + torch.randn_like(rp) * 1e-5
        in_ = reprojection_loss(nxt_img,  ref_img, ssim) + torch.randn_like(rn) * 1e-5

        combined = torch.cat([rp, rn, ip, in_], dim=1)
        photo_sum += combined.min(dim=1, keepdim=True).values.mean()

        # Apply scale-weighted smoothness to native-resolution disparities.
        # The normalization and its gradient are evaluated in fp32.
        h_s = H // (2 ** s)
        w_s = W // (2 ** s)
        with torch.autocast(device_type='cuda', enabled=False):
            if disp.shape[2:] != (h_s, w_s):
                disp_native = F.interpolate(disp.float(), (h_s, w_s),
                                            mode='bilinear', align_corners=False)
            else:
                disp_native = disp.float()
            disp_native = disp_native.clamp(min=1e-4, max=1.0)
            if s > 0:
                ref_native = F.interpolate(ref_img.float(), (h_s, w_s), mode='area')
            else:
                ref_native = ref_img.float()
            mean = disp_native.mean([2, 3], keepdim=True).clamp(min=1e-4)
            disp_norm = disp_native / (mean + 1e-7)
            smooth_sum = smooth_sum + smooth_loss(disp_norm, ref_native) / (2 ** s)

    return photo_sum / num_scales, smooth_sum / num_scales
