import torch
import torch.nn.functional as F


def get_kitti_intrinsics_batch(B, H, W, device):
    fx = 721.5377 / 1242.0
    fy = 721.5377 / 375.0
    cx = 609.5593 / 1242.0
    cy = 172.854 / 375.0
    K = torch.tensor(
        [[fx * W, 0, cx * W], [0, fy * H, cy * H], [0, 0, 1]],
        dtype=torch.float32, device=device,
    ).unsqueeze(0).expand(B, -1, -1).clone()
    return K, torch.inverse(K)


def projective_inverse_warp(src_img, depth, pose, K, K_inv):
    B, _, H, W = src_img.shape
    ys = torch.linspace(0, H - 1, H, device=depth.device)
    xs = torch.linspace(0, W - 1, W, device=depth.device)
    y, x = torch.meshgrid(ys, xs, indexing='ij')
    grid = torch.stack([x, y, torch.ones_like(x)], 0).unsqueeze(0).expand(B, -1, -1, -1)
    cam = K_inv.bmm(grid.reshape(B, 3, -1)) * depth.reshape(B, 1, -1)
    R, t = pose[:, :3, :3], pose[:, :3, 3:4]
    cam_t = R.bmm(cam) + t
    pix = K.bmm(cam_t)
    z = pix[:, 2].clamp(min=1e-7)
    x_n = 2 * (pix[:, 0] / z / (W - 1) - 0.5)
    y_n = 2 * (pix[:, 1] / z / (H - 1) - 0.5)
    flow = torch.stack([x_n, y_n], -1).reshape(B, H, W, 2)
    warped = F.grid_sample(src_img, flow, mode='bilinear', padding_mode='border', align_corners=True)
    valid = ((pix[:, 2] > 0) & (x_n > -1) & (x_n < 1) & (y_n > -1) & (y_n < 1))
    return warped, valid.float().reshape(B, 1, H, W)
