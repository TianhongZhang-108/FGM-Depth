import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T
from torchvision.transforms import functional as TF
import torch.nn.functional as F
from typing import Optional


def _replace_ext(path: str, ext: Optional[str]) -> str:
    if ext is None:
        return path
    base, _ = os.path.splitext(path)
    return base + (ext if ext.startswith('.') else '.' + ext)


def _load_mask(path: Optional[str], H: int, W: int, strict: bool) -> torch.Tensor:
    if path is None or not os.path.exists(path):
        if strict and path:
            raise FileNotFoundError(path)
        return torch.zeros(1, H, W, dtype=torch.long)
    ext = os.path.splitext(path)[1].lower()
    if ext == '.npy':
        arr = np.load(path)
        if arr.ndim == 3:
            arr = arr[..., 0]
    else:
        img = Image.open(path)
        if img.size != (W, H):
            img = img.resize((W, H), Image.NEAREST)
        arr = np.array(img)
        if arr.ndim == 3:
            arr = arr[..., 0]
    t = torch.from_numpy(arr).long().unsqueeze(0)
    if t.shape[1] != H or t.shape[2] != W:
        t = F.interpolate(t.float().unsqueeze(0), (H, W), mode='nearest')[0].long()
    return t


class KITTITripletDataset(Dataset):
    """KITTI triplet dataset with optional instance masks."""

    def __init__(self, root_dir, list_file, img_size=(192, 640),
                 mask_root=None, mask_ext=None, strict_mask=False, is_train=True):
        self.root_dir = root_dir
        self.mask_root = mask_root
        self.mask_ext = mask_ext
        self.strict_mask = strict_mask
        self.img_size = img_size
        self.is_train = is_train

        with open(list_file) as f:
            self.samples = [l.strip().split() for l in f if l.strip()]

        self.color_aug = T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)
        self.normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.samples)

    def _load_img(self, rel_path):
        img = Image.open(os.path.join(self.root_dir, rel_path)).convert('RGB')
        return img.resize((self.img_size[1], self.img_size[0]), Image.BILINEAR)

    def _get_mask(self, rel_path):
        if self.mask_root is None:
            return torch.zeros(1, self.img_size[0], self.img_size[1], dtype=torch.long)
        path = os.path.join(self.mask_root, _replace_ext(rel_path, self.mask_ext))
        return _load_mask(path, self.img_size[0], self.img_size[1], self.strict_mask)

    def __getitem__(self, idx):
        try:
            ref_p, prev_p, next_p = self.samples[idx]
            ref, prev, nxt = self._load_img(ref_p), self._load_img(prev_p), self._load_img(next_p)
            ref_mask = self._get_mask(ref_p)

            do_flip = False
            if self.is_train:
                if random.random() > 0.5:
                    do_flip = True
                    ref, prev, nxt = TF.hflip(ref), TF.hflip(prev), TF.hflip(nxt)
                    ref_mask = torch.flip(ref_mask, dims=[2])
                if random.random() > 0.5:
                    params = self.color_aug.get_params(
                        self.color_aug.brightness, self.color_aug.contrast,
                        self.color_aug.saturation, self.color_aug.hue)
                    if callable(params):  # older torchvision interface
                        ref, prev, nxt = params(ref), params(prev), params(nxt)
                    else:
                        order, brightness, contrast, saturation, hue = params
                        transforms = (TF.adjust_brightness, TF.adjust_contrast,
                                      TF.adjust_saturation, TF.adjust_hue)
                        factors = (brightness, contrast, saturation, hue)
                        for op in order:
                            i = int(op)
                            if factors[i] is not None:
                                fn, factor = transforms[i], factors[i]
                                ref, prev, nxt = fn(ref, factor), fn(prev, factor), fn(nxt, factor)

            ref = self.normalize(TF.to_tensor(ref))
            prev = self.normalize(TF.to_tensor(prev))
            nxt = self.normalize(TF.to_tensor(nxt))
            return prev, ref, nxt, do_flip, ref_mask
        except Exception as exc:
            raise RuntimeError(
                f'Failed to load KITTI triplet at index {idx}: {self.samples[idx] if 0 <= idx < len(self.samples) else idx}'
            ) from exc
