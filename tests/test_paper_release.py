"""Checks for the retained paper variants and the evaluation data contract."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml
from PIL import Image
from datasets.kitti import KITTITripletDataset
from models.depth_net import DepthNet
from boundary_eval import compute_metrics, aggregate_metrics

ROOT = Path(__file__).resolve().parents[1]


class PaperReleaseTests(unittest.TestCase):
    def test_paper_variants_forward(self):
        configs = list((ROOT / 'configs/ablations').glob('*.yaml'))
        self.assertEqual(len(configs), 5)
        for path in configs + [ROOT / 'configs/kitti/fgm_depth_192x640.yaml']:
            cfg = yaml.safe_load(path.read_text())
            with self.subTest(variant=path.stem):
                model = DepthNet(encoder='resnet18', gqa_dim=32, num_blocks=1,
                                 num_heads=4, num_kv_heads=2, pretrained=False,
                                 img_size=(64,128), attn_type=cfg['attn_type'],
                                 use_mha=cfg['use_mha'], use_mask_head=cfg['use_mask_head'],
                                 mask_bias=cfg['mask_bias'], mask_suppress_cross=cfg['mask_suppress_cross']).eval()
                with torch.inference_mode():
                    out = model(torch.randn(1,3,64,128))
                self.assertEqual(tuple(out['depth',0].shape),(1,1,64,128))
                self.assertTrue(torch.isfinite(out['depth',0]).all())
                self.assertEqual(('mask_logits',0) in out,cfg['use_mask_head'])

    def test_kitti_color_jitter_is_shared(self):
        # Exercise the actual dataset augmentation branch without external files.
        ds = KITTITripletDataset.__new__(KITTITripletDataset)
        from torchvision import transforms as T
        ds.samples = [('target','previous','next')]
        ds.img_size = (16,32)
        ds.is_train = True
        ds.color_aug = T.ColorJitter(0.2,0.2,0.2,0.1)
        ds.normalize = T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        image = Image.fromarray(np.full((16,32,3),100,dtype=np.uint8))
        with patch.object(ds,'_load_img',return_value=image), patch.object(ds,'_get_mask',return_value=torch.zeros(1,16,32,dtype=torch.long)), patch('datasets.kitti.random.random',side_effect=[0.0,1.0]):
            prev, ref, nxt, flip, mask = ds[0]
        self.assertTrue(torch.equal(prev,ref) and torch.equal(ref,nxt))
        self.assertFalse(flip)
        self.assertEqual(tuple(mask.shape),(1,16,32))

    def test_disparity_conventions_and_regional_scaling(self):
        raw = np.linspace(0.05,0.8,48*80,dtype=np.float32).reshape(48,80)
        scaled = 0.01+9.99*raw
        gt = 2.0/scaled
        fg = np.zeros_like(gt,dtype=np.uint8)
        fg[25:35,20:45] = 1
        a = compute_metrics(raw,gt,fg,3)
        b = compute_metrics(scaled,gt,fg,3,scaled=True)
        for m,n in zip(a,b):
            self.assertIsNotNone(m)
            self.assertAlmostEqual(m['abs_rel'],0,places=5)
            self.assertAlmostEqual(m['abs_rel'],n['abs_rel'],places=5)
        self.assertAlmostEqual(aggregate_metrics([a[0],b[0]],mode='frame')['abs_rel'],0,places=5)


if __name__ == '__main__':
    unittest.main()
