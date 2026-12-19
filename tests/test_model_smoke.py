import unittest

import torch

from models.depth_net import DepthNet
from models.pose_net import PoseNet


class ModelSmokeTests(unittest.TestCase):
    def test_depth_network_forward(self):
        image = torch.randn(1, 3, 64, 128)
        model = DepthNet(
            encoder="resnet18",
            gqa_dim=32,
            num_blocks=1,
            num_heads=4,
            num_kv_heads=2,
            img_size=(64, 128),
            pretrained=False,
        ).eval()
        with torch.inference_mode():
            output = model(image)
        self.assertEqual(tuple(output[("depth", 0)].shape), (1, 1, 64, 128))
        self.assertEqual(tuple(output[("mask_logits", 0)].shape), (1, 1, 4, 8))

    def test_pose_network_forward(self):
        image = torch.randn(1, 3, 64, 128)
        model = PoseNet(pretrained=False).eval()
        with torch.inference_mode():
            transform = model(image, image)
        self.assertEqual(tuple(transform.shape), (1, 4, 4))
        self.assertTrue(torch.allclose(transform[:, 3, :], torch.tensor([[0.0, 0.0, 0.0, 1.0]])))


if __name__ == "__main__":
    unittest.main()
