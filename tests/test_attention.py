import unittest

import torch

from models.attention import BottleneckAttention, build_mask_attn_bias


class ForegroundBiasTests(unittest.TestCase):
    def test_foreground_only_bias(self):
        query_groups = torch.tensor([[1, 0]])
        key_groups = torch.tensor([[1, 0, 1]])
        bias = build_mask_attn_bias(
            query_groups,
            key_groups,
            bias_value=0.5,
            suppress_cross=False,
        )
        expected = torch.tensor([[[[0.5, 0.0, 0.5], [0.0, 0.0, 0.0]]]])
        self.assertTrue(torch.equal(bias, expected))

    def test_two_sided_ablation_bias(self):
        query_groups = torch.tensor([[1, 0]])
        key_groups = torch.tensor([[1, 0]])
        bias = build_mask_attn_bias(
            query_groups,
            key_groups,
            bias_value=2.0,
            suppress_cross=True,
        )
        expected = torch.tensor([[[[2.0, -2.0], [-2.0, 0.0]]]])
        self.assertTrue(torch.equal(bias, expected))

    def test_gqa_bottleneck_output_shape_and_gradient(self):
        module = BottleneckAttention(
            in_ch_q=64,
            in_ch_kv=32,
            dim=32,
            num_blocks=1,
            num_heads=4,
            num_kv_heads=2,
            mask_bias=0.5,
            mask_suppress_cross=False,
            img_size=(64, 128),
        )
        query = torch.randn(2, 64, 2, 4, requires_grad=True)
        context = torch.randn(2, 32, 4, 8, requires_grad=True)
        mask = torch.randint(0, 2, (2, 1, 8, 16))
        output = module(query, context, mask=mask)
        self.assertEqual(tuple(output.shape), (2, 32, 2, 4))
        output.mean().backward()
        self.assertIsNotNone(query.grad)
        self.assertIsNotNone(context.grad)


if __name__ == "__main__":
    unittest.main()
