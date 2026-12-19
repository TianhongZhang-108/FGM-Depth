import unittest
import torch
from utils.checkpoints import select_depth_state


class CheckpointTests(unittest.TestCase):
    def test_raw_and_ema_selection(self):
        raw = torch.tensor([1.0])
        ema = torch.tensor([2.0])
        checkpoint = {"raw_depth_sd": {"module.weight": raw},
                      "depth_net_state_dict": {"weight": ema},
                      "cfg": {"data_root": "data/kitti/raw"}}
        self.assertTrue(torch.equal(select_depth_state(checkpoint)["weight"], raw))
        self.assertTrue(torch.equal(select_depth_state(checkpoint, True)["weight"], ema))
        self.assertEqual(set(select_depth_state(checkpoint)), {"weight"})

    def test_tensor_only_and_metadata_rejection(self):
        state = {"weight": torch.ones(1)}
        self.assertEqual(set(select_depth_state(state)), {"weight"})
        with self.assertRaises(TypeError):
            select_depth_state({"weight": torch.ones(1), "cfg": {}})
        with self.assertRaises(ValueError):
            select_depth_state(state, True)
        with self.assertRaises(ValueError):
            select_depth_state({"weight": torch.ones(1), "module.weight": torch.ones(1)})

    def test_legacy_partial_ema_preserves_buffers(self):
        checkpoint = {"depth_net_state_dict": {"weight": torch.ones(1), "buffer": torch.zeros(1)},
                      "ema_shadow": {"weight": torch.full((1,), 2.0)}}
        result = select_depth_state(checkpoint, True)
        self.assertEqual(set(result), {"weight", "buffer"})
        self.assertEqual(result["weight"].item(), 2.0)


if __name__ == '__main__':
    unittest.main()
