import unittest

import torch

from train import _zero_loss_from_outputs


class TrainingUtilityTests(unittest.TestCase):
    def test_zero_loss_is_finite_and_connected(self):
        prediction = torch.tensor([float("nan"), 2.0], requires_grad=True)
        pose = torch.tensor([1.0, float("inf")], requires_grad=True)
        zero_loss = _zero_loss_from_outputs({("disp", 0): prediction}, pose)
        self.assertIsNotNone(zero_loss)
        self.assertTrue(torch.isfinite(zero_loss))
        self.assertEqual(float(zero_loss.detach()), 0.0)
        zero_loss.backward()
        self.assertTrue(torch.equal(prediction.grad, torch.zeros_like(prediction)))
        self.assertTrue(torch.equal(pose.grad, torch.zeros_like(pose)))


if __name__ == "__main__":
    unittest.main()
