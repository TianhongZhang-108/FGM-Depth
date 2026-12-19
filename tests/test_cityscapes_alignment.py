import unittest

import numpy as np

from evaluate_cityscapes import align_cityscapes_evaluation


class CityscapesAlignmentTests(unittest.TestCase):
    def test_same_crop_is_applied_to_gt_prediction_and_mask(self):
        gt = np.ones((1024, 2048), dtype=np.float32)
        pred = np.ones((192, 640), dtype=np.float32)
        mask = np.zeros((1024, 2048), dtype=np.uint8)
        mask[300:400, 400:600] = 1

        gt_eval, pred_eval, mask_eval = align_cityscapes_evaluation(gt, pred, mask)

        self.assertEqual(gt_eval.shape, (512, 1664))
        self.assertEqual(pred_eval.shape, gt_eval.shape)
        self.assertEqual(mask_eval.shape, gt_eval.shape)
        self.assertEqual(int(mask_eval.sum()), 100 * 200)


if __name__ == "__main__":
    unittest.main()
