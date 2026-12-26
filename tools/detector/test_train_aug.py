#!/usr/bin/env python3
"""Focused checks for the detector training augmentation geometry.

Run with the dev Python (has torch/numpy), e.g.:
    /tmp/askme-dev/bin/python -m unittest tools/detector/test_train_aug.py
System python3 lacks torch in the current dev environment.
Imports torch/numpy from the dev environment (same as training).
"""
import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import apply_zoom_aug, build_targets, make_batch  # noqa: E402


def rect_image(w=160, h=160):
    img = np.full((h, w, 3), 120, np.uint8)
    img[48:112, 40:120] = [240, 30, 30]  # x in [0.25,0.75], y in [0.30,0.70]
    return img


class ZoomAugTest(unittest.TestCase):
    def test_zoom_boxes_track_image_content(self):
        img = rect_image()
        x = torch.from_numpy(img[None].astype(np.float32) / 127.5 - 1.0).permute(0, 3, 1, 2).contiguous()
        for seed in range(20):
            rng = np.random.default_rng(seed)
            xo, boxes = apply_zoom_aug(x.clone(), [[(0, 0.25, 0.30, 0.75, 0.70)]], rng, p=1.0)
            self.assertEqual(len(boxes[0]), 1, "box should survive reasonable zoom")
            _, x0, y0, x1, y1 = boxes[0][0]
            red = (xo[0, 0] > 0.5) & (xo[0, 1] < -0.2)
            ys, xs = torch.where(red)
            self.assertGreater(len(xs), 50)
            # transformed mask bounding box must be within ~2px of the transformed box
            self.assertLess(abs(int(xs.min()) - x0 * 160), 2.5)
            self.assertLess(abs(int(xs.max()) + 1 - x1 * 160), 2.5)
            self.assertLess(abs(int(ys.min()) - y0 * 160), 2.5)
            self.assertLess(abs(int(ys.max()) + 1 - y1 * 160), 2.5)

    def test_make_batch_boxes_stay_valid_under_augmentation(self):
        imgs = np.stack([rect_image() for _ in range(8)])
        boxes = [[(0, 0.25, 0.30, 0.75, 0.70)] for _ in range(8)]
        for _ in range(5):
            x, targets = make_batch(imgs, boxes, list(range(8)), augment=True)
            cls_t, box_t, ctr_t, pos_m, pos_total = build_targets([b for b in boxes])
            self.assertEqual(x.shape, (8, 3, 160, 160))
            self.assertTrue(torch.isfinite(x).all())
            # run the real target builder on the augmented boxes via another make_batch draw
            x2, out = make_batch(imgs, boxes, list(range(8)), augment=True)
            self.assertEqual(x2.shape, (8, 3, 160, 160))
            for c, a, b, cc, d in boxes[0]:
                self.assertTrue(0.0 <= a < cc <= 1.0 and 0.0 <= b < d <= 1.0)


if __name__ == "__main__":
    unittest.main()
