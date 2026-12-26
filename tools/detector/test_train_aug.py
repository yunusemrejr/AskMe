#!/usr/bin/env python3
"""Focused checks for the detector training augmentation geometry.

Run with the dev Python (has torch/numpy), e.g.:
    /tmp/askme-dev/bin/python -m unittest tools/detector/test_train_aug.py
System python3 lacks torch in the current dev environment.
Imports torch/numpy from the dev environment (same as training).
"""
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import AskMeTinyDet, decode_outputs  # noqa: E402
from train import (  # noqa: E402
    apply_zoom_aug,
    build_targets,
    compute_sample_probs,
    load_resume,
    make_batch,
    save_checkpoint,
)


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
        for seed in range(5):
            rng = np.random.default_rng(100 + seed)
            x, targets, aug_boxes = make_batch(
                imgs, boxes, list(range(8)), augment=True, return_boxes=True, rng=rng
            )
            self.assertEqual(x.shape, (8, 3, 160, 160))
            self.assertTrue(torch.isfinite(x).all())
            for bi in range(8):
                for c, a, b, cc, d in aug_boxes[bi]:
                    self.assertTrue(0.0 <= a < cc <= 1.0 and 0.0 <= b < d <= 1.0,
                                    f"invalid transformed box: {(c, a, b, cc, d)}")
            ref = build_targets(aug_boxes, img_size=160)
            self.assertEqual(targets[4], ref[4], "returned targets must match build_targets(aug_boxes)")
            for si in range(3):
                self.assertTrue(torch.equal(targets[0][si], ref[0][si]))
                self.assertTrue(torch.equal(targets[1][si], ref[1][si]))
                self.assertTrue(torch.equal(targets[2][si], ref[2][si]))
                self.assertTrue(torch.equal(targets[3][si], ref[3][si]))

    def test_sample_probs_no_early_image_inflation(self):
        # 10 images all containing only class 0 -> every image must have equal weight
        boxes = [[(0, 0.1, 0.1, 0.5, 0.5)] for _ in range(10)]
        probs, counts = compute_sample_probs(boxes, 10)
        self.assertEqual(int(counts[0]), 10)
        self.assertTrue(np.allclose(probs, np.full(10, 0.1), atol=1e-12),
                        f"early images must not be inflated: {probs}")

    def test_resume_roundtrip_restores_optimizer_and_epoch(self):
        m = AskMeTinyDet()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        x = torch.randn(2, 3, 160, 160)
        loss = sum(o[0].sum() for o in m(x))
        loss.backward()
        opt.step()
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "last.pt")
            save_checkpoint(p, m, opt, epoch=7, global_step=42, best_map=0.123, state_dict_only=False)
            m2 = AskMeTinyDet()
            opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-3)
            start_ep, step, best = load_resume(p, m2, opt2, "cpu", reset_epoch=False)
            self.assertEqual(start_ep, 8)
            self.assertEqual(step, 42)
            self.assertAlmostEqual(best, 0.123)
            self.assertTrue(len(opt2.state) > 0)

    def test_decode_outputs_filters_tiny_boxes_before_topk(self):
        # Scale 0 (20x20): cell (0,0) has huge logit but degenerate <0.01 box;
        # cell (5,5) has valid box and smaller score.
        cls = [torch.full((1, 20, g, g), -10.0) for g in (20, 10, 5)]
        box = [torch.zeros((1, 4, g, g)) for g in (20, 10, 5)]
        ctr = [torch.full((1, 1, g, g), 5.0) for g in (20, 10, 5)]
        cls[0][0, 0, 0, 0] = 10.0
        box[0][0, :, 0, 0] = -5.0  # exp(-5) ~= 0.0067 -> width ~= 0.00067 < 0.01
        cls[0][0, 3, 5, 5] = 2.0
        box[0][0, :, 5, 5] = 0.0   # exp(0) = 1 -> width = 2/20 = 0.10 >= 0.01
        dec = decode_outputs(cls, box, ctr, topk=1)
        boxes, scores, clses = dec[0]
        self.assertGreaterEqual(len(clses), 1)
        self.assertEqual(int(clses[0]), 3, "tiny degenerate box must be filtered before topk")

    def test_img_size_validation_and_resize(self):
        imgs = np.stack([rect_image(160, 160) for _ in range(2)])
        boxes = [[(0, 0.25, 0.30, 0.75, 0.70)] for _ in range(2)]
        x, targets = make_batch(imgs, boxes, [0, 1], augment=False, img_size=128)
        self.assertEqual(x.shape, (2, 3, 128, 128))
        self.assertEqual(targets[0][0].shape[-2:], (16, 16))
        with self.assertRaises(ValueError):
            make_batch(imgs, boxes, [0], augment=False, img_size=150)


if __name__ == "__main__":
    unittest.main()
