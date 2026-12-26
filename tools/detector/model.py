"""AskMe-TinyDet v2: custom dense anchor-free detector (dev training code).

Pure PyTorch is used only during offline training. The exported model is
executed by AskMe's own zero-dependency Rust runtime.

Architecture: depthwise-separable CNN backbone (24/32/48/48/64/64/96/96),
3-level top-down FPN (48 ch) and FCOS-style dense heads predicting per-cell
class logits, ltrb box distances (stride units) and centerness.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

CLASS_NAMES = [
    "person", "bicycle", "car", "motorcycle", "bus", "truck", "bird", "cat", "dog",
    "horse", "sheep", "cow", "bottle", "chair", "potted plant", "tv", "laptop",
    "cell phone", "book", "clock",
]
NUM_CLASSES = len(CLASS_NAMES)
INPUT_SIZE = 160
STRIDES = (8, 16, 32)
GRID_SIZES = (20, 10, 5)
FPN_CHANNELS = 64

# Export order expected by the Rust runtime and export.py.
CONV_NAMES = ("stem", "s1", "s2", "s3", "s3b", "s4", "s5", "s6", "s7")
HEAD_NAMES = ("head3", "head4", "head5")


class ConvBNAct(nn.Module):
    def __init__(self, cin: int, cout: int, k: int = 3, s: int = 1, act: bool = True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, s, k // 2, bias=False)
        self.bn = nn.BatchNorm2d(cout, eps=1e-4, momentum=0.03)
        self.act = act

    def forward(self, x):
        y = self.bn(self.conv(x))
        if self.act:
            y = F.relu6(y)
        return y


class DSBlock(nn.Module):
    """Depthwise-separable residual block with ReLU6."""

    def __init__(self, cin: int, cout: int, stride: int = 1, residual: bool = False):
        super().__init__()
        self.residual = residual and stride == 1 and cin == cout
        self.dw = nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False)
        self.dw_bn = nn.BatchNorm2d(cin, eps=1e-4, momentum=0.03)
        self.pw = nn.Conv2d(cin, cout, 1, 1, 0, bias=False)
        self.pw_bn = nn.BatchNorm2d(cout, eps=1e-4, momentum=0.03)

    def forward(self, x):
        y = F.relu6(self.dw_bn(self.dw(x)))
        y = self.pw_bn(self.pw(y))
        if self.residual:
            y = y + x
        return F.relu6(y)


class DWSep(nn.Module):
    """Depthwise 3x3 + pointwise 1x1 smoothing block."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.dw = nn.Conv2d(cin, cin, 3, 1, 1, groups=cin, bias=False)
        self.dw_bn = nn.BatchNorm2d(cin, eps=1e-4, momentum=0.03)
        self.pw = nn.Conv2d(cin, cout, 1, 1, 0, bias=False)
        self.pw_bn = nn.BatchNorm2d(cout, eps=1e-4, momentum=0.03)

    def forward(self, x):
        y = F.relu6(self.dw_bn(self.dw(x)))
        return F.relu6(self.pw_bn(self.pw(y)))


class ScaleHead(nn.Module):
    """FCOS-style shared conv trunk with cls, box (4) and centerness (1)."""

    def __init__(self, ch: int, num_classes: int):
        super().__init__()
        self.dw = nn.Conv2d(ch, ch, 3, 1, 1, groups=ch, bias=False)
        self.dw_bn = nn.BatchNorm2d(ch, eps=1e-4, momentum=0.03)
        self.pw = ConvBNAct(ch, ch, 1, 1, act=True)
        self.cls = nn.Conv2d(ch, num_classes, 1)
        self.box = nn.Conv2d(ch, 4, 1)
        self.ctr = nn.Conv2d(ch, 1, 1)
        nn.init.constant_(self.cls.bias, -2.8)
        nn.init.zeros_(self.box.bias)
        nn.init.zeros_(self.ctr.bias)
        nn.init.normal_(self.cls.weight, std=0.01)
        nn.init.normal_(self.box.weight, std=0.01)
        nn.init.normal_(self.ctr.weight, std=0.01)

    def forward(self, x):
        y = F.relu6(self.dw_bn(self.dw(x)))
        y = self.pw(y)
        return self.cls(y), self.box(y), self.ctr(y)


class AskMeTinyDet(nn.Module):
    """Custom compact dense detector: DSConv backbone + FPN + FCOS heads."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.stem = ConvBNAct(3, 32, 3, 2)          # 80
        self.s1 = DSBlock(32, 48, 2)                # 40
        self.s2 = DSBlock(48, 64, 2)                # 20
        self.s3 = DSBlock(64, 64, 1, True)          # 20  -> P3
        self.s3b = DSBlock(64, 64, 1, True)         # 20
        self.s4 = DSBlock(64, 96, 2)                # 10
        self.s5 = DSBlock(96, 96, 1, True)          # 10  -> P4
        self.s6 = DSBlock(96, 128, 2)               # 5
        self.s7 = DSBlock(128, 128, 1, True)        # 5   -> P5

        c = FPN_CHANNELS
        self.lat5 = ConvBNAct(128, c, 1, 1, act=True)
        self.lat4 = ConvBNAct(96, c, 1, 1, act=True)
        self.lat3 = ConvBNAct(64, c, 1, 1, act=True)
        self.smooth4 = DWSep(c, c)
        self.smooth3 = DWSep(c, c)

        self.head3 = ScaleHead(c, num_classes)
        self.head4 = ScaleHead(c, num_classes)
        self.head5 = ScaleHead(c, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.s1(x)
        x = self.s2(x)
        p3 = self.s3(x)
        p3 = self.s3b(p3)
        x = self.s4(p3)
        p4 = self.s5(x)
        x = self.s6(p4)
        p5 = self.s7(x)

        f5 = self.lat5(p5)
        f4 = self.lat4(p4) + F.interpolate(f5, scale_factor=2.0, mode="nearest")
        f4 = self.smooth4(f4)
        f3 = self.lat3(p3) + F.interpolate(f4, scale_factor=2.0, mode="nearest")
        f3 = self.smooth3(f3)

        return [self.head3(f3), self.head4(f4), self.head5(f5)]


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def decode_outputs(cls_logits, box_logits, ctr_logits, strides=STRIDES, topk: int = 100):
    """Decode multi-scale FCOS outputs into normalized xyxy boxes.

    Filters out degenerate boxes (width < 0.01 or height < 0.01) and non-finite
    entries before top-k selection, matching `src/ml/detect.rs`.
    Returns per-image (boxes[N,4], scores[N], classes[N]) candidates sorted
    globally by score (not yet NMS-filtered).
    """
    B = cls_logits[0].shape[0]
    out = []
    for b in range(B):
        boxes_b, scores_b, clses_b = [], [], []
        for si, stride in enumerate(strides):
            cls = cls_logits[si][b]
            box = box_logits[si][b]
            ctr = ctr_logits[si][b]
            C, gh, gw = cls.shape
            probs = torch.sigmoid(cls).clamp(0.0, 1.0)
            ctr_p = torch.sigmoid(ctr).clamp(0.0, 1.0)
            scores = torch.sqrt((probs * ctr_p).clamp(min=0.0, max=1.0))

            gy_grid, gx_grid = torch.meshgrid(
                torch.arange(gh, dtype=torch.float32, device=box.device),
                torch.arange(gw, dtype=torch.float32, device=box.device),
                indexing="ij",
            )
            flat_box = box.reshape(4, gh * gw)
            l = torch.exp(torch.clamp(flat_box[0], -5.0, 2.5))
            t = torch.exp(torch.clamp(flat_box[1], -5.0, 2.5))
            r = torch.exp(torch.clamp(flat_box[2], -5.0, 2.5))
            btm = torch.exp(torch.clamp(flat_box[3], -5.0, 2.5))
            cx = gx_grid.reshape(-1) + 0.5
            cy = gy_grid.reshape(-1) + 0.5
            x0 = ((cx - l) / gw).clamp(0.0, 1.0)
            y0 = ((cy - t) / gh).clamp(0.0, 1.0)
            x1 = ((cx + r) / gw).clamp(0.0, 1.0)
            y1 = ((cy + btm) / gh).clamp(0.0, 1.0)
            valid_box = (
                torch.isfinite(l)
                & torch.isfinite(t)
                & torch.isfinite(r)
                & torch.isfinite(btm)
                & ((x1 - x0) >= 0.01)
                & ((y1 - y0) >= 0.01)
            )
            valid_scores = scores.reshape(C, gh * gw)
            valid_mask = valid_box.unsqueeze(0).expand(C, -1) & torch.isfinite(valid_scores)
            masked_scores = torch.where(
                valid_mask, valid_scores, torch.full_like(valid_scores, -1.0)
            )
            flat_scores = masked_scores.reshape(-1)
            k = min(topk, flat_scores.numel())
            top_scores, top_idx = torch.topk(flat_scores, k)
            keep = top_scores >= 0.0
            top_scores = top_scores[keep]
            top_idx = top_idx[keep]
            if top_idx.numel() == 0:
                continue
            cell_idx = top_idx % (gh * gw)
            cls_idx = top_idx // (gh * gw)
            boxes_b.append(torch.stack([x0[cell_idx], y0[cell_idx], x1[cell_idx], y1[cell_idx]], 1))
            scores_b.append(top_scores)
            clses_b.append(cls_idx)
        if not boxes_b:
            out.append((
                torch.zeros((0, 4), dtype=torch.float32),
                torch.zeros((0,), dtype=torch.float32),
                torch.zeros((0,), dtype=torch.long),
            ))
            continue
        boxes = torch.cat(boxes_b, 0)
        scores = torch.cat(scores_b, 0)
        clses = torch.cat(clses_b, 0)
        order = torch.argsort(scores, descending=True)
        out.append((boxes[order], scores[order], clses[order]))
    return out


def nms_per_class(boxes, scores, classes, score_thr=0.25, iou_thr=0.45, topk=16):
    order = torch.argsort(scores, descending=True)
    boxes = boxes[order]
    scores = scores[order]
    classes = classes[order]
    keep = []
    suppressed = torch.zeros_like(scores, dtype=torch.bool)
    for i in range(len(scores)):
        if scores[i] < score_thr:
            break
        if suppressed[i]:
            continue
        keep.append(i)
        if len(keep) >= topk:
            break
        same = (classes == classes[i]) & (~suppressed)
        same[:i] = False
        if not same.any():
            continue
        a = boxes[i]
        b = boxes[same]
        ix0 = torch.maximum(a[0], b[:, 0])
        iy0 = torch.maximum(a[1], b[:, 1])
        ix1 = torch.minimum(a[2], b[:, 2])
        iy1 = torch.minimum(a[3], b[:, 3])
        inter = (ix1 - ix0).clamp(min=0) * (iy1 - iy0).clamp(min=0)
        area_a = (a[2] - a[0]).clamp(min=0) * (a[3] - a[1]).clamp(min=0)
        area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
        iou = inter / (area_a + area_b - inter).clamp(min=1e-6)
        idxs = torch.nonzero(same, as_tuple=False).squeeze(1)
        suppressed[idxs[iou > iou_thr]] = True
    idx = torch.tensor(keep, dtype=torch.long)
    return boxes[idx], scores[idx], classes[idx]


def decode_nms(cls_logits, box_logits, ctr_logits, score_thr=0.25, iou_thr=0.45, topk=16):
    preds = decode_outputs(cls_logits, box_logits, ctr_logits)
    out = []
    for boxes, scores, clses in preds:
        b, s, c = nms_per_class(boxes, scores, clses, score_thr, iou_thr, topk)
        out.append((b, s, c))
    return out
