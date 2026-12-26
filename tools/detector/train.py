#!/usr/bin/env python3
"""Train AskMe-TinyDet v2 from random initialization on the COCO-2017 subset.

Dev-only tooling (requires torch+numpy+Pillow). The resulting int8 weights are
exported into AskMe's own zero-dependency Rust inference runtime.
Objective: dense FCOS-style focal classification + GIoU/L1 box + centerness.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from model import (
    AskMeTinyDet, CLASS_NAMES, GRID_SIZES, INPUT_SIZE, NUM_CLASSES, STRIDES,
    count_params, decode_outputs,
)

SIZE_THRESHOLDS = (30.0, 76.0)  # px at 160x160 -> assigned stride 8/16/32
CENTER_RADIUS = 1.5             # center sampling radius in stride units


def _grid_sizes_for(img_size: int) -> tuple[int, ...]:
    if img_size <= 0 or img_size % max(STRIDES) != 0:
        raise ValueError(f"img_size must be a positive multiple of {max(STRIDES)}, got {img_size}")
    return tuple(img_size // s for s in STRIDES)


def compute_sample_probs(boxes_list, n_items: int) -> tuple[np.ndarray, np.ndarray]:
    """Two-pass class-balanced inverse-sqrt image sampling probabilities."""
    cls_img_count = np.zeros(NUM_CLASSES, dtype=np.float64)
    present_per_img: list[list[int]] = []
    for i in range(n_items):
        present = sorted({c for c, *_ in boxes_list[i]})
        present_per_img.append(present)
        for c in present:
            cls_img_count[c] += 1.0
    img_weight = np.zeros(n_items, dtype=np.float64)
    for i, present in enumerate(present_per_img):
        if present:
            img_weight[i] = sum(1.0 / math.sqrt(max(1.0, cls_img_count[c])) for c in present)
        else:
            img_weight[i] = 0.05
    total_w = img_weight.sum()
    sample_prob = img_weight / total_w if total_w > 0 else np.full(n_items, 1.0 / max(1, n_items))
    return sample_prob, cls_img_count


def build_targets(boxes_list, img_size: int = INPUT_SIZE):
    grid_sizes = _grid_sizes_for(img_size)
    B = len(boxes_list)
    cls_targets, box_targets, ctr_targets, pos_masks = [], [], [], []
    pos_total = 0
    size_scale = img_size / float(INPUT_SIZE)
    s_lo, s_hi = SIZE_THRESHOLDS[0] * size_scale, SIZE_THRESHOLDS[1] * size_scale
    for si, stride in enumerate(STRIDES):
        gh = gw = grid_sizes[si]
        cls_t = np.zeros((B, NUM_CLASSES, gh, gw), dtype=np.float32)
        box_t = np.zeros((B, 4, gh, gw), dtype=np.float32)
        ctr_t = np.zeros((B, 1, gh, gw), dtype=np.float32)
        pos_m = np.zeros((B, 1, gh, gw), dtype=np.float32)
        for bi, boxes in enumerate(boxes_list):
            cell_owner = {}  # (gy, gx) -> (area, cid, ltrb)
            for cid, x0, y0, x1, y1 in boxes:
                w_px = (x1 - x0) * img_size
                h_px = (y1 - y0) * img_size
                if w_px <= 0.5 or h_px <= 0.5:
                    continue
                mx = max(w_px, h_px)
                if mx <= s_lo:
                    target_s = 0
                elif mx <= s_hi:
                    target_s = 1
                else:
                    target_s = 2
                if target_s != si:
                    continue
                x0_px, y0_px = x0 * img_size, y0 * img_size
                x1_px, y1_px = x1 * img_size, y1 * img_size
                cx_px = (x0_px + x1_px) * 0.5
                cy_px = (y0_px + y1_px) * 0.5
                cgx = min(max(int(cx_px / stride), 0), gw - 1)
                cgy = min(max(int(cy_px / stride), 0), gh - 1)
                radius = CENTER_RADIUS * stride
                cand = []
                for gy in range(max(0, cgy - 1), min(gh, cgy + 2)):
                    for gx in range(max(0, cgx - 1), min(gw, cgx + 2)):
                        ccx = (gx + 0.5) * stride
                        ccy = (gy + 0.5) * stride
                        if not (x0_px <= ccx <= x1_px and y0_px <= ccy <= y1_px):
                            continue
                        if abs(ccx - cx_px) > radius or abs(ccy - cy_px) > radius:
                            continue
                        cand.append((gx, gy))
                if not cand:
                    cand = [(cgx, cgy)]
                area = w_px * h_px
                for gx, gy in cand:
                    ccx = (gx + 0.5) * stride
                    ccy = (gy + 0.5) * stride
                    l = max(0.05, (ccx - x0_px) / stride)
                    t = max(0.05, (ccy - y0_px) / stride)
                    r = max(0.05, (x1_px - ccx) / stride)
                    b = max(0.05, (y1_px - ccy) / stride)
                    key = (gy, gx)
                    prev = cell_owner.get(key)
                    if prev is not None and prev[0] <= area:
                        continue
                    cell_owner[key] = (area, cid, (l, t, r, b))
            for (gy, gx), (_, cid, (l, t, r, b)) in cell_owner.items():
                cls_t[bi, cid, gy, gx] = 1.0
                box_t[bi, :, gy, gx] = (l, t, r, b)
                pos_m[bi, 0, gy, gx] = 1.0
                ctr = math.sqrt(
                    (min(l, r) / max(l, r)) * (min(t, b) / max(t, b))
                )
                ctr_t[bi, 0, gy, gx] = ctr
                pos_total += 1
        cls_targets.append(torch.from_numpy(cls_t))
        box_targets.append(torch.from_numpy(box_t))
        ctr_targets.append(torch.from_numpy(ctr_t))
        pos_masks.append(torch.from_numpy(pos_m))
    return cls_targets, box_targets, ctr_targets, pos_masks, pos_total


def focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    p = torch.sigmoid(logits).clamp(1e-4, 1.0 - 1e-4)
    pos = targets > 0.5
    neg = ~pos
    pos_loss = -alpha * ((1.0 - p) ** gamma) * torch.log(p) * pos
    neg_loss = -(1.0 - alpha) * (p ** gamma) * torch.log(1.0 - p) * neg
    return pos_loss.sum() + neg_loss.sum()


def giou_loss_sum(pred_xyxy, target_xyxy):
    px0, py0, px1, py1 = pred_xyxy.unbind(1)
    tx0, ty0, tx1, ty1 = target_xyxy.unbind(1)
    ix0 = torch.maximum(px0, tx0)
    iy0 = torch.maximum(py0, ty0)
    ix1 = torch.minimum(px1, tx1)
    iy1 = torch.minimum(py1, ty1)
    inter = (ix1 - ix0).clamp(min=0) * (iy1 - iy0).clamp(min=0)
    pa = (px1 - px0).clamp(min=0) * (py1 - py0).clamp(min=0)
    ta = (tx1 - tx0).clamp(min=0) * (ty1 - ty0).clamp(min=0)
    union = (pa + ta - inter).clamp(min=1e-6)
    iou = inter / union
    cx0 = torch.minimum(px0, tx0)
    cy0 = torch.minimum(py0, ty0)
    cx1 = torch.maximum(px1, tx1)
    cy1 = torch.maximum(py1, ty1)
    ca = (cx1 - cx0).clamp(min=0) * (cy1 - cy0).clamp(min=0)
    giou = iou - (ca - union) / ca.clamp(min=1e-6)
    return (1.0 - giou).sum()


def compute_loss(outputs, targets):
    cls_targets, box_targets, ctr_targets, pos_masks, pos_total = targets
    denom = float(max(1, pos_total))
    cls_sum = 0.0
    box_sum = 0.0
    ctr_sum = 0.0
    for si in range(len(STRIDES)):
        cls, box, ctr = outputs[si]
        cls_sum = cls_sum + focal_loss(cls, cls_targets[si])
        m = pos_masks[si][:, 0] > 0.5
        n = int(m.sum())
        if n == 0:
            continue
        b_idx, ys, xs = torch.nonzero(m, as_tuple=True)
        gh, gw = cls.shape[-2], cls.shape[-1]
        raw = box[b_idx, :, ys, xs]  # [n,4] raw ltrb
        ltrb = torch.exp(torch.clamp(raw, -5.0, 2.5))
        gx = xs.float()
        gy = ys.float()
        # Normalized centre coordinates.
        cx = (gx + 0.5) / gw
        cy = (gy + 0.5) / gh
        l_n = ltrb[:, 0] / gw
        t_n = ltrb[:, 1] / gh
        r_n = ltrb[:, 2] / gw
        b_n = ltrb[:, 3] / gh
        pred_xyxy = torch.stack([cx - l_n, cy - t_n, cx + r_n, cy + b_n], 1)

        tgt = box_targets[si][b_idx, :, ys, xs]
        tl, tt, tr, tb = tgt.unbind(1)
        tgt_xyxy = torch.stack(
            [cx - tl / gw, cy - tt / gh, cx + tr / gw, cy + tb / gh], 1
        )
        giou = giou_loss_sum(pred_xyxy, tgt_xyxy)
        tgt_norm = torch.stack([tl / gw, tt / gh, tr / gw, tb / gh], 1)
        pred_norm = torch.stack([l_n, t_n, r_n, b_n], 1)
        l1 = F.l1_loss(pred_norm, tgt_norm, reduction="sum")
        box_sum = box_sum + 2.0 * giou + 0.5 * l1

        ctr_raw = ctr[b_idx, 0, ys, xs]
        ctr_tgt = ctr_targets[si][b_idx, 0, ys, xs]
        ctr_sum = ctr_sum + F.binary_cross_entropy_with_logits(
            ctr_raw, ctr_tgt, reduction="sum"
        )
    cls_l = cls_sum / denom
    box_l = box_sum / denom
    ctr_l = ctr_sum / denom
    total = cls_l + box_l + ctr_l
    return total, cls_l.detach(), box_l.detach(), ctr_l.detach()


def apply_zoom_aug(x, boxes_used, rng, p=0.75):
    """Apply a batched random zoom-in crop (with translation) to CHW images.

    For each image we sample a square window side `cw = 1/s` (s in [0.90, 1.35])
    and origin `(xo, yo)`, then bilinearly resample the window to the full input
    canvas. Boxes transform as `(coord - origin) * s`, clipped to [0, 1]; boxes
    shrunk below 0.4% of the canvas on either axis are dropped. Because the
    window can extend past the image for s < 1, border pixels are replicated.
    """
    thetas = []
    out_boxes = []
    for bi, bs in enumerate(boxes_used):
        if rng.random() < p:
            s = float(rng.uniform(0.90, 1.35))
            cw = 1.0 / s
            lo, hi = min(0.0, 1.0 - cw), max(0.0, 1.0 - cw)
            xo = float(rng.uniform(lo, hi))
            yo = float(rng.uniform(lo, hi))
            nb = []
            for c, x0, y0, x1, y1 in bs:
                nx0 = max(0.0, min(1.0, (x0 - xo) * s))
                ny0 = max(0.0, min(1.0, (y0 - yo) * s))
                nx1 = max(0.0, min(1.0, (x1 - xo) * s))
                ny1 = max(0.0, min(1.0, (y1 - yo) * s))
                if nx1 - nx0 > 0.004 and ny1 - ny0 > 0.004:
                    nb.append((c, nx0, ny0, nx1, ny1))
            bs = nb
            thetas.append([cw, 0.0, 2.0 * xo + cw - 1.0, 0.0, cw, 2.0 * yo + cw - 1.0])
        else:
            thetas.append([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        out_boxes.append(bs)
    theta = torch.tensor(thetas, dtype=torch.float32).reshape(len(boxes_used), 2, 3)
    grid = torch.nn.functional.affine_grid(theta, x.shape, align_corners=False)
    x = torch.nn.functional.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return x, out_boxes


def make_batch(imgs_np, boxes_list, idxs, augment=True, zoom_aug=True, img_size: int = INPUT_SIZE,
               return_boxes: bool = False, rng=None):
    _grid_sizes_for(img_size)
    arr = imgs_np[idxs].astype(np.float32) / 127.5 - 1.0
    x = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
    if x.shape[-2] != img_size or x.shape[-1] != img_size:
        x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", align_corners=False)
    boxes_used = []
    if augment:
        if rng is None:
            rng = np.random.default_rng()
        # Batched random zoom-in crop (implies random translation too). Sampling
        # random square windows makes the detector scale/translation robust, which
        # both helps small-object recall and makes crop/tile inference valid.
        if zoom_aug:
            x, boxes_used = apply_zoom_aug(x, [list(boxes_list[idx]) for idx in idxs], rng)
            for bi in range(len(idxs)):
                bs = boxes_used[bi]
                if rng.random() < 0.5:
                    x[bi] = torch.flip(x[bi], dims=[2])
                    bs = [(c, 1.0 - x1, y0, 1.0 - x0, y1) for (c, x0, y0, x1, y1) in bs]
                if rng.random() < 0.15:
                    x[bi] = torch.flip(x[bi], dims=[1])
                    bs = [(c, x0, 1.0 - y1, x1, 1.0 - y0) for (c, x0, y0, x1, y1) in bs]
                gain = float(rng.uniform(0.84, 1.18))
                bias = float(rng.uniform(-0.08, 0.08))
                contrast = float(rng.uniform(0.86, 1.16))
                gray = float(rng.uniform(0.82, 1.18))
                mean = x[bi].mean()
                x[bi] = ((x[bi] - mean) * contrast + mean) * gain + bias
                if rng.random() < 0.15:
                    lum = x[bi].mean(0, keepdim=True)
                    x[bi] = (0.35 * x[bi] + 0.65 * lum) * gray
                if rng.random() < 0.2:
                    # Random erasing / cutout: light regularizer for tiny detectors.
                    eh_lo = max(1, int(round(10 * img_size / INPUT_SIZE)))
                    eh_hi = max(eh_lo + 1, min(img_size, int(round(34 * img_size / INPUT_SIZE))))
                    eh = int(rng.integers(eh_lo, eh_hi))
                    ew = int(rng.integers(eh_lo, eh_hi))
                    ey = int(rng.integers(0, max(1, img_size - eh)))
                    ex = int(rng.integers(0, max(1, img_size - ew)))
                    x[bi, :, ey:ey + eh, ex:ex + ew] = float(rng.uniform(-0.2, 0.2))
                boxes_used[bi] = bs
        else:
            for bi, idx in enumerate(idxs):
                bs = list(boxes_list[idx])
                if rng.random() < 0.5:
                    x[bi] = torch.flip(x[bi], dims=[2])
                    bs = [(c, 1.0 - x1, y0, 1.0 - x0, y1) for (c, x0, y0, x1, y1) in bs]
                boxes_used.append(bs)
                gain = float(rng.uniform(0.86, 1.16))
                bias = float(rng.uniform(-0.07, 0.07))
                contrast = float(rng.uniform(0.88, 1.14))
                mean = x[bi].mean()
                x[bi] = ((x[bi] - mean) * contrast + mean) * gain + bias
        x = torch.clamp(x, -1.2, 1.2)
    else:
        boxes_used = [list(boxes_list[idx]) for idx in idxs]
    targets = build_targets(boxes_used, img_size=img_size)
    if return_boxes:
        return x, targets, boxes_used
    return x, targets


def iou_xyxy(a, b):
    x0 = max(a[0], b[0]); y0 = max(a[1], b[1])
    x1 = min(a[2], b[2]); y1 = min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, area_a + area_b - inter)


@torch.no_grad()
def evaluate_map(model, imgs_np, boxes_list, idxs, device, score_thr=0.05,
                 iou_thr=0.5, nms_thr=0.45, batch_size=64, max_dets=50,
                 img_size: int = INPUT_SIZE):
    _grid_sizes_for(img_size)
    model.eval()
    per_cls_preds = [[] for _ in range(NUM_CLASSES)]
    per_cls_gts = [[] for _ in range(NUM_CLASSES)]
    gt_counts = []
    preds_by_img = []
    for start in range(0, len(idxs), batch_size):
        batch_idx = idxs[start:start + batch_size]
        arr = imgs_np[batch_idx].astype(np.float32) / 127.5 - 1.0
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous().to(device)
        if x.shape[-2] != img_size or x.shape[-1] != img_size:
            x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", align_corners=False)
        outs = model(x)
        cls_l = [o[0].cpu() for o in outs]
        box_l = [o[1].cpu() for o in outs]
        ctr_l = [o[2].cpu() for o in outs]
        dec = decode_outputs(cls_l, box_l, ctr_l, topk=100)
        for boxes, scores, clses in dec:
            mask = scores >= score_thr
            boxes, scores, clses = boxes[mask], scores[mask], clses[mask]
            order = torch.argsort(scores, descending=True)[:max_dets]
            boxes, scores, clses = boxes[order], scores[order], clses[order]
            preds_by_img.append((boxes.numpy(), scores.numpy(), clses.numpy()))
    n_eval = len(idxs)
    for bi in range(n_eval):
        gts = boxes_list[idxs[bi]]
        gt_counts.append(len(gts))
        for cid, x0, y0, x1, y1 in gts:
            per_cls_gts[cid].append((bi, [x0, y0, x1, y1]))
        boxes, scores, clses = preds_by_img[bi]
        keep_mask = np.ones(len(scores), dtype=bool)
        for i in range(len(scores)):
            if not keep_mask[i]:
                continue
            for j in range(i + 1, len(scores)):
                if not keep_mask[j] or clses[j] != clses[i]:
                    continue
                if iou_xyxy(boxes[i], boxes[j]) > nms_thr:
                    keep_mask[j] = False
        for i in range(len(scores)):
            if keep_mask[i]:
                per_cls_preds[int(clses[i])].append((float(scores[i]), bi, boxes[i].tolist()))

    def ap_for_class(clsid, iou_t=0.5):
        gts = per_cls_gts[clsid]
        n_gt = len(gts)
        if n_gt == 0:
            return None, 0
        preds = sorted(per_cls_preds[clsid], key=lambda t: -t[0])
        if not preds:
            return 0.0, n_gt
        matched = {}
        for bi, box in gts:
            matched.setdefault(bi, []).append([False, box])
        tp = np.zeros(len(preds), dtype=np.float32)
        fp = np.zeros(len(preds), dtype=np.float32)
        for pi, (score, bi, box) in enumerate(preds):
            gt_list = matched.get(bi, [])
            best_iou, best_j = 0.0, -1
            for j, (used, gbox) in enumerate(gt_list):
                if used:
                    continue
                v = iou_xyxy(box, gbox)
                if v > best_iou:
                    best_iou, best_j = v, j
            if best_j >= 0 and best_iou >= iou_t:
                gt_list[best_j][0] = True
                tp[pi] = 1.0
            else:
                fp[pi] = 1.0
        tp_c = np.cumsum(tp)
        fp_c = np.cumsum(fp)
        rec = tp_c / n_gt
        prec = tp_c / np.maximum(tp_c + fp_c, 1e-9)
        mrec = np.concatenate([[0.0], rec, [1.0]])
        mpre = np.concatenate([[0.0], prec, [0.0]])
        for k in range(len(mpre) - 2, -1, -1):
            mpre[k] = max(mpre[k], mpre[k + 1])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
        return ap, n_gt

    aps, per_class_ap, n_gt_by_cls = [], {}, {}
    tp_at, fp_at = 0, 0
    scores_thr = 0.25
    for c in range(NUM_CLASSES):
        ap, ngt = ap_for_class(c, iou_thr)
        n_gt_by_cls[CLASS_NAMES[c]] = ngt
        if ap is not None:
            aps.append(ap)
            per_class_ap[CLASS_NAMES[c]] = round(ap, 4)
        # Deployment-threshold precision/recall.
        gts = per_cls_gts[c]
        matched = {}
        for bi, box in gts:
            matched.setdefault(bi, []).append([False, box])
        for score, bi, box in sorted(per_cls_preds[c], key=lambda t: -t[0]):
            if score < scores_thr:
                break
            gt_list = matched.get(bi, [])
            best_iou, best_j = 0.0, -1
            for j, (used, gbox) in enumerate(gt_list):
                if used:
                    continue
                v = iou_xyxy(box, gbox)
                if v > best_iou:
                    best_iou, best_j = v, j
            if best_j >= 0 and best_iou >= 0.5:
                gt_list[best_j][0] = True
                tp_at += 1
            else:
                fp_at += 1
    total_gt = sum(gt_counts)
    fn_at = max(0, total_gt - tp_at)
    precision = tp_at / max(1, tp_at + fp_at)
    recall = tp_at / max(1, total_gt)
    mAP = float(np.mean(aps)) if aps else 0.0
    return {
        "mAP@0.50": mAP,
        "classes_with_gt": len(aps),
        "per_class_gt": n_gt_by_cls,
        "per_class_ap": per_class_ap,
        "precision@0.25": precision,
        "recall@0.25": recall,
        "tp": tp_at, "fp": fp_at, "fn": fn_at, "gt": total_gt,
    }


def save_checkpoint(path: str, model, opt, epoch: int, global_step: int, best_map: float, state_dict_only: bool = False):
    tmp = path + ".tmp"
    if state_dict_only:
        torch.save(model.state_dict(), tmp)
    else:
        torch.save({
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "best_map": best_map,
        }, tmp)
    os.replace(tmp, path)


def load_resume(path: str, model, opt, device: str, reset_epoch: bool = False) -> tuple[int, int, float]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"])
        if not reset_epoch:
            if "optimizer" in ckpt:
                opt.load_state_dict(ckpt["optimizer"])
            return int(ckpt.get("epoch", 0)) + 1, int(ckpt.get("global_step", 0)), float(ckpt.get("best_map", -1.0))
        return 1, 0, -1.0
    model.load_state_dict(ckpt)
    return 1, 0, -1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/tmp/askme-data")
    ap.add_argument("--imgs", default=None, help="override cache image npy path")
    ap.add_argument("--boxes", default=None, help="override cache boxes json path")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", default="/tmp/askme-dev/checkpoints")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--fine-tune", action="store_true", help="when resuming, reset optimizer and epoch counter")
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--img-size", type=int, default=INPUT_SIZE)
    ap.add_argument("--balanced", type=int, default=1)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--warmup-epochs", type=float, default=0.0, help="0 uses default min(2, max(1, epochs//10))")
    args = ap.parse_args()
    _grid_sizes_for(args.img_size)
    torch.set_num_threads(args.threads)
    device = "cpu"
    os.makedirs(args.out, exist_ok=True)

    imgs = np.load(args.imgs or f"{args.root}/cache160_imgs.npy", mmap_mode="r")
    meta = json.load(open(args.boxes or f"{args.root}/cache160_boxes.json"))
    boxes = meta["boxes"]
    n_train = meta["train_count"]
    n_val = meta["val_count"]
    train_idx = list(range(n_train))
    val_idx = list(range(n_train, n_train + n_val))
    if args.max_train > 0:
        train_idx = train_idx[:args.max_train]
    # Two-pass class-balanced image sampling weights: rarer classes get more views.
    sample_prob, cls_img_count = compute_sample_probs(boxes, len(train_idx))
    sampling_desc = (
        "class-balanced inverse-sqrt image sampling (--balanced=1)"
        if args.balanced
        else "uniform images (no class-balanced oversampling, --balanced=0)"
    )
    print("class image counts:", {CLASS_NAMES[i]: int(cls_img_count[i]) for i in range(NUM_CLASSES)}, flush=True)
    print(f"dataset: {len(train_idx)} train, {len(val_idx)} val, img_size={args.img_size}, sampling={sampling_desc}", flush=True)

    model = AskMeTinyDet().to(device)
    print(f"params: {count_params(model):,} (~{count_params(model)/1024:.1f} KB int8)", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    start_epoch = 1
    global_step = 0
    best_map = -1.0
    if args.resume:
        start_epoch, global_step, best_map = load_resume(
            args.resume, model, opt, device, reset_epoch=args.fine_tune
        )
        print(f"resumed {args.resume} (start_epoch={start_epoch}, global_step={global_step}, best_map={best_map:.4f})", flush=True)
    steps_per_epoch = math.ceil(len(train_idx) / args.batch)
    total_steps = steps_per_epoch * args.epochs
    warmup_ep = args.warmup_epochs if args.warmup_epochs > 0 else min(2, max(1, args.epochs // 10))
    warmup_steps = int(round(steps_per_epoch * warmup_ep))

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t0 = time.time()
        rng = np.random.default_rng(1000 + epoch)
        if args.balanced:
            order = rng.choice(np.array(train_idx), size=len(train_idx), replace=True, p=sample_prob)
        else:
            order = np.array(train_idx)
            rng.shuffle(order)
        loss_acc = cls_acc = box_acc = ctr_acc = 0.0
        n_batches = 0
        for start in range(0, len(order), args.batch):
            idxs = order[start:start + args.batch].tolist()
            x, targets = make_batch(imgs, boxes, idxs, augment=True, img_size=args.img_size)
            opt.zero_grad(set_to_none=True)
            outs = model(x)
            loss, cls_l, box_l, ctr_l = compute_loss(outs, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if global_step < warmup_steps:
                lr_now = args.lr * (global_step + 1) / max(1, warmup_steps)
            else:
                prog = min(1.0, (global_step - warmup_steps) / max(1, total_steps - warmup_steps))
                lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
            for g in opt.param_groups:
                g["lr"] = lr_now
            opt.step()
            global_step += 1
            loss_acc += float(loss.detach())
            cls_acc += float(cls_l)
            box_acc += float(box_l)
            ctr_acc += float(ctr_l)
            n_batches += 1
            if n_batches % 20 == 0:
                print(f"  ep {epoch} step {n_batches}/{steps_per_epoch} loss {loss_acc/n_batches:.3f} "
                      f"cls {cls_acc/n_batches:.3f} box {box_acc/n_batches:.3f} "
                      f"ctr {ctr_acc/n_batches:.3f} lr {lr_now:.2e}", flush=True)
        dt = time.time() - t0
        print(f"epoch {epoch}/{args.epochs}: loss={loss_acc/max(1,n_batches):.4f} "
              f"(cls={cls_acc/max(1,n_batches):.4f}, box={box_acc/max(1,n_batches):.4f}, "
              f"ctr={ctr_acc/max(1,n_batches):.4f}) {dt:.1f}s", flush=True)
        save_checkpoint(f"{args.out}/last.pt", model, opt, epoch, global_step, best_map, state_dict_only=False)
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            t_eval = time.time()
            metrics = evaluate_map(model, imgs, boxes, val_idx, device, img_size=args.img_size)
            print(f"eval ep {epoch} ({time.time()-t_eval:.1f}s): mAP@0.5={metrics['mAP@0.50']:.4f} "
                  f"P@0.25={metrics['precision@0.25']:.3f} R@0.25={metrics['recall@0.25']:.3f} "
                  f"tp={metrics['tp']} fp={metrics['fp']} fn={metrics['fn']}", flush=True)
            print("  per-class AP:", metrics["per_class_ap"], flush=True)
            with open(f"{args.out}/metrics.json", "w") as f:
                json.dump({
                    "epoch": epoch,
                    "balanced": int(args.balanced),
                    "sampling": sampling_desc,
                    "img_size": int(args.img_size),
                    "train_images": len(train_idx),
                    "val_images": len(val_idx),
                    **metrics,
                }, f, indent=2)
            if metrics["mAP@0.50"] > best_map:
                best_map = metrics["mAP@0.50"]
                save_checkpoint(f"{args.out}/best.pt", model, opt, epoch, global_step, best_map, state_dict_only=True)
                print("  new best saved", flush=True)
    print("training done; best mAP@0.5 =", best_map, flush=True)


if __name__ == "__main__":
    main()
