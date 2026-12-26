#!/usr/bin/env python3
"""Held-out COCO-20 accuracy gate for the AskMe detector.

Evaluates a trained checkpoint on the fixed 600-image validation split of the
COCO-2017 20-class subset and fails (exit 1) if the metrics drop below the
checked-in floor in docs/accuracy_baseline.json. Run after any change to data,
architecture, loss or training recipe:

    python tools/detector/eval_coco.py \
        --checkpoint /tmp/askme-dev/checkpoints/best.pt \
        --root /tmp/askme-data --baseline docs/accuracy_baseline.json

The validation subset itself is dev-only (not shipped); the shipped runtime is
guarded separately by tests/detector_accuracy.rs on checked-in real fixtures.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import CLASS_NAMES, GRID_SIZES, INPUT_SIZE, STRIDES, AskMeTinyDet  # noqa: E402
from train import evaluate_map  # noqa: E402


class _Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def take(self, n: int) -> bytes:
        if self.pos + n > len(self.data):
            raise ValueError("truncated AMW1 file")
        out = self.data[self.pos:self.pos + n]
        self.pos += n
        return out

    def u8(self) -> int:
        return self.take(1)[0]

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def string(self) -> str:
        n = self.u8()
        return self.take(n).decode("utf-8")


def _parse_amw_layers(path: str) -> tuple[int, list[str], dict[str, nn.Conv2d]]:
    with open(path, "rb") as f:
        raw = f.read()
    r = _Reader(raw)
    if r.take(4) != b"AMW1":
        raise ValueError("invalid AMW1 magic")
    version = r.u32()
    input_size = r.u32()
    num_classes = r.u32()
    num_scales = r.u32()
    if version != 1:
        raise ValueError(f"unsupported AMW1 version {version}")
    strides = tuple(r.u32() for _ in range(num_scales))
    grids = tuple(r.u32() for _ in range(num_scales))
    if strides != STRIDES or grids != GRID_SIZES:
        raise ValueError(f"unexpected AMW1 strides/grids: {strides} / {grids}")
    num_tensors = r.u32()
    classes = [r.string() for _ in range(num_classes)]
    if classes != CLASS_NAMES:
        raise ValueError("AMW1 class names mismatch")
    layers: dict[str, nn.Conv2d] = {}
    for _ in range(num_tensors):
        name = r.string()
        oc, ic, k, stride, group = (r.u32() for _ in range(5))
        scales = np.frombuffer(r.take(oc * 4), dtype="<f4").copy()
        bias = np.frombuffer(r.take(oc * 4), dtype="<f4").copy()
        if group == 1:
            q_bytes = r.take(k * k * ic * oc)
            q = np.frombuffer(q_bytes, dtype=np.int8).reshape(k, k, ic, oc).astype(np.float32)
            w = (q * scales[None, None, None, :]).transpose(3, 2, 0, 1).copy()
        elif group == oc and group == ic:
            q_bytes = r.take(k * k * oc)
            q = np.frombuffer(q_bytes, dtype=np.int8).reshape(k, k, oc).astype(np.float32)
            w = (q * scales[None, None, :]).transpose(2, 0, 1)[:, None, :, :].copy()
        else:
            raise ValueError(f"unsupported group={group} in {name}")
        conv = nn.Conv2d(ic, oc, k, stride=stride, padding=k // 2, groups=group, bias=True)
        with torch.no_grad():
            conv.weight.copy_(torch.from_numpy(w))
            conv.bias.copy_(torch.from_numpy(bias))
        layers[name] = conv
    if r.pos != len(raw):
        raise ValueError(f"trailing bytes in AMW1: {len(raw) - r.pos}")
    return input_size, classes, layers


class AmwDetector(nn.Module):
    """Exact int8-dequantized folded AskMe-TinyDet loaded from an .amw file."""

    def __init__(self, amw_path: str):
        super().__init__()
        self.input_size, self.classes, layer_map = _parse_amw_layers(amw_path)
        self.layers = nn.ModuleDict({k.replace(".", "__"): v for k, v in layer_map.items()})

    def _l(self, name: str) -> nn.Conv2d:
        return self.layers[name.replace(".", "__")]

    def _ds(self, x, name: str, residual: bool = False):
        y = F.relu6(self._l(f"{name}.dw")(x))
        y = self._l(f"{name}.pw")(y)
        if residual:
            y = y + x
        return F.relu6(y)

    def _head(self, x, name: str):
        y = F.relu6(self._l(f"{name}.dw")(x))
        y = F.relu6(self._l(f"{name}.pw")(y))
        return self._l(f"{name}.cls")(y), self._l(f"{name}.box")(y), self._l(f"{name}.ctr")(y)

    def forward(self, x):
        x = F.relu6(self._l("stem")(x))
        x = self._ds(x, "s1", False)
        x = self._ds(x, "s2", False)
        p3 = self._ds(x, "s3", True)
        p3 = self._ds(p3, "s3b", True)
        x = self._ds(p3, "s4", False)
        p4 = self._ds(x, "s5", True)
        x = self._ds(p4, "s6", False)
        p5 = self._ds(x, "s7", True)

        f5 = F.relu6(self._l("lat5")(p5))
        f4 = F.relu6(self._l("lat4")(p4)) + F.interpolate(f5, scale_factor=2.0, mode="nearest")
        f4 = self._ds(f4, "smooth4", False)
        f3 = F.relu6(self._l("lat3")(p3)) + F.interpolate(f4, scale_factor=2.0, mode="nearest")
        f3 = self._ds(f3, "smooth3", False)
        return [self._head(f3, "head3"), self._head(f4, "head4"), self._head(f5, "head5")]


def main() -> int:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", help="PyTorch checkpoint (.pt state_dict or resume dict)")
    src.add_argument("--amw", help="Exported int8 .amw model file")
    ap.add_argument("--root", default="/tmp/askme-data")
    ap.add_argument("--imgs", default=None, help="override cache image npy path")
    ap.add_argument("--boxes", default=None, help="override cache boxes json path")
    ap.add_argument("--baseline", default="docs/accuracy_baseline.json")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    imgs = np.load(args.imgs or f"{args.root}/cache160_imgs.npy", mmap_mode="r")
    meta = json.load(open(args.boxes or f"{args.root}/cache160_boxes.json"))
    boxes = meta["boxes"]
    n_train, n_val = meta["train_count"], meta["val_count"]
    val_idx = list(range(n_train, n_train + n_val))
    if args.amw:
        model = AmwDetector(args.amw)
        img_size = model.input_size
    else:
        model = AskMeTinyDet()
        sd = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and "model" in sd:
            sd = sd["model"]
        model.load_state_dict(sd)
        img_size = INPUT_SIZE
    metrics = evaluate_map(model, imgs, boxes, val_idx, "cpu", img_size=img_size)
    metrics["mode"] = "amw_int8" if args.amw else "pytorch_fp32"
    print(json.dumps(metrics, indent=2))
    if not os.path.exists(args.baseline):
        print(f"ACCURACY GATE FAILED: baseline file {args.baseline} is missing (fail-closed)", file=sys.stderr)
        return 2
    base = json.load(open(args.baseline))
    failures = []
    for key in ("mAP@0.50", "precision@0.25", "recall@0.25"):
        floor = float(base.get(key, 0.0))
        got = float(metrics.get(key, 0.0))
        if got + 1e-9 < floor:
            failures.append(f"{key}: got {got:.4f} < floor {floor:.4f}")
    for cname, floor in base.get("per_class_floors", {}).items():
        got = float(metrics.get("per_class_ap", {}).get(cname, 0.0))
        if got + 1e-9 < float(floor):
            failures.append(f"AP[{cname}]: got {got:.4f} < floor {float(floor):.4f}")
    if failures:
        print("ACCURACY GATE FAILED:", file=sys.stderr)
        for f in failures:
            print("  -", f, file=sys.stderr)
        return 1
    print("accuracy gate PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
