#!/usr/bin/env python3
"""Fold BatchNorm, quantize AskMe-TinyDet to per-channel int8 and write .amw.

The `.amw` container is AskMe's own tiny model format, read by the zero-crate
Rust runtime in `src/ml/detect.rs`. No pretrained weights are involved: the
checkpoint must originate from `train.py` or a resumed run of it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct

import numpy as np
import torch

from model import CLASS_NAMES, GRID_SIZES, INPUT_SIZE, NUM_CLASSES, STRIDES, AskMeTinyDet


def fold_conv_bn(conv: torch.nn.Conv2d, bn: torch.nn.BatchNorm2d | None):
    w = conv.weight.detach().float()
    if conv.bias is not None:
        b = conv.bias.detach().float()
    else:
        b = torch.zeros(w.shape[0], dtype=torch.float32)
    if bn is None:
        return w, b
    gamma = bn.weight.detach().float()
    beta = bn.bias.detach().float()
    mean = bn.running_mean.detach().float()
    var = bn.running_var.detach().float()
    scale = gamma / torch.sqrt(var + bn.eps)
    w = w * scale[:, None, None, None]
    b = (b - mean) * scale + beta
    return w, b


def quantize_tensor(name: str, conv: torch.nn.Conv2d, bn=None):
    w, bias = fold_conv_bn(conv, bn)
    oc, ic_per_group, kh, kw = w.shape
    groups = conv.groups
    assert groups in (1, oc), "only dense or depthwise convolutions are supported"
    if groups != 1 and groups == oc:
        # shape [C, 1, k, k] -> runtime [k, k, C]
        w_flat = w.reshape(oc, kh, kw)
        w_runtime = w_flat.permute(1, 2, 0).contiguous()
        per_ch = w_runtime.reshape(kh * kw * oc, oc) if False else None
        # per out-channel scale is per input channel C == out channel C
        maxabs = w_flat.abs().amax(dim=(1, 2))
    else:
        # PyTorch [oc, ic, k, k] -> runtime [k, k, ic, oc]
        w_runtime = w.permute(2, 3, 1, 0).contiguous()
        maxabs = w.abs().amax(dim=(1, 2, 3))
    scales = torch.where(maxabs > 1e-12, maxabs / 127.0, torch.ones_like(maxabs))
    q = torch.round(w_runtime / (scales.reshape((1, 1, 1, oc)) if groups == 1 else scales.reshape((1, 1, oc))))
    q = q.clamp(-127, 127).to(torch.int8).cpu().numpy()
    scales_np = scales.cpu().numpy().astype(np.float32)
    bias_np = bias.cpu().numpy().astype(np.float32)
    return {
        "name": name,
        "out_c": int(oc),
        "in_c": int(conv.in_channels),
        "k": int(kh),
        "stride": int(conv.stride[0]),
        "group": int(groups),
        "scales": scales_np,
        "bias": bias_np,
        "q": q,
    }


def write_amw(path: str, tensors: list[dict], input_size=INPUT_SIZE, classes=CLASS_NAMES):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(b"AMW1")
        f.write(struct.pack("<IIII", 1, input_size, len(classes), len(STRIDES)))
        f.write(struct.pack(f"<{len(STRIDES)}I", *STRIDES))
        f.write(struct.pack(f"<{len(GRID_SIZES)}I", *GRID_SIZES))
        f.write(struct.pack("<I", len(tensors)))
        for name in classes:
            b = name.encode("utf-8")
            f.write(struct.pack("<B", len(b)))
            f.write(b)
        for t in tensors:
            nb = t["name"].encode("utf-8")
            f.write(struct.pack("<B", len(nb)))
            f.write(nb)
            f.write(struct.pack("<IIIII", t["out_c"], t["in_c"], t["k"], t["stride"], t["group"]))
            f.write(t["scales"].astype("<f4").tobytes())
            f.write(t["bias"].astype("<f4").tobytes())
            f.write(t["q"].astype(np.int8).tobytes())
    os.replace(tmp, path)
    with open(path, "rb") as rf:
        h = hashlib.sha256(rf.read()).hexdigest()
    return h


def export_checkpoint(checkpoint: str, out_path: str, metrics_path: str | None = None, balanced: int | None = None):
    model = AskMeTinyDet()
    sd = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]
    model.load_state_dict(sd)
    model.eval()

    tensors = []
    tensors.append(quantize_tensor("stem", model.stem.conv, model.stem.bn))
    for name in ("s1", "s2", "s3", "s3b", "s4", "s5", "s6", "s7"):
        blk = getattr(model, name)
        tensors.append(quantize_tensor(f"{name}.dw", blk.dw, blk.dw_bn))
        tensors.append(quantize_tensor(f"{name}.pw", blk.pw, blk.pw_bn))
    for name in ("lat5", "lat4", "lat3"):
        m = getattr(model, name)
        tensors.append(quantize_tensor(name, m.conv, m.bn))
    for name in ("smooth4", "smooth3"):
        m = getattr(model, name)
        tensors.append(quantize_tensor(f"{name}.dw", m.dw, m.dw_bn))
        tensors.append(quantize_tensor(f"{name}.pw", m.pw, m.pw_bn))
    for name in ("head3", "head4", "head5"):
        h = getattr(model, name)
        tensors.append(quantize_tensor(f"{name}.dw", h.dw, h.dw_bn))
        tensors.append(quantize_tensor(f"{name}.pw", h.pw.conv, h.pw.bn))
        tensors.append(quantize_tensor(f"{name}.cls", h.cls, None))
        tensors.append(quantize_tensor(f"{name}.box", h.box, None))
        tensors.append(quantize_tensor(f"{name}.ctr", h.ctr, None))
    digest = write_amw(out_path, tensors)
    size = sum(t["q"].nbytes + t["scales"].nbytes + t["bias"].nbytes for t in tensors)
    ckpt_sha = hashlib.sha256(open(checkpoint, "rb").read()).hexdigest()
    metrics = None
    if metrics_path:
        try:
            metrics = json.load(open(metrics_path))
        except Exception:
            metrics = None
    is_balanced = (
        bool(balanced)
        if balanced is not None
        else (bool(metrics["balanced"]) if metrics and "balanced" in metrics else True)
    )
    sampling_desc = (
        metrics["sampling"]
        if metrics and "sampling" in metrics
        else (
            "class-balanced inverse-sqrt image sampling (--balanced=1)"
            if is_balanced
            else "uniform images (no class-balanced oversampling, --balanced=0)"
        )
    )
    train_images = int(metrics.get("train_images", 20000)) if metrics else 20000
    val_images = int(metrics.get("val_images", 600)) if metrics else 600
    meta = {
        "format": "AMW1",
        "model": "AskMe-TinyDet-v4 (DSConv-FPN-FCOS)",
        "input_size": INPUT_SIZE,
        "classes": CLASS_NAMES,
        "strides": list(STRIDES),
        "grid_sizes": list(GRID_SIZES),
        "tensors": len(tensors),
        "weight_bytes": sum(t["q"].nbytes for t in tensors),
        "payload_bytes": size,
        "file_bytes": len(open(out_path, "rb").read()),
        "sha256": digest,
        "source_checkpoint_sha256": ckpt_sha,
        "training": {
            "random_init": True,
            "pretrained_checkpoints": False,
            "tool": "tools/detector/train.py",
            "dataset": {
                "name": "COCO-2017 20-class balanced subset",
                "source": "https://cocodataset.org/ (train2017 + val2017)",
                "annotations_license": "CC BY 4.0",
                "images_license": "Flickr per-image licenses as listed by COCO",
                "train_images": train_images,
                "val_images": val_images,
                "classes": CLASS_NAMES,
                "selection_seed": {"train": 1701, "val": 1702},
                "sampling": sampling_desc,
                "augmentation": "random zoom-in crop/translation, horizontal/vertical flip, brightness/contrast, desaturation, cutout",
                "cache_sha256": "not-shipped; dev-only cache built from COCO downloads",
            },
            "metrics": metrics,
        },
        "provenance": "All weights trained from random initialization by tools/detector/train.py; no downloaded or distilled pretrained weights were used.",
    }
    tmp_json = out_path + ".json.tmp"
    with open(tmp_json, "w") as f:
        json.dump(meta, f, indent=2)
    os.replace(tmp_json, out_path + ".json")
    print(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--metrics", default=None)
    ap.add_argument("--balanced", type=int, default=None, help="override balanced sampling metadata (0 or 1)")
    args = ap.parse_args()
    export_checkpoint(args.checkpoint, args.out, args.metrics, balanced=args.balanced)
