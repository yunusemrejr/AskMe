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
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import AskMeTinyDet  # noqa: E402
from train import evaluate_map  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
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
    model = AskMeTinyDet()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    metrics = evaluate_map(model, imgs, boxes, val_idx, "cpu")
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
