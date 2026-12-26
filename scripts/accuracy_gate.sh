#!/usr/bin/env bash
# Accuracy regression gate for AskMe's object detector.
#  1. Always runs the checked-in real-image/real-video runtime fixtures
#     (tests/detector_accuracy.rs) against the shipped int8 asset.
#  2. If the dev COCO-20 cache and a trained checkpoint are available (or passed
#     via env), runs the held-out mAP/P/R + per-class floor gate.
# Usage: scripts/accuracy_gate.sh [checkpoint.pt] [cache_root]
set -euo pipefail
cd "$(dirname "$0")/.."
cargo test --release --test detector_accuracy -- --nocapture
CKPT="${1:-${ASKME_DETECTOR_CHECKPOINT:-}}"
ROOT="${2:-${ASKME_COCO_CACHE:-/tmp/askme-data}}"
if [[ -n "$CKPT" && -f "$CKPT" && -f "$ROOT/cache160_imgs.npy" && -f "$ROOT/cache160_boxes.json" ]]; then
  PY="${ASKME_PYTHON:-python3}"
  "$PY" tools/detector/eval_coco.py --checkpoint "$CKPT" --root "$ROOT" --baseline docs/accuracy_baseline.json
else
  echo "NOTE: real-image/video fixture gate PASSED; held-out COCO-20 gate SKIPPED (no checkpoint/cache). Set ASKME_PYTHON and pass <checkpoint.pt> [cache_root] to run full accuracy gate." >&2
fi
