#!/usr/bin/env bash
# Emits AskMe detector/size/latency/index-growth benchmark JSON.
# Usage: scripts/bench.sh [optional_video.mp4]
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --release --quiet
if [ $# -ge 1 ]; then
  ./target/release/askme --bench-video "$1" | tee docs/benchmarks_final.json
else
  ./target/release/askme --bench | tee docs/benchmarks_final.json
fi
