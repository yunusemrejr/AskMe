#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$ROOT_DIR/target/release/askme"

needs_build=0
if [[ ! -x "$BIN" ]]; then
    needs_build=1
elif find "$ROOT_DIR/src" "$ROOT_DIR/Cargo.toml" "$ROOT_DIR/build.rs" -newer "$BIN" -print -quit 2>/dev/null | grep -q .; then
    needs_build=1
fi

if [[ "$needs_build" -eq 1 ]]; then
    echo "[AskMe] Building compact release binary..."
    (cd "$ROOT_DIR" && cargo build --release --quiet)
fi

exec "$BIN" "$@"
