#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="${HOME}/.local/bin"
APP_DIR="${HOME}/.local/share/applications"
ICON_DIR="${HOME}/.local/share/icons/hicolor/scalable/apps"

echo "[AskMe] Building optimized release binary..."
(cd "$ROOT_DIR" && cargo build --release)

mkdir -p "$BIN_DIR" "$APP_DIR" "$ICON_DIR"

install -m 755 "$ROOT_DIR/target/release/askme" "$BIN_DIR/askme"
install -m 644 "$ROOT_DIR/assets/askme.svg" "$ICON_DIR/askme.svg"

cat > "$APP_DIR/askme.desktop" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=AskMe
GenericName=Multimodal Local Search
Comment=Edge-optimized local semantic search across documents, code, archives, images, audio, and video
Exec=${BIN_DIR}/askme %F
Icon=askme
Terminal=false
Categories=Utility;Search;Office;AudioVideo;
Keywords=search;semantic;multimodal;files;pdf;video;audio;embeddings;
StartupNotify=true
StartupWMClass=askme
EOF

chmod 644 "$APP_DIR/askme.desktop"

if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$APP_DIR" >/dev/null 2>&1 || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
    gtk-update-icon-cache -f -t "${HOME}/.local/share/icons/hicolor" >/dev/null 2>&1 || true
fi

BIN_SIZE="$(du -h "$BIN_DIR/askme" | cut -f1)"
echo "[AskMe] Installed native Linux app:"
echo "  Binary:  $BIN_DIR/askme ($BIN_SIZE)"
echo "  Desktop: $APP_DIR/askme.desktop"
echo "  Icon:    $ICON_DIR/askme.svg"
echo "  Launch via application menu ('AskMe'), 'askme', or './run.sh'."
