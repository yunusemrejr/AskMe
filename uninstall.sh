#!/usr/bin/env bash
set -euo pipefail

rm -f "${HOME}/.local/bin/askme"
rm -f "${HOME}/.local/share/applications/askme.desktop"
rm -f "${HOME}/.local/share/icons/hicolor/scalable/apps/askme.svg"

if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "${HOME}/.local/share/applications" >/dev/null 2>&1 || true
fi

echo "[AskMe] Uninstalled from ~/.local (index preserved at ~/.local/share/askme/index.akm)."
