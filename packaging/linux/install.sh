#!/usr/bin/env bash
# Installiert Visual Atlas für den aktuellen Benutzer (kein root nötig).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
dest="${XDG_DATA_HOME:-$HOME/.local/share}/visual-atlas"
mkdir -p "$dest" "$HOME/.local/bin" "$HOME/.local/share/applications"
rm -rf "$dest/app" && cp -r "$here/VisualAtlas" "$dest/app"
ln -sf "$dest/app/VisualAtlas" "$HOME/.local/bin/visual-atlas"
cat > "$HOME/.local/share/applications/visual-atlas.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Visual Atlas
Comment=Lokale Bildsammlung verwalten
Exec=$dest/app/VisualAtlas
Terminal=false
Categories=Graphics;Photography;
EOF
echo "Installiert. Start über das Anwendungsmenü oder 'visual-atlas'."
echo "Deinstallieren: rm -rf '$dest' ~/.local/bin/visual-atlas ~/.local/share/applications/visual-atlas.desktop"
