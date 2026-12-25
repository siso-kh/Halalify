#!/bin/bash
# Copy the Studio Console front (no build step) into the Capacitor shell's web root.
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/mobile/www"
mkdir -p "$DEST"
for f in index.html styles.css app.js api.js api-web.js api-native.js; do
  cp "$ROOT/webapp/$f" "$DEST/$f"
done
echo "synced webapp -> mobile/www: $(ls "$DEST" | tr '\n' ' ')"
