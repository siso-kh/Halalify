#!/usr/bin/env bash
# Fetch a static ffmpeg/ffprobe build into .tools/ (no root needed).
# Used when the container has no package manager access; harmless elsewhere.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
tools="$root/.tools"
target="$tools/ffmpeg-release-amd64-static.tar.xz"
url="https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz"

mkdir -p "$tools"
if compgen -G "$tools/ffmpeg-*-static/ffmpeg" > /dev/null; then
  echo "ffmpeg already present: $(compgen -G "$tools/ffmpeg-*-static/ffmpeg" | head -1)"
  exit 0
fi

echo "downloading ffmpeg static build (~40 MB)..."
curl -fsSL -o "$target" "$url"
tar -xf "$target" -C "$tools"
rm -f "$target"
echo "ready: $(compgen -G "$tools/ffmpeg-*-static/ffmpeg" | head -1)"
