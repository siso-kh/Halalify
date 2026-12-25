#!/bin/bash
# Release guard (D-002). Returns 0 only when a release APK may be built.
# The htdemucs weights are research-only, so release stays blocked until a model that may be
# redistributed is in place. After a licence review, add the file models/RELEASE_OK with a note
# that says which model is shipped and why it is allowed.
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [ ! -f "$ROOT/models/RELEASE_OK" ]; then
  echo "Release blocked: the htdemucs model weights are research-only (D-002)." >&2
  echo "No release APK is built while the app ships research-only weights." >&2
  echo "To allow a release, ship a model that may be redistributed and add models/RELEASE_OK after review." >&2
  exit 1
fi
echo "Release allowed: models/RELEASE_OK is present."
cat "$ROOT/models/RELEASE_OK"
