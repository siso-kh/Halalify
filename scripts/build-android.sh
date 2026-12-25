#!/bin/bash
# Build the offline Android shell (research build). Usage: scripts/build-android.sh [debug|release]
# Uses the local toolchain in .tools/ when present; otherwise JAVA_HOME / ANDROID_HOME must be set.
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
[ -d .tools/jdk ] && export JAVA_HOME="$ROOT/.tools/jdk"
[ -d .tools/android-sdk ] && export ANDROID_HOME="$ROOT/.tools/android-sdk"
export ANDROID_SDK_ROOT="$ANDROID_HOME"
export PATH="$JAVA_HOME/bin:$PATH"
MODE="${1:-debug}"
bash scripts/sync-web.sh
# Pack the mobile model (research-only htdemucs weights, not committed; D-002).
MODEL_SRC="$ROOT/models/htdemucs_fp16.onnx"
if [ -f "$MODEL_SRC" ]; then
  mkdir -p mobile/android/app/src/main/assets/models
  cp -f "$MODEL_SRC" mobile/android/app/src/main/assets/models/htdemucs_fp16.onnx
else
  echo "WARN: $MODEL_SRC not found - htdemucs will be reported unavailable in this build." >&2
fi
cd mobile
npx cap sync android
cd android
if [ "$MODE" = "release" ]; then
  ./gradlew assembleRelease --no-daemon
  echo "APK: mobile/android/app/build/outputs/apk/release/app-release-unsigned.apk"
else
  ./gradlew assembleDebug --no-daemon
  echo "APK: mobile/android/app/build/outputs/apk/debug/app-debug.apk"
fi
