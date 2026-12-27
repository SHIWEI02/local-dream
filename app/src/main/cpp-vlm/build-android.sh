#!/usr/bin/env bash
# Cross-compile libvlm_core.so for arm64-v8a with the Android NDK (no QNN needed).
# Usage:
#   ANDROID_NDK_HOME=/path/to/ndk ./build-android.sh [ndk_path] [ndk_platform]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NDK="${1:-${ANDROID_NDK_HOME:-${ANDROID_NDK_ROOT:-}}}"
PLATFORM="${2:-android-28}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"

if [ -z "$NDK" ] || [ ! -f "$NDK/build/cmake/android.toolchain.cmake" ]; then
  echo "Android NDK not found: '$NDK'. Pass it as arg1 or set ANDROID_NDK_HOME." >&2
  exit 1
fi

CMAKE_BIN="${CMAKE_BIN:-cmake}"

"$CMAKE_BIN" -S "$HERE" -B "$HERE/build/android" \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM="$PLATFORM" \
  -DANDROID_STL=c++_static \
  -DCMAKE_BUILD_TYPE=Release

"$CMAKE_BIN" --build "$HERE/build/android" --target vlm_core --parallel "$JOBS"

mkdir -p "$HERE/../jniLibs/arm64-v8a"
cp "$HERE/build/android/bin/arm64-v8a/libvlm_core.so" "$HERE/../jniLibs/arm64-v8a/libvlm_core.so"
echo "Copied libvlm_core.so -> $HERE/../jniLibs/arm64-v8a/libvlm_core.so"
ls -lh "$HERE/../jniLibs/arm64-v8a/libvlm_core.so"
