#!/usr/bin/env bash
set -euo pipefail
: "${ANDROID_NDK:?Set ANDROID_NDK to Android NDK path}"
ROOT="$(cd "$(dirname "$0")" && pwd)"
CC="$ANDROID_NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android24-clang"
mkdir -p "$ROOT/out"
"$CC" -std=c11 -O2 -fPIC -shared -Wall -Wextra -I"$ROOT/include" \
  "$ROOT/src/gow_shader_bridge.c" "$ROOT/src/gow_vk_callbacks.c" \
  -ldl -o "$ROOT/out/libgow_shader_bridge.so"
printf 'Created %s\n' "$ROOT/out/libgow_shader_bridge.so"
