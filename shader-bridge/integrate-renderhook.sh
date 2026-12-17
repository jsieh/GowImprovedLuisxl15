#!/usr/bin/env bash
# Stage the bridge inside the real extracted RenderHook source tree.
# Does not claim to patch unknown Vulkan frame callbacks without inspecting them.
set -euo pipefail
PROJECT="${1:?Usage: integrate-renderhook.sh EXTRACTED_PROJECT_DIR}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PROJECT="$(cd "$PROJECT" && pwd)"
test -f "$PROJECT/scripts/build-renderhook.sh" || { echo 'ERROR: RenderHook source marker missing (scripts/build-renderhook.sh)' >&2; exit 1; }
test -f "$PROJECT/scripts/build-android-runtime.sh" || { echo 'ERROR: Android runtime source marker missing' >&2; exit 1; }
mkdir -p "$PROJECT/shader-bridge/include" "$PROJECT/shader-bridge/src" "$PROJECT/data/shader-config"
cp "$HERE"/include/*.h "$PROJECT/shader-bridge/include/"
cp "$HERE"/src/*.c "$PROJECT/shader-bridge/src/"
cp "$HERE"/renderhook-integration.h "$PROJECT/shader-bridge/"
cp "$HERE"/shader-config/*.ini "$PROJECT/data/shader-config/"
cat > "$PROJECT/shader-bridge/INTEGRATION_STATUS.txt" <<'EOF'
Bridge ABI and dispatch source staged in extracted RenderHook project.
The actual Vulkan RenderHook callbacks still need to call:
  gow_bridge_start(app_owned_game_data_directory)
  gow_bridge_frame(current_valid_GowShaderFrame)
  gow_bridge_stop()
Do not enable effect plugins until valid render target, depth/normal resources and
command buffer lifecycle are identified and connected in the original source.
EOF
printf 'Staged RenderHook shader bridge into %s\n' "$PROJECT"
