#!/usr/bin/env bash
set -euo pipefail
ROOT="${1:?Usage: check-host-hooks.sh EXTRACTED_PROJECT_DIR}"
test -d "$ROOT"
printf 'RenderHook host integration scan:\n'
for marker in 'dlopen' 'vkCmd' 'vkQueuePresentKHR' 'vkCreateDevice' 'renderhook'; do
  echo "--- $marker ---"
  grep -RIl --include='*.c' --include='*.cpp' --include='*.h' -- "$marker" "$ROOT/runtime" "$ROOT/examples" 2>/dev/null | head -n 20 || true
done
if grep -Rql --include='*.c' --include='*.cpp' -- 'gow_bridge_frame' "$ROOT/runtime" "$ROOT/examples" 2>/dev/null; then
  echo 'HOST_HOOK=found'
else
  echo 'HOST_HOOK=missing: bridge staged but not called from Vulkan rendering sources'
fi
