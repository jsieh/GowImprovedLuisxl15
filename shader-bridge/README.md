# RenderHook shader bridge for solid-memory

A versioned C plugin ABI and Android ARM64 dynamic library dispatcher are implemented in `include/` and `src/`. Three independent shader configs are under `shader-config/`.

## Staging into the extracted RenderHook ZIP source
Run `bash shader-bridge/integrate-renderhook.sh /path/to/extracted/project` after extraction; it verifies both RenderHook build scripts, stages bridge sources under `project/shader-bridge/`, and installs per-plugin .ini files in `project/data/shader-config/`.

`bash shader-bridge/check-host-hooks.sh /path/to/extracted/project` lists probable graphics hook locations. It reports `HOST_HOOK=missing` until actual renderer calls are wired up. This staging does **not** automatically modify unknown Vulkan callbacks.

## Bridge build
`ANDROID_NDK=/path/to/android-ndk-r29 bash shader-bridge/build-bridge.sh` produces `out/libgow_shader_bridge.so` (ARM64).

## Integration still required for working graphics
The existing RenderHook ZIP needs inspected to locate its accurate Vulkan init, frame-recording, and shutdown hooks. Wire `gow_bridge_start()`, `gow_bridge_frame()`, and `gow_bridge_stop()` there using valid Vulkan handles, proper image layouts, synchronization and render resources. Expand ABI for depth/normal, matrices and light information before implementing shader effects. Do not report visual effects or independent SSSR/SSS/SSObjectReflection .so as working until produced and validated.

Selected plugin filenames: `libgow_ssobjectreflection.so`, `libgow_sssr.so`, `libgow_sss.so`. Config files: `ssobjectreflection.ini`, `sssr.ini`, `sss.ini`.
