# RenderHook shader bridge (solid-memory)

Phase 1 implementation: versioned C ABI and dispatcher for three separate Android arm64 `.so` plugins. Each plugin has its own `.ini` config. The bridge is NOT yet wired into the RenderHook source inside `gow-renderhook-modmenu-0.1.5_8.zip`; building this bridge alone does not enable graphics effects.

## Build
Set `ANDROID_NDK` to the installed Android NDK directory and run `bash shader-bridge/build-bridge.sh` from the repository root. Output: `shader-bridge/out/libgow_shader_bridge.so`.

## Integration contract
1. Integrate `src/gow_shader_bridge.c` into the existing RenderHook's Vulkan rendering build, or link to its compiled `.so` and call the functions from the render thread.
2. After renderer initialization call `gow_bridge_start(game_data_dir)` where `game_data_dir` contains `renderhook/*.so` and `shader-config/*.ini`.
3. During native Vulkan command recording (before command buffer submission), supply a **valid** `GowShaderFrame` to `gow_bridge_frame`.
4. At renderer shutdown, after pending GPU work has completed, call `gow_bridge_stop()`.
5. Do not pass fake depth, normal, or color views. Do not load untrusted plugin binaries.

Planned module names: `libgow_ssobjectreflection.so`, `libgow_sssr.so`, `libgow_sss.so`.

**Remaining work**: inspect and patch actual ZIP RenderHook integration points, expand ABI to image layouts, projection/view transforms, lighting inputs, Vulkan descriptors and synchronization, implement each shader pipeline, and evaluate on-device. SSObjectReflection is designed separately from SSR/SSSR. No visual effect is claimed to work in this stage.
