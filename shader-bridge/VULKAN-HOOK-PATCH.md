# Vulkan callback wiring patch for the existing RenderHook

**Repository: solid-memory.** The callback adapter now lives in `include/gow_vk_callbacks.h` and `src/gow_vk_callbacks.c`, compiled into `libgow_shader_bridge.so` with `build-bridge.sh`.

## Wire into actual RenderHook source after extracting project ZIP

Include `gow_vk_callbacks.h` in the RenderHook Vulkan rendering implementation (link with `libgow_shader_bridge.so`, or compile bridge sources into that library). Then insert these THREE calls in the **real** Vulkan lifecycle functions, replacing the placeholders with the host's actual variables:

1. After `VkDevice` has been created and the app-owned game data path is available:

```c
int plugin_count = gow_vk_on_device_ready(game_data_dir, vk_device);
```

2. Inside the recording function where the Vulkan command buffer is already recording, after necessary image-layout transitions and outside incompatible render passes, before `vkEndCommandBuffer`:

```c
int shader_status = gow_vk_on_record_frame(vk_device, cmd,
    render_target_view, depth_view, normal_view,
    framebuffer_width, framebuffer_height, frame_index);
```

3. On renderer device shutdown, **after inflight GPU use is complete** and before library unload:

```c
/* Host must ensure GPU completion here, e.g. vkDeviceWaitIdle(vk_device). */
gow_vk_on_device_shutdown();
```

**Important:** No source files inside the original ZIP were directly modified by this addition. The existing RenderHook Vulkan code must still be inspected to identify exact functions and image views. This adapter is a compilable hook entrypoint, not automatic Vulkan interception. ABI v1 currently lacks descriptor, layout, projection and lighting data required by SSObjectReflection, SSSR and SSS; `.ini` files exist but effect binaries are not yet implemented.

For runtime loader deployment place trusted plugins under `<game_data_dir>/renderhook/` and their `.ini` files under `<game_data_dir>/shader-config/`. Never call plugin callbacks from `vkQueuePresentKHR` after submission or without a recording command buffer.
