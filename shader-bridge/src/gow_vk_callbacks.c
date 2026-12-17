#include "gow_vk_callbacks.h"
#include "gow_shader_bridge.h"
#include <stdint.h>

/* Shader bridge adapter for Vulkan lifecycle callbacks in the native RenderHook.
 * This does not intercept Vulkan calls automatically. The real host must invoke it.
 * Vulkan handles are passed opaquely through ABI v1 on 64-bit Android. */
static VkDevice active_device = VK_NULL_HANDLE;
static int initialized = 0;

__attribute__((visibility("default")))
int gow_vk_on_device_ready(const char *root, VkDevice device) {
    if (initialized || !root || !*root || device == VK_NULL_HANDLE) return -1;
    int result = gow_bridge_start(root);
    if (result < 0) return result;
    active_device = device;
    initialized = 1;
    return result;
}

__attribute__((visibility("default")))
int gow_vk_on_record_frame(VkDevice device, VkCommandBuffer cmd,
                           VkImageView color, VkImageView depth, VkImageView normal,
                           uint32_t width, uint32_t height, uint64_t frame_number) {
    if (!initialized || device == VK_NULL_HANDLE || device != active_device ||
        cmd == VK_NULL_HANDLE || color == VK_NULL_HANDLE || !width || !height) return -1;
    GowShaderFrame frame = {0};
    frame.abi_version = GOW_SHADER_ABI_VERSION;
    frame.width = width;
    frame.height = height;
    frame.frame_number = frame_number;
    frame.device = (void *)device;
    frame.command_buffer = (void *)cmd;
    frame.color_view = (void *)(uintptr_t)color;
    frame.depth_view = (void *)(uintptr_t)depth;
    frame.normal_view = (void *)(uintptr_t)normal;
    return gow_bridge_frame(&frame);
}

__attribute__((visibility("default")))
void gow_vk_on_device_shutdown(void) {
    if (!initialized) return;
    gow_bridge_stop();
    initialized = 0;
    active_device = VK_NULL_HANDLE;
}
