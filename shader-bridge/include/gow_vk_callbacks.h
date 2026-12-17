#ifndef GOW_VK_CALLBACKS_H
#define GOW_VK_CALLBACKS_H
#include <stdint.h>
#include <vulkan/vulkan.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Call only from RenderHook's Vulkan render thread, not from vkQueuePresentKHR.
 * root must be a trusted game-owned data directory. Returns loaded plugin count. */
int gow_vk_on_device_ready(const char *root, VkDevice device);
/* Record into an ACTIVE VkCommandBuffer, outside an incompatible render pass.
 * The caller owns resource transitions, synchronization, and image-view lifetimes.
 * Returns 0 when handled, negative on failure. */
int gow_vk_on_record_frame(VkDevice device, VkCommandBuffer cmd,
                            VkImageView color, VkImageView depth, VkImageView normal,
                            uint32_t width, uint32_t height, uint64_t frame_number);
/* Call once after GPU has finished using plugin resources (e.g. device idle). */
void gow_vk_on_device_shutdown(void);
#ifdef __cplusplus
}
#endif
#endif
