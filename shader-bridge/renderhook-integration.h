#ifndef GOW_RENDERHOOK_INTEGRATION_H
#define GOW_RENDERHOOK_INTEGRATION_H
/* Include from the original RenderHook once real Vulkan frame lifecycle is identified.
 * Never call frame() from an arbitrary JNI/UI thread. */
#include "include/gow_shader_bridge.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Runtime host calls this from Vulkan initialization with app-owned data root. */
static inline int gow_renderhook_shader_start(const char *data_root) {
    return gow_bridge_start(data_root);
}
/* Renderhook host supplies *real* image views and a recording command buffer. */
static inline int gow_renderhook_shader_frame(const GowShaderFrame *frame) {
    return gow_bridge_frame(frame);
}
/* Only call when no recorded frames are using the shader plugins. */
static inline void gow_renderhook_shader_stop(void) { gow_bridge_stop(); }
#ifdef __cplusplus
}
#endif
#endif
