#ifndef GOW_SHADER_PLUGIN_H
#define GOW_SHADER_PLUGIN_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define GOW_SHADER_ABI_VERSION 1u
/* Vulkan handles are opaque; host owns them and their synchronization. */
typedef struct GowShaderFrame {
  uint32_t abi_version, width, height;
  uint64_t frame_number;
  void *device, *command_buffer;
  void *color_view, *depth_view, *normal_view;
} GowShaderFrame;
/* A plugin implements all three functions. Return 0 for success. */
int gow_shader_init(uint32_t abi_version, const char *config_path);
int gow_shader_frame(const GowShaderFrame *frame);
void gow_shader_shutdown(void);
#ifdef __cplusplus
}
#endif
#endif
