#ifndef GOW_SHADER_BRIDGE_H
#define GOW_SHADER_BRIDGE_H
#include "gow_shader_plugin.h"
#ifdef __cplusplus
extern "C" {
#endif
int gow_bridge_start(const char *game_data_dir);
int gow_bridge_frame(const GowShaderFrame *frame);
void gow_bridge_stop(void);
#ifdef __cplusplus
}
#endif
#endif
