#include "gow_shader_plugin.h"
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>

#define COUNT 3
#define MAX_PATH 1024
typedef int (*init_fn)(uint32_t,const char *);
typedef int (*frame_fn)(const GowShaderFrame *);
typedef void (*stop_fn)(void);
typedef struct { const char *name; const char *config; void *handle; frame_fn frame; stop_fn stop; } Plugin;
static Plugin plugins[COUNT] = {
 {"libgow_ssobjectreflection.so","ssobjectreflection.ini",0,0,0},
 {"libgow_sssr.so","sssr.ini",0,0,0},
 {"libgow_sss.so","sss.ini",0,0,0}
};
static int running;
static int combine(char *out, size_t cap, const char *base, const char *dir, const char *filename) {
 int n = snprintf(out,cap,"%s/%s/%s",base,dir,filename);
 return n > 0 && (size_t)n < cap ? 0 : -1;
}
/* RenderHook integration: call only from the Vulkan render thread, after device init.
 * root is application-controlled game data directory. Plugins must be trusted. */
__attribute__((visibility("default"))) int gow_bridge_start(const char *root) {
 if (running || !root || !*root) return -1;
 running = 1;
 int num = 0;
 for (int i=0;i<COUNT;i++) {
  Plugin *p = &plugins[i]; char path[MAX_PATH], config[MAX_PATH];
  if (combine(path,sizeof(path),root,"renderhook",p->name) || combine(config,sizeof(config),root,"shader-config",p->config)) continue;
  p->handle = dlopen(path,RTLD_NOW|RTLD_LOCAL);
  if (!p->handle) { fprintf(stderr,"shader bridge: %s: %s\n",p->name,dlerror()); continue; }
  init_fn init = (init_fn)dlsym(p->handle,"gow_shader_init");
  p->frame = (frame_fn)dlsym(p->handle,"gow_shader_frame");
  p->stop = (stop_fn)dlsym(p->handle,"gow_shader_shutdown");
  if (!init || !p->frame || !p->stop || init(GOW_SHADER_ABI_VERSION,config)!=0) {
   dlclose(p->handle); p->handle=0; p->frame=0; p->stop=0;
   fprintf(stderr,"shader bridge: invalid plugin %s\n",p->name); continue;
  }
  num++;
 }
 return num;
}
/* Invoke while recording a valid Vulkan command buffer. Host owns all view handles. */
__attribute__((visibility("default"))) int gow_bridge_frame(const GowShaderFrame *f) {
 if (!running || !f || f->abi_version != GOW_SHADER_ABI_VERSION ||
  !f->device || !f->command_buffer || !f->color_view || !f->width || !f->height) return -1;
 int failed=0;
 for (int i=0;i<COUNT;i++) if (plugins[i].handle && plugins[i].frame(f)) failed++;
 return failed ? -failed : 0;
}
__attribute__((visibility("default"))) void gow_bridge_stop(void) {
 if (!running) return;
 for (int i=COUNT-1;i>=0;i--) {
  Plugin *p=&plugins[i];
  if(p->handle) { p->stop(); dlclose(p->handle); }
  p->handle=0; p->frame=0; p->stop=0;
 }
 running=0;
}
