#ifndef BOKU3_RSX_DEKO3D_BACKEND_H
#define BOKU3_RSX_DEKO3D_BACKEND_H

#include "ps3emu/ps3types.h"

#ifdef __cplusplus
extern "C" {
#endif

int  rsx_deko3d_backend_init(u32 width, u32 height, const char* title);
void rsx_deko3d_backend_present(void);
void rsx_deko3d_backend_present_overlay_only(void);
void rsx_deko3d_backend_prepare_next_frame(void);
int  rsx_deko3d_backend_pump_messages(void);
void rsx_deko3d_backend_shutdown(void);
void rsx_deko3d_backend_set_config_dir(const char* dir);
void rsx_deko3d_backend_set_fps_hud(int enabled);
int  rsx_deko3d_backend_get_fps_hud(void);
void rsx_deko3d_backend_toggle_fps_hud(void);

#ifdef __cplusplus
}
#endif

#endif /* BOKU3_RSX_DEKO3D_BACKEND_H */
