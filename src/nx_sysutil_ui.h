#ifndef BOKU3_NX_SYSUTIL_UI_H
#define BOKU3_NX_SYSUTIL_UI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NxSaveSlotItem {
    char dir_name[64];
    char title[128];
    char subtitle[128];
    char detail[256];
    char timestamp[32];
    int  is_new_slot;
} NxSaveSlotItem;

void nx_sysutil_ui_init(void);
void nx_sysutil_ui_shutdown(void);

int  nx_sysutil_ui_is_modal_active(void);
int  nx_sysutil_ui_suppress_game_input(void);

int  nx_sysutil_ui_acquire_frame(const uint32_t** out_rgba,
                                 uint32_t* out_w,
                                 uint32_t* out_h,
                                 uint32_t* out_ver);
void nx_sysutil_ui_release_frame(void);

int  nx_sysutil_ui_show_msg_dialog(uint32_t type, const char* msg_utf8);
void nx_sysutil_ui_open_status(const char* title_utf8, const char* msg_utf8,
                                int show_bar, int percent);
void nx_sysutil_ui_update_status(const char* msg_utf8, int percent);
void nx_sysutil_ui_close_status(void);
void nx_sysutil_ui_show_toast(const char* msg_utf8, uint32_t duration_ms);

int  nx_sysutil_ui_pick_save_slot(int is_save,
                                  const NxSaveSlotItem* items,
                                  int count,
                                  int initial_focus);

#ifdef __cplusplus
}
#endif

#endif /* BOKU3_NX_SYSUTIL_UI_H */
