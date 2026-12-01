#pragma once

#include <stdint.h>
#include <stddef.h>
#include <vector>
#include <string>

#ifdef __cplusplus
extern "C" {
#endif

int  rsx_dksh_compiler_init(void);
void rsx_dksh_compiler_shutdown(void);

#ifdef __cplusplus
}
#endif

enum {
    RSX_DKSH_STAGE_VERTEX   = 0,
    RSX_DKSH_STAGE_FRAGMENT = 1,
};

bool rsx_dksh_compile_glsl(int stage, const char* glsl, std::vector<uint8_t>& out_dksh, std::string& out_log);
bool rsx_dksh_compile_hlsl(int stage, const char* hlsl, std::vector<uint8_t>& out_dksh, std::string& out_log);
