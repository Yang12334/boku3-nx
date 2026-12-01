cmake_minimum_required(VERSION 3.20)
project(boku3_nx C CXX ASM)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED PS3RECOMP_PLATFORM_SWITCH)
    set(PS3RECOMP_PLATFORM_SWITCH ON CACHE BOOL "" FORCE)
endif()

set(DANTE_THIRDPARTY_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../dante-src/dantes-inferno-nx-1.1.0/sdk/thirdparty"
    CACHE PATH "Path to dante-src sdk/thirdparty containing uam and SPIRV-Cross")

# ── 1. FFmpeg (static libavutil + libavcodec for Switch) + ps3recomp runtime ─
add_subdirectory(third_party/ffmpeg_nx)

set(PS3RECOMP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(PS3RECOMP_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(PS3RECOMP_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
set(PS3RECOMP_FFMPEG_RUNTIME ON CACHE BOOL "" FORCE)
set(PS3RECOMP_FFMPEG_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ffmpeg" CACHE PATH "" FORCE)
add_subdirectory(third_party/ps3recomp)
target_include_directories(ps3recomp_runtime BEFORE PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ffmpeg_nx"
)
target_compile_options(ps3recomp_runtime PRIVATE
    -mcpu=cortex-a57 -fno-math-errno -fno-trapping-math
)

# ── 2. glslang (HLSL -> SPIR-V 1.0) ──────────────────────────────────────────
set(ENABLE_GLSLANG_BINARIES OFF CACHE BOOL "" FORCE)
set(ENABLE_GLSLANG_JS OFF CACHE BOOL "" FORCE)
set(ENABLE_OPT OFF CACHE BOOL "" FORCE)
set(ALLOW_EXTERNAL_SPIRV_TOOLS OFF CACHE BOOL "" FORCE)
set(ENABLE_SPVREMAPPER OFF CACHE BOOL "" FORCE)
set(GLSLANG_TESTS OFF CACHE BOOL "" FORCE)
set(GLSLANG_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(BUILD_EXTERNAL OFF CACHE BOOL "" FORCE)
set(ENABLE_HLSL ON CACHE BOOL "" FORCE)
set(ENABLE_RTTI ON CACHE BOOL "" FORCE)
set(ENABLE_EXCEPTIONS ON CACHE BOOL "" FORCE)
set(ENABLE_PCH OFF CACHE BOOL "" FORCE)
set(SKIP_GLSLANG_INSTALL ON CACHE BOOL "" FORCE)
add_subdirectory(third_party/glslang)

# ── 3. SPIRV-Cross (SPIR-V -> GLSL 460) ──────────────────────────────────────
set(SPIRV_CROSS_CLI OFF CACHE BOOL "" FORCE)
set(SPIRV_CROSS_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(SPIRV_CROSS_ENABLE_HLSL OFF CACHE BOOL "" FORCE)
set(SPIRV_CROSS_ENABLE_MSL OFF CACHE BOOL "" FORCE)
set(SPIRV_CROSS_ENABLE_CPP OFF CACHE BOOL "" FORCE)
set(SPIRV_CROSS_ENABLE_REFLECT OFF CACHE BOOL "" FORCE)
set(SPIRV_CROSS_ENABLE_C_API OFF CACHE BOOL "" FORCE)
set(SPIRV_CROSS_ENABLE_UTIL OFF CACHE BOOL "" FORCE)
set(SPIRV_CROSS_SKIP_INSTALL ON CACHE BOOL "" FORCE)
# OFF: with ON every SPIRV_CROSS_THROW becomes abort(), which kills the Switch
# process silently and bypasses the try/catch in rsx_shader_dksh.cpp.
set(SPIRV_CROSS_EXCEPTIONS_TO_ASSERTIONS OFF CACHE BOOL "" FORCE)
add_subdirectory("${DANTE_THIRDPARTY_DIR}/SPIRV-Cross" "${CMAKE_BINARY_DIR}/third_party_spirv_cross")

# ── 4. uam (GLSL 460 -> Maxwell DKSH) ────────────────────────────────────────
add_subdirectory("${DANTE_THIRDPARTY_DIR}/uam" "${CMAKE_BINARY_DIR}/third_party_uam")

# ── 5. Recompiled PPU translation units (O1, no debug info for fast link) ───
file(GLOB RECOMP_CHUNKS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/work/recompiled/ppu_recomp_*.cpp")
list(FILTER RECOMP_CHUNKS EXCLUDE REGEX "ppu_recomp_table\\.cpp$")

add_library(boku3_recomp OBJECT
    ${RECOMP_CHUNKS}
    "${CMAKE_CURRENT_SOURCE_DIR}/work/recompiled/ppu_recomp_table.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/work/recompiled/ppu_hle_nids.cpp"
)
target_include_directories(boku3_recomp PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/work/recompiled"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ps3recomp/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ps3recomp/runtime"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ps3recomp/runtime/ppu"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ps3recomp/runtime/memory"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ps3recomp/runtime/platform"
)
target_compile_options(boku3_recomp PRIVATE -O3 -fno-strict-aliasing -ffp-contract=off -mcpu=cortex-a57 -fno-math-errno -fno-trapping-math -DPPU_FAST_FP -DPPU_FAST_MEM -g0 -w)

# ── 5b. Lifted SPU job binaries (O2, native AArch64 for real-time audio) ─────
file(GLOB SPU_JOB_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/work/spu_lifted/*/spu_recomp.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/work/spu_lifted/boku3_spu_jobs.c"
)
add_library(boku3_spu_jobs STATIC ${SPU_JOB_SOURCES})
target_include_directories(boku3_spu_jobs PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ps3recomp/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ps3recomp/runtime/spu"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ps3recomp/runtime/platform"
)
target_compile_options(boku3_spu_jobs PRIVATE -O3 -fno-strict-aliasing -ffp-contract=off -mcpu=cortex-a57 -g0 -w -DSPU_FLOAT_FAST=1 -DSPU_CTX_TRAMPOLINE=1 -DSPU_LS_NO_DIAG=1 -DSPU_LS_DIRECT_STORE=1 -DSPU_INLINE_CHANNELS=1 -DSPU_DIRECT_FAST=1 -fno-math-errno -fno-trapping-math)

# ── 6. Main Switch executable (.elf) ─────────────────────────────────────────
add_executable(boku3_nx
    src/main.cpp
    src/stubs.cpp
    src/boku3_spu_fast.c
    src/guest_arena_nx.c
    src/nx_posix_shims.c
    src/switch_crash_log.cpp
    src/boku3_fiber_asm.S
    src/boku3_fiber_nx.cpp
    src/rsx_shader_dksh.cpp
    src/rsx_deko3d_backend.cpp
    src/nx_sysutil_ui.cpp
    third_party/ps3recomp/runtime/ppu/ppu_loader.cpp
    third_party/ps3recomp/runtime/ppu/ppu_hle.cpp
    third_party/ps3recomp/runtime/ppu/ppu_fs.cpp
    third_party/ps3recomp/runtime/ppu/ppu_sysprx.cpp
    $<TARGET_OBJECTS:boku3_recomp>
)

set_target_properties(boku3_nx PROPERTIES
    OUTPUT_NAME "boku3_nx"
    SUFFIX ".elf"
)

target_include_directories(boku3_nx PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/work/recompiled"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ps3recomp/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ps3recomp/runtime"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ps3recomp/runtime/ppu"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ps3recomp/runtime/memory"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ps3recomp/runtime/platform"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ps3recomp/runtime/syscalls"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ps3recomp/libs"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ps3recomp/libs/font"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ps3recomp/libs/video"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/glslang"
    "${DANTE_THIRDPARTY_DIR}/SPIRV-Cross"
    "${DANTE_THIRDPARTY_DIR}/uam"
)

target_compile_options(boku3_nx PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -mcpu=cortex-a57 -fno-math-errno -fno-trapping-math -Wno-unused-parameter -Wno-sign-compare>
    $<$<COMPILE_LANGUAGE:C>:-O3 -mcpu=cortex-a57 -fno-math-errno -fno-trapping-math -Wno-unused-parameter -Wno-sign-compare>
)

# Route every abort() (std::terminate, assert, libraries) through
# __wrap_abort in switch_crash_log.cpp so it leaves a crash log behind.
target_link_options(boku3_nx PRIVATE "-Wl,--wrap=abort")

target_link_libraries(boku3_nx PRIVATE
    boku3_spu_jobs
    ps3recomp_runtime
    ffmpeg_avcodec
    ffmpeg_avutil
    uamlib
    spirv-cross-glsl
    spirv-cross-core
    glslang
    glslang-default-resource-limits
    SPIRV
    deko3d
    nx
    m
)

# ── 7. NACP + NRO packaging ──────────────────────────────────────────────────
set(_DEVKITPRO_TOOLS "${DEVKITPRO}/tools/bin")
if(CMAKE_HOST_WIN32)
    set(_HOST_EXE ".exe")
else()
    set(_HOST_EXE "")
endif()

set(_NACPTOOL "${_DEVKITPRO_TOOLS}/nacptool${_HOST_EXE}")
set(_ELF2NRO  "${_DEVKITPRO_TOOLS}/elf2nro${_HOST_EXE}")
find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(_NACP_FILE "${CMAKE_BINARY_DIR}/boku3_nx.nacp")
set(_NRO_FILE  "${CMAKE_BINARY_DIR}/boku3_nx.nro")
set(_ICON_FILE "${CMAKE_CURRENT_SOURCE_DIR}/work/icon.jpg")
set(_NACP_PATCH_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/scripts/patch_nacp_utf8.py")
set(_SHADER_CACHE_SRC  "${CMAKE_CURRENT_SOURCE_DIR}/deploy/switch/boku3-nx/shader_cache")
set(_ROMFS_STAGE_DIR   "${CMAKE_BINARY_DIR}/romfs_stage")

file(GLOB _PRECOMPILED_DKSH CONFIGURE_DEPENDS "${_SHADER_CACHE_SRC}/*.dksh")

add_custom_command(
    OUTPUT "${_NRO_FILE}"
    COMMAND "${CMAKE_COMMAND}" -E rm -rf "${_ROMFS_STAGE_DIR}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_ROMFS_STAGE_DIR}/shader_cache"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory "${_SHADER_CACHE_SRC}" "${_ROMFS_STAGE_DIR}/shader_cache"
    COMMAND "${_NACPTOOL}" --create "Boku no Natsuyasumi 3" "boku3-nx" "1.0.3" "${_NACP_FILE}"
    COMMAND "${Python3_EXECUTABLE}" "${_NACP_PATCH_SCRIPT}" "${_NACP_FILE}"
    COMMAND "${_ELF2NRO}" "$<TARGET_FILE:boku3_nx>" "${_NRO_FILE}" "--icon=${_ICON_FILE}" "--nacp=${_NACP_FILE}" "--romfsdir=romfs_stage"
    WORKING_DIRECTORY "${CMAKE_BINARY_DIR}"
    DEPENDS boku3_nx "${_ICON_FILE}" "${_NACP_PATCH_SCRIPT}" ${_PRECOMPILED_DKSH}
    COMMENT "Packaging Nintendo Switch NRO: boku3_nx.nro"
    VERBATIM
)

add_custom_target(boku3_nx_nro ALL DEPENDS "${_NRO_FILE}")
