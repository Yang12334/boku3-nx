#include "rsx_deko3d_backend.h"
#include "rsx_shader_dksh.h"
#include "nx_sysutil_ui.h"

#include "rsx_draw_engine.h"
#include "rsx_commands.h"
#include "rsx_primitives.h"
#include "rsx_texture_layout.h"

#define u128 nx_u128
#define s128 nx_s128
#include <deko3d.h>
#include <switch.h>
#undef u128
#undef s128

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

extern "C" unsigned cellGcm_flip_request_count(void);

namespace {

constexpr uint32_t kFrameSlots    = 3u;
constexpr uint32_t kCmdMemSize    = 2u << 20;
constexpr uint32_t kCodeMemSize   = 16u << 20;
constexpr uint32_t kUploadMemSize = 64u << 20;
constexpr uint32_t kVboCacheSize  = 192u << 20;
constexpr uint32_t kVboHashSlots  = 32768u;
constexpr uint32_t kMaxImgDescs   = 4096u;
constexpr uint32_t kMaxSmpDescs   = 512u;
constexpr uint32_t kMaxObjs       = 4096u;
constexpr uint32_t kMaxPipes      = 4096u;
constexpr uint32_t kSwapImages    = 3u;
constexpr uint32_t kFpsHudW       = 128u;
constexpr uint32_t kFpsHudH       = 32u;

static inline bool is_dyn_scalable_dim(uint32_t w, uint32_t h)
{
    return (w == 1280u && (h == 720u || h == 768u));
}

static constexpr uint32_t kMaxDynTier = 3u;

static inline void compute_dyn_phys(uint32_t w, uint32_t h, uint32_t tier, uint32_t& pw, uint32_t& ph)
{
    static constexpr uint32_t kNum[4] = { 16u, 14u, 12u, 10u };
    const uint32_t t = (tier <= kMaxDynTier) ? tier : kMaxDynTier;
    pw = (w * kNum[t]) / 16u;
    ph = (h * kNum[t]) / 16u;
}

constexpr uint32_t align_up(uint32_t v, uint32_t a)
{
    return (v + a - 1u) & ~(a - 1u);
}

enum ObjKind {
    OBJ_NONE = 0,
    OBJ_TEX,
    OBJ_COLOR,
    OBJ_VIEW,
    OBJ_SUBVIEW,
    OBJ_DEPTH,
};

struct DkObj {
    ObjKind       kind = OBJ_NONE;
    DkMemBlock    mem  = nullptr;
    DkImage       img{};
    DkImageView   view{};
    DkImageFormat fmt  = DkImageFormat_None;
    rsx_be_format be_fmt = RSX_BE_FMT_NONE;
    uint32_t      w = 0, h = 0, mips = 1, faces = 1;
    uint32_t      phys_w = 0, phys_h = 0;
    bool          dyn_scalable = false;
    uint32_t      bpp = 0, block_bytes = 0;
    uint32_t      desc_idx = 0;
    uint32_t      parent_surface = 0;
    uint32_t      remap = 0, rsx_fmt = 0;
    bool          cube = false;
    bool          snapshot = false;
    bool          can_render = false;
    bool          dirty_write = false;
    uint32_t      snapshot_hd = 0;
    uint32_t      depth_color_hd = 0;
    uint64_t      write_seq = 0;
    uint64_t      subview_copied_seq = 0;
    uint32_t      child_views[16]{};
    uint32_t      child_view_count = 0;
    bool          child_views_overflow = false;
};

struct DkPipe {
    bool                used = false;
    DkShader            vs{};
    DkShader            fs{};
    rsx_be_render_state rs{};
    uint32_t            nslots = 0;
    uint32_t            stride = 0;
    rsx_be_format       rt_fmt = RSX_BE_FMT_NONE;
    uint32_t            rt_count = 1;
    DkRasterizerState   ras_no_bias{};
    DkRasterizerState   ras_bias{};
    DkColorState        cs{};
    DkColorWriteState   cws{};
    DkBlendState        bs{};
    DkDepthStencilState ds{};
    DkVtxAttribState    va[16]{};
    uint32_t            va_count = 0;
};

enum DkDirtyBits : uint32_t {
    DK_DIRTY_RT      = 1u << 0,
    DK_DIRTY_PIPE    = 1u << 1,
    DK_DIRTY_TEX     = 1u << 2,
    DK_DIRTY_VP      = 1u << 3,
    DK_DIRTY_SC      = 1u << 4,
    DK_DIRTY_STENCIL = 1u << 5,
    DK_DIRTY_BCOL    = 1u << 6,
    DK_DIRTY_DBZ     = 1u << 7,
    DK_DIRTY_BIAS    = 1u << 8,
    DK_DIRTY_ALL     = 0x1FFu,
};

struct DkshHeader {
    uint32_t magic;
    uint32_t header_bytes;
    uint32_t control_bytes;
    uint32_t code_bytes;
    uint32_t programs_off;
    uint32_t programs;
};

struct DkBackendState {
    std::mutex mu;
    bool       inited = false;
    uint32_t   width  = 1280;
    uint32_t   height = 720;

    DkDevice    device    = nullptr;
    DkQueue     queue     = nullptr;
    DkSwapchain swapchain = nullptr;
    DkMemBlock  swap_mem[kSwapImages]{};
    DkImage     swap_imgs[kSwapImages]{};
    DkImageView swap_views[kSwapImages]{};

    DkCmdBuf    cmdbuf    = nullptr;
    DkMemBlock  cmd_mem[kFrameSlots]{};
    std::vector<DkMemBlock> extra_cmd_mems[kFrameSlots];
    DkFence     fence[kFrameSlots]{};
    bool        fence_pending[kFrameSlots]{};
    uint32_t    cur_slot  = 0;
    bool        cmd_dirty = false;

    DkMemBlock  code_mem  = nullptr;
    uint32_t    code_used = 0;

    DkMemBlock  upload_mem[kFrameSlots]{};
    bool        upload_cpu_cached = false;
    uint32_t    upload_used = 0;
    uint32_t    upload_flushed_to = 0;

    DkMemBlock  readback_mem  = nullptr;
    uint32_t    readback_size = 0;

    DkMemBlock  desc_mem  = nullptr;
    DkImageDescriptor*   img_descs = nullptr;
    DkSamplerDescriptor* smp_descs = nullptr;
    uint32_t    next_img_desc = 1;
    uint32_t    next_smp_desc = 1;
    std::vector<uint32_t> free_img_descs;

    /* Caches / pools */
    DkObj       objs[kMaxObjs]{};
    DkPipe      pipes[kMaxPipes]{};
    struct SmpEntry { uint64_t key; uint32_t desc_idx; };
    std::vector<SmpEntry> smp_cache;

    uint32_t    dummy_tex_hd  = 0;
    uint32_t    dummy_cube_hd = 0;
    uint32_t    dummy_smp_idx = 0;

    /* Scratch depth when draw binds no depth target */
    DkMemBlock  scratch_depth_mem = nullptr;
    DkImage     scratch_depth_img{};
    DkImageView scratch_depth_view{};
    uint32_t    scratch_w = 0, scratch_h = 0;

    /* Present blit, copy-RGBA, FSR, depth-copy & depth-as-color shaders */
    DkShader    blit_vs{};
    DkShader    blit_fs{};
    bool        blit_ready = false;
    DkShader    copy_rgba_fs{};
    bool        copy_rgba_ready = false;
    DkShader    fsr_fs{};
    bool        fsr_ready = false;
    DkShader    depth_copy_fs{};
    bool        depth_copy_ready = false;
    DkShader    depth_color_fs{};
    bool        depth_color_ready = false;

    /* Dynamic resolution controller (720p -> 450p hard floor in 4 clean tiers: 720, 630, 540, 450) */
    uint32_t    dyn_tier = 0;
    uint32_t    dyn_target_tier = 0;
    uint64_t    dyn_last_fence_ns = 0;
    uint64_t    dyn_last_pres_ns = 0;
    float       dyn_fence_ema_ms = 0.0f;
    float       dyn_frame_ema_ms = 33.3f;
    float       dyn_last_sample_fence_ms = 0.0f;
    uint32_t    dyn_down_streak = 0;
    uint32_t    dyn_up_streak = 0;
    uint32_t    dyn_cooldown = 0;
    uint32_t    dyn_up_hold = 36u;
    uint32_t    dyn_frames_since_up = 999u;
    uint32_t    dyn_up_fails = 0;
    uint32_t    dyn_fail_draws = 0;
    uint32_t    dyn_fail_verts = 0;
    uint32_t    dyn_light_scene_streak = 0;
    uint32_t    dyn_frame_draws_cur = 0;
    uint32_t    dyn_frame_verts_cur = 0;
    uint32_t    dyn_last_frame_draws = 0;
    uint32_t    dyn_last_frame_verts = 0;
    bool        dyn_probe_active = false;
    bool        dyn_need_desc_inv = false;
    DkMemBlock  dyn_stage_mem = nullptr;
    uint32_t    dyn_stage_size = 0;

    /* Top-right FPS overlay HUD */
    DkShader    fps_fs{};
    bool        fps_ready = false;
    DkMemBlock  fps_mem = nullptr;
    DkImage     fps_img{};
    DkImageView fps_view{};
    uint32_t    fps_desc_idx = 0;
    uint32_t    fps_smp_idx = 0;
    uint64_t    fps_last_ns = 0;
    uint32_t    fps_last_flips = 0;
    float       fps_value = 0.0f;
    char        fps_text[16]{};
    uint32_t    fps_rgba[kFpsHudW * kFpsHudH]{};
    std::atomic<bool> fps_dirty{true};
    std::atomic<bool> fps_enabled{true};
    char        cfg_path[384]{};
    std::mutex  cfg_mu;

    /* System Dialog / Save UI overlay (960x540 scaled onto 1280x720) */
    DkMemBlock  ui_mem = nullptr;
    DkImage     ui_img{};
    DkImageView ui_view{};
    uint32_t    ui_desc_idx = 0;
    uint32_t    ui_smp_idx = 0;
    uint32_t    ui_uploaded_ver = 0;
    bool        ui_ready = false;

    /* Active draw state */
    uint32_t    rt[RSX_BE_MAX_COLOR_TARGETS]{};
    uint32_t    nrt = 0;
    uint32_t    depth_hd = 0;
    uint32_t    pipeline = 0;

    uint8_t     vs_const[16384]{};
    const void* vs_const_ptr = nullptr;
    uint32_t    vs_const_bytes = 0;
    uint8_t     ps_const[16384]{};
    const void* ps_const_ptr = nullptr;
    uint32_t    ps_const_bytes = 0;

    uint32_t    tex[RSX_BE_MAX_TEXTURES]{};
    rsx_be_sampler_desc samp[RSX_BE_MAX_TEXTURES]{};
    uint32_t    tex_mask = 0;

    uint32_t    vtex[RSX_BE_MAX_VERTEX_TEXTURES]{};
    rsx_be_sampler_desc vsamp[RSX_BE_MAX_VERTEX_TEXTURES]{};
    uint32_t    vtex_mask = 0;

    float       vp[4]{0, 0, 1280, 720};
    bool        have_vp = false;
    uint32_t    sc[4]{0, 0, 1280, 720};
    bool        have_sc = false;
    uint32_t    stencil_ref = 0;
    float       blend_color[4]{0, 0, 0, 0};
    float       depth_bounds[2]{0.0f, 1.0f};
    float       depth_bias_slope = 0.0f;
    float       depth_bias_units = 0.0f;

    uint32_t    last_presented_surface = 0;
    bool        pending_rt_write = false;
    uint32_t    last_rt[RSX_BE_MAX_COLOR_TARGETS]{};
    uint32_t    last_nrt = 0;
    uint32_t    last_depth_hd = 0;

    /* Per-command-list state caches (invalidated on begin_cmd_recording/clear/present) */
    bool        vs_const_dirty = true;
    DkGpuAddr   last_vs_ubo_gpu = 0;
    uint32_t    last_vs_ubo_sz  = 0;
    bool        ps_const_dirty = true;
    DkGpuAddr   last_ps_ubo_gpu = 0;
    uint32_t    last_ps_ubo_sz  = 0;

    bool        draw_state_valid = false;
    uint32_t    bound_rt[RSX_BE_MAX_COLOR_TARGETS]{};
    uint32_t    bound_nrt = 0;
    uint32_t    bound_depth_hd = 0;
    bool        bound_scratch_depth = false;
    uint32_t    bound_pipeline = 0;
    uint32_t    bound_pipe_nrt = 0;
    bool        bound_pipe_db_nonzero = false;
    uint32_t    bound_stride = 0;
    uint32_t    bound_vtx_buf_count = 0;
    bool        bound_vtx_attrib_custom = false;
    DkVtxAttribState bound_compact_va[16]{};
    uint32_t    bound_compact_va_count = 0;
    DkGpuAddr   bound_vs_ubo = 0;
    uint32_t    bound_vs_ubo_sz = 0;
    DkGpuAddr   bound_ps_ubo = 0;
    uint32_t    bound_ps_ubo_sz = 0;

    bool        samp_dirty = true;
    bool        tex_dirty = true;
    uint32_t    dirty_bits = DK_DIRTY_ALL;
    uint32_t    tex_dirty_mask = 0xFFFFu;
    bool        tex_has_rt_alias = true;
    uint32_t    cached_smp_idx[RSX_BE_MAX_TEXTURES]{};
    bool        tex_handles_bound = false;
    DkResHandle bound_tex_handles[RSX_BE_MAX_TEXTURES]{};
    bool        vtex_dirty = true;
    bool        vtex_handles_bound = false;
    DkResHandle bound_vtex_handles[RSX_BE_MAX_VERTEX_TEXTURES]{};

    float       bound_vp[4]{};
    uint32_t    bound_sc[4]{};
    uint32_t    bound_stencil_ref = 0xFFFFFFFFu;
    uint32_t    bound_s_write_mask = 0xFFFFFFFFu;
    uint32_t    bound_s_func_mask = 0xFFFFFFFFu;
    float       bound_blend_color[4]{-1, -1, -1, -1};
    bool        bound_dbz_en = false;
    float       bound_dbz[2]{-1, -1};
    float       bound_bias_slope = 0.0f;
    float       bound_bias_units = 0.0f;

    /* Perf instrumentation */
    uint64_t    perf_last_ns = 0;
    uint64_t    perf_draw_ns = 0;
    uint32_t    perf_draw_sample = 0;
    uint64_t    perf_flush_ns = 0;
    uint64_t    perf_fence_ns = 0;
    uint64_t    perf_acq_ns = 0;
    uint64_t    perf_pres_ns = 0;
    uint64_t    perf_vbytes = 0;
    uint64_t    perf_ubytes = 0;
    uint32_t    perf_draws = 0;
    uint32_t    perf_verts = 0;
    uint32_t    perf_flushes = 0;
    uint32_t    perf_pres = 0;
    uint32_t    perf_ubo_skips = 0;
    uint32_t    perf_state_skips = 0;
    uint32_t    perf_flush_reasons[6]{}; /* 0=subw, 1=rb, 2=vbo, 3=up, 4=scr, 5=shd */
    uint32_t    perf_vbo_hits = 0;
    uint32_t    perf_vbo_first = 0;
    uint32_t    perf_vbo_admit = 0;
    uint32_t    perf_bar_tex = 0;
    uint32_t    perf_bar_tex_d = 0;
    uint32_t    perf_bar_tex_s = 0;
    uint32_t    perf_bar_tex_c = 0;
    uint32_t    perf_bar_rt = 0;
    uint32_t    perf_copies = 0;
    uint32_t    perf_snaps = 0;
    uint32_t    perf_tex_ups = 0;

    /* Zero-copy dynamic draw upload & texture upload state */
    bool        cmd_recording_active = false;
    bool        upload_draw_active = false;
    bool        upload_draw_compact = false;
    DkVtxAttribState upload_compact_va[16]{};
    uint32_t    upload_compact_va_count = 0;
    DkGpuAddr   upload_draw_vgpu = 0;
    uint32_t    upload_draw_vbytes = 0;
    DkGpuAddr   upload_draw_igpu = 0;
    uint32_t    upload_draw_ibytes = 0;
    DkGpuAddr   upload_draw_cgpu = 0;
    uint32_t    upload_draw_cbytes = 0;
    bool        tex_upload_active = false;
    uint32_t    tex_upload_hd = 0;
    DkGpuAddr   tex_upload_gpu = 0;
    uint32_t    tex_upload_bytes = 0;

    /* Fast tracking for active objects and dirty write flags (avoids O(4096) scans) */
    uint32_t    max_obj_idx = 0;
    uint32_t    dirty_write_objs[64]{};
    uint32_t    dirty_write_count = 0;
    bool        dirty_write_overflow = false;

    /* Deferred resource release & static VBO/IBO GPU cache */
    struct RetiredRes { DkMemBlock mem; uint32_t desc_idx; };
    std::vector<RetiredRes> retired[kFrameSlots];

    struct SlotDiag {
        uint32_t draws = 0;
        uint32_t color_snaps = 0;
        uint32_t depth_snaps = 0;
        uint32_t depth_as_col = 0;
        uint32_t subview_copies = 0;
        uint32_t surface_blits = 0;
        uint32_t dyn_resizes = 0;
        uint32_t last_pipe = 0;
        uint32_t last_rt = 0;
        uint32_t last_z = 0;
        uint32_t last_vtx = 0;
        uint32_t last_idx = 0;
        uint32_t last_tex0 = 0;
    };
    SlotDiag slot_diag[kFrameSlots]{};
    const char* dbg_rt_site = "?";
    uint32_t    dbg_rt_hd = 0;
    uint32_t    dbg_z_hd = 0;

    struct VboCacheEntry {
        uint64_t     key_lo = 0;
        uint64_t     key_hi = 0;
        rsx_topology topology = RSX_TOPOLOGY_TRIANGLES;
        uint32_t     stride = 0;
        uint32_t     vertex_count = 0;
        uint32_t     index_count = 0;
        DkGpuAddr    vgpu = 0;
        uint32_t     vbytes = 0;
        DkGpuAddr    igpu = 0;
        bool         occupied = false;
    };
    DkMemBlock    vbo_cache_mem = nullptr;
    bool          vbo_cache_cpu_cached = false;
    uint32_t      vbo_cache_used = 0;
    uint32_t      vbo_cache_count = 0;
    VboCacheEntry vbo_cache[kVboHashSlots]{};
    uint32_t      last_vbo_probe_slot = 0xFFFFFFFFu;
    static constexpr uint32_t kVboSeenSlots = 4096u;
    uint64_t      vbo_seen[kVboSeenSlots]{};
};

DkBackendState g_dk;

void dk_debug_cb(void*, const char* ctx, DkResult res, const char* msg)
{
    if (res != DkResult_Success) {
        fprintf(stderr, "[deko3d] %s error (%d): %s (site=%s rt=%u z=%u)\n",
                ctx ? ctx : "?", int(res), msg ? msg : "",
                g_dk.dbg_rt_site ? g_dk.dbg_rt_site : "?",
                g_dk.dbg_rt_hd, g_dk.dbg_z_hd);
        fflush(stderr);
    }
}

void add_cmd_mem_cb(void*, DkCmdBuf cmdbuf, size_t min_req)
{
    uint32_t sz = align_up(std::max(static_cast<uint32_t>(min_req), 256u << 10), DK_MEMBLOCK_ALIGNMENT);
    DkMemBlockMaker mm;
    dkMemBlockMakerDefaults(&mm, g_dk.device, sz);
    mm.flags = DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached;
    DkMemBlock blk = dkMemBlockCreate(&mm);
    if (blk) {
        g_dk.extra_cmd_mems[g_dk.cur_slot].push_back(blk);
        dkCmdBufAddMemory(cmdbuf, blk, 0, sz);
    }
}

void mark_obj_dirty_write(uint32_t hd)
{
    if (!hd || hd >= kMaxObjs) return;
    DkObj& o = g_dk.objs[hd];
    if (!o.dirty_write) {
        o.dirty_write = true;
        if (g_dk.dirty_write_count < 64u) {
            g_dk.dirty_write_objs[g_dk.dirty_write_count++] = hd;
        } else {
            g_dk.dirty_write_overflow = true;
        }
    }
}

void mark_all_clean(void)
{
    if (!g_dk.dirty_write_overflow) {
        for (uint32_t i = 0; i < g_dk.dirty_write_count; i++) {
            const uint32_t hd = g_dk.dirty_write_objs[i];
            if (hd && hd < kMaxObjs) g_dk.objs[hd].dirty_write = false;
        }
        g_dk.dirty_write_count = 0;
    } else {
        const uint32_t limit = std::min(g_dk.max_obj_idx + 1u, kMaxObjs);
        for (uint32_t i = 1; i < limit; i++) {
            g_dk.objs[i].dirty_write = false;
        }
        g_dk.dirty_write_count = 0;
        g_dk.dirty_write_overflow = false;
    }
    g_dk.pending_rt_write = false;
}

bool obj_has_dirty_write(uint32_t hd)
{
    if (!hd || hd >= kMaxObjs) return false;
    const DkObj& o = g_dk.objs[hd];
    if (o.dirty_write) return true;
    // OBJ_SUBVIEW owns an independent DkMemBlock populated via dkCmdBufCopyImage
    // (which already emits barrier + invalidate), so it never aliases parent writes.
    if (o.kind == OBJ_VIEW && o.parent_surface && o.parent_surface < kMaxObjs) {
        return g_dk.objs[o.parent_surface].dirty_write;
    }
    return false;
}

void invalidate_draw_state_cache(void)
{
    g_dk.draw_state_valid = false;
    g_dk.tex_handles_bound = false;
    g_dk.vtex_handles_bound = false;
    g_dk.vtex_dirty = true;
    g_dk.bound_vs_ubo = 0;
    g_dk.bound_ps_ubo = 0;
    g_dk.bound_vtx_buf_count = 0;
    g_dk.bound_vtx_attrib_custom = false;
    g_dk.bound_compact_va_count = 0;
    g_dk.dirty_bits = DK_DIRTY_ALL;
    g_dk.tex_dirty_mask = 0xFFFFu;
    g_dk.tex_has_rt_alias = true;
    g_dk.last_nrt = 0;
    g_dk.last_depth_hd = 0;
    for (uint32_t i = 0; i < RSX_BE_MAX_COLOR_TARGETS; i++) g_dk.last_rt[i] = 0;
}

void free_img_desc(uint32_t idx);

static void wait_fence_diag_locked(DkFence& fence, const char* where, uint32_t slot)
{
    DkResult r = dkFenceWait(&fence, 2000000000LL);
    if (r == DkResult_Timeout) {
        uint32_t live_objs = 0, live_pipes = 0;
        const uint32_t limit = std::min(g_dk.max_obj_idx + 1u, kMaxObjs);
        for (uint32_t i = 1; i < limit; i++) {
            if (g_dk.objs[i].kind != OBJ_NONE) live_objs++;
        }
        for (uint32_t i = 0; i < kMaxPipes; i++) {
            if (g_dk.pipes[i].used) live_pipes++;
        }
        fprintf(stderr,
                "[DK-HANG] %s fence wait >2s: slot=%u cur=%u qerr=%d tier=%u objs=%u(max=%u) desc=%u(free=%zu) smp=%u pipes=%u code=%u vbo=%u/%u draws=%u rt=%u z=%u pipe=%u\n",
                where, slot, g_dk.cur_slot, g_dk.queue ? int(dkQueueIsInErrorState(g_dk.queue)) : -1,
                g_dk.dyn_tier,
                live_objs, g_dk.max_obj_idx, g_dk.next_img_desc, g_dk.free_img_descs.size(),
                g_dk.next_smp_desc, live_pipes, g_dk.code_used,
                g_dk.vbo_cache_used, g_dk.vbo_cache_count, g_dk.dyn_last_frame_draws,
                g_dk.nrt ? g_dk.rt[0] : 0u, g_dk.depth_hd, g_dk.pipeline);
        for (uint32_t si = 0; si < kFrameSlots; si++) {
            const auto& sd = g_dk.slot_diag[si];
            fprintf(stderr,
                    "[DK-HANG]   slot[%u]: draws=%u csnap=%u dsnap=%u dac=%u sub=%u blit=%u dyn=%u last(pipe=%u rt=%u z=%u v=%u i=%u tex0=%u)\n",
                    si, sd.draws, sd.color_snaps, sd.depth_snaps, sd.depth_as_col,
                    sd.subview_copies, sd.surface_blits, sd.dyn_resizes,
                    sd.last_pipe, sd.last_rt, sd.last_z, sd.last_vtx, sd.last_idx, sd.last_tex0);
        }
        fflush(stderr);
        r = dkFenceWait(&fence, -1);
        fprintf(stderr, "[DK-HANG] %s fence wait finished rc=%d qerr=%d\n",
                where, int(r), g_dk.queue ? int(dkQueueIsInErrorState(g_dk.queue)) : -1);
        fflush(stderr);
    } else if (r != DkResult_Success) {
        fprintf(stderr, "[DK-ERR] %s dkFenceWait(slot=%u) rc=%d\n", where, slot, int(r));
        fflush(stderr);
    }
}

void begin_cmd_recording(void)
{
    const uint32_t s = g_dk.cur_slot;
    if (g_dk.fence_pending[s]) {
        const uint64_t ft0 = armTicksToNs(armGetSystemTick());
        wait_fence_diag_locked(g_dk.fence[s], "begin_cmd", s);
        g_dk.perf_fence_ns += armTicksToNs(armGetSystemTick()) - ft0;
        g_dk.fence_pending[s] = false;
    }
    for (const auto& r : g_dk.retired[s]) {
        if (r.mem) dkMemBlockDestroy(r.mem);
        if (r.desc_idx) free_img_desc(r.desc_idx);
    }
    g_dk.retired[s].clear();
    dkCmdBufClear(g_dk.cmdbuf);
    for (DkMemBlock b : g_dk.extra_cmd_mems[s]) {
        if (b) dkMemBlockDestroy(b);
    }
    g_dk.extra_cmd_mems[s].clear();
    dkCmdBufAddMemory(g_dk.cmdbuf, g_dk.cmd_mem[s], 0, kCmdMemSize);
    DkGpuAddr base = dkMemBlockGetGpuAddr(g_dk.desc_mem);
    dkCmdBufBindImageDescriptorSet(g_dk.cmdbuf, base, kMaxImgDescs);
    dkCmdBufBindSamplerDescriptorSet(g_dk.cmdbuf, base + DkGpuAddr(kMaxImgDescs) * sizeof(DkImageDescriptor), kMaxSmpDescs);
    g_dk.upload_used = 0;
    g_dk.upload_flushed_to = 0;
    g_dk.upload_draw_active = false;
    g_dk.tex_upload_active = false;
    dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_None,
                    g_dk.dyn_need_desc_inv
                        ? (DkInvalidateFlags_Descriptors | DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache)
                        : DkInvalidateFlags_L2Cache);
    g_dk.dyn_need_desc_inv = false;
    g_dk.cmd_dirty = false;
    g_dk.cmd_recording_active = true;
    g_dk.slot_diag[s] = DkBackendState::SlotDiag{};
    g_dk.last_nrt = 0;
    g_dk.last_depth_hd = 0;
    for (uint32_t i = 0; i < RSX_BE_MAX_COLOR_TARGETS; i++) g_dk.last_rt[i] = 0;
    g_dk.vs_const_dirty = true;
    g_dk.ps_const_dirty = true;
    g_dk.tex_dirty = true;
    g_dk.last_vs_ubo_gpu = 0;
    g_dk.last_ps_ubo_gpu = 0;
    g_dk.samp_dirty = true;
    memset(g_dk.cached_smp_idx, 0, sizeof(g_dk.cached_smp_idx));
    invalidate_draw_state_cache();
}

static inline void ensure_cmd_recording(void)
{
    if (__builtin_expect(!g_dk.cmd_recording_active, 0)) {
        begin_cmd_recording();
    }
}

static inline void flush_upload_cpu_cache_locked(void)
{
    if (!g_dk.upload_cpu_cached) return;
    const uint32_t s = g_dk.cur_slot;
    if (g_dk.upload_mem[s] && g_dk.upload_used > g_dk.upload_flushed_to) {
        const uint32_t from = g_dk.upload_flushed_to & ~63u;
        uint32_t to = align_up(g_dk.upload_used, 64u);
        if (to > kUploadMemSize) to = kUploadMemSize;
        if (to > from) {
            dkMemBlockFlushCpuCache(g_dk.upload_mem[s], from, to - from);
        }
        g_dk.upload_flushed_to = to;
    }
}

void flush_sync(uint32_t reason = 5u)
{
    if (!g_dk.inited) return;
    const uint64_t st0 = armTicksToNs(armGetSystemTick());
    g_dk.perf_flushes++;
    if (reason < 6u) g_dk.perf_flush_reasons[reason]++;
    const uint32_t s = g_dk.cur_slot;
    for (uint32_t i = 0; i < kFrameSlots; i++) {
        if (i != s && g_dk.fence_pending[i]) {
            const uint64_t ft0 = armTicksToNs(armGetSystemTick());
            wait_fence_diag_locked(g_dk.fence[i], "flush_other", i);
            g_dk.perf_fence_ns += armTicksToNs(armGetSystemTick()) - ft0;
            g_dk.fence_pending[i] = false;
        }
    }
    if (g_dk.cmd_recording_active && g_dk.cmd_dirty) {
        flush_upload_cpu_cache_locked();
        dkCmdBufSignalFence(g_dk.cmdbuf, &g_dk.fence[s], true);
        DkCmdList list = dkCmdBufFinishList(g_dk.cmdbuf);
        dkQueueSubmitCommands(g_dk.queue, list);
        dkQueueFlush(g_dk.queue);
        const uint64_t ft0 = armTicksToNs(armGetSystemTick());
        wait_fence_diag_locked(g_dk.fence[s], "flush_cur", s);
        g_dk.perf_fence_ns += armTicksToNs(armGetSystemTick()) - ft0;
        g_dk.fence_pending[s] = false;
        g_dk.cmd_recording_active = false;
    } else {
        const uint64_t ft0 = armTicksToNs(armGetSystemTick());
        if (g_dk.fence_pending[s]) {
            wait_fence_diag_locked(g_dk.fence[s], "flush_idle", s);
            g_dk.fence_pending[s] = false;
        }
        dkQueueWaitIdle(g_dk.queue);
        g_dk.perf_fence_ns += armTicksToNs(armGetSystemTick()) - ft0;
        if (g_dk.cmd_recording_active) {
            dkCmdBufFinishList(g_dk.cmdbuf);
            g_dk.cmd_recording_active = false;
        }
    }
    mark_all_clean();
    begin_cmd_recording();
    g_dk.perf_flush_ns += armTicksToNs(armGetSystemTick()) - st0;
}

uint32_t alloc_upload(uint32_t bytes, uint32_t alignment, void** out_cpu, DkGpuAddr* out_gpu)
{
    ensure_cmd_recording();
    uint32_t off = align_up(g_dk.upload_used, std::max(alignment, 4u));
    if (off + bytes > kUploadMemSize) {
        flush_sync(3u);
        off = 0;
        if (bytes > kUploadMemSize) return 0xFFFFFFFFu;
    }
    g_dk.upload_used = off + bytes;
    const uint32_t s = g_dk.cur_slot;
    *out_cpu = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(g_dk.upload_mem[s])) + off;
    *out_gpu = dkMemBlockGetGpuAddr(g_dk.upload_mem[s]) + off;
    return off;
}

bool load_dksh_shader(DkShader& out, const std::vector<uint8_t>& dksh)
{
    if (dksh.size() < sizeof(DkshHeader)) return false;
    DkshHeader hdr{};
    memcpy(&hdr, dksh.data(), sizeof(hdr));
    if (hdr.magic != 0x48534B44u || hdr.programs < 1 ||
        uint64_t(hdr.control_bytes) + hdr.code_bytes > dksh.size()) {
        return false;
    }
    uint32_t at = align_up(g_dk.code_used, DK_SHADER_CODE_ALIGNMENT);
    if (uint64_t(at) + hdr.code_bytes > kCodeMemSize - DK_SHADER_CODE_UNUSABLE_SIZE) {
        return false;
    }
    memcpy(static_cast<uint8_t*>(dkMemBlockGetCpuAddr(g_dk.code_mem)) + at,
           dksh.data() + hdr.control_bytes, hdr.code_bytes);
    DkShaderMaker sm;
    dkShaderMakerDefaults(&sm, g_dk.code_mem, at);
    sm.control = dksh.data();
    sm.programId = 0;
    dkShaderInitialize(&out, &sm);
    if (!dkShaderIsValid(&out)) return false;
    g_dk.code_used = at + hdr.code_bytes;
    ensure_cmd_recording();
    dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_None, DkInvalidateFlags_Shader);
    g_dk.cmd_dirty = true;
    return true;
}

DkImageFormat map_be_format(rsx_be_format fmt, uint32_t* out_bpp, uint32_t* out_block)
{
    *out_bpp = 0;
    *out_block = 0;
    switch (fmt) {
    case RSX_BE_FMT_R8:            *out_bpp = 1;  return DkImageFormat_R8_Unorm;
    case RSX_BE_FMT_R8G8:          *out_bpp = 2;  return DkImageFormat_RG8_Unorm;
    case RSX_BE_FMT_R8G8B8A8:      *out_bpp = 4;  return DkImageFormat_RGBA8_Unorm;
    case RSX_BE_FMT_BC1:           *out_block = 8;  return DkImageFormat_RGBA_BC1;
    case RSX_BE_FMT_BC2:           *out_block = 16; return DkImageFormat_RGBA_BC2;
    case RSX_BE_FMT_BC3:           *out_block = 16; return DkImageFormat_RGBA_BC3;
    case RSX_BE_FMT_R16:           *out_bpp = 2;  return DkImageFormat_R16_Unorm;
    case RSX_BE_FMT_R16G16:        *out_bpp = 4;  return DkImageFormat_RG16_Unorm;
    case RSX_BE_FMT_R16G16F:       *out_bpp = 4;  return DkImageFormat_RG16_Float;
    case RSX_BE_FMT_R16G16B16A16F: *out_bpp = 8;  return DkImageFormat_RGBA16_Float;
    case RSX_BE_FMT_R32F:          *out_bpp = 4;  return DkImageFormat_R32_Float;
    case RSX_BE_FMT_R32G32B32A32F: *out_bpp = 16; return DkImageFormat_RGBA32_Float;
    default:                       return DkImageFormat_None;
    }
}

static DkImageSwizzle dk_remap_sel(u8 sel)
{
    switch (sel) {
    case 0: return DkImageSwizzle_Red;
    case 1: return DkImageSwizzle_Green;
    case 2: return DkImageSwizzle_Blue;
    case 3: return DkImageSwizzle_Alpha;
    case RSX_REMAP_ONE: return DkImageSwizzle_One;
    default: return DkImageSwizzle_Zero;
    }
}

static void apply_rsx_swizzle(DkImageView& view, u32 remap, u32 rsx_fmt)
{
    u8 sel[4];
    rsx_texture_component_remap(remap, rsx_fmt & 0x9Fu, sel);
    view.swizzle[0] = dk_remap_sel(sel[1]); /* R */
    view.swizzle[1] = dk_remap_sel(sel[2]); /* G */
    view.swizzle[2] = dk_remap_sel(sel[3]); /* B */
    view.swizzle[3] = dk_remap_sel(sel[0]); /* A */
}

uint32_t alloc_obj(void)
{
    for (uint32_t i = 1; i < kMaxObjs; i++) {
        if (g_dk.objs[i].kind == OBJ_NONE) {
            if (i > g_dk.max_obj_idx) g_dk.max_obj_idx = i;
            return i;
        }
    }
    static uint32_t s_obj_full = 0;
    if (s_obj_full++ < 4u) { fprintf(stderr, "[DK-ERR] kMaxObjs (%u) exhausted!\n", kMaxObjs); fflush(stderr); }
    return 0;
}

uint32_t alloc_img_desc(void)
{
    if (!g_dk.free_img_descs.empty()) {
        uint32_t idx = g_dk.free_img_descs.back();
        g_dk.free_img_descs.pop_back();
        return idx;
    }
    if (g_dk.next_img_desc >= kMaxImgDescs) {
        static uint32_t s_desc_full = 0;
        if (s_desc_full++ < 4u) { fprintf(stderr, "[DK-ERR] kMaxImgDescs (%u) exhausted!\n", kMaxImgDescs); fflush(stderr); }
        return 0;
    }
    return g_dk.next_img_desc++;
}

void free_img_desc(uint32_t idx)
{
    if (idx > 0 && idx < kMaxImgDescs) {
        g_dk.free_img_descs.push_back(idx);
    }
}

void invalidate_draw_state_cache(void);

void retire_res_locked(DkMemBlock mem, uint32_t desc_idx)
{
    if (mem || desc_idx) {
        g_dk.retired[g_dk.cur_slot].push_back({mem, desc_idx});
    }
}

void release_obj_locked(uint32_t hd)
{
    if (!hd || hd >= kMaxObjs) return;
    DkObj& o = g_dk.objs[hd];
    if (o.kind == OBJ_NONE) return;
    const uint32_t snap = o.snapshot_hd;
    const uint32_t dcol = o.depth_color_hd;
    const uint32_t parent = o.parent_surface;
    const bool is_snap = o.snapshot;
    const bool parent_view = (o.kind == OBJ_VIEW || o.kind == OBJ_SUBVIEW);
    uint32_t children[16]{};
    const uint32_t nchild = o.child_view_count;
    const bool children_overflow = o.child_views_overflow;
    if (nchild) memcpy(children, o.child_views, nchild * sizeof(uint32_t));

    retire_res_locked(o.mem, o.desc_idx);
    o = DkObj{};
    if (parent && parent < kMaxObjs && g_dk.objs[parent].kind != OBJ_NONE) {
        DkObj& po = g_dk.objs[parent];
        if (parent_view) {
            for (uint32_t k = 0; k < po.child_view_count; k++) {
                if (po.child_views[k] == hd) {
                    po.child_views[k] = po.child_views[--po.child_view_count];
                    break;
                }
            }
        }
        if (is_snap) {
            if (po.snapshot_hd == hd) po.snapshot_hd = 0;
            if (po.depth_color_hd == hd) po.depth_color_hd = 0;
        }
    }
    if (g_dk.last_presented_surface == hd) g_dk.last_presented_surface = 0;
    bool invalidated = false;
    for (uint32_t i = 0; i < RSX_BE_MAX_COLOR_TARGETS; i++) {
        if (g_dk.rt[i] == hd) { g_dk.rt[i] = 0; invalidated = true; }
        if (g_dk.last_rt[i] == hd) g_dk.last_rt[i] = 0;
        if (g_dk.bound_rt[i] == hd) { g_dk.bound_rt[i] = 0; invalidated = true; }
    }
    if (g_dk.depth_hd == hd) { g_dk.depth_hd = 0; invalidated = true; }
    if (g_dk.last_depth_hd == hd) g_dk.last_depth_hd = 0;
    if (g_dk.bound_depth_hd == hd) { g_dk.bound_depth_hd = 0; invalidated = true; }
    for (uint32_t u = 0; u < RSX_BE_MAX_TEXTURES; u++) {
        if (g_dk.tex[u] == hd) { g_dk.tex[u] = 0; invalidated = true; }
    }
    for (uint32_t u = 0; u < RSX_BE_MAX_VERTEX_TEXTURES; u++) {
        if (g_dk.vtex[u] == hd) { g_dk.vtex[u] = 0; g_dk.vtex_dirty = true; invalidated = true; }
    }
    if (invalidated) invalidate_draw_state_cache();
    if (snap && snap < kMaxObjs && snap != hd) release_obj_locked(snap);
    if (dcol && dcol < kMaxObjs && dcol != hd) release_obj_locked(dcol);
    for (uint32_t k = 0; k < nchild; k++) {
        if (children[k] && children[k] < kMaxObjs && children[k] != hd)
            release_obj_locked(children[k]);
    }
    if (children_overflow) {
        const uint32_t limit = std::min(g_dk.max_obj_idx + 1u, kMaxObjs);
        for (uint32_t i = 1; i < limit; i++) {
            if ((g_dk.objs[i].kind == OBJ_VIEW || g_dk.objs[i].kind == OBJ_SUBVIEW) &&
                g_dk.objs[i].parent_surface == hd) {
                release_obj_locked(i);
            }
        }
    }
}

uint32_t alloc_smp_desc(void)
{
    if (g_dk.next_smp_desc >= kMaxSmpDescs) return 0;
    return g_dk.next_smp_desc++;
}

DkWrapMode map_wrap(uint8_t w)
{
    switch (w & 0xFu) {
    case 1:  return DkWrapMode_Repeat;
    case 2:  return DkWrapMode_MirroredRepeat;
    case 4:  return DkWrapMode_ClampToBorder;
    case 5:  return DkWrapMode_Clamp;
    default: return DkWrapMode_ClampToEdge;
    }
}

uint32_t get_sampler_desc(const rsx_be_sampler_desc* d)
{
    uint32_t lo = 0, hi = 0;
    memcpy(&lo, &d->min_lod, 4);
    memcpy(&hi, &d->max_lod, 4);
    uint64_t key = uint64_t(d->min_linear) | (uint64_t(d->mag_linear) << 1) |
                   (uint64_t(d->mip_linear) << 2) | (uint64_t(d->mip_present) << 3) |
                   (uint64_t(d->wrap_s & 0xF) << 4) | (uint64_t(d->wrap_t & 0xF) << 8) |
                   (uint64_t(d->wrap_r & 0xF) << 12) | (uint64_t(d->border & 3) << 16) |
                   (uint64_t(lo >> 16) << 20) | (uint64_t(hi >> 16) << 36);
    for (const auto& e : g_dk.smp_cache) {
        if (e.key == key) return e.desc_idx;
    }
    uint32_t idx = alloc_smp_desc();
    if (!idx) return g_dk.dummy_smp_idx;

    DkSampler s;
    dkSamplerDefaults(&s);
    s.minFilter = d->min_linear ? DkFilter_Linear : DkFilter_Nearest;
    s.magFilter = d->mag_linear ? DkFilter_Linear : DkFilter_Nearest;
    s.mipFilter = !d->mip_present ? DkMipFilter_None
                : (d->mip_linear ? DkMipFilter_Linear : DkMipFilter_Nearest);
    s.wrapMode[0] = map_wrap(d->wrap_s);
    s.wrapMode[1] = map_wrap(d->wrap_t);
    s.wrapMode[2] = map_wrap(d->wrap_r);
    s.lodClampMin = d->min_lod;
    s.lodClampMax = d->mip_present ? std::max(d->max_lod, d->min_lod) : d->min_lod;
    if (d->border == 1) {
        s.borderColor[3].value_f = 1.0f;
    } else if (d->border == 2) {
        for (int c = 0; c < 4; c++) s.borderColor[c].value_f = 1.0f;
    }
    dkSamplerDescriptorInitialize(&g_dk.smp_descs[idx], &s);
    dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_None, DkInvalidateFlags_Descriptors);
    g_dk.cmd_dirty = true;
    g_dk.smp_cache.push_back({key, idx});
    return idx;
}

DkBlendFactor map_blend_factor(u32 f)
{
    switch (f) {
    case 0x0000: return DkBlendFactor_Zero;
    case 0x0001: return DkBlendFactor_One;
    case 0x0300: return DkBlendFactor_SrcColor;
    case 0x0301: return DkBlendFactor_InvSrcColor;
    case 0x0302: return DkBlendFactor_SrcAlpha;
    case 0x0303: return DkBlendFactor_InvSrcAlpha;
    case 0x0304: return DkBlendFactor_DstAlpha;
    case 0x0305: return DkBlendFactor_InvDstAlpha;
    case 0x0306: return DkBlendFactor_DstColor;
    case 0x0307: return DkBlendFactor_InvDstColor;
    case 0x0308: return DkBlendFactor_SrcAlphaSaturate;
    case 0x8001: return DkBlendFactor_ConstColor;
    case 0x8002: return DkBlendFactor_InvConstColor;
    case 0x8003: return DkBlendFactor_ConstAlpha;
    case 0x8004: return DkBlendFactor_InvConstAlpha;
    default:     return DkBlendFactor_One;
    }
}

DkBlendOp map_blend_op(u32 e)
{
    switch (e) {
    case 0x8007: return DkBlendOp_Min;
    case 0x8008: return DkBlendOp_Max;
    case 0x800A: return DkBlendOp_Sub;
    case 0x800B: return DkBlendOp_RevSub;
    default:     return DkBlendOp_Add;
    }
}

DkCompareOp map_compare(u32 f)
{
    if (f >= 0x0200u && f <= 0x0207u) {
        return static_cast<DkCompareOp>((f - 0x0200u) + 1u);
    }
    return DkCompareOp_Always;
}

DkStencilOp map_stencil_op(u32 op)
{
    switch (op) {
    case 0x0000: return DkStencilOp_Zero;
    case 0x1E01: return DkStencilOp_Replace;
    case 0x1E02: return DkStencilOp_Incr;
    case 0x1E03: return DkStencilOp_Decr;
    case 0x150A: return DkStencilOp_Invert;
    case 0x8507: return DkStencilOp_IncrWrap;
    case 0x8508: return DkStencilOp_DecrWrap;
    default:     return DkStencilOp_Keep;
    }
}

DkPrimitive map_topology(rsx_topology t)
{
    switch (t) {
    case RSX_TOPOLOGY_POINTS:         return DkPrimitive_Points;
    case RSX_TOPOLOGY_LINES:          return DkPrimitive_Lines;
    case RSX_TOPOLOGY_LINE_STRIP:     return DkPrimitive_LineStrip;
    case RSX_TOPOLOGY_TRIANGLE_STRIP: return DkPrimitive_TriangleStrip;
    case RSX_TOPOLOGY_TRIANGLES:
    default:                          return DkPrimitive_Triangles;
    }
}

static inline uint32_t hw_compress_flag(DkImageFormat df)
{
    switch (df) {
    case DkImageFormat_RGBA8_Unorm:
    case DkImageFormat_RGBA16_Float:
    case DkImageFormat_RG16_Float:
    case DkImageFormat_R32_Float:
    case DkImageFormat_Z24S8:
        return DkImageFlags_HwCompression;
    default:
        return 0u;
    }
}

static inline void scale_rect_to_phys(uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                                      uint32_t log_w, uint32_t log_h,
                                      uint32_t phys_w, uint32_t phys_h,
                                      uint32_t& ox, uint32_t& oy, uint32_t& ow, uint32_t& oh)
{
    if ((phys_w == log_w && phys_h == log_h) || !log_w || !log_h) {
        ox = x; oy = y; ow = w; oh = h;
        return;
    }
    ox = std::min(x * phys_w / log_w, phys_w);
    oy = std::min(y * phys_h / log_h, phys_h);
    const uint32_t ex = std::min(((x + w) * phys_w + log_w - 1u) / log_w, phys_w);
    const uint32_t ey = std::min(((y + h) * phys_h + log_h - 1u) / log_h, phys_h);
    ow = (ex > ox) ? (ex - ox) : 0u;
    oh = (ey > oy) ? (ey - oy) : 0u;
}

bool ensure_scratch_depth(uint32_t w, uint32_t h)
{
    if (g_dk.scratch_depth_mem && g_dk.scratch_w >= w && g_dk.scratch_h >= h) return true;
    flush_sync(4u);
    if (g_dk.scratch_depth_mem) {
        dkMemBlockDestroy(g_dk.scratch_depth_mem);
        g_dk.scratch_depth_mem = nullptr;
    }
    DkImageLayoutMaker lm;
    dkImageLayoutMakerDefaults(&lm, g_dk.device);
    lm.type = DkImageType_2D;
    lm.flags = DkImageFlags_UsageRender | DkImageFlags_HwCompression;
    lm.format = DkImageFormat_Z24S8;
    lm.dimensions[0] = w;
    lm.dimensions[1] = h;
    DkImageLayout layout;
    dkImageLayoutInitialize(&layout, &lm);
    uint32_t sz = align_up(static_cast<uint32_t>(dkImageLayoutGetSize(&layout)), DK_MEMBLOCK_ALIGNMENT);
    DkMemBlockMaker mm;
    dkMemBlockMakerDefaults(&mm, g_dk.device, sz);
    mm.flags = DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image | DkMemBlockFlags_ZeroFillInit;
    g_dk.scratch_depth_mem = dkMemBlockCreate(&mm);
    if (!g_dk.scratch_depth_mem) return false;
    dkImageInitialize(&g_dk.scratch_depth_img, &layout, g_dk.scratch_depth_mem, 0);
    dkImageViewDefaults(&g_dk.scratch_depth_view, &g_dk.scratch_depth_img);
    g_dk.scratch_w = w;
    g_dk.scratch_h = h;
    return true;
}

/* ---- rsx_draw_backend callbacks ---- */

int dk_be_init(void*, u32 width, u32 height)
{
    (void)width; (void)height;
    return g_dk.inited ? 0 : -1;
}

void dk_be_shutdown(void*) {}

void dk_be_submit_and_wait(void*, u32 reason)
{
    (void)reason;
    std::lock_guard<std::mutex> lk(g_dk.mu);
    flush_sync(0u);
}

u32 dk_be_texture_create(void*, rsx_be_format fmt, u32 w, u32 h, u32 mips, u32 faces, u32 remap, u32 rsx_fmt)
{
    std::lock_guard<std::mutex> lk(g_dk.mu);
    ensure_cmd_recording();
    uint32_t bpp = 0, blk = 0;
    DkImageFormat df = map_be_format(fmt, &bpp, &blk);
    if (df == DkImageFormat_None || !w || !h) return 0;
    bool cube = (faces == 6);
    if (!mips) mips = 1;

    uint32_t hd = alloc_obj();
    uint32_t did = alloc_img_desc();
    if (!hd || !did) {
        if (did) free_img_desc(did);
        return 0;
    }
    ensure_cmd_recording();

    if (!blk && !cube) {
        /* Uncompressed 2D textures uploaded via CopyBufferToImage use the 2D engine. */
    }
    DkImageLayoutMaker lm;
    dkImageLayoutMakerDefaults(&lm, g_dk.device);
    lm.type = cube ? DkImageType_Cubemap : DkImageType_2D;
    lm.flags = (!blk && !cube) ? DkImageFlags_Usage2DEngine : 0u;
    lm.format = df;
    lm.dimensions[0] = w;
    lm.dimensions[1] = h;
    lm.mipLevels = mips;
    DkImageLayout layout;
    dkImageLayoutInitialize(&layout, &lm);

    uint32_t sz = align_up(static_cast<uint32_t>(dkImageLayoutGetSize(&layout)), DK_MEMBLOCK_ALIGNMENT);
    DkMemBlockMaker mm;
    dkMemBlockMakerDefaults(&mm, g_dk.device, sz);
    mm.flags = DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image | DkMemBlockFlags_ZeroFillInit;
    DkMemBlock mem = dkMemBlockCreate(&mm);
    if (!mem) {
        free_img_desc(did);
        return 0;
    }

    DkObj& o = g_dk.objs[hd];
    o = DkObj{};
    o.kind = OBJ_TEX;
    o.mem = mem;
    o.fmt = df;
    o.be_fmt = fmt;
    o.w = w; o.h = h; o.mips = mips; o.faces = cube ? 6u : 1u;
    o.bpp = bpp; o.block_bytes = blk;
    o.desc_idx = did;
    o.cube = cube;
    o.remap = remap;
    o.rsx_fmt = rsx_fmt;

    dkImageInitialize(&o.img, &layout, mem, 0);
    dkImageViewDefaults(&o.view, &o.img);
    apply_rsx_swizzle(o.view, remap, rsx_fmt);
    dkImageDescriptorInitialize(&g_dk.img_descs[did], &o.view, false, false);
    dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_None, DkInvalidateFlags_Descriptors);
    g_dk.cmd_dirty = true;
    return hd;
}

void dk_be_texture_upload(void*, u32 texture, u32 face, u32 mip, u32 w, u32 h,
                          const void* src, u32 row_bytes, u32 rows)
{
    std::lock_guard<std::mutex> lk(g_dk.mu);
    if (!texture || texture >= kMaxObjs) return;
    DkObj& o = g_dk.objs[texture];
    if (o.kind != OBJ_TEX || !src || !w || !h || !rows || face >= o.faces || mip >= o.mips) return;
    ensure_cmd_recording();

    uint32_t tight = o.block_bytes ? ((w + 3u) / 4u) * o.block_bytes : w * o.bpp;
    uint32_t copy_bytes = tight * rows;
    void* cpu = nullptr;
    DkGpuAddr gpu = 0;
    if (alloc_upload(copy_bytes, 256u, &cpu, &gpu) == 0xFFFFFFFFu) return;

    if (row_bytes == tight) {
        memcpy(cpu, src, copy_bytes);
    } else {
        for (uint32_t r = 0; r < rows; r++) {
            memcpy(static_cast<uint8_t*>(cpu) + r * tight,
                   static_cast<const uint8_t*>(src) + r * row_bytes,
                   tight);
        }
    }

    DkImageView dst_view;
    dkImageViewDefaults(&dst_view, &o.img);
    dst_view.layerOffset = static_cast<uint16_t>(face);
    dst_view.layerCount = 1;
    dst_view.mipLevelOffset = static_cast<uint8_t>(mip);
    dst_view.mipLevelCount = 1;

    DkCopyBuf cb{gpu, 0, 0};
    DkImageRect rect{0, 0, 0, w, h, 1};
    dkCmdBufCopyBufferToImage(g_dk.cmdbuf, &cb, &dst_view, &rect, 0);
    dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_Primitives, DkInvalidateFlags_Image);
    g_dk.perf_tex_ups++;
    g_dk.cmd_dirty = true;
}

void* dk_be_texture_begin_upload(void*, u32 texture, u32 bytes)
{
    std::lock_guard<std::mutex> lk(g_dk.mu);
    ensure_cmd_recording();
    if (!texture || texture >= kMaxObjs || !bytes) return nullptr;
    const DkObj& o = g_dk.objs[texture];
    if (o.kind != OBJ_TEX || g_dk.tex_upload_active) return nullptr;
    void* cpu = nullptr;
    DkGpuAddr gpu = 0;
    if (alloc_upload(bytes, 256u, &cpu, &gpu) == 0xFFFFFFFFu) return nullptr;
    g_dk.tex_upload_active = true;
    g_dk.tex_upload_hd = texture;
    g_dk.tex_upload_gpu = gpu;
    g_dk.tex_upload_bytes = bytes;
    return cpu;
}

void dk_be_texture_commit_upload(void*, u32 texture, u32 face, u32 mip,
                                 u32 x, u32 y, u32 w, u32 h, u32 bytes)
{
    (void)bytes;
    std::lock_guard<std::mutex> lk(g_dk.mu);
    if (!g_dk.tex_upload_active) return;
    g_dk.tex_upload_active = false;
    if (!texture || texture != g_dk.tex_upload_hd || texture >= kMaxObjs) return;
    DkObj& o = g_dk.objs[texture];
    if (o.kind != OBJ_TEX || !w || !h || face >= o.faces || mip >= o.mips) return;

    DkImageView dst_view;
    dkImageViewDefaults(&dst_view, &o.img);
    dst_view.layerOffset = static_cast<uint16_t>(face);
    dst_view.layerCount = 1;
    dst_view.mipLevelOffset = static_cast<uint8_t>(mip);
    dst_view.mipLevelCount = 1;

    DkCopyBuf cb{g_dk.tex_upload_gpu, 0, 0};
    DkImageRect rect{x, y, 0, w, h, 1};
    dkCmdBufCopyBufferToImage(g_dk.cmdbuf, &cb, &dst_view, &rect, 0);
    dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_Primitives, DkInvalidateFlags_Image);
    g_dk.perf_tex_ups++;
    g_dk.cmd_dirty = true;
}

void dk_be_texture_release(void*, u32 texture)
{
    std::lock_guard<std::mutex> lk(g_dk.mu);
    release_obj_locked(texture);
}

u32 dk_be_color_target_create(void*, rsx_be_format fmt, u32 w, u32 h, const void* seed, u32 seed_row_bytes)
{
    std::lock_guard<std::mutex> lk(g_dk.mu);
    uint32_t bpp = 0, blk = 0;
    DkImageFormat df = map_be_format(fmt, &bpp, &blk);
    if (df == DkImageFormat_None || blk || !w || !h) return 0;
    ensure_cmd_recording();

    uint32_t hd = alloc_obj();
    uint32_t did = alloc_img_desc();
    if (!hd || !did) {
        if (did) free_img_desc(did);
        return 0;
    }
    ensure_cmd_recording();

    const bool scalable = is_dyn_scalable_dim(w, h);
    DkImageLayoutMaker lm;
    dkImageLayoutMakerDefaults(&lm, g_dk.device);
    lm.type = DkImageType_2D;
    // Dynamic RTs omit HwCompression so in-place tier resizes never corrupt GMMU compbit rows.
    lm.flags = DkImageFlags_UsageRender | DkImageFlags_Usage2DEngine | (scalable ? 0u : hw_compress_flag(df));
    lm.format = df;
    lm.dimensions[0] = w;
    lm.dimensions[1] = h;
    DkImageLayout max_layout;
    dkImageLayoutInitialize(&max_layout, &lm);

    uint32_t sz = align_up(static_cast<uint32_t>(dkImageLayoutGetSize(&max_layout)), DK_MEMBLOCK_ALIGNMENT);
    DkMemBlockMaker mm;
    dkMemBlockMakerDefaults(&mm, g_dk.device, sz);
    mm.flags = DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image | DkMemBlockFlags_ZeroFillInit;
    DkMemBlock mem = dkMemBlockCreate(&mm);
    if (!mem) {
        free_img_desc(did);
        return 0;
    }

    uint32_t pw = w, ph = h;
    if (scalable) compute_dyn_phys(w, h, g_dk.dyn_tier, pw, ph);
    DkImageLayout layout = max_layout;
    if (scalable && (pw != w || ph != h)) {
        lm.dimensions[0] = pw;
        lm.dimensions[1] = ph;
        dkImageLayoutInitialize(&layout, &lm);
    }

    DkObj& o = g_dk.objs[hd];
    o = DkObj{};
    o.kind = OBJ_COLOR;
    o.mem = mem;
    o.fmt = df;
    o.be_fmt = fmt;
    o.w = w; o.h = h; o.bpp = bpp;
    o.phys_w = pw; o.phys_h = ph;
    o.dyn_scalable = scalable;
    o.can_render = true;
    o.desc_idx = did;
    o.write_seq = 1;

    dkImageInitialize(&o.img, &layout, mem, 0);
    dkImageViewDefaults(&o.view, &o.img);
    dkImageDescriptorInitialize(&g_dk.img_descs[did], &o.view, false, false);
    dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_None, DkInvalidateFlags_Descriptors);

    if (seed && fmt == RSX_BE_FMT_R8G8B8A8 && seed_row_bytes) {
        uint32_t tight = pw * 4u;
        void* cpu = nullptr;
        DkGpuAddr gpu = 0;
        if (alloc_upload(tight * ph, 256u, &cpu, &gpu) != 0xFFFFFFFFu) {
            if (pw == w && ph == h) {
                for (uint32_t r = 0; r < h; r++) {
                    memcpy(static_cast<uint8_t*>(cpu) + r * tight,
                           static_cast<const uint8_t*>(seed) + r * seed_row_bytes, tight);
                }
            } else {
                for (uint32_t r = 0; r < ph; r++) {
                    const uint32_t sy = r * h / ph;
                    const uint32_t* srow = reinterpret_cast<const uint32_t*>(
                        static_cast<const uint8_t*>(seed) + sy * seed_row_bytes);
                    uint32_t* drow = static_cast<uint32_t*>(cpu) + r * pw;
                    for (uint32_t c = 0; c < pw; c++) drow[c] = srow[c * w / pw];
                }
            }
            DkCopyBuf cb{gpu, 0, 0};
            DkImageRect rect{0, 0, 0, pw, ph, 1};
            dkCmdBufCopyBufferToImage(g_dk.cmdbuf, &cb, &o.view, &rect, 0);
            dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_Primitives, DkInvalidateFlags_Image);
        }
    }
    g_dk.cmd_dirty = true;
    return hd;
}

void dk_be_color_target_release(void*, u32 surface)
{
    dk_be_texture_release(nullptr, surface);
}

void dk_be_color_target_write(void*, u32 surface, u32 x, u32 y, u32 w, u32 h, const void* rows, u32 row_bytes)
{
    std::lock_guard<std::mutex> lk(g_dk.mu);
    if (!surface || surface >= kMaxObjs || !rows || !w || !h) return;
    DkObj& o = g_dk.objs[surface];
    if (o.kind != OBJ_COLOR || o.be_fmt != RSX_BE_FMT_R8G8B8A8) return;
    if (x + w > o.w || y + h > o.h) return;
    ensure_cmd_recording();
    const uint32_t pw = o.phys_w ? o.phys_w : o.w;
    const uint32_t ph = o.phys_h ? o.phys_h : o.h;
    uint32_t dx = x, dy = y, dw = w, dh = h;
    scale_rect_to_phys(x, y, w, h, o.w, o.h, pw, ph, dx, dy, dw, dh);
    if (!dw || !dh) return;
    uint32_t tight = dw * 4u;
    void* cpu = nullptr;
    DkGpuAddr gpu = 0;
    if (alloc_upload(tight * dh, 256u, &cpu, &gpu) == 0xFFFFFFFFu) return;
    if (dw == w && dh == h) {
        for (uint32_t r = 0; r < h; r++) {
            memcpy(static_cast<uint8_t*>(cpu) + r * tight,
                   static_cast<const uint8_t*>(rows) + r * row_bytes, tight);
        }
    } else {
        for (uint32_t r = 0; r < dh; r++) {
            const uint32_t sy = r * h / dh;
            const uint32_t* srow = reinterpret_cast<const uint32_t*>(
                static_cast<const uint8_t*>(rows) + sy * row_bytes);
            uint32_t* drow = static_cast<uint32_t*>(cpu) + r * dw;
            for (uint32_t c = 0; c < dw; c++) drow[c] = srow[c * w / dw];
        }
    }
    if (g_dk.pending_rt_write) {
        dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_Fragments, DkInvalidateFlags_L2Cache | DkInvalidateFlags_Image);
    }
    DkCopyBuf cb{gpu, 0, 0};
    DkImageRect rect{dx, dy, 0, dw, dh, 1};
    dkCmdBufCopyBufferToImage(g_dk.cmdbuf, &cb, &o.view, &rect, 0);
    dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_Full, DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache);
    mark_all_clean();
    o.write_seq++;
    g_dk.cmd_dirty = true;
}

u32 dk_be_surface_view(void*, u32 surface, u32 remap, u32 rsx_format)
{
    if (!surface || surface >= kMaxObjs || g_dk.objs[surface].kind != OBJ_COLOR) return 0;
    DkObj& src = g_dk.objs[surface];
    for (uint32_t k = 0; k < src.child_view_count; k++) {
        const uint32_t i = src.child_views[k];
        if (i && i < kMaxObjs && g_dk.objs[i].kind == OBJ_VIEW &&
            g_dk.objs[i].remap == remap && g_dk.objs[i].rsx_fmt == rsx_format) {
            return i;
        }
    }
    if (src.child_views_overflow) {
        const uint32_t limit = std::min(g_dk.max_obj_idx + 1u, kMaxObjs);
        for (uint32_t i = 1; i < limit; i++) {
            if (g_dk.objs[i].kind == OBJ_VIEW && g_dk.objs[i].parent_surface == surface &&
                g_dk.objs[i].remap == remap && g_dk.objs[i].rsx_fmt == rsx_format) {
                return i;
            }
        }
    }
    uint32_t hd = alloc_obj();
    uint32_t did = alloc_img_desc();
    if (!hd || !did) {
        if (did) free_img_desc(did);
        return 0;
    }
    ensure_cmd_recording();
    DkObj& o = g_dk.objs[hd];
    o = DkObj{};
    o.kind = OBJ_VIEW;
    o.parent_surface = surface;
    o.remap = remap;
    o.rsx_fmt = rsx_format;
    o.phys_w = src.phys_w;
    o.phys_h = src.phys_h;
    o.dyn_scalable = src.dyn_scalable;
    o.desc_idx = did;
    o.view = src.view;
    apply_rsx_swizzle(o.view, remap, rsx_format);
    dkImageDescriptorInitialize(&g_dk.img_descs[did], &o.view, false, false);
    dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_None, DkInvalidateFlags_Descriptors);
    if (src.child_view_count < 16u) {
        src.child_views[src.child_view_count++] = hd;
    } else {
        src.child_views_overflow = true;
    }
    g_dk.cmd_dirty = true;
    return hd;
}

u32 dk_be_surface_subview(void*, u32 surface, u32 w, u32 h, u32 remap, u32 rsx_format)
{
    if (!surface || surface >= kMaxObjs || !w || !h) return 0;
    DkObj& src = g_dk.objs[surface];
    if (src.kind != OBJ_COLOR || w > src.w || h > src.h) return 0;
    if (w == src.w && h == src.h) return 0;

    uint32_t hd = 0;
    for (uint32_t k = 0; k < src.child_view_count; k++) {
        const uint32_t i = src.child_views[k];
        if (i && i < kMaxObjs) {
            const DkObj& c = g_dk.objs[i];
            if (c.kind == OBJ_SUBVIEW && c.w == w && c.h == h &&
                c.remap == remap && c.rsx_fmt == rsx_format) {
                hd = i;
                break;
            }
        }
    }
    if (!hd && src.child_views_overflow) {
        const uint32_t limit = std::min(g_dk.max_obj_idx + 1u, kMaxObjs);
        for (uint32_t i = 1; i < limit; i++) {
            const DkObj& c = g_dk.objs[i];
            if (c.kind == OBJ_SUBVIEW && c.parent_surface == surface &&
                c.w == w && c.h == h && c.remap == remap && c.rsx_fmt == rsx_format) {
                hd = i;
                break;
            }
        }
    }
    if (!hd) {
        ensure_cmd_recording();
        hd = alloc_obj();
        uint32_t did = alloc_img_desc();
        if (!hd || !did) {
            if (did) free_img_desc(did);
            return 0;
        }
        const uint32_t spw = src.phys_w ? src.phys_w : src.w;
        const uint32_t sph = src.phys_h ? src.phys_h : src.h;
        const uint32_t sw = src.dyn_scalable ? std::max(1u, w * spw / src.w) : w;
        const uint32_t sh = src.dyn_scalable ? std::max(1u, h * sph / src.h) : h;

        DkImageLayoutMaker lm;
        dkImageLayoutMakerDefaults(&lm, g_dk.device);
        lm.type = DkImageType_2D;
        lm.flags = DkImageFlags_Usage2DEngine | (src.dyn_scalable ? 0u : hw_compress_flag(src.fmt));
        lm.format = src.fmt;
        lm.dimensions[0] = w;
        lm.dimensions[1] = h;
        DkImageLayout max_layout;
        dkImageLayoutInitialize(&max_layout, &lm);

        uint32_t sz = align_up(static_cast<uint32_t>(dkImageLayoutGetSize(&max_layout)), DK_MEMBLOCK_ALIGNMENT);
        DkMemBlockMaker mm;
        dkMemBlockMakerDefaults(&mm, g_dk.device, sz);
        mm.flags = DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image | DkMemBlockFlags_ZeroFillInit;
        DkMemBlock mem = dkMemBlockCreate(&mm);
        if (!mem) {
            free_img_desc(did);
            return 0;
        }
        DkImageLayout layout = max_layout;
        if (src.dyn_scalable && (sw != w || sh != h)) {
            lm.dimensions[0] = sw;
            lm.dimensions[1] = sh;
            dkImageLayoutInitialize(&layout, &lm);
        }
        DkObj& dst = g_dk.objs[hd];
        dst = DkObj{};
        dst.kind = OBJ_SUBVIEW;
        dst.parent_surface = surface;
        dst.mem = mem;
        dst.fmt = src.fmt;
        dst.be_fmt = src.be_fmt;
        dst.w = w; dst.h = h; dst.bpp = src.bpp;
        dst.phys_w = sw; dst.phys_h = sh;
        dst.dyn_scalable = src.dyn_scalable;
        dst.remap = remap;
        dst.rsx_fmt = rsx_format;
        dst.desc_idx = did;
        dst.subview_copied_seq = 0;

        dkImageInitialize(&dst.img, &layout, mem, 0);
        dkImageViewDefaults(&dst.view, &dst.img);
        apply_rsx_swizzle(dst.view, remap, rsx_format);
        dkImageDescriptorInitialize(&g_dk.img_descs[did], &dst.view, false, false);
        dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_None, DkInvalidateFlags_Descriptors);
        if (src.child_view_count < 16u) {
            src.child_views[src.child_view_count++] = hd;
        } else {
            src.child_views_overflow = true;
        }
        g_dk.cmd_dirty = true;
    }

    DkObj& dst = g_dk.objs[hd];
    if (dst.subview_copied_seq != src.write_seq) {
        ensure_cmd_recording();
        if (src.dirty_write) {
            dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_Fragments, DkInvalidateFlags_L2Cache | DkInvalidateFlags_Image);
            mark_all_clean();
            src.dirty_write = false;
        }
        const uint32_t spw = src.phys_w ? src.phys_w : src.w;
        const uint32_t sph = src.phys_h ? src.phys_h : src.h;
        const uint32_t cw = std::min(spw, dst.phys_w ? dst.phys_w : w);
        const uint32_t ch = std::min(sph, dst.phys_h ? dst.phys_h : h);
        DkImageView dst_copy_view;
        dkImageViewDefaults(&dst_copy_view, &dst.img);
        DkImageRect rect{0, 0, 0, cw, ch, 1};
        dkCmdBufCopyImage(g_dk.cmdbuf, &src.view, &rect, &dst_copy_view, &rect, 0);
        dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_Full, DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache);
        dst.subview_copied_seq = src.write_seq;
        dst.dirty_write = false;
        g_dk.slot_diag[g_dk.cur_slot].subview_copies++;
        g_dk.perf_copies++;
        g_dk.cmd_dirty = true;
    }
    return hd;
}

u32 dk_be_depth_target_create(void*, u32 w, u32 h)
{
    std::lock_guard<std::mutex> lk(g_dk.mu);
    if (!w || !h) return 0;
    ensure_cmd_recording();
    uint32_t hd = alloc_obj();
    uint32_t did = alloc_img_desc();
    if (!hd || !did) {
        if (did) free_img_desc(did);
        return 0;
    }
    ensure_cmd_recording();

    const bool scalable = is_dyn_scalable_dim(w, h);
    DkImageLayoutMaker lm;
    dkImageLayoutMakerDefaults(&lm, g_dk.device);
    lm.type = DkImageType_2D;
    lm.flags = DkImageFlags_UsageRender | (scalable ? 0u : DkImageFlags_HwCompression);
    lm.format = DkImageFormat_Z24S8;
    lm.dimensions[0] = w;
    lm.dimensions[1] = h;
    DkImageLayout max_layout;
    dkImageLayoutInitialize(&max_layout, &lm);

    uint32_t sz = align_up(static_cast<uint32_t>(dkImageLayoutGetSize(&max_layout)), DK_MEMBLOCK_ALIGNMENT);
    DkMemBlockMaker mm;
    dkMemBlockMakerDefaults(&mm, g_dk.device, sz);
    mm.flags = DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image | DkMemBlockFlags_ZeroFillInit;
    DkMemBlock mem = dkMemBlockCreate(&mm);
    if (!mem) {
        free_img_desc(did);
        return 0;
    }

    uint32_t pw = w, ph = h;
    if (scalable) compute_dyn_phys(w, h, g_dk.dyn_tier, pw, ph);
    DkImageLayout layout = max_layout;
    if (scalable && (pw != w || ph != h)) {
        lm.dimensions[0] = pw;
        lm.dimensions[1] = ph;
        dkImageLayoutInitialize(&layout, &lm);
    }

    DkObj& o = g_dk.objs[hd];
    o = DkObj{};
    o.kind = OBJ_DEPTH;
    o.mem = mem;
    o.fmt = DkImageFormat_Z24S8;
    o.w = w; o.h = h;
    o.phys_w = pw; o.phys_h = ph;
    o.dyn_scalable = scalable;
    o.can_render = true;
    o.desc_idx = did;
    dkImageInitialize(&o.img, &layout, mem, 0);
    dkImageViewDefaults(&o.view, &o.img);
    DkImageView samp_view = o.view;
    samp_view.dsSource = DkDsSource_Depth;
    samp_view.swizzle[0] = DkImageSwizzle_Red;
    samp_view.swizzle[1] = DkImageSwizzle_Red;
    samp_view.swizzle[2] = DkImageSwizzle_Red;
    samp_view.swizzle[3] = DkImageSwizzle_Red;
    dkImageDescriptorInitialize(&g_dk.img_descs[did], &samp_view, false, false);
    dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_None, DkInvalidateFlags_Descriptors);
    g_dk.cmd_dirty = true;
    return hd;
}

void dk_be_depth_target_release(void*, u32 depth)
{
    dk_be_texture_release(nullptr, depth);
}

u32 dk_be_depth_snapshot(void*, u32 depth, u32 w, u32 h)
{
    (void)w; (void)h;
    if (!g_dk.inited || !g_dk.blit_ready || !g_dk.depth_copy_ready ||
        !depth || depth >= kMaxObjs)
        return 0;
    DkObj& src = g_dk.objs[depth];
    if (src.kind != OBJ_DEPTH || !src.desc_idx) return 0;
    ensure_cmd_recording();

    const uint32_t sw = src.phys_w ? src.phys_w : src.w;
    const uint32_t sh = src.phys_h ? src.phys_h : src.h;
    uint32_t hd = src.snapshot_hd;
    if (!hd || hd >= kMaxObjs || g_dk.objs[hd].kind != OBJ_TEX ||
        !g_dk.objs[hd].snapshot || !g_dk.objs[hd].can_render ||
        g_dk.objs[hd].parent_surface != depth ||
        g_dk.objs[hd].fmt != DkImageFormat_Z24S8 ||
        g_dk.objs[hd].w != sw || g_dk.objs[hd].h != sh) {
        if (hd && hd < kMaxObjs && g_dk.objs[hd].kind != OBJ_NONE &&
            g_dk.objs[hd].snapshot && g_dk.objs[hd].parent_surface == depth) {
            release_obj_locked(hd);
        }
        src.snapshot_hd = 0;
        hd = alloc_obj();
        uint32_t did = alloc_img_desc();
        if (!hd || !did) {
            if (did) free_img_desc(did);
            return 0;
        }

        DkImageLayoutMaker lm;
        dkImageLayoutMakerDefaults(&lm, g_dk.device);
        lm.type = DkImageType_2D;
        lm.flags = DkImageFlags_UsageRender | (src.dyn_scalable ? 0u : DkImageFlags_HwCompression);
        lm.format = DkImageFormat_Z24S8;
        lm.dimensions[0] = sw;
        lm.dimensions[1] = sh;
        DkImageLayout layout;
        dkImageLayoutInitialize(&layout, &lm);

        uint32_t sz = align_up(static_cast<uint32_t>(dkImageLayoutGetSize(&layout)), DK_MEMBLOCK_ALIGNMENT);
        DkMemBlockMaker mm;
        dkMemBlockMakerDefaults(&mm, g_dk.device, sz);
        mm.flags = DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image | DkMemBlockFlags_ZeroFillInit;
        DkMemBlock mem = dkMemBlockCreate(&mm);
        if (!mem) {
            free_img_desc(did);
            return 0;
        }

        DkObj& dst = g_dk.objs[hd];
        dst = DkObj{};
        dst.kind = OBJ_TEX;
        dst.snapshot = true;
        dst.can_render = true;
        dst.parent_surface = depth;
        dst.mem = mem;
        dst.fmt = DkImageFormat_Z24S8;
        dst.w = sw; dst.h = sh;
        dst.phys_w = sw; dst.phys_h = sh;
        dst.desc_idx = did;

        dkImageInitialize(&dst.img, &layout, mem, 0);
        dkImageViewDefaults(&dst.view, &dst.img);
        dst.view.dsSource = DkDsSource_Depth;
        dst.view.swizzle[0] = DkImageSwizzle_Red;
        dst.view.swizzle[1] = DkImageSwizzle_Red;
        dst.view.swizzle[2] = DkImageSwizzle_Red;
        dst.view.swizzle[3] = DkImageSwizzle_Red;
        dkImageDescriptorInitialize(&g_dk.img_descs[did], &dst.view, false, false);
        dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_None, DkInvalidateFlags_Descriptors);
        src.snapshot_hd = hd;
    }

    DkObj& dst = g_dk.objs[hd];
    if (src.dirty_write) {
        dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_Fragments, DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache);
        mark_all_clean();
        src.dirty_write = false;
    }
    if (g_dk.dyn_need_desc_inv) {
        dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_None,
                        DkInvalidateFlags_Descriptors | DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache);
        g_dk.dyn_need_desc_inv = false;
    }

    /* Z24S8 does not support DkImageFlags_Usage2DEngine in deko3d; copy via a 3D depth-write pass. */
    DkImageView rt_view;
    dkImageViewDefaults(&rt_view, &dst.img);
    g_dk.dbg_rt_site = "depth_snap"; g_dk.dbg_rt_hd = 0; g_dk.dbg_z_hd = hd;
    dkCmdBufBindRenderTargets(g_dk.cmdbuf, nullptr, 0, &rt_view);
    DkViewport vp{0.0f, 0.0f, float(sw), float(sh), 0.0f, 1.0f};
    DkScissor sc{0u, 0u, sw, sh};
    dkCmdBufSetViewports(g_dk.cmdbuf, 0, &vp, 1);
    dkCmdBufSetScissors(g_dk.cmdbuf, 0, &sc, 1);

    DkShader const* sh_pair[2] = { &g_dk.blit_vs, &g_dk.depth_copy_fs };
    dkCmdBufBindShaders(g_dk.cmdbuf, DkStageFlag_Vertex | DkStageFlag_Fragment, sh_pair, 2);

    DkRasterizerState ras; dkRasterizerStateDefaults(&ras); ras.cullMode = DkFace_None;
    DkColorState cs; dkColorStateDefaults(&cs);
    DkColorWriteState cws; dkColorWriteStateDefaults(&cws);
    DkDepthStencilState ds; dkDepthStencilStateDefaults(&ds);
    ds.depthTestEnable = true;
    ds.depthWriteEnable = true;
    ds.depthCompareOp = DkCompareOp_Always;
    dkCmdBufBindRasterizerState(g_dk.cmdbuf, &ras);
    dkCmdBufBindColorState(g_dk.cmdbuf, &cs);
    dkCmdBufBindColorWriteState(g_dk.cmdbuf, &cws);
    dkCmdBufBindDepthStencilState(g_dk.cmdbuf, &ds);
    dkCmdBufBindVtxAttribState(g_dk.cmdbuf, nullptr, 0);
    dkCmdBufBindVtxBufferState(g_dk.cmdbuf, nullptr, 0);
    DkResHandle th = dkMakeTextureHandle(src.desc_idx, g_dk.fps_smp_idx ? g_dk.fps_smp_idx : g_dk.dummy_smp_idx);
    dkCmdBufBindTexture(g_dk.cmdbuf, DkStage_Fragment, 0, th);
    dkCmdBufDraw(g_dk.cmdbuf, DkPrimitive_TriangleStrip, 4, 1, 0, 0);
    dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_Fragments,
                    DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache | DkInvalidateFlags_Zcull);
    mark_all_clean();
    invalidate_draw_state_cache();
    g_dk.slot_diag[g_dk.cur_slot].depth_snaps++;
    g_dk.perf_snaps++;
    g_dk.cmd_dirty = true;
    return hd;
}

u32 dk_be_depth_as_color(void*, u32 depth, u32 w, u32 h, u32 rsx_fmt)
{
    (void)rsx_fmt;
    std::lock_guard<std::mutex> lk(g_dk.mu);
    if (!g_dk.inited || !g_dk.blit_ready || !g_dk.depth_color_ready ||
        !depth || depth >= kMaxObjs || !w || !h)
        return 0;
    DkObj& src = g_dk.objs[depth];
    if (src.kind != OBJ_DEPTH) return 0;

    ensure_cmd_recording();
    const uint32_t snap_hd = dk_be_depth_snapshot(nullptr, depth, w, h);
    if (!snap_hd || snap_hd >= kMaxObjs || !g_dk.objs[snap_hd].desc_idx) return 0;
    const DkObj& snap_obj = g_dk.objs[snap_hd];
    const uint32_t spw = snap_obj.w;
    const uint32_t sph = snap_obj.h;
    const uint32_t cw = (src.dyn_scalable && src.w) ? std::max(1u, w * spw / src.w) : w;
    const uint32_t ch = (src.dyn_scalable && src.h) ? std::max(1u, h * sph / src.h) : h;

    uint32_t hd = src.depth_color_hd;
    if (!hd || hd >= kMaxObjs || g_dk.objs[hd].kind != OBJ_COLOR ||
        !g_dk.objs[hd].snapshot || !g_dk.objs[hd].can_render ||
        g_dk.objs[hd].parent_surface != depth ||
        g_dk.objs[hd].w != w || g_dk.objs[hd].h != h ||
        g_dk.objs[hd].phys_w != cw || g_dk.objs[hd].phys_h != ch) {
        if (hd && hd < kMaxObjs && g_dk.objs[hd].kind != OBJ_NONE &&
            g_dk.objs[hd].snapshot && g_dk.objs[hd].parent_surface == depth) {
            release_obj_locked(hd);
        }
        src.depth_color_hd = 0;
        hd = alloc_obj();
        uint32_t did = alloc_img_desc();
        if (!hd || !did) {
            if (did) free_img_desc(did);
            return 0;
        }

        DkImageLayoutMaker lm;
        dkImageLayoutMakerDefaults(&lm, g_dk.device);
        lm.type = DkImageType_2D;
        lm.flags = DkImageFlags_UsageRender | DkImageFlags_Usage2DEngine | (src.dyn_scalable ? 0u : hw_compress_flag(DkImageFormat_RGBA8_Unorm));
        lm.format = DkImageFormat_RGBA8_Unorm;
        lm.dimensions[0] = cw;
        lm.dimensions[1] = ch;
        DkImageLayout layout;
        dkImageLayoutInitialize(&layout, &lm);

        const uint32_t sz = align_up(static_cast<uint32_t>(dkImageLayoutGetSize(&layout)), DK_MEMBLOCK_ALIGNMENT);
        DkMemBlockMaker mm;
        dkMemBlockMakerDefaults(&mm, g_dk.device, sz);
        mm.flags = DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image | DkMemBlockFlags_ZeroFillInit;
        DkMemBlock mem = dkMemBlockCreate(&mm);
        if (!mem) {
            free_img_desc(did);
            return 0;
        }

        DkObj& dst = g_dk.objs[hd];
        dst = DkObj{};
        dst.kind = OBJ_COLOR;
        dst.snapshot = true;
        dst.parent_surface = depth;
        dst.mem = mem;
        dst.fmt = DkImageFormat_RGBA8_Unorm;
        dst.be_fmt = RSX_BE_FMT_R8G8B8A8;
        dst.w = w; dst.h = h; dst.bpp = 4u;
        dst.phys_w = cw; dst.phys_h = ch;
        dst.dyn_scalable = src.dyn_scalable;
        dst.can_render = true;
        dst.desc_idx = did;
        dst.write_seq = 1u;

        dkImageInitialize(&dst.img, &layout, mem, 0);
        dkImageViewDefaults(&dst.view, &dst.img);
        dkImageDescriptorInitialize(&g_dk.img_descs[did], &dst.view, false, false);
        dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_None, DkInvalidateFlags_Descriptors);
        src.depth_color_hd = hd;
    }

    DkObj& dst = g_dk.objs[hd];
    const DkImageView* sv = &dst.view;
    g_dk.dbg_rt_site = "depth_as_color"; g_dk.dbg_rt_hd = hd; g_dk.dbg_z_hd = 0;
    dkCmdBufBindRenderTargets(g_dk.cmdbuf, &sv, 1, nullptr);
    DkViewport dvp{0.0f, 0.0f, float(cw), float(ch), 0.0f, 1.0f};
    DkScissor dsc{0u, 0u, cw, ch};
    dkCmdBufSetViewports(g_dk.cmdbuf, 0, &dvp, 1);
    dkCmdBufSetScissors(g_dk.cmdbuf, 0, &dsc, 1);

    DkShader const* sh[2] = { &g_dk.blit_vs, &g_dk.depth_color_fs };
    dkCmdBufBindShaders(g_dk.cmdbuf, DkStageFlag_Vertex | DkStageFlag_Fragment, sh, 2);

    DkRasterizerState ras; dkRasterizerStateDefaults(&ras); ras.cullMode = DkFace_None;
    DkColorState cs; dkColorStateDefaults(&cs);
    DkColorWriteState cws; dkColorWriteStateDefaults(&cws);
    DkDepthStencilState ds; dkDepthStencilStateDefaults(&ds);
    ds.depthTestEnable = false; ds.depthWriteEnable = false;
    dkCmdBufBindRasterizerState(g_dk.cmdbuf, &ras);
    dkCmdBufBindColorState(g_dk.cmdbuf, &cs);
    dkCmdBufBindColorWriteState(g_dk.cmdbuf, &cws);
    dkCmdBufBindDepthStencilState(g_dk.cmdbuf, &ds);
    dkCmdBufBindVtxAttribState(g_dk.cmdbuf, nullptr, 0);
    dkCmdBufBindVtxBufferState(g_dk.cmdbuf, nullptr, 0);
    DkResHandle th = dkMakeTextureHandle(snap_obj.desc_idx, g_dk.fps_smp_idx ? g_dk.fps_smp_idx : g_dk.dummy_smp_idx);
    dkCmdBufBindTexture(g_dk.cmdbuf, DkStage_Fragment, 0, th);
    dkCmdBufDraw(g_dk.cmdbuf, DkPrimitive_TriangleStrip, 4, 1, 0, 0);
    dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_Fragments, DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache);
    mark_all_clean();
    dst.write_seq++;
    invalidate_draw_state_cache();
    g_dk.slot_diag[g_dk.cur_slot].depth_as_col++;
    g_dk.cmd_dirty = true;
    return hd;
}

u32 dk_be_pipeline_create(void*, const char* vs_hlsl, const char* ps_hlsl,
                          const rsx_be_render_state* rs, const rsx_vertex_layout_plan* layout,
                          u32 vertex_stride, rsx_be_format rt_fmt, u32 rt_count)
{
    std::lock_guard<std::mutex> lk(g_dk.mu);
    if (!vs_hlsl || !ps_hlsl || !rs || !layout || !vertex_stride) return 0;

    uint32_t slot = kMaxPipes;
    for (uint32_t i = 0; i < kMaxPipes; i++) {
        if (!g_dk.pipes[i].used) { slot = i; break; }
    }
    if (slot == kMaxPipes) return 0;

    static unsigned s_fail_logs = 0;
    std::vector<uint8_t> vs_dksh, ps_dksh;
    std::string log;
    if (!rsx_dksh_compile_hlsl(RSX_DKSH_STAGE_VERTEX, vs_hlsl, vs_dksh, log)) {
        if (s_fail_logs++ < 16) fprintf(stderr, "[deko3d] VS compile failed: %.300s\n", log.c_str());
        return 0;
    }
    if (!rsx_dksh_compile_hlsl(RSX_DKSH_STAGE_FRAGMENT, ps_hlsl, ps_dksh, log)) {
        if (s_fail_logs++ < 16) fprintf(stderr, "[deko3d] PS compile failed: %.300s\n", log.c_str());
        return 0;
    }

    DkPipe& P = g_dk.pipes[slot];
    P = DkPipe{};
    if (!load_dksh_shader(P.vs, vs_dksh) || !load_dksh_shader(P.fs, ps_dksh)) {
        if (s_fail_logs++ < 16)
            fprintf(stderr, "[deko3d] DKSH load failed (code memory %u/%u used)\n",
                    g_dk.code_used, kCodeMemSize);
        P = DkPipe{};
        return 0;
    }
    {
        static unsigned s_pipes = 0;
        if (++s_pipes <= 32)
            fprintf(stderr, "[deko3d] pipeline %u created: %u vertex slots, stride %u, %u RT, "
                            "blend=%u(%x/%x) atest=%u(%x) depth=%u/%u cull=%u cmask=0x%X\n",
                    slot + 1u, layout->count, vertex_stride, rt_count,
                    rs->blend_enable, rs->sf_rgb, rs->df_rgb,
                    rs->alpha_test_enable, rs->alpha_func,
                    rs->depth_test, rs->depth_write, rs->cull_enable, rs->color_mask);
    }
    P.used = true;
    P.rs = *rs;
    P.nslots = layout->count;
    P.stride = vertex_stride;
    P.rt_fmt = rt_fmt;
    P.rt_count = std::min(rt_count, uint32_t(RSX_BE_MAX_COLOR_TARGETS));

    dkRasterizerStateDefaults(&P.ras_no_bias);
    P.ras_no_bias.depthClampEnable = rs->depth_clamp ? 1 : 0;
    P.ras_no_bias.cullMode = !rs->cull_enable ? DkFace_None
                           : (rs->cull_face == 0x0404u || rs->cull_face == 0x0408u) ? DkFace_Front : DkFace_Back;
    P.ras_no_bias.frontFace = (rs->front_face == 0x0901u) ? DkFrontFace_CCW : DkFrontFace_CW;
    P.ras_no_bias.depthBiasEnableMask = 0;
    P.ras_bias = P.ras_no_bias;
    P.ras_bias.depthBiasEnableMask = DkPolygonFlag_All;

    dkColorStateDefaults(&P.cs);
    for (uint32_t i = 0; i < P.rt_count; i++) {
        bool be = (i == 0) ? (rs->blend_enable != 0) : (((rs->blend_mrt >> i) & 1u) != 0);
        dkColorStateSetBlendEnable(&P.cs, i, be);
    }
    dkColorWriteStateDefaults(&P.cws);
    if (P.rt_count > 0) {
        uint32_t m0 = 0;
        if ((rs->color_mask >> 16) & 0xFFu) m0 |= DkColorMask_R;
        if ((rs->color_mask >>  8) & 0xFFu) m0 |= DkColorMask_G;
        if ((rs->color_mask >>  0) & 0xFFu) m0 |= DkColorMask_B;
        if ((rs->color_mask >> 24) & 0xFFu) m0 |= DkColorMask_A;
        dkColorWriteStateSetMask(&P.cws, 0, m0);
        for (uint32_t i = 1; i < P.rt_count; i++) {
            uint32_t nib = (rs->color_mask_mrt >> (i * 4u)) & 0xFu;
            uint32_t mi = 0;
            if (nib & 2u) mi |= DkColorMask_R;
            if (nib & 4u) mi |= DkColorMask_G;
            if (nib & 8u) mi |= DkColorMask_B;
            if (nib & 1u) mi |= DkColorMask_A;
            dkColorWriteStateSetMask(&P.cws, i, mi);
        }
    }
    dkBlendStateDefaults(&P.bs);
    dkBlendStateSetOps(&P.bs, map_blend_op(rs->eq_rgb), map_blend_op(rs->eq_a));
    dkBlendStateSetFactors(&P.bs, map_blend_factor(rs->sf_rgb), map_blend_factor(rs->df_rgb),
                           map_blend_factor(rs->sf_a), map_blend_factor(rs->df_a));
    dkDepthStencilStateDefaults(&P.ds);
    P.ds.depthTestEnable = rs->depth_test ? 1 : 0;
    P.ds.depthWriteEnable = (rs->depth_test && rs->depth_write) ? 1 : 0;
    P.ds.depthCompareOp = map_compare(rs->depth_func);
    P.ds.stencilTestEnable = rs->stencil_enable ? 1 : 0;
    P.ds.stencilFrontCompareOp = map_compare(rs->s_func);
    P.ds.stencilFrontFailOp = map_stencil_op(rs->s_fail);
    P.ds.stencilFrontDepthFailOp = map_stencil_op(rs->s_zfail);
    P.ds.stencilFrontPassOp = map_stencil_op(rs->s_zpass);
    if (rs->stencil_two_sided) {
        P.ds.stencilBackCompareOp = map_compare(rs->bs_func);
        P.ds.stencilBackFailOp = map_stencil_op(rs->bs_fail);
        P.ds.stencilBackDepthFailOp = map_stencil_op(rs->bs_zfail);
        P.ds.stencilBackPassOp = map_stencil_op(rs->bs_zpass);
    } else {
        P.ds.stencilBackCompareOp = P.ds.stencilFrontCompareOp;
        P.ds.stencilBackFailOp = P.ds.stencilFrontFailOp;
        P.ds.stencilBackDepthFailOp = P.ds.stencilFrontDepthFailOp;
        P.ds.stencilBackPassOp = P.ds.stencilFrontPassOp;
    }
    P.va_count = std::min(P.nslots, 16u);
    for (uint32_t s = 0; s < P.va_count; s++) {
        P.va[s].bufferId = 0;
        P.va[s].offset = static_cast<uint16_t>(s * 16u);
        P.va[s].size = DkVtxAttribSize_4x32;
        P.va[s].type = DkVtxAttribType_Float;
    }
    return slot + 1u;
}

void dk_be_pipeline_release(void*, u32 pipeline)
{
    std::lock_guard<std::mutex> lk(g_dk.mu);
    if (!pipeline || pipeline > kMaxPipes) return;
    g_dk.pipes[pipeline - 1u] = DkPipe{};
    if (g_dk.pipeline == pipeline) g_dk.pipeline = 0;
}

void dk_be_bind_targets(void*, const u32* surfaces, u32 count, u32 depth)
{
    if (count > RSX_BE_MAX_COLOR_TARGETS) count = RSX_BE_MAX_COLOR_TARGETS;
    bool diff = (g_dk.nrt != count || g_dk.depth_hd != depth);
    for (uint32_t i = 0; i < RSX_BE_MAX_COLOR_TARGETS; i++) {
        const u32 v = (i < count && surfaces) ? surfaces[i] : 0;
        if (g_dk.rt[i] != v) { g_dk.rt[i] = v; diff = true; }
    }
    g_dk.nrt = count;
    g_dk.depth_hd = depth;
    if (diff) {
        g_dk.dirty_bits |= DK_DIRTY_RT;
    }
}

void dk_be_bind_pipeline(void*, u32 pipeline)
{
    if (g_dk.pipeline != pipeline) {
        g_dk.pipeline = pipeline;
        g_dk.dirty_bits |= DK_DIRTY_PIPE;
    }
}

void dk_be_bind_vs_constants(void*, const void* data, u32 bytes)
{
    if (!data || !bytes) {
        g_dk.vs_const_ptr = nullptr;
        if (g_dk.vs_const_bytes != 0) {
            g_dk.vs_const_bytes = 0;
            g_dk.vs_const_dirty = true;
        }
        return;
    }
    uint32_t n = std::min(bytes, uint32_t(sizeof(g_dk.vs_const)));
    g_dk.vs_const_ptr = data;
    g_dk.vs_const_bytes = n;
    g_dk.vs_const_dirty = true;
}

void dk_be_bind_ps_constants(void*, const void* data, u32 bytes)
{
    if (!data || !bytes) {
        g_dk.ps_const_ptr = nullptr;
        if (g_dk.ps_const_bytes != 0) {
            g_dk.ps_const_bytes = 0;
            g_dk.ps_const_dirty = true;
        }
        return;
    }
    uint32_t n = std::min(bytes, uint32_t(sizeof(g_dk.ps_const)));
    memcpy(g_dk.ps_const, data, n);
    g_dk.ps_const_ptr = nullptr;
    g_dk.ps_const_bytes = n;
    g_dk.ps_const_dirty = true;
}

void dk_be_bind_textures(void*, const u32* textures, const rsx_be_sampler_desc* samplers, u32 mask)
{
    const uint32_t toggled = g_dk.tex_mask ^ mask;
    uint32_t dmask = toggled;
    uint32_t active = mask | g_dk.tex_mask;
    while (active) {
        const uint32_t u = static_cast<uint32_t>(__builtin_ctz(active));
        active &= active - 1u;
        const bool on = ((mask >> u) & 1u) != 0;
        const uint32_t nt = (on && textures) ? textures[u] : 0u;
        if (g_dk.tex[u] != nt) {
            g_dk.tex[u] = nt;
            dmask |= (1u << u);
        }
        if (on && samplers) {
            if (memcmp(&g_dk.samp[u], &samplers[u], sizeof(rsx_be_sampler_desc)) != 0) {
                g_dk.samp[u] = samplers[u];
                g_dk.cached_smp_idx[u] = 0;
                dmask |= (1u << u);
            }
        }
    }
    g_dk.tex_mask = mask;
    if (dmask) {
        g_dk.tex_dirty = true;
        g_dk.tex_dirty_mask |= dmask;
        g_dk.dirty_bits |= DK_DIRTY_TEX;
        bool alias = false;
        for (uint32_t tm = mask; tm; ) {
            const uint32_t u = static_cast<uint32_t>(__builtin_ctz(tm));
            tm &= tm - 1u;
            const uint32_t hd = g_dk.tex[u];
            if (hd && hd < kMaxObjs) {
                const uint8_t k = g_dk.objs[hd].kind;
                if (k != OBJ_TEX && k != OBJ_SUBVIEW) {
                    alias = true;
                    break;
                }
            }
        }
        g_dk.tex_has_rt_alias = alias;
    }
}

void dk_be_bind_vertex_textures(void*, const u32* textures, const rsx_be_sampler_desc* samplers, u32 mask)
{
    if (!mask && !g_dk.vtex_mask) return;
    uint32_t active = mask | g_dk.vtex_mask;
    while (active) {
        const uint32_t u = static_cast<uint32_t>(__builtin_ctz(active));
        active &= active - 1u;
        if (u >= RSX_BE_MAX_VERTEX_TEXTURES) continue;
        const bool on = ((mask >> u) & 1u) != 0;
        const uint32_t nt = (on && textures) ? textures[u] : 0u;
        if (g_dk.vtex[u] != nt) {
            g_dk.vtex[u] = nt;
            g_dk.vtex_dirty = true;
        }
        if (on && samplers &&
            memcmp(&g_dk.vsamp[u], &samplers[u], sizeof(rsx_be_sampler_desc)) != 0) {
            g_dk.vsamp[u] = samplers[u];
            g_dk.vtex_dirty = true;
        }
    }
    if (g_dk.vtex_mask != mask) {
        g_dk.vtex_mask = mask;
        g_dk.vtex_dirty = true;
    }
}

void dk_be_set_viewport(void*, float x, float y, float w, float h)
{
    if (!g_dk.have_vp || g_dk.vp[0] != x || g_dk.vp[1] != y || g_dk.vp[2] != w || g_dk.vp[3] != h) {
        g_dk.vp[0] = x; g_dk.vp[1] = y; g_dk.vp[2] = w; g_dk.vp[3] = h;
        g_dk.have_vp = true;
        g_dk.dirty_bits |= DK_DIRTY_VP;
    }
}

void dk_be_set_scissor(void*, u32 x, u32 y, u32 w, u32 h)
{
    if (!g_dk.have_sc || g_dk.sc[0] != x || g_dk.sc[1] != y || g_dk.sc[2] != w || g_dk.sc[3] != h) {
        g_dk.sc[0] = x; g_dk.sc[1] = y; g_dk.sc[2] = w; g_dk.sc[3] = h;
        g_dk.have_sc = true;
        g_dk.dirty_bits |= DK_DIRTY_SC;
    }
}

void dk_be_set_stencil_ref(void*, u32 ref)
{
    if (g_dk.stencil_ref != ref) {
        g_dk.stencil_ref = ref;
        g_dk.dirty_bits |= DK_DIRTY_STENCIL;
    }
}

void dk_be_set_depth_bounds(void*, float mn, float mx)
{
    if (g_dk.depth_bounds[0] != mn || g_dk.depth_bounds[1] != mx) {
        g_dk.depth_bounds[0] = mn;
        g_dk.depth_bounds[1] = mx;
        g_dk.dirty_bits |= DK_DIRTY_DBZ;
    }
}

void dk_be_set_blend_color(void*, const float rgba[4])
{
    if (rgba && memcmp(g_dk.blend_color, rgba, sizeof(g_dk.blend_color)) != 0) {
        memcpy(g_dk.blend_color, rgba, sizeof(g_dk.blend_color));
        g_dk.dirty_bits |= DK_DIRTY_BCOL;
    }
}

void dk_be_set_depth_bias(void*, float slope, float units, u32 depth_bits)
{
    const float u = (depth_bits == 16u) ? units * 256.0f : units;
    if (g_dk.depth_bias_slope != slope || g_dk.depth_bias_units != u) {
        g_dk.depth_bias_slope = slope;
        g_dk.depth_bias_units = u;
        g_dk.dirty_bits |= DK_DIRTY_BIAS;
    }
}

void dk_emit_draw_locked(rsx_topology topology, u32 stride,
                         DkGpuAddr vgpu, uint32_t vbytes, u32 vertex_count,
                         DkGpuAddr igpu, u32 index_count,
                         bool use_compact = false,
                         const DkVtxAttribState* compact_va = nullptr,
                         uint32_t compact_va_count = 0,
                         DkGpuAddr cgpu = 0, uint32_t cbytes = 0)
{
    const DkPipe& P = g_dk.pipes[g_dk.pipeline - 1u];

    uint32_t cur_rt[RSX_BE_MAX_COLOR_TARGETS]{};
    const DkImageView* rts[RSX_BE_MAX_COLOR_TARGETS]{};
    uint32_t valid_nrt = 0;
    for (uint32_t i = 0; i < g_dk.nrt; i++) {
        uint32_t hd = g_dk.rt[i];
        if (hd && hd < kMaxObjs && g_dk.objs[hd].kind == OBJ_COLOR) {
            if (!g_dk.objs[hd].can_render) {
                fprintf(stderr, "[DK-ERR] emit_draw RT[%u]=%u not renderable (snap=%u %ux%u)\n",
                        i, hd, unsigned(g_dk.objs[hd].snapshot), g_dk.objs[hd].w, g_dk.objs[hd].h);
                fflush(stderr);
                continue;
            }
            cur_rt[valid_nrt] = hd;
            rts[valid_nrt++] = &g_dk.objs[hd].view;
        }
    }

    uint32_t cur_depth_hd = 0;
    bool using_scratch = false;
    const DkImageView* dview = nullptr;
    if (g_dk.depth_hd && g_dk.depth_hd < kMaxObjs && g_dk.objs[g_dk.depth_hd].kind == OBJ_DEPTH &&
        g_dk.objs[g_dk.depth_hd].can_render) {
        cur_depth_hd = g_dk.depth_hd;
        dview = &g_dk.objs[g_dk.depth_hd].view;
    } else if (valid_nrt > 0) {
        const DkObj& rt0 = g_dk.objs[cur_rt[0]];
        if (ensure_scratch_depth(rt0.phys_w ? rt0.phys_w : rt0.w, rt0.phys_h ? rt0.phys_h : rt0.h)) {
            dview = &g_dk.scratch_depth_view;
            using_scratch = true;
        }
    }
    if (!valid_nrt && !cur_depth_hd) return;
    if (g_dk.dyn_need_desc_inv) {
        dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_None,
                        DkInvalidateFlags_Descriptors | DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache);
        g_dk.dyn_need_desc_inv = false;
    }
    const DkObj& base_obj = valid_nrt ? g_dk.objs[cur_rt[0]] : g_dk.objs[cur_depth_hd];
    const uint32_t base_w = base_obj.w;
    const uint32_t base_h = base_obj.h;
    const uint32_t base_pw = base_obj.phys_w ? base_obj.phys_w : base_w;
    const uint32_t base_ph = base_obj.phys_h ? base_obj.phys_h : base_h;

    /* Upload VS & PS constants (reuse previous UBO if unchanged in this cmdbuf) */
    DkGpuAddr vs_ubo_gpu = 0, ps_ubo_gpu = 0;
    uint32_t vs_ubo_sz = 0, ps_ubo_sz = 0;
    if (g_dk.vs_const_bytes) {
        vs_ubo_sz = align_up(g_dk.vs_const_bytes, DK_UNIFORM_BUF_ALIGNMENT);
        if (!g_dk.vs_const_dirty && g_dk.last_vs_ubo_gpu && g_dk.last_vs_ubo_sz == vs_ubo_sz) {
            vs_ubo_gpu = g_dk.last_vs_ubo_gpu;
            g_dk.perf_ubo_skips++;
        } else {
            void* c = nullptr;
            if (alloc_upload(vs_ubo_sz, DK_UNIFORM_BUF_ALIGNMENT, &c, &vs_ubo_gpu) == 0xFFFFFFFFu) return;
            const uint8_t* vsrc = static_cast<const uint8_t*>(
                g_dk.vs_const_ptr ? g_dk.vs_const_ptr : g_dk.vs_const);
#if defined(__aarch64__) && defined(__ARM_NEON)
            uint8_t* vdst = static_cast<uint8_t*>(c);
            uint32_t bi = 0;
            for (; bi + 64u <= g_dk.vs_const_bytes; bi += 64u) {
                const uint8x16_t a0 = vld1q_u8(vsrc + bi);
                const uint8x16_t a1 = vld1q_u8(vsrc + bi + 16u);
                const uint8x16_t a2 = vld1q_u8(vsrc + bi + 32u);
                const uint8x16_t a3 = vld1q_u8(vsrc + bi + 48u);
                vst1q_u8(vdst + bi, a0);
                vst1q_u8(vdst + bi + 16u, a1);
                vst1q_u8(vdst + bi + 32u, a2);
                vst1q_u8(vdst + bi + 48u, a3);
            }
            if (bi < g_dk.vs_const_bytes) memcpy(vdst + bi, vsrc + bi, g_dk.vs_const_bytes - bi);
#else
            memcpy(c, vsrc, g_dk.vs_const_bytes);
#endif
            g_dk.last_vs_ubo_gpu = vs_ubo_gpu;
            g_dk.last_vs_ubo_sz = vs_ubo_sz;
            g_dk.vs_const_dirty = false;
            g_dk.perf_ubytes += vs_ubo_sz;
        }
    }
    if (g_dk.ps_const_bytes) {
        ps_ubo_sz = align_up(g_dk.ps_const_bytes, DK_UNIFORM_BUF_ALIGNMENT);
        if (!g_dk.ps_const_dirty && g_dk.last_ps_ubo_gpu && g_dk.last_ps_ubo_sz == ps_ubo_sz) {
            ps_ubo_gpu = g_dk.last_ps_ubo_gpu;
            g_dk.perf_ubo_skips++;
        } else {
            void* c = nullptr;
            if (alloc_upload(ps_ubo_sz, DK_UNIFORM_BUF_ALIGNMENT, &c, &ps_ubo_gpu) == 0xFFFFFFFFu) return;
            const uint8_t* psrc = static_cast<const uint8_t*>(
                g_dk.ps_const_ptr ? g_dk.ps_const_ptr : g_dk.ps_const);
#if defined(__aarch64__) && defined(__ARM_NEON)
            uint8_t* pdst = static_cast<uint8_t*>(c);
            uint32_t pbi = 0;
            for (; pbi + 64u <= g_dk.ps_const_bytes; pbi += 64u) {
                const uint8x16_t a0 = vld1q_u8(psrc + pbi);
                const uint8x16_t a1 = vld1q_u8(psrc + pbi + 16u);
                const uint8x16_t a2 = vld1q_u8(psrc + pbi + 32u);
                const uint8x16_t a3 = vld1q_u8(psrc + pbi + 48u);
                vst1q_u8(pdst + pbi, a0);
                vst1q_u8(pdst + pbi + 16u, a1);
                vst1q_u8(pdst + pbi + 32u, a2);
                vst1q_u8(pdst + pbi + 48u, a3);
            }
            if (pbi < g_dk.ps_const_bytes) memcpy(pdst + pbi, psrc + pbi, g_dk.ps_const_bytes - pbi);
#else
            memcpy(c, psrc, g_dk.ps_const_bytes);
#endif
            g_dk.last_ps_ubo_gpu = ps_ubo_gpu;
            g_dk.last_ps_ubo_sz = ps_ubo_sz;
            g_dk.ps_const_dirty = false;
            g_dk.perf_ubytes += ps_ubo_sz;
        }
    }

    bool need_tex_barrier = false;
    uint32_t tex_bar_hd = 0;
    if (g_dk.tex_has_rt_alias) {
        for (uint32_t tm = g_dk.tex_mask; tm; ) {
            const uint32_t u = static_cast<uint32_t>(__builtin_ctz(tm));
            tm &= tm - 1u;
            const uint32_t th = g_dk.tex[u];
            if (obj_has_dirty_write(th)) {
                need_tex_barrier = true;
                tex_bar_hd = th;
                break;
            }
        }
    }
    if (need_tex_barrier) {
        dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_Fragments, DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache);
        mark_all_clean();
        g_dk.perf_bar_tex++;
        if (tex_bar_hd && tex_bar_hd < kMaxObjs) {
            const uint8_t tk = g_dk.objs[tex_bar_hd].kind;
            if (tk == OBJ_DEPTH) g_dk.perf_bar_tex_d++;
            else if (tk == OBJ_VIEW || tk == OBJ_SUBVIEW) g_dk.perf_bar_tex_s++;
            else g_dk.perf_bar_tex_c++;
        }
    } else if (g_dk.pending_rt_write && (g_dk.dirty_bits & DK_DIRTY_RT)) {
        bool rt_changed = (valid_nrt != g_dk.last_nrt) || (cur_depth_hd != g_dk.last_depth_hd);
        if (!rt_changed) {
            for (uint32_t i = 0; i < valid_nrt; i++) {
                if (cur_rt[i] != g_dk.last_rt[i]) {
                    rt_changed = true;
                    break;
                }
            }
        }
        if (rt_changed) {
            // Maxwell 3D ROP orders color/depth writes across dkCmdBufBindRenderTargets;
            // explicit fragment barriers are deferred to copy/snapshot/blit consumers.
            g_dk.pending_rt_write = false;
        }
    }

    const bool rt_same = g_dk.draw_state_valid &&
                         (!(g_dk.dirty_bits & DK_DIRTY_RT) ||
                          (valid_nrt == g_dk.bound_nrt &&
                           cur_depth_hd == g_dk.bound_depth_hd &&
                           using_scratch == g_dk.bound_scratch_depth &&
                           memcmp(cur_rt, g_dk.bound_rt, valid_nrt * sizeof(uint32_t)) == 0));
    if (!rt_same) {
        g_dk.dbg_rt_site = "emit_draw";
        g_dk.dbg_rt_hd = valid_nrt ? cur_rt[0] : 0u;
        g_dk.dbg_z_hd = cur_depth_hd;
        dkCmdBufBindRenderTargets(g_dk.cmdbuf, valid_nrt ? rts : nullptr, valid_nrt, dview);
        if (valid_nrt) memcpy(g_dk.bound_rt, cur_rt, valid_nrt * sizeof(uint32_t));
        g_dk.bound_nrt = valid_nrt;
        g_dk.bound_depth_hd = cur_depth_hd;
        g_dk.bound_scratch_depth = using_scratch;
    } else {
        g_dk.perf_state_skips++;
    }

    const rsx_be_render_state& rs = P.rs;
    const bool db_nonzero = (g_dk.depth_bias_slope != 0.0f || g_dk.depth_bias_units != 0.0f);
    const bool pipe_same = g_dk.draw_state_valid &&
                           (!(g_dk.dirty_bits & (DK_DIRTY_PIPE | DK_DIRTY_RT | DK_DIRTY_BIAS)) ||
                            (g_dk.pipeline == g_dk.bound_pipeline &&
                             valid_nrt == g_dk.bound_pipe_nrt &&
                             db_nonzero == g_dk.bound_pipe_db_nonzero));
    if (!pipe_same) {
        DkShader const* shaders[2] = { &P.vs, &P.fs };
        dkCmdBufBindShaders(g_dk.cmdbuf, DkStageFlag_Vertex | DkStageFlag_Fragment, shaders, 2);
        dkCmdBufBindRasterizerState(g_dk.cmdbuf, db_nonzero ? &P.ras_bias : &P.ras_no_bias);
        if (valid_nrt == P.rt_count) {
            dkCmdBufBindColorState(g_dk.cmdbuf, &P.cs);
            dkCmdBufBindColorWriteState(g_dk.cmdbuf, &P.cws);
        } else {
            DkColorState cs;
            dkColorStateDefaults(&cs);
            for (uint32_t i = 0; i < valid_nrt; i++) {
                bool be = (i == 0) ? (rs.blend_enable != 0) : (((rs.blend_mrt >> i) & 1u) != 0);
                dkColorStateSetBlendEnable(&cs, i, be);
            }
            dkCmdBufBindColorState(g_dk.cmdbuf, &cs);

            DkColorWriteState cws;
            dkColorWriteStateDefaults(&cws);
            uint32_t m0 = 0;
            if (valid_nrt > 0) {
                if ((rs.color_mask >> 16) & 0xFFu) m0 |= DkColorMask_R;
                if ((rs.color_mask >>  8) & 0xFFu) m0 |= DkColorMask_G;
                if ((rs.color_mask >>  0) & 0xFFu) m0 |= DkColorMask_B;
                if ((rs.color_mask >> 24) & 0xFFu) m0 |= DkColorMask_A;
            }
            dkColorWriteStateSetMask(&cws, 0, m0);
            for (uint32_t i = 1; i < valid_nrt; i++) {
                uint32_t nib = (rs.color_mask_mrt >> (i * 4u)) & 0xFu;
                uint32_t mi = 0;
                if (nib & 2u) mi |= DkColorMask_R;
                if (nib & 4u) mi |= DkColorMask_G;
                if (nib & 8u) mi |= DkColorMask_B;
                if (nib & 1u) mi |= DkColorMask_A;
                dkColorWriteStateSetMask(&cws, i, mi);
            }
            dkCmdBufBindColorWriteState(g_dk.cmdbuf, &cws);
        }
        for (uint32_t i = 0; i < valid_nrt; i++) {
            dkCmdBufBindBlendState(g_dk.cmdbuf, i, &P.bs);
        }
        dkCmdBufBindDepthStencilState(g_dk.cmdbuf, &P.ds);
        if (!use_compact) {
            dkCmdBufBindVtxAttribState(g_dk.cmdbuf, P.va, P.va_count);
            g_dk.bound_vtx_attrib_custom = false;
            g_dk.bound_compact_va_count = 0;
        }

        g_dk.bound_pipeline = g_dk.pipeline;
        g_dk.bound_pipe_nrt = valid_nrt;
        g_dk.bound_pipe_db_nonzero = db_nonzero;
    } else {
        g_dk.perf_state_skips++;
    }

    if (use_compact && compact_va && compact_va_count) {
        if (!g_dk.draw_state_valid || !g_dk.bound_vtx_attrib_custom ||
            g_dk.bound_compact_va_count != compact_va_count ||
            memcmp(g_dk.bound_compact_va, compact_va, compact_va_count * sizeof(DkVtxAttribState)) != 0) {
            dkCmdBufBindVtxAttribState(g_dk.cmdbuf, compact_va, compact_va_count);
            memcpy(g_dk.bound_compact_va, compact_va, compact_va_count * sizeof(DkVtxAttribState));
            g_dk.bound_compact_va_count = compact_va_count;
            g_dk.bound_vtx_attrib_custom = true;
        }
    } else if (g_dk.bound_vtx_attrib_custom) {
        dkCmdBufBindVtxAttribState(g_dk.cmdbuf, P.va, P.va_count);
        g_dk.bound_vtx_attrib_custom = false;
        g_dk.bound_compact_va_count = 0;
    }

    if (use_compact && cgpu && cbytes) {
        if (!g_dk.draw_state_valid || g_dk.bound_stride != stride || g_dk.bound_vtx_buf_count != 2u) {
            DkVtxBufferState vbs[2] = { {stride, 0u}, {0u, 0u} };
            dkCmdBufBindVtxBufferState(g_dk.cmdbuf, vbs, 2u);
            g_dk.bound_stride = stride;
            g_dk.bound_vtx_buf_count = 2u;
        }
        DkBufExtents bufs[2] = { {vgpu, vbytes}, {cgpu, cbytes} };
        dkCmdBufBindVtxBuffers(g_dk.cmdbuf, 0u, bufs, 2u);
    } else {
        if (!g_dk.draw_state_valid || g_dk.bound_stride != stride || g_dk.bound_vtx_buf_count != 1u) {
            DkVtxBufferState vb{stride, 0};
            dkCmdBufBindVtxBufferState(g_dk.cmdbuf, &vb, 1);
            g_dk.bound_stride = stride;
            g_dk.bound_vtx_buf_count = 1u;
        }
        dkCmdBufBindVtxBuffer(g_dk.cmdbuf, 0, vgpu, vbytes);
    }

    if (vs_ubo_gpu && (!g_dk.draw_state_valid || g_dk.bound_vs_ubo != vs_ubo_gpu || g_dk.bound_vs_ubo_sz != vs_ubo_sz)) {
        dkCmdBufBindUniformBuffer(g_dk.cmdbuf, DkStage_Vertex, 0, vs_ubo_gpu, vs_ubo_sz);
        g_dk.bound_vs_ubo = vs_ubo_gpu;
        g_dk.bound_vs_ubo_sz = vs_ubo_sz;
    }
    if (ps_ubo_gpu && (!g_dk.draw_state_valid || g_dk.bound_ps_ubo != ps_ubo_gpu || g_dk.bound_ps_ubo_sz != ps_ubo_sz)) {
        dkCmdBufBindUniformBuffer(g_dk.cmdbuf, DkStage_Fragment, 1, ps_ubo_gpu, ps_ubo_sz);
        g_dk.bound_ps_ubo = ps_ubo_gpu;
        g_dk.bound_ps_ubo_sz = ps_ubo_sz;
    }

    if (!g_dk.draw_state_valid || !g_dk.tex_handles_bound) {
        DkResHandle tex_handles[RSX_BE_MAX_TEXTURES]{};
        const uint32_t dummy_img = g_dk.objs[g_dk.dummy_tex_hd].desc_idx;
        const DkResHandle dummy_h = dkMakeTextureHandle(dummy_img, g_dk.dummy_smp_idx);
        for (uint32_t u = 0; u < RSX_BE_MAX_TEXTURES; u++) {
            DkResHandle h = dummy_h;
            if (((g_dk.tex_mask >> u) & 1u) && g_dk.tex[u] && g_dk.tex[u] < kMaxObjs) {
                const DkObj& to = g_dk.objs[g_dk.tex[u]];
                if (to.kind == OBJ_TEX || to.kind == OBJ_COLOR ||
                    to.kind == OBJ_VIEW || to.kind == OBJ_SUBVIEW) {
                    uint32_t smp_idx = g_dk.cached_smp_idx[u];
                    if (!smp_idx || g_dk.samp_dirty) {
                        smp_idx = get_sampler_desc(&g_dk.samp[u]);
                        g_dk.cached_smp_idx[u] = smp_idx;
                    }
                    h = dkMakeTextureHandle(to.desc_idx, smp_idx);
                }
            }
            tex_handles[u] = h;
        }
        dkCmdBufBindTextures(g_dk.cmdbuf, DkStage_Fragment, 0, tex_handles, RSX_BE_MAX_TEXTURES);
        memcpy(g_dk.bound_tex_handles, tex_handles, sizeof(tex_handles));
        g_dk.tex_handles_bound = true;
        g_dk.samp_dirty = false;
        g_dk.tex_dirty = false;
        g_dk.tex_dirty_mask = 0;
    } else if ((g_dk.dirty_bits & DK_DIRTY_TEX) && g_dk.tex_dirty_mask) {
        const uint32_t dummy_img = g_dk.objs[g_dk.dummy_tex_hd].desc_idx;
        const DkResHandle dummy_h = dkMakeTextureHandle(dummy_img, g_dk.dummy_smp_idx);
        for (uint32_t tm = g_dk.tex_dirty_mask; tm; ) {
            const uint32_t u = static_cast<uint32_t>(__builtin_ctz(tm));
            tm &= tm - 1u;
            DkResHandle h = dummy_h;
            if (((g_dk.tex_mask >> u) & 1u) && g_dk.tex[u] && g_dk.tex[u] < kMaxObjs) {
                const DkObj& to = g_dk.objs[g_dk.tex[u]];
                if (to.kind == OBJ_TEX || to.kind == OBJ_COLOR ||
                    to.kind == OBJ_VIEW || to.kind == OBJ_SUBVIEW) {
                    uint32_t smp_idx = g_dk.cached_smp_idx[u];
                    if (!smp_idx || g_dk.samp_dirty) {
                        smp_idx = get_sampler_desc(&g_dk.samp[u]);
                        g_dk.cached_smp_idx[u] = smp_idx;
                    }
                    h = dkMakeTextureHandle(to.desc_idx, smp_idx);
                }
            }
            if (h != g_dk.bound_tex_handles[u]) {
                g_dk.bound_tex_handles[u] = h;
                dkCmdBufBindTexture(g_dk.cmdbuf, DkStage_Fragment, u, h);
            }
        }
        g_dk.samp_dirty = false;
        g_dk.tex_dirty = false;
        g_dk.tex_dirty_mask = 0;
    }

    if (g_dk.vtex_mask && (!g_dk.draw_state_valid || !g_dk.vtex_handles_bound || g_dk.vtex_dirty)) {
        const uint32_t dummy_img = g_dk.objs[g_dk.dummy_tex_hd].desc_idx;
        const DkResHandle dummy_h = dkMakeTextureHandle(dummy_img, g_dk.dummy_smp_idx);
        DkResHandle vh[RSX_BE_MAX_VERTEX_TEXTURES]{};
        for (uint32_t u = 0; u < RSX_BE_MAX_VERTEX_TEXTURES; u++) {
            DkResHandle h = dummy_h;
            if (((g_dk.vtex_mask >> u) & 1u) && g_dk.vtex[u] && g_dk.vtex[u] < kMaxObjs) {
                const DkObj& to = g_dk.objs[g_dk.vtex[u]];
                if (to.kind == OBJ_TEX || to.kind == OBJ_COLOR ||
                    to.kind == OBJ_VIEW || to.kind == OBJ_SUBVIEW) {
                    const uint32_t smp_idx = get_sampler_desc(&g_dk.vsamp[u]);
                    h = dkMakeTextureHandle(to.desc_idx, smp_idx);
                }
            }
            vh[u] = h;
            if (!g_dk.draw_state_valid || !g_dk.vtex_handles_bound || vh[u] != g_dk.bound_vtex_handles[u]) {
                dkCmdBufBindTexture(g_dk.cmdbuf, DkStage_Vertex, 16u + u, vh[u]);
                g_dk.bound_vtex_handles[u] = vh[u];
            }
        }
        g_dk.vtex_handles_bound = true;
        g_dk.vtex_dirty = false;
    } else if (g_dk.vtex_dirty) {
        g_dk.vtex_dirty = false;
    }

    if (!g_dk.draw_state_valid || (g_dk.dirty_bits & (DK_DIRTY_VP | DK_DIRTY_RT))) {
        const float sx = (base_pw != base_w && base_w) ? (float(base_pw) / float(base_w)) : 1.0f;
        const float sy = (base_ph != base_h && base_h) ? (float(base_ph) / float(base_h)) : 1.0f;
        // Shift downscaled viewports by -13/32 (-0.40625) physical pixel so (8k+0.8) atlas card seams
        // at 450p/540p/630p never coincide with rasterizer pixel centers or land on u0-epsilon texel edges.
        const float vp_bias_x = (sx < 1.0f) ? -0.40625f : 0.0f;
        const float vp_bias_y = (sy < 1.0f) ? -0.40625f : 0.0f;
        DkViewport dvp{
            (g_dk.have_vp ? g_dk.vp[0] : 0.0f) * sx + vp_bias_x,
            (g_dk.have_vp ? g_dk.vp[1] : 0.0f) * sy + vp_bias_y,
            g_dk.have_vp ? (g_dk.vp[2] * sx) : float(base_pw),
            g_dk.have_vp ? (g_dk.vp[3] * sy) : float(base_ph),
            0.0f, 1.0f
        };
        if (!g_dk.draw_state_valid ||
            dvp.x != g_dk.bound_vp[0] || dvp.y != g_dk.bound_vp[1] ||
            dvp.width != g_dk.bound_vp[2] || dvp.height != g_dk.bound_vp[3]) {
            dkCmdBufSetViewports(g_dk.cmdbuf, 0, &dvp, 1);
            g_dk.bound_vp[0] = dvp.x; g_dk.bound_vp[1] = dvp.y;
            g_dk.bound_vp[2] = dvp.width; g_dk.bound_vp[3] = dvp.height;
        }
    }
    if (!g_dk.draw_state_valid || (g_dk.dirty_bits & (DK_DIRTY_SC | DK_DIRTY_RT))) {
        uint32_t sx0, sy0, sw0, sh0;
        scale_rect_to_phys(g_dk.have_sc ? g_dk.sc[0] : 0u,
                           g_dk.have_sc ? g_dk.sc[1] : 0u,
                           g_dk.have_sc ? g_dk.sc[2] : base_w,
                           g_dk.have_sc ? g_dk.sc[3] : base_h,
                           base_w, base_h, base_pw, base_ph,
                           sx0, sy0, sw0, sh0);
        DkScissor dsc{sx0, sy0, sw0, sh0};
        if (!g_dk.draw_state_valid ||
            dsc.x != g_dk.bound_sc[0] || dsc.y != g_dk.bound_sc[1] ||
            dsc.width != g_dk.bound_sc[2] || dsc.height != g_dk.bound_sc[3]) {
            dkCmdBufSetScissors(g_dk.cmdbuf, 0, &dsc, 1);
            g_dk.bound_sc[0] = dsc.x; g_dk.bound_sc[1] = dsc.y;
            g_dk.bound_sc[2] = dsc.width; g_dk.bound_sc[3] = dsc.height;
        }
    }
    if (!g_dk.draw_state_valid || (g_dk.dirty_bits & (DK_DIRTY_STENCIL | DK_DIRTY_PIPE))) {
        if (!g_dk.draw_state_valid || g_dk.bound_stencil_ref != g_dk.stencil_ref ||
            g_dk.bound_s_write_mask != rs.s_write_mask || g_dk.bound_s_func_mask != rs.s_func_mask) {
            dkCmdBufSetStencil(g_dk.cmdbuf, DkFace_FrontAndBack,
                               static_cast<uint8_t>(rs.s_write_mask),
                               static_cast<uint8_t>(g_dk.stencil_ref),
                               static_cast<uint8_t>(rs.s_func_mask));
            g_dk.bound_stencil_ref = g_dk.stencil_ref;
            g_dk.bound_s_write_mask = rs.s_write_mask;
            g_dk.bound_s_func_mask = rs.s_func_mask;
        }
    }
    if (!g_dk.draw_state_valid || (g_dk.dirty_bits & DK_DIRTY_BCOL)) {
        if (!g_dk.draw_state_valid || memcmp(g_dk.bound_blend_color, g_dk.blend_color, sizeof(g_dk.blend_color)) != 0) {
            dkCmdBufSetBlendConst(g_dk.cmdbuf, g_dk.blend_color[0], g_dk.blend_color[1],
                                  g_dk.blend_color[2], g_dk.blend_color[3]);
            memcpy(g_dk.bound_blend_color, g_dk.blend_color, sizeof(g_dk.blend_color));
        }
    }
    if (!g_dk.draw_state_valid || (g_dk.dirty_bits & (DK_DIRTY_DBZ | DK_DIRTY_PIPE))) {
        const bool dbz_en = (rs.depth_bounds_test != 0);
        if (!g_dk.draw_state_valid || g_dk.bound_dbz_en != dbz_en ||
            g_dk.bound_dbz[0] != g_dk.depth_bounds[0] || g_dk.bound_dbz[1] != g_dk.depth_bounds[1]) {
            dkCmdBufSetDepthBounds(g_dk.cmdbuf, dbz_en, g_dk.depth_bounds[0], g_dk.depth_bounds[1]);
            g_dk.bound_dbz_en = dbz_en;
            g_dk.bound_dbz[0] = g_dk.depth_bounds[0];
            g_dk.bound_dbz[1] = g_dk.depth_bounds[1];
        }
    }
    if (!g_dk.draw_state_valid || (g_dk.dirty_bits & DK_DIRTY_BIAS)) {
        if (!g_dk.draw_state_valid || g_dk.bound_bias_slope != g_dk.depth_bias_slope ||
            g_dk.bound_bias_units != g_dk.depth_bias_units) {
            dkCmdBufSetDepthBias(g_dk.cmdbuf, g_dk.depth_bias_units, 0.0f, g_dk.depth_bias_slope);
            g_dk.bound_bias_slope = g_dk.depth_bias_slope;
            g_dk.bound_bias_units = g_dk.depth_bias_units;
        }
    }
    g_dk.dirty_bits = 0;
    g_dk.draw_state_valid = true;

    DkPrimitive prim = map_topology(topology);
    if (igpu && index_count) {
        dkCmdBufBindIdxBuffer(g_dk.cmdbuf, DkIdxFormat_Uint32, igpu);
        dkCmdBufDrawIndexed(g_dk.cmdbuf, prim, index_count, 1, 0, 0, 0);
    } else {
        dkCmdBufDraw(g_dk.cmdbuf, prim, vertex_count, 1, 0, 0);
    }
    bool wrote_any = false;
    for (uint32_t i = 0; i < valid_nrt; i++) {
        const bool cw = (i == 0u) ? (rs.color_mask != 0u)
                                  : (((rs.color_mask_mrt >> (i * 4u)) & 0xFu) != 0u);
        if (cw) {
            mark_obj_dirty_write(cur_rt[i]);
            g_dk.objs[cur_rt[i]].write_seq++;
            wrote_any = true;
        }
        g_dk.last_rt[i] = cur_rt[i];
    }
    for (uint32_t i = valid_nrt; i < RSX_BE_MAX_COLOR_TARGETS; i++) {
        g_dk.last_rt[i] = 0;
    }
    g_dk.last_nrt = valid_nrt;
    g_dk.last_depth_hd = cur_depth_hd;
    if (cur_depth_hd && dview &&
        ((rs.depth_test && rs.depth_write) || (rs.stencil_enable && rs.s_write_mask != 0u))) {
        mark_obj_dirty_write(cur_depth_hd);
        g_dk.objs[cur_depth_hd].write_seq++;
        wrote_any = true;
    }
    if (wrote_any) g_dk.pending_rt_write = true;
    g_dk.cmd_dirty = true;
    const uint32_t vcnt = (igpu && index_count) ? index_count : vertex_count;
    g_dk.perf_draws++;
    g_dk.perf_verts += vcnt;
    g_dk.dyn_frame_draws_cur++;
    g_dk.dyn_frame_verts_cur += vcnt;
    {
        auto& sd = g_dk.slot_diag[g_dk.cur_slot];
        sd.draws++;
        sd.last_pipe = g_dk.pipeline;
        sd.last_rt = valid_nrt ? cur_rt[0] : 0u;
        sd.last_z = cur_depth_hd;
        sd.last_vtx = vertex_count;
        sd.last_idx = index_count;
        sd.last_tex0 = (g_dk.tex_mask & 1u) ? g_dk.tex[0] : 0u;
    }
}

void dk_be_draw(void*, rsx_topology topology, const void* vertices,
                u32 vertex_count, u32 stride, const u32* indices, u32 index_count)
{
    const bool sample = ((g_dk.perf_draw_sample++ & 15u) == 0u);
    const uint64_t dt0 = sample ? armTicksToNs(armGetSystemTick()) : 0ull;
    if (!g_dk.inited || !g_dk.pipeline || g_dk.pipeline > kMaxPipes) return;
    const DkPipe& P = g_dk.pipes[g_dk.pipeline - 1u];
    if (!P.used || !vertices || !vertex_count || !stride) return;
    const bool has_color = (g_dk.nrt > 0 && g_dk.rt[0] && g_dk.rt[0] < kMaxObjs &&
                            g_dk.objs[g_dk.rt[0]].kind == OBJ_COLOR);
    const bool has_depth = (g_dk.depth_hd && g_dk.depth_hd < kMaxObjs &&
                            g_dk.objs[g_dk.depth_hd].kind == OBJ_DEPTH);
    if (!has_color && !has_depth) return;

    uint32_t vbytes = vertex_count * stride;
    void* vcpu = nullptr;
    DkGpuAddr vgpu = 0;
    if (alloc_upload(vbytes, 16u, &vcpu, &vgpu) == 0xFFFFFFFFu) return;
    memcpy(vcpu, vertices, vbytes);
    g_dk.perf_vbytes += vbytes;

    DkGpuAddr igpu = 0;
    if (indices && index_count) {
        uint32_t ibytes = index_count * 4u;
        void* icpu = nullptr;
        if (alloc_upload(ibytes, 16u, &icpu, &igpu) == 0xFFFFFFFFu) return;
        memcpy(icpu, indices, ibytes);
        g_dk.perf_vbytes += ibytes;
    }
    dk_emit_draw_locked(topology, stride, vgpu, vbytes, vertex_count, igpu, index_count);
    if (sample) g_dk.perf_draw_ns += ((armTicksToNs(armGetSystemTick()) - dt0) << 4);
}

static void map_compact_vtx_attrib(const rsx_be_vtx_attrib& src, DkVtxAttribState& dst)
{
    dst = DkVtxAttribState{};
    dst.bufferId = src.buffer_id;
    dst.offset = src.offset;
    switch (src.fmt) {
    case RSX_BE_VTX_F32x4:      dst.size = DkVtxAttribSize_4x32; dst.type = DkVtxAttribType_Float;   break;
    case RSX_BE_VTX_F32x3:      dst.size = DkVtxAttribSize_3x32; dst.type = DkVtxAttribType_Float;   break;
    case RSX_BE_VTX_F32x2:      dst.size = DkVtxAttribSize_2x32; dst.type = DkVtxAttribType_Float;   break;
    case RSX_BE_VTX_F32x1:      dst.size = DkVtxAttribSize_1x32; dst.type = DkVtxAttribType_Float;   break;
    case RSX_BE_VTX_UNORM8x4:   dst.size = DkVtxAttribSize_4x8;  dst.type = DkVtxAttribType_Unorm;   break;
    case RSX_BE_VTX_USCALED8x4: dst.size = DkVtxAttribSize_4x8;  dst.type = DkVtxAttribType_Uscaled; break;
    case RSX_BE_VTX_F16x4:      dst.size = DkVtxAttribSize_4x16; dst.type = DkVtxAttribType_Float;   break;
    case RSX_BE_VTX_F16x2:      dst.size = DkVtxAttribSize_2x16; dst.type = DkVtxAttribType_Float;   break;
    case RSX_BE_VTX_SNORM16x4:  dst.size = DkVtxAttribSize_4x16; dst.type = DkVtxAttribType_Snorm;   break;
    case RSX_BE_VTX_SNORM16x2:  dst.size = DkVtxAttribSize_2x16; dst.type = DkVtxAttribType_Snorm;   break;
    default:                    dst.size = DkVtxAttribSize_4x32; dst.type = DkVtxAttribType_Float;   break;
    }
}

int dk_be_draw_begin_upload(void*, u32 vbytes, u32 ibytes,
                            void** out_vcpu, u32** out_icpu)
{
    g_dk.upload_draw_active = false;
    g_dk.upload_draw_compact = false;
    g_dk.upload_draw_cgpu = 0;
    g_dk.upload_draw_cbytes = 0;
    if (!g_dk.inited || !g_dk.pipeline || g_dk.pipeline > kMaxPipes) return 0;
    const DkPipe& P = g_dk.pipes[g_dk.pipeline - 1u];
    if (!P.used || !vbytes || !out_vcpu) return 0;
    if (ibytes && !out_icpu) return 0;
    const bool has_color = (g_dk.nrt > 0 && g_dk.rt[0] && g_dk.rt[0] < kMaxObjs &&
                            g_dk.objs[g_dk.rt[0]].kind == OBJ_COLOR);
    const bool has_depth = (g_dk.depth_hd && g_dk.depth_hd < kMaxObjs &&
                            g_dk.objs[g_dk.depth_hd].kind == OBJ_DEPTH);
    if (!has_color && !has_depth) return 0;

    const uint32_t aligned_v = align_up(vbytes, 64u);
    if (ibytes > kUploadMemSize || aligned_v > kUploadMemSize - ibytes) return 0;
    if (align_up(g_dk.upload_used, 64u) + aligned_v + ibytes > kUploadMemSize) {
        flush_sync(3u);
    }

    void* vcpu = nullptr;
    DkGpuAddr vgpu = 0;
    if (alloc_upload(vbytes, 64u, &vcpu, &vgpu) == 0xFFFFFFFFu) return 0;
    void* icpu = nullptr;
    DkGpuAddr igpu = 0;
    if (ibytes) {
        if (alloc_upload(ibytes, 64u, &icpu, &igpu) == 0xFFFFFFFFu) return 0;
    }
    g_dk.upload_draw_active = true;
    g_dk.upload_draw_vgpu = vgpu;
    g_dk.upload_draw_vbytes = vbytes;
    g_dk.upload_draw_igpu = ibytes ? igpu : 0;
    g_dk.upload_draw_ibytes = ibytes;
    *out_vcpu = vcpu;
    if (out_icpu) *out_icpu = static_cast<u32*>(icpu);
    return 1;
}

int dk_be_draw_begin_upload_compact(void*, u32 vbytes, u32 ibytes,
                                    u32 const_bytes,
                                    const rsx_be_vtx_attrib* attribs,
                                    u32 attrib_count, u32 compact_stride,
                                    void** out_vcpu, u32** out_icpu,
                                    void** out_ccpu)
{
    g_dk.upload_draw_active = false;
    g_dk.upload_draw_compact = false;
    g_dk.upload_draw_cgpu = 0;
    g_dk.upload_draw_cbytes = 0;
    if (!g_dk.inited || !g_dk.pipeline || g_dk.pipeline > kMaxPipes) return 0;
    const DkPipe& P = g_dk.pipes[g_dk.pipeline - 1u];
    if (!P.used || !vbytes || !out_vcpu || !attribs || !attrib_count ||
        attrib_count > 16u || !compact_stride) return 0;
    if (ibytes && !out_icpu) return 0;
    if (const_bytes && !out_ccpu) return 0;
    const bool has_color = (g_dk.nrt > 0 && g_dk.rt[0] && g_dk.rt[0] < kMaxObjs &&
                            g_dk.objs[g_dk.rt[0]].kind == OBJ_COLOR);
    const bool has_depth = (g_dk.depth_hd && g_dk.depth_hd < kMaxObjs &&
                            g_dk.objs[g_dk.depth_hd].kind == OBJ_DEPTH);
    if (!has_color && !has_depth) return 0;

    const uint32_t aligned_v = align_up(vbytes, 64u);
    const uint32_t aligned_i = align_up(ibytes, 64u);
    const uint32_t aligned_c = align_up(const_bytes, 64u);
    if (aligned_v > kUploadMemSize || aligned_i > kUploadMemSize - aligned_v ||
        aligned_c > kUploadMemSize - aligned_v - aligned_i) return 0;
    if (align_up(g_dk.upload_used, 64u) + aligned_v + aligned_i + aligned_c > kUploadMemSize) {
        flush_sync(3u);
    }

    void* vcpu = nullptr;
    DkGpuAddr vgpu = 0;
    if (alloc_upload(vbytes, 64u, &vcpu, &vgpu) == 0xFFFFFFFFu) return 0;
    void* icpu = nullptr;
    DkGpuAddr igpu = 0;
    if (ibytes) {
        if (alloc_upload(ibytes, 64u, &icpu, &igpu) == 0xFFFFFFFFu) return 0;
    }
    void* ccpu = nullptr;
    DkGpuAddr cgpu = 0;
    if (const_bytes) {
        if (alloc_upload(const_bytes, 64u, &ccpu, &cgpu) == 0xFFFFFFFFu) return 0;
    }

    for (uint32_t s = 0; s < attrib_count; s++) {
        map_compact_vtx_attrib(attribs[s], g_dk.upload_compact_va[s]);
    }
    g_dk.upload_compact_va_count = attrib_count;
    g_dk.upload_draw_compact = true;
    g_dk.upload_draw_active = true;
    g_dk.upload_draw_vgpu = vgpu;
    g_dk.upload_draw_vbytes = vbytes;
    g_dk.upload_draw_igpu = ibytes ? igpu : 0;
    g_dk.upload_draw_ibytes = ibytes;
    g_dk.upload_draw_cgpu = const_bytes ? cgpu : 0;
    g_dk.upload_draw_cbytes = const_bytes;
    *out_vcpu = vcpu;
    if (out_icpu) *out_icpu = static_cast<u32*>(icpu);
    if (out_ccpu) *out_ccpu = ccpu;
    return 1;
}

void dk_be_draw_commit_upload(void*, rsx_topology topology,
                              u32 vertex_count, u32 stride, u32 index_count)
{
    const bool sample = ((g_dk.perf_draw_sample++ & 15u) == 0u);
    const uint64_t dt0 = sample ? armTicksToNs(armGetSystemTick()) : 0ull;
    const bool use_compact = g_dk.upload_draw_compact;
    g_dk.upload_draw_compact = false;
    if (!g_dk.upload_draw_active) return;
    g_dk.upload_draw_active = false;
    if (!g_dk.inited || !g_dk.pipeline || g_dk.pipeline > kMaxPipes) return;
    const DkPipe& P = g_dk.pipes[g_dk.pipeline - 1u];
    if (!P.used || !vertex_count || !stride) return;
    const bool has_color = (g_dk.nrt > 0 && g_dk.rt[0] && g_dk.rt[0] < kMaxObjs &&
                            g_dk.objs[g_dk.rt[0]].kind == OBJ_COLOR);
    const bool has_depth = (g_dk.depth_hd && g_dk.depth_hd < kMaxObjs &&
                            g_dk.objs[g_dk.depth_hd].kind == OBJ_DEPTH);
    if (!has_color && !has_depth) return;
    g_dk.perf_vbytes += g_dk.upload_draw_vbytes + g_dk.upload_draw_ibytes + g_dk.upload_draw_cbytes;
    dk_emit_draw_locked(topology, stride,
                        g_dk.upload_draw_vgpu, g_dk.upload_draw_vbytes, vertex_count,
                        g_dk.upload_draw_igpu, index_count,
                        use_compact,
                        use_compact ? g_dk.upload_compact_va : nullptr,
                        use_compact ? g_dk.upload_compact_va_count : 0u,
                        use_compact ? g_dk.upload_draw_cgpu : 0,
                        use_compact ? g_dk.upload_draw_cbytes : 0u);
    if (sample) g_dk.perf_draw_ns += ((armTicksToNs(armGetSystemTick()) - dt0) << 4);
}

static const DkBackendState::VboCacheEntry* vbo_cache_find_locked(
    u64 key_lo, u64 key_hi, rsx_topology topology, u32 stride)
{
    if (!(key_lo | key_hi)) return nullptr;
    const uint32_t mask = kVboHashSlots - 1u;
    uint32_t slot = static_cast<uint32_t>((key_lo ^ (key_lo >> 32) ^ key_hi) & mask);
    for (uint32_t probe = 0; probe < kVboHashSlots; probe++) {
        const auto& e = g_dk.vbo_cache[slot];
        if (!e.occupied) return nullptr;
        if (e.key_lo == key_lo && e.key_hi == key_hi &&
            e.topology == topology && e.stride == stride) {
            return &e;
        }
        slot = (slot + 1u) & mask;
    }
    return nullptr;
}

int dk_be_draw_cached(void*, u64 key_lo, u64 key_hi,
                      rsx_topology topology, u32 stride,
                      const void* vertices, u32 vertex_count,
                      const u32* indices, u32 index_count)
{
    if (!g_dk.inited || !g_dk.vbo_cache_mem || !stride || !(key_lo | key_hi)) {
        return 0;
    }
    const DkBackendState::VboCacheEntry* hit = nullptr;
    if (g_dk.last_vbo_probe_slot < kVboHashSlots) {
        const auto& pe = g_dk.vbo_cache[g_dk.last_vbo_probe_slot];
        if (pe.occupied && pe.key_lo == key_lo && pe.key_hi == key_hi &&
            pe.topology == topology && pe.stride == stride) {
            hit = &pe;
        }
    }
    if (!hit) hit = vbo_cache_find_locked(key_lo, key_hi, topology, stride);
    if (!vertices && vertex_count == 0u && index_count == 0u) {
        if (hit) g_dk.last_vbo_probe_slot = static_cast<uint32_t>(hit - g_dk.vbo_cache);
        return hit ? 1 : 0;
    }

    const bool sample = ((g_dk.perf_draw_sample++ & 15u) == 0u);
    const uint64_t dt0 = sample ? armTicksToNs(armGetSystemTick()) : 0ull;
    if (!g_dk.pipeline || g_dk.pipeline > kMaxPipes) return 0;
    const DkPipe& P = g_dk.pipes[g_dk.pipeline - 1u];
    const bool has_color = (g_dk.nrt > 0 && g_dk.rt[0] && g_dk.rt[0] < kMaxObjs &&
                            g_dk.objs[g_dk.rt[0]].kind == OBJ_COLOR);
    const bool has_depth = (g_dk.depth_hd && g_dk.depth_hd < kMaxObjs &&
                            g_dk.objs[g_dk.depth_hd].kind == OBJ_DEPTH);
    if (!P.used || (!has_color && !has_depth)) return 0;

    if (!vertices && vertex_count == 0xFFFFFFFFu) {
        if (!hit) return 0;
        ensure_cmd_recording();
        g_dk.perf_vbo_hits++;
        dk_emit_draw_locked(hit->topology, hit->stride,
                            hit->vgpu, hit->vbytes, hit->vertex_count,
                            hit->igpu, hit->index_count);
        if (sample) g_dk.perf_draw_ns += ((armTicksToNs(armGetSystemTick()) - dt0) << 4);
        return 1;
    }
    if (!vertices || !vertex_count) return 0;

    if (hit) {
        ensure_cmd_recording();
        g_dk.perf_vbo_hits++;
        dk_emit_draw_locked(hit->topology, hit->stride,
                            hit->vgpu, hit->vbytes, hit->vertex_count,
                            hit->igpu, hit->index_count);
        if (sample) g_dk.perf_draw_ns += ((armTicksToNs(armGetSystemTick()) - dt0) << 4);
        return 1;
    }

    uint32_t vbytes = vertex_count * stride;
    uint32_t ibytes = (indices && index_count) ? index_count * 4u : 0u;
    uint32_t aligned_v = align_up(vbytes, 64u);
    uint32_t total = aligned_v + align_up(ibytes, 64u);
    if (total > kVboCacheSize) return 0;

    if (g_dk.vbo_cache_used + total > kVboCacheSize ||
        g_dk.vbo_cache_count >= (kVboHashSlots * 3u) / 4u) {
        flush_sync(2u);
        memset(g_dk.vbo_cache, 0, sizeof(g_dk.vbo_cache));
        g_dk.vbo_cache_used = 0;
        g_dk.vbo_cache_count = 0;
        g_dk.last_vbo_probe_slot = 0xFFFFFFFFu;
        dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_Primitives, DkInvalidateFlags_L2Cache);
    }

    uint32_t off = g_dk.vbo_cache_used;
    g_dk.vbo_cache_used += total;
    uint8_t* dst_cpu = static_cast<uint8_t*>(dkMemBlockGetCpuAddr(g_dk.vbo_cache_mem)) + off;
    DkGpuAddr dst_gpu = dkMemBlockGetGpuAddr(g_dk.vbo_cache_mem) + off;
    memcpy(dst_cpu, vertices, vbytes);
    g_dk.perf_vbytes += vbytes;
    DkGpuAddr igpu = 0;
    if (ibytes) {
        memcpy(dst_cpu + aligned_v, indices, ibytes);
        igpu = dst_gpu + aligned_v;
        g_dk.perf_vbytes += ibytes;
    }
    if (g_dk.vbo_cache_cpu_cached) {
        const uint32_t flush_off = off & ~63u;
        const uint32_t flush_end = (off + total + 63u) & ~63u;
        dkMemBlockFlushCpuCache(g_dk.vbo_cache_mem, flush_off, flush_end - flush_off);
    }
    dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_None,
                    g_dk.dyn_need_desc_inv
                        ? (DkInvalidateFlags_Descriptors | DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache)
                        : DkInvalidateFlags_L2Cache);
    g_dk.dyn_need_desc_inv = false;

    const uint32_t mask = kVboHashSlots - 1u;
    uint32_t slot = static_cast<uint32_t>((key_lo ^ (key_lo >> 32) ^ key_hi) & mask);
    while (g_dk.vbo_cache[slot].occupied) slot = (slot + 1u) & mask;
    g_dk.vbo_cache[slot] = {
        key_lo, key_hi, topology, stride, vertex_count, index_count,
        dst_gpu, vbytes, igpu, true
    };
    g_dk.vbo_cache_count++;
    g_dk.perf_vbo_admit++;

    dk_emit_draw_locked(topology, stride, dst_gpu, vbytes, vertex_count, igpu, index_count);
    if (sample) g_dk.perf_draw_ns += ((armTicksToNs(armGetSystemTick()) - dt0) << 4);
    return 1;
}

void dk_be_clear_color_rect(void*, u32 surface, const float rgba[4], u32 x, u32 y, u32 w, u32 h)
{
    if (!surface || surface >= kMaxObjs || !rgba) return;
    DkObj& o = g_dk.objs[surface];
    if (o.kind != OBJ_COLOR || !o.can_render) return;
    ensure_cmd_recording();
    const DkImageView* tv = &o.view;
    g_dk.dbg_rt_site = "clear_color"; g_dk.dbg_rt_hd = surface; g_dk.dbg_z_hd = 0;
    dkCmdBufBindRenderTargets(g_dk.cmdbuf, &tv, 1, nullptr);
    uint32_t sx0 = x, sy0 = y, sw0 = w, sh0 = h;
    scale_rect_to_phys(x, y, w, h, o.w, o.h, o.phys_w ? o.phys_w : o.w, o.phys_h ? o.phys_h : o.h,
                       sx0, sy0, sw0, sh0);
    DkScissor sc{sx0, sy0, sw0, sh0};
    dkCmdBufSetScissors(g_dk.cmdbuf, 0, &sc, 1);
    dkCmdBufClearColorFloat(g_dk.cmdbuf, 0, DkColorMask_RGBA, rgba[0], rgba[1], rgba[2], rgba[3]);
    invalidate_draw_state_cache();
    mark_obj_dirty_write(surface);
    o.write_seq++;
    g_dk.last_nrt = 1u;
    g_dk.last_rt[0] = surface;
    for (uint32_t i = 1; i < RSX_BE_MAX_COLOR_TARGETS; i++) g_dk.last_rt[i] = 0;
    g_dk.last_depth_hd = 0;
    g_dk.pending_rt_write = true;
    g_dk.cmd_dirty = true;
}

void dk_be_clear_color(void* u, u32 surface, const float rgba[4])
{
    if (!surface || surface >= kMaxObjs) return;
    dk_be_clear_color_rect(u, surface, rgba, 0, 0, g_dk.objs[surface].w, g_dk.objs[surface].h);
}

void dk_be_clear_depth_stencil_rect(void*, u32 depth, u32 flags, float depth_value, u8 stencil,
                                    u32 x, u32 y, u32 w, u32 h)
{
    if (!depth || depth >= kMaxObjs) return;
    DkObj& o = g_dk.objs[depth];
    if (o.kind != OBJ_DEPTH || !o.can_render) return;
    ensure_cmd_recording();
    // dkCmdBufClearDepthStencil is ordered in the 3D queue; no extra fragment barrier needed.
    g_dk.dbg_rt_site = "clear_depth"; g_dk.dbg_rt_hd = 0; g_dk.dbg_z_hd = depth;
    dkCmdBufBindRenderTargets(g_dk.cmdbuf, nullptr, 0, &o.view);
    uint32_t sx0 = x, sy0 = y, sw0 = w, sh0 = h;
    scale_rect_to_phys(x, y, w, h, o.w, o.h, o.phys_w ? o.phys_w : o.w, o.phys_h ? o.phys_h : o.h,
                       sx0, sy0, sw0, sh0);
    DkScissor sc{sx0, sy0, sw0, sh0};
    dkCmdBufSetScissors(g_dk.cmdbuf, 0, &sc, 1);
    dkCmdBufClearDepthStencil(g_dk.cmdbuf,
                              (flags & RSX_BE_CLEAR_DEPTH) != 0, depth_value,
                              (flags & RSX_BE_CLEAR_STENCIL) ? 0xFFu : 0u, stencil);
    dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_None, DkInvalidateFlags_Zcull);
    invalidate_draw_state_cache();
    mark_obj_dirty_write(depth);
    o.write_seq++;
    g_dk.last_nrt = 0;
    for (uint32_t i = 0; i < RSX_BE_MAX_COLOR_TARGETS; i++) g_dk.last_rt[i] = 0;
    g_dk.last_depth_hd = depth;
    g_dk.pending_rt_write = true;
    g_dk.cmd_dirty = true;
}

void dk_be_clear_depth_stencil(void* u, u32 depth, u32 flags, float depth_value, u8 stencil)
{
    if (!depth || depth >= kMaxObjs) return;
    dk_be_clear_depth_stencil_rect(u, depth, flags, depth_value, stencil,
                                   0, 0, g_dk.objs[depth].w, g_dk.objs[depth].h);
}

void present_surface_locked(uint32_t surface);

const uint8_t* fps_glyph_5x7(char c)
{
    static const uint8_t kSpace[7] = {0x00,0x00,0x00,0x00,0x00,0x00,0x00};
    static const uint8_t kDot[7]   = {0x00,0x00,0x00,0x00,0x00,0x06,0x06};
    static const uint8_t kColon[7] = {0x00,0x06,0x06,0x00,0x06,0x06,0x00};
    static const uint8_t kDash[7]  = {0x00,0x00,0x00,0x1F,0x00,0x00,0x00};
    static const uint8_t kF[7]     = {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10};
    static const uint8_t kP[7]     = {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10};
    static const uint8_t kS[7]     = {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E};
    static const uint8_t kDigits[10][7] = {
        {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E},
        {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E},
        {0x0E,0x11,0x01,0x02,0x04,0x08,0x1F},
        {0x1F,0x02,0x04,0x02,0x01,0x11,0x0E},
        {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02},
        {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E},
        {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E},
        {0x1F,0x01,0x02,0x04,0x08,0x08,0x08},
        {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E},
        {0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C},
    };
    if (c >= '0' && c <= '9') return kDigits[c - '0'];
    switch (c) {
    case '.': return kDot;
    case ':': return kColon;
    case '-': return kDash;
    case 'F': return kF;
    case 'P': return kP;
    case 'S': return kS;
    default:  return kSpace;
    }
}

void rasterize_fps_hud(const char* text, uint32_t fg_abgr)
{
    constexpr uint32_t kBg     = 0xB4181210u; /* dark translucent pill */
    constexpr uint32_t kBorder = 0xD2706050u;
    constexpr uint32_t kShadow = 0xE6000000u;

    for (uint32_t y = 0; y < kFpsHudH; y++) {
        for (uint32_t x = 0; x < kFpsHudW; x++) {
            const bool edge = (x == 0 || y == 0 || x == kFpsHudW - 1u || y == kFpsHudH - 1u);
            g_dk.fps_rgba[y * kFpsHudW + x] = edge ? kBorder : kBg;
        }
    }

    const size_t len = strlen(text);
    const uint32_t text_w = len ? static_cast<uint32_t>(len * 12u - 2u) : 0u;
    const uint32_t x_start = (kFpsHudW > text_w) ? (kFpsHudW - text_w) / 2u : 4u;
    constexpr uint32_t y_start = 9u; /* 7*2 = 14 px tall, vertically centered in 32 px */

    for (size_t ci = 0; ci < len; ci++) {
        const uint8_t* rows = fps_glyph_5x7(text[ci]);
        const uint32_t gx0 = x_start + static_cast<uint32_t>(ci) * 12u;
        for (uint32_t r = 0; r < 7u; r++) {
            const uint8_t bits = rows[r];
            for (uint32_t c = 0; c < 5u; c++) {
                if ((bits & (0x10u >> c)) == 0) continue;
                const uint32_t px = gx0 + c * 2u;
                const uint32_t py = y_start + r * 2u;
                for (uint32_t dy = 0; dy < 2u; dy++) {
                    for (uint32_t dx = 0; dx < 2u; dx++) {
                        if (px + dx + 1u < kFpsHudW && py + dy + 1u < kFpsHudH) {
                            g_dk.fps_rgba[(py + dy + 1u) * kFpsHudW + (px + dx + 1u)] = kShadow;
                        }
                    }
                }
            }
        }
        for (uint32_t r = 0; r < 7u; r++) {
            const uint8_t bits = rows[r];
            for (uint32_t c = 0; c < 5u; c++) {
                if ((bits & (0x10u >> c)) == 0) continue;
                const uint32_t px = gx0 + c * 2u;
                const uint32_t py = y_start + r * 2u;
                for (uint32_t dy = 0; dy < 2u; dy++) {
                    for (uint32_t dx = 0; dx < 2u; dx++) {
                        if (px + dx < kFpsHudW && py + dy < kFpsHudH) {
                            g_dk.fps_rgba[(py + dy) * kFpsHudW + (px + dx)] = fg_abgr;
                        }
                    }
                }
            }
        }
    }
}

void update_and_draw_fps_hud_locked(const DkImageView* sv)
{
    if (!g_dk.fps_enabled.load(std::memory_order_relaxed)) return;
    if (!g_dk.fps_ready || !g_dk.blit_ready || !g_dk.fps_mem || !sv) return;

    const uint64_t now_ns = armTicksToNs(armGetSystemTick());
    if (g_dk.fps_last_ns == 0) {
        g_dk.fps_last_ns = now_ns;
        g_dk.fps_last_flips = cellGcm_flip_request_count();
    } else if (now_ns > g_dk.fps_last_ns) {
        const uint64_t dt_ns = now_ns - g_dk.fps_last_ns;
        if (dt_ns >= 250000000ULL) {
            const uint32_t cur_flips = cellGcm_flip_request_count();
            const uint32_t df = cur_flips - g_dk.fps_last_flips;
            const float inst = static_cast<float>(df) * 1e9f / static_cast<float>(dt_ns);
            g_dk.fps_value = (g_dk.fps_value > 0.05f || df > 0u)
                             ? (g_dk.fps_value * 0.4f + inst * 0.6f)
                             : 0.0f;
            if (g_dk.fps_value < 0.05f) g_dk.fps_value = 0.0f;
            g_dk.fps_last_ns = now_ns;
            g_dk.fps_last_flips = cur_flips;
        }
    }

    char next_text[16];
    snprintf(next_text, sizeof(next_text), "%.1f FPS", g_dk.fps_value);
    if (strcmp(next_text, g_dk.fps_text) != 0 || g_dk.fps_dirty.load(std::memory_order_relaxed)) {
        snprintf(g_dk.fps_text, sizeof(g_dk.fps_text), "%s", next_text);
        const uint32_t fg = (g_dk.fps_value >= 28.0f) ? 0xFF80FF60u
                          : (g_dk.fps_value >= 15.0f) ? 0xFF40D0FFu
                                                      : 0xFF6060FFu;
        rasterize_fps_hud(g_dk.fps_text, fg);
        g_dk.fps_dirty.store(false, std::memory_order_relaxed);

        void* ucpu = nullptr;
        DkGpuAddr ugpu = 0;
        if (alloc_upload(sizeof(g_dk.fps_rgba), 256u, &ucpu, &ugpu) != 0xFFFFFFFFu) {
            memcpy(ucpu, g_dk.fps_rgba, sizeof(g_dk.fps_rgba));
            DkCopyBuf cb{ugpu, 0, 0};
            DkImageRect rect{0, 0, 0, kFpsHudW, kFpsHudH, 1};
            dkCmdBufCopyBufferToImage(g_dk.cmdbuf, &cb, &g_dk.fps_view, &rect, 0);
            dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_Primitives, DkInvalidateFlags_Image);
        }
    }

    const uint32_t hud_x = (g_dk.width > kFpsHudW + 12u) ? (g_dk.width - kFpsHudW - 12u) : 0u;
    const uint32_t hud_y = 12u;
    g_dk.dbg_rt_site = "fps_hud"; g_dk.dbg_rt_hd = 0; g_dk.dbg_z_hd = 0;
    dkCmdBufBindRenderTargets(g_dk.cmdbuf, &sv, 1, nullptr);
    DkViewport hvp{float(hud_x), float(hud_y), float(kFpsHudW), float(kFpsHudH), 0.0f, 1.0f};
    DkScissor hsc{hud_x, hud_y, kFpsHudW, kFpsHudH};
    dkCmdBufSetViewports(g_dk.cmdbuf, 0, &hvp, 1);
    dkCmdBufSetScissors(g_dk.cmdbuf, 0, &hsc, 1);

    DkShader const* hsh[2] = { &g_dk.blit_vs, &g_dk.fps_fs };
    dkCmdBufBindShaders(g_dk.cmdbuf, DkStageFlag_Vertex | DkStageFlag_Fragment, hsh, 2);

    DkRasterizerState hras; dkRasterizerStateDefaults(&hras); hras.cullMode = DkFace_None;
    DkColorState hcs; dkColorStateDefaults(&hcs);
    dkColorStateSetBlendEnable(&hcs, 0, true);
    DkBlendState hbs; dkBlendStateDefaults(&hbs);
    dkBlendStateSetOps(&hbs, DkBlendOp_Add, DkBlendOp_Add);
    dkBlendStateSetFactors(&hbs, DkBlendFactor_SrcAlpha, DkBlendFactor_InvSrcAlpha,
                           DkBlendFactor_One, DkBlendFactor_InvSrcAlpha);
    DkColorWriteState hcws; dkColorWriteStateDefaults(&hcws);
    DkDepthStencilState hds; dkDepthStencilStateDefaults(&hds);
    hds.depthTestEnable = false; hds.depthWriteEnable = false;
    dkCmdBufBindRasterizerState(g_dk.cmdbuf, &hras);
    dkCmdBufBindColorState(g_dk.cmdbuf, &hcs);
    dkCmdBufBindBlendState(g_dk.cmdbuf, 0, &hbs);
    dkCmdBufBindColorWriteState(g_dk.cmdbuf, &hcws);
    dkCmdBufBindDepthStencilState(g_dk.cmdbuf, &hds);
    dkCmdBufBindVtxAttribState(g_dk.cmdbuf, nullptr, 0);
    dkCmdBufBindVtxBufferState(g_dk.cmdbuf, nullptr, 0);
    DkResHandle hth = dkMakeTextureHandle(g_dk.fps_desc_idx, g_dk.fps_smp_idx);
    dkCmdBufBindTexture(g_dk.cmdbuf, DkStage_Fragment, 0, hth);
    dkCmdBufDraw(g_dk.cmdbuf, DkPrimitive_TriangleStrip, 4, 1, 0, 0);
}

void draw_sysutil_ui_locked(const DkImageView* sv)
{
    if (!g_dk.ui_ready || !g_dk.blit_ready || !g_dk.ui_mem || !sv) return;
    const uint32_t* rgba = nullptr;
    uint32_t uw = 0, uh = 0, uver = 0;
    if (!nx_sysutil_ui_acquire_frame(&rgba, &uw, &uh, &uver)) return;

    if (rgba && uw == 960u && uh == 540u && uver != g_dk.ui_uploaded_ver) {
        const uint32_t bytes = uw * uh * 4u;
        void* ucpu = nullptr;
        DkGpuAddr ugpu = 0;
        if (alloc_upload(bytes, 256u, &ucpu, &ugpu) != 0xFFFFFFFFu) {
            memcpy(ucpu, rgba, bytes);
            DkCopyBuf cb{ugpu, 0, 0};
            DkImageRect rect{0, 0, 0, uw, uh, 1};
            dkCmdBufCopyBufferToImage(g_dk.cmdbuf, &cb, &g_dk.ui_view, &rect, 0);
            dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_Primitives, DkInvalidateFlags_Image);
            g_dk.ui_uploaded_ver = uver;
        }
    }
    nx_sysutil_ui_release_frame();

    g_dk.dbg_rt_site = "sysutil_ui"; g_dk.dbg_rt_hd = 0; g_dk.dbg_z_hd = 0;
    dkCmdBufBindRenderTargets(g_dk.cmdbuf, &sv, 1, nullptr);
    DkViewport uvp{0.0f, 0.0f, float(g_dk.width), float(g_dk.height), 0.0f, 1.0f};
    DkScissor usc{0u, 0u, g_dk.width, g_dk.height};
    dkCmdBufSetViewports(g_dk.cmdbuf, 0, &uvp, 1);
    dkCmdBufSetScissors(g_dk.cmdbuf, 0, &usc, 1);

    DkShader const* sh[2] = { &g_dk.blit_vs, &g_dk.fps_fs };
    dkCmdBufBindShaders(g_dk.cmdbuf, DkStageFlag_Vertex | DkStageFlag_Fragment, sh, 2);

    DkRasterizerState ras; dkRasterizerStateDefaults(&ras); ras.cullMode = DkFace_None;
    DkColorState cs; dkColorStateDefaults(&cs);
    dkColorStateSetBlendEnable(&cs, 0, true);
    DkBlendState bs; dkBlendStateDefaults(&bs);
    dkBlendStateSetOps(&bs, DkBlendOp_Add, DkBlendOp_Add);
    dkBlendStateSetFactors(&bs, DkBlendFactor_SrcAlpha, DkBlendFactor_InvSrcAlpha,
                           DkBlendFactor_One, DkBlendFactor_InvSrcAlpha);
    DkColorWriteState cws; dkColorWriteStateDefaults(&cws);
    DkDepthStencilState ds; dkDepthStencilStateDefaults(&ds);
    ds.depthTestEnable = false; ds.depthWriteEnable = false;
    dkCmdBufBindRasterizerState(g_dk.cmdbuf, &ras);
    dkCmdBufBindColorState(g_dk.cmdbuf, &cs);
    dkCmdBufBindBlendState(g_dk.cmdbuf, 0, &bs);
    dkCmdBufBindColorWriteState(g_dk.cmdbuf, &cws);
    dkCmdBufBindDepthStencilState(g_dk.cmdbuf, &ds);
    dkCmdBufBindVtxAttribState(g_dk.cmdbuf, nullptr, 0);
    dkCmdBufBindVtxBufferState(g_dk.cmdbuf, nullptr, 0);
    DkResHandle th = dkMakeTextureHandle(g_dk.ui_desc_idx, g_dk.ui_smp_idx);
    dkCmdBufBindTexture(g_dk.cmdbuf, DkStage_Fragment, 0, th);
    dkCmdBufDraw(g_dk.cmdbuf, DkPrimitive_TriangleStrip, 4, 1, 0, 0);
}

void present_surface_locked(uint32_t surface)
{
    if (!g_dk.inited || !g_dk.swapchain) return;
    ensure_cmd_recording();
    const uint64_t pt0 = armTicksToNs(armGetSystemTick());
    if (surface) g_dk.last_presented_surface = surface;
    else surface = g_dk.last_presented_surface;

    if (surface && surface < kMaxObjs && g_dk.objs[surface].kind == OBJ_COLOR) {
        static uint32_t s_pres_seen[8][2]{};
        static uint32_t s_npres = 0;
        uint32_t sw = g_dk.objs[surface].w, sh = g_dk.objs[surface].h;
        bool dup = false;
        for (uint32_t i = 0; i < s_npres; i++) {
            if (s_pres_seen[i][0] == sw && s_pres_seen[i][1] == sh) { dup = true; break; }
        }
        if (!dup && s_npres < 8u) {
            s_pres_seen[s_npres][0] = sw;
            s_pres_seen[s_npres][1] = sh;
            s_npres++;
            fprintf(stderr, "[VP-TRACE-BE #%u] present surf=%u (%ux%u) -> swap=(%ux%u)\n",
                    s_npres, surface, sw, sh, g_dk.width, g_dk.height);
        }
    }

    const uint64_t at0 = armTicksToNs(armGetSystemTick());
    int slot = dkQueueAcquireImage(g_dk.queue, g_dk.swapchain);
    g_dk.perf_acq_ns += armTicksToNs(armGetSystemTick()) - at0;
    if (slot < 0 || slot >= static_cast<int>(kSwapImages)) {
        fprintf(stderr, "[DK-ERR] dkQueueAcquireImage returned invalid slot=%d\n", slot);
        fflush(stderr);
        return;
    }

    dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_Fragments, DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache);
    mark_all_clean();

    const DkImageView* sv = &g_dk.swap_views[slot];
    g_dk.dbg_rt_site = "present"; g_dk.dbg_rt_hd = 0; g_dk.dbg_z_hd = 0;
    dkCmdBufBindRenderTargets(g_dk.cmdbuf, &sv, 1, nullptr);
    DkViewport vp{0.0f, 0.0f, float(g_dk.width), float(g_dk.height), 0.0f, 1.0f};
    DkScissor sc{0u, 0u, g_dk.width, g_dk.height};
    dkCmdBufSetViewports(g_dk.cmdbuf, 0, &vp, 1);
    dkCmdBufSetScissors(g_dk.cmdbuf, 0, &sc, 1);

    if (g_dk.dyn_need_desc_inv) {
        dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_None,
                        DkInvalidateFlags_Descriptors | DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache);
        g_dk.dyn_need_desc_inv = false;
    }
    const bool has_blit_src = (surface && surface < kMaxObjs &&
                               g_dk.objs[surface].kind == OBJ_COLOR && g_dk.blit_ready);
    if (!has_blit_src) {
        dkCmdBufClearColorFloat(g_dk.cmdbuf, 0, DkColorMask_RGBA, 0.0f, 0.0f, 0.0f, 1.0f);
    } else {
        const DkObj& src_obj = g_dk.objs[surface];
        const uint32_t src_pw = src_obj.phys_w ? src_obj.phys_w : src_obj.w;
        const uint32_t src_ph = src_obj.phys_h ? src_obj.phys_h : src_obj.h;
        bool use_fsr = (g_dk.fsr_ready && src_pw && src_ph &&
                        (src_pw < src_obj.w || src_ph < src_obj.h) &&
                        !(g_dk.dyn_tier >= kMaxDynTier && g_dk.dyn_fence_ema_ms > 5.0f));
        if (use_fsr) {
            void* ubo_cpu = nullptr;
            DkGpuAddr ubo_gpu = 0;
            const uint32_t ubo_sz = align_up(16u, DK_UNIFORM_BUF_ALIGNMENT);
            if (alloc_upload(ubo_sz, DK_UNIFORM_BUF_ALIGNMENT, &ubo_cpu, &ubo_gpu) != 0xFFFFFFFFu) {
                float dims[4] = {
                    static_cast<float>(src_pw), static_cast<float>(src_ph),
                    1.0f / static_cast<float>(src_pw), 1.0f / static_cast<float>(src_ph)
                };
                memcpy(ubo_cpu, dims, sizeof(dims));
                dkCmdBufBindUniformBuffer(g_dk.cmdbuf, DkStage_Fragment, 0, ubo_gpu, ubo_sz);
            } else {
                use_fsr = false;
            }
        }
        DkShader const* sh[2] = { &g_dk.blit_vs, use_fsr ? &g_dk.fsr_fs : &g_dk.blit_fs };
        dkCmdBufBindShaders(g_dk.cmdbuf, DkStageFlag_Vertex | DkStageFlag_Fragment, sh, 2);

        DkRasterizerState ras; dkRasterizerStateDefaults(&ras); ras.cullMode = DkFace_None;
        DkColorState cs; dkColorStateDefaults(&cs);
        DkColorWriteState cws; dkColorWriteStateDefaults(&cws);
        DkDepthStencilState ds; dkDepthStencilStateDefaults(&ds);
        ds.depthTestEnable = false; ds.depthWriteEnable = false;
        dkCmdBufBindRasterizerState(g_dk.cmdbuf, &ras);
        dkCmdBufBindColorState(g_dk.cmdbuf, &cs);
        dkCmdBufBindColorWriteState(g_dk.cmdbuf, &cws);
        dkCmdBufBindDepthStencilState(g_dk.cmdbuf, &ds);

        dkCmdBufBindVtxAttribState(g_dk.cmdbuf, nullptr, 0);
        dkCmdBufBindVtxBufferState(g_dk.cmdbuf, nullptr, 0);
        DkResHandle th = dkMakeTextureHandle(src_obj.desc_idx, g_dk.dummy_smp_idx);
        dkCmdBufBindTexture(g_dk.cmdbuf, DkStage_Fragment, 0, th);
        dkCmdBufDraw(g_dk.cmdbuf, DkPrimitive_TriangleStrip, 4, 1, 0, 0);
    }

    draw_sysutil_ui_locked(sv);
    update_and_draw_fps_hud_locked(sv);

    const uint32_t fslot = g_dk.cur_slot;
    flush_upload_cpu_cache_locked();
    dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_Fragments, 0);
    dkCmdBufSignalFence(g_dk.cmdbuf, &g_dk.fence[fslot], true);
    DkCmdList list = dkCmdBufFinishList(g_dk.cmdbuf);
    dkQueueSubmitCommands(g_dk.queue, list);
    dkQueueFlush(g_dk.queue);
    dkQueuePresentImage(g_dk.queue, g_dk.swapchain, slot);
    g_dk.fence_pending[fslot] = true;
    g_dk.cur_slot = (fslot + 1u) % kFrameSlots;
    g_dk.cmd_recording_active = false;

    const uint64_t pnow = armTicksToNs(armGetSystemTick());
    g_dk.dyn_last_frame_draws = g_dk.dyn_frame_draws_cur;
    g_dk.dyn_last_frame_verts = g_dk.dyn_frame_verts_cur;
    g_dk.dyn_frame_draws_cur = 0;
    g_dk.dyn_frame_verts_cur = 0;
    g_dk.perf_pres++;
    g_dk.perf_pres_ns += pnow - pt0;
    if (!g_dk.perf_last_ns) g_dk.perf_last_ns = pnow;
    else if (pnow - g_dk.perf_last_ns >= 1000000000ULL) {
        fprintf(stderr,
                "[PERF-DK] pres=%u pres_ms=%.1f acq_ms=%.1f fence_ms=%.1f flush=%u(%u,%u,%u,%u) flush_ms=%.1f "
                "draws=%u verts=%u draw_ms=%.1f up_MB=%.2f ubo_skips=%u st_skips=%u vbo=%u/%u/%u bar=%u(%u,%u,%u)/%u cp=%u sn=%u tu=%u\n",
                g_dk.perf_pres,
                double(g_dk.perf_pres_ns) / 1000000.0,
                double(g_dk.perf_acq_ns) / 1000000.0,
                double(g_dk.perf_fence_ns) / 1000000.0,
                g_dk.perf_flushes,
                g_dk.perf_flush_reasons[0], g_dk.perf_flush_reasons[1],
                g_dk.perf_flush_reasons[2], g_dk.perf_flush_reasons[3],
                double(g_dk.perf_flush_ns) / 1000000.0,
                g_dk.perf_draws,
                g_dk.perf_verts,
                double(g_dk.perf_draw_ns) / 1000000.0,
                double(g_dk.perf_vbytes + g_dk.perf_ubytes) / (1024.0 * 1024.0),
                g_dk.perf_ubo_skips,
                g_dk.perf_state_skips,
                g_dk.perf_vbo_hits, g_dk.perf_vbo_first, g_dk.perf_vbo_admit,
                g_dk.perf_bar_tex, g_dk.perf_bar_tex_d, g_dk.perf_bar_tex_s, g_dk.perf_bar_tex_c, g_dk.perf_bar_rt,
                g_dk.perf_copies, g_dk.perf_snaps, g_dk.perf_tex_ups);
        g_dk.perf_last_ns = pnow;
        g_dk.perf_draw_ns = g_dk.perf_flush_ns = g_dk.perf_fence_ns = g_dk.perf_acq_ns = g_dk.perf_pres_ns = 0;
        g_dk.perf_vbytes = g_dk.perf_ubytes = 0;
        g_dk.perf_draws = g_dk.perf_verts = g_dk.perf_flushes = g_dk.perf_pres = 0;
        g_dk.perf_ubo_skips = g_dk.perf_state_skips = 0;
        memset(g_dk.perf_flush_reasons, 0, sizeof(g_dk.perf_flush_reasons));
        g_dk.perf_vbo_hits = g_dk.perf_vbo_first = g_dk.perf_vbo_admit = 0;
        g_dk.perf_bar_tex = g_dk.perf_bar_tex_d = g_dk.perf_bar_tex_s = g_dk.perf_bar_tex_c = 0;
        g_dk.perf_bar_rt = g_dk.perf_copies = g_dk.perf_snaps = g_dk.perf_tex_ups = 0;
    }
}

void apply_dyn_tier_locked(uint32_t new_tier);

void dk_be_present(void*, u32 surface)
{
    bool resized = false;
    {
        std::lock_guard<std::mutex> lk(g_dk.mu);
        present_surface_locked(surface);
        if (g_dk.dyn_target_tier != g_dk.dyn_tier) {
            ensure_cmd_recording();
            apply_dyn_tier_locked(g_dk.dyn_target_tier);
            resized = true;
        }
    }
    if (resized) {
        rsx_draw_engine_on_target_resize();
    }
}

void dk_be_readback(void*, u32 surface, u32 x, u32 y, u32 w, u32 h, void* out, u32 out_pitch)
{
    std::lock_guard<std::mutex> lk(g_dk.mu);
    if (!surface || surface >= kMaxObjs || !out || !w || !h || !out_pitch) return;
    ensure_cmd_recording();
    DkObj& o = g_dk.objs[surface];
    if (o.kind != OBJ_COLOR || x + w > o.w || y + h > o.h) return;
    const uint32_t pw = o.phys_w ? o.phys_w : o.w;
    const uint32_t ph = o.phys_h ? o.phys_h : o.h;
    uint32_t rx = x, ry = y, rw = w, rh = h;
    scale_rect_to_phys(x, y, w, h, o.w, o.h, pw, ph, rx, ry, rw, rh);
    if (!rw || !rh) {
        for (uint32_t r = 0; r < h; r++) memset(static_cast<uint8_t*>(out) + r * out_pitch, 0, w * o.bpp);
        return;
    }
    uint32_t tight = rw * o.bpp;
    uint32_t need = align_up(tight * rh, DK_MEMBLOCK_ALIGNMENT);
    if (!g_dk.readback_mem || g_dk.readback_size < need) {
        if (g_dk.readback_mem) dkMemBlockDestroy(g_dk.readback_mem);
        DkMemBlockMaker rmm;
        dkMemBlockMakerDefaults(&rmm, g_dk.device, need);
        rmm.flags = DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached;
        g_dk.readback_mem = dkMemBlockCreate(&rmm);
        g_dk.readback_size = g_dk.readback_mem ? need : 0u;
    }
    if (!g_dk.readback_mem) return;
    void* cpu = dkMemBlockGetCpuAddr(g_dk.readback_mem);
    DkGpuAddr gpu = dkMemBlockGetGpuAddr(g_dk.readback_mem);
    if (g_dk.pending_rt_write) {
        dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_Primitives, DkInvalidateFlags_L2Cache);
    }
    DkCopyBuf dst{gpu, 0, 0};
    DkImageRect rect{rx, ry, 0, rw, rh, 1};
    dkCmdBufCopyImageToBuffer(g_dk.cmdbuf, &o.view, &rect, &dst, 0);
    g_dk.cmd_dirty = true;
    flush_sync(1u);
    if (rw == w && rh == h) {
        for (uint32_t r = 0; r < h; r++) {
            memcpy(static_cast<uint8_t*>(out) + r * out_pitch,
                   static_cast<const uint8_t*>(cpu) + r * tight, tight);
        }
    } else {
        const uint32_t bpp = o.bpp;
        for (uint32_t r = 0; r < h; r++) {
            const uint8_t* srow = static_cast<const uint8_t*>(cpu) + (r * rh / h) * tight;
            uint8_t* drow = static_cast<uint8_t*>(out) + r * out_pitch;
            for (uint32_t c = 0; c < w; c++) {
                memcpy(drow + c * bpp, srow + (c * rw / w) * bpp, bpp);
            }
        }
    }
}

u32 dk_be_color_snapshot(void*, u32 surface)
{
    if (!surface || surface >= kMaxObjs) return 0;
    DkObj& src = g_dk.objs[surface];
    if (src.kind != OBJ_COLOR) return 0;
    ensure_cmd_recording();

    const uint32_t sw = src.phys_w ? src.phys_w : src.w;
    const uint32_t sh = src.phys_h ? src.phys_h : src.h;
    uint32_t hd = src.snapshot_hd;
    if (!hd || hd >= kMaxObjs || g_dk.objs[hd].kind != OBJ_COLOR ||
        !g_dk.objs[hd].snapshot || g_dk.objs[hd].parent_surface != surface ||
        g_dk.objs[hd].w != src.w || g_dk.objs[hd].h != src.h ||
        g_dk.objs[hd].phys_w != sw || g_dk.objs[hd].phys_h != sh ||
        g_dk.objs[hd].fmt != src.fmt) {
        if (hd && hd < kMaxObjs && g_dk.objs[hd].kind != OBJ_NONE &&
            g_dk.objs[hd].snapshot && g_dk.objs[hd].parent_surface == surface) {
            release_obj_locked(hd);
        }
        src.snapshot_hd = 0;
        hd = alloc_obj();
        uint32_t did = alloc_img_desc();
        if (!hd || !did) {
            if (did) free_img_desc(did);
            return 0;
        }

        DkImageLayoutMaker lm;
        dkImageLayoutMakerDefaults(&lm, g_dk.device);
        lm.type = DkImageType_2D;
        lm.flags = DkImageFlags_Usage2DEngine | (src.dyn_scalable ? 0u : hw_compress_flag(src.fmt));
        lm.format = src.fmt;
        lm.dimensions[0] = sw;
        lm.dimensions[1] = sh;
        DkImageLayout layout;
        dkImageLayoutInitialize(&layout, &lm);

        uint32_t sz = align_up(static_cast<uint32_t>(dkImageLayoutGetSize(&layout)), DK_MEMBLOCK_ALIGNMENT);
        DkMemBlockMaker mm;
        dkMemBlockMakerDefaults(&mm, g_dk.device, sz);
        mm.flags = DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image | DkMemBlockFlags_ZeroFillInit;
        DkMemBlock mem = dkMemBlockCreate(&mm);
        if (!mem) {
            free_img_desc(did);
            return 0;
        }

        DkObj& dst = g_dk.objs[hd];
        dst = DkObj{};
        dst.kind = OBJ_COLOR;
        dst.snapshot = true;
        dst.parent_surface = surface;
        dst.mem = mem;
        dst.fmt = src.fmt;
        dst.be_fmt = src.be_fmt;
        dst.w = src.w; dst.h = src.h; dst.bpp = src.bpp;
        dst.phys_w = sw; dst.phys_h = sh;
        dst.dyn_scalable = src.dyn_scalable;
        dst.desc_idx = did;

        dkImageInitialize(&dst.img, &layout, mem, 0);
        dkImageViewDefaults(&dst.view, &dst.img);
        dkImageDescriptorInitialize(&g_dk.img_descs[did], &dst.view, false, false);
        dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_None, DkInvalidateFlags_Descriptors);
        src.snapshot_hd = hd;
    }

    DkObj& dst = g_dk.objs[hd];
    if (src.dirty_write) {
        dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_Fragments, DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache);
        mark_all_clean();
        src.dirty_write = false;
    }
    DkImageRect rect{0, 0, 0, sw, sh, 1};
    dkCmdBufCopyImage(g_dk.cmdbuf, &src.view, &rect, &dst.view, &rect, 0);
    dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_Full, DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache);
    dst.write_seq++;
    g_dk.slot_diag[g_dk.cur_slot].color_snaps++;
    g_dk.perf_snaps++;
    g_dk.cmd_dirty = true;
    return hd;
}

int dk_be_surface_blit(void*, u32 dst_surface, u32 dst_x, u32 dst_y,
                       u32 src_surface, u32 src_x, u32 src_y,
                       u32 w, u32 h)
{
    if (!w || !h || !dst_surface || dst_surface >= kMaxObjs ||
        !src_surface || src_surface >= kMaxObjs || dst_surface == src_surface)
        return 0;
    DkObj& dst = g_dk.objs[dst_surface];
    DkObj& src = g_dk.objs[src_surface];
    if (dst.kind != OBJ_COLOR || src.kind != OBJ_COLOR) return 0;
    if (src.fmt != dst.fmt) return 0;
    if (src_x + w > src.w || src_y + h > src.h) return 0;
    if (dst_x + w > dst.w || dst_y + h > dst.h) return 0;

    ensure_cmd_recording();
    if (src.dirty_write) {
        dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_Fragments, DkInvalidateFlags_L2Cache | DkInvalidateFlags_Image);
        mark_all_clean();
        src.dirty_write = false;
    }
    uint32_t sx = src_x, sy = src_y, sw = w, sh = h;
    uint32_t dx = dst_x, dy = dst_y, dw = w, dh = h;
    scale_rect_to_phys(src_x, src_y, w, h, src.w, src.h,
                       src.phys_w ? src.phys_w : src.w, src.phys_h ? src.phys_h : src.h,
                       sx, sy, sw, sh);
    scale_rect_to_phys(dst_x, dst_y, w, h, dst.w, dst.h,
                       dst.phys_w ? dst.phys_w : dst.w, dst.phys_h ? dst.phys_h : dst.h,
                       dx, dy, dw, dh);
    if (!sw || !sh || !dw || !dh) return 1;
    DkImageRect srect{sx, sy, 0, sw, sh, 1};
    DkImageRect drect{dx, dy, 0, dw, dh, 1};
    const bool same_comp = (src.dyn_scalable == dst.dyn_scalable);
    if (same_comp && sw == dw && sh == dh) {
        dkCmdBufCopyImage(g_dk.cmdbuf, &src.view, &srect, &dst.view, &drect, 0);
        dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_Full, DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache);
    } else if (same_comp) {
        dkCmdBufBlitImage(g_dk.cmdbuf, &src.view, &srect, &dst.view, &drect, DkBlitFlag_FilterLinear, 0);
        dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_Full, DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache);
    } else if (dst.can_render && g_dk.blit_ready && g_dk.copy_rgba_ready && src.desc_idx) {
        const DkImageView* tv = &dst.view;
        g_dk.dbg_rt_site = "surface_blit"; g_dk.dbg_rt_hd = dst_surface; g_dk.dbg_z_hd = 0;
        dkCmdBufBindRenderTargets(g_dk.cmdbuf, &tv, 1, nullptr);
        DkViewport bvp{float(dx), float(dy), float(dw), float(dh), 0.0f, 1.0f};
        DkScissor bsc{dx, dy, dw, dh};
        dkCmdBufSetViewports(g_dk.cmdbuf, 0, &bvp, 1);
        dkCmdBufSetScissors(g_dk.cmdbuf, 0, &bsc, 1);
        DkShader const* sh_pair[2] = { &g_dk.blit_vs, &g_dk.copy_rgba_fs };
        dkCmdBufBindShaders(g_dk.cmdbuf, DkStageFlag_Vertex | DkStageFlag_Fragment, sh_pair, 2);
        DkRasterizerState ras; dkRasterizerStateDefaults(&ras); ras.cullMode = DkFace_None;
        DkColorState cs; dkColorStateDefaults(&cs);
        DkColorWriteState cws; dkColorWriteStateDefaults(&cws);
        DkDepthStencilState ds; dkDepthStencilStateDefaults(&ds);
        ds.depthTestEnable = false; ds.depthWriteEnable = false;
        dkCmdBufBindRasterizerState(g_dk.cmdbuf, &ras);
        dkCmdBufBindColorState(g_dk.cmdbuf, &cs);
        dkCmdBufBindColorWriteState(g_dk.cmdbuf, &cws);
        dkCmdBufBindDepthStencilState(g_dk.cmdbuf, &ds);
        dkCmdBufBindVtxAttribState(g_dk.cmdbuf, nullptr, 0);
        dkCmdBufBindVtxBufferState(g_dk.cmdbuf, nullptr, 0);
        DkResHandle th = dkMakeTextureHandle(src.desc_idx, g_dk.dummy_smp_idx);
        dkCmdBufBindTexture(g_dk.cmdbuf, DkStage_Fragment, 0, th);
        dkCmdBufDraw(g_dk.cmdbuf, DkPrimitive_TriangleStrip, 4, 1, 0, 0);
        dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_Fragments, DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache);
        invalidate_draw_state_cache();
    } else {
        return 0;
    }
    mark_all_clean();
    dst.dirty_write = false;
    dst.write_seq++;
    g_dk.slot_diag[g_dk.cur_slot].surface_blits++;
    g_dk.perf_copies++;
    g_dk.cmd_dirty = true;
    return 1;
}

void apply_dyn_tier_locked(uint32_t new_tier)
{
    new_tier = std::min(new_tier, kMaxDynTier);
    if (new_tier == g_dk.dyn_tier) return;

    ensure_cmd_recording();
    g_dk.slot_diag[g_dk.cur_slot].dyn_resizes++;
    g_dk.dyn_tier = new_tier;
    const uint32_t limit = std::min(g_dk.max_obj_idx + 1u, kMaxObjs);

    struct OldRes {
        DkMemBlock mem;
        uint32_t   desc_idx;
    };
    struct ColorPreserve {
        uint32_t obj_idx;
        uint32_t old_did;
    };
    std::vector<OldRes> trash;
    std::vector<ColorPreserve> preserves;

    // Drain prior GPU work on old surfaces before sampling or releasing descriptors.
    dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_Full,
                    DkInvalidateFlags_Descriptors | DkInvalidateFlags_Image |
                    DkInvalidateFlags_L2Cache | DkInvalidateFlags_Zcull);

    auto alloc_img_mem = [](const DkObj& o, uint32_t max_w, uint32_t max_h, uint32_t flags) -> DkMemBlock {
        DkImageLayoutMaker mlm;
        dkImageLayoutMakerDefaults(&mlm, g_dk.device);
        mlm.type = DkImageType_2D;
        mlm.flags = flags;
        mlm.format = o.fmt;
        mlm.dimensions[0] = max_w;
        mlm.dimensions[1] = max_h;
        DkImageLayout max_layout;
        dkImageLayoutInitialize(&max_layout, &mlm);
        const uint32_t sz = align_up(static_cast<uint32_t>(dkImageLayoutGetSize(&max_layout)), DK_MEMBLOCK_ALIGNMENT);
        DkMemBlockMaker mm;
        dkMemBlockMakerDefaults(&mm, g_dk.device, sz);
        mm.flags = DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image | DkMemBlockFlags_ZeroFillInit;
        return dkMemBlockCreate(&mm);
    };

    const bool can_3d = (g_dk.blit_ready && g_dk.copy_rgba_ready);
    for (uint32_t i = 1; i < limit; i++) {
        DkObj& o = g_dk.objs[i];
        if (!o.dyn_scalable || !o.mem || o.snapshot) continue;
        if (o.kind != OBJ_COLOR && o.kind != OBJ_DEPTH) continue;
        const uint32_t old_pw = o.phys_w ? o.phys_w : o.w;
        const uint32_t old_ph = o.phys_h ? o.phys_h : o.h;
        uint32_t new_pw = o.w, new_ph = o.h;
        compute_dyn_phys(o.w, o.h, new_tier, new_pw, new_ph);
        if (old_pw == new_pw && old_ph == new_ph) continue;

        const uint32_t flags = (o.kind == OBJ_COLOR)
            ? (DkImageFlags_UsageRender | DkImageFlags_Usage2DEngine)
            : DkImageFlags_UsageRender;
        DkMemBlock fresh = alloc_img_mem(o, o.w, o.h, flags);
        if (!fresh) continue;

        const uint32_t old_did = o.desc_idx;
        uint32_t new_did = old_did;
        if (old_did) {
            uint32_t nd = alloc_img_desc();
            if (nd) {
                new_did = nd;
                trash.push_back({ o.mem, old_did });
                if (o.kind == OBJ_COLOR && o.write_seq > 0u && can_3d) {
                    preserves.push_back({ i, old_did });
                }
            } else {
                trash.push_back({ o.mem, 0u });
            }
        } else {
            trash.push_back({ o.mem, 0u });
        }

        o.mem = fresh;
        o.desc_idx = new_did;
        o.phys_w = new_pw;
        o.phys_h = new_ph;

        DkImageLayoutMaker lm;
        dkImageLayoutMakerDefaults(&lm, g_dk.device);
        lm.type = DkImageType_2D;
        lm.flags = flags;
        lm.format = o.fmt;
        lm.dimensions[0] = o.phys_w;
        lm.dimensions[1] = o.phys_h;
        DkImageLayout layout;
        dkImageLayoutInitialize(&layout, &lm);

        dkImageInitialize(&o.img, &layout, o.mem, 0);
        dkImageViewDefaults(&o.view, &o.img);
        if (o.desc_idx) {
            if (o.kind == OBJ_DEPTH) {
                DkImageView sv = o.view;
                sv.dsSource = DkDsSource_Depth;
                sv.swizzle[0] = DkImageSwizzle_Red;
                sv.swizzle[1] = DkImageSwizzle_Red;
                sv.swizzle[2] = DkImageSwizzle_Red;
                sv.swizzle[3] = DkImageSwizzle_Red;
                dkImageDescriptorInitialize(&g_dk.img_descs[o.desc_idx], &sv, false, false);
            } else {
                dkImageDescriptorInitialize(&g_dk.img_descs[o.desc_idx], &o.view, false, false);
            }
        }
        if (o.kind == OBJ_COLOR) {
            const DkImageView* tv = &o.view;
            g_dk.dbg_rt_site = "dyn_clear_c"; g_dk.dbg_rt_hd = i; g_dk.dbg_z_hd = 0;
            dkCmdBufBindRenderTargets(g_dk.cmdbuf, &tv, 1, nullptr);
            DkScissor csc{0u, 0u, o.phys_w, o.phys_h};
            dkCmdBufSetScissors(g_dk.cmdbuf, 0, &csc, 1);
            dkCmdBufClearColorFloat(g_dk.cmdbuf, 0, DkColorMask_RGBA, 0.0f, 0.0f, 0.0f, 0.0f);
            o.dirty_write = false;
            g_dk.cmd_dirty = true;
        } else if (o.kind == OBJ_DEPTH) {
            g_dk.dbg_rt_site = "dyn_clear_z"; g_dk.dbg_rt_hd = 0; g_dk.dbg_z_hd = i;
            dkCmdBufBindRenderTargets(g_dk.cmdbuf, nullptr, 0, &o.view);
            DkScissor dsc{0u, 0u, o.phys_w, o.phys_h};
            dkCmdBufSetScissors(g_dk.cmdbuf, 0, &dsc, 1);
            dkCmdBufClearDepthStencil(g_dk.cmdbuf, true, 1.0f, 0xFFu, 0);
            o.dirty_write = false;
            g_dk.cmd_dirty = true;
        }
    }

    if (!preserves.empty()) {
        dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_Full,
                        DkInvalidateFlags_Descriptors | DkInvalidateFlags_Image | DkInvalidateFlags_L2Cache);
        DkShader const* sh[2] = { &g_dk.blit_vs, &g_dk.copy_rgba_fs };
        dkCmdBufBindShaders(g_dk.cmdbuf, DkStageFlag_Vertex | DkStageFlag_Fragment, sh, 2);
        DkRasterizerState ras; dkRasterizerStateDefaults(&ras); ras.cullMode = DkFace_None;
        DkColorState cs; dkColorStateDefaults(&cs);
        DkColorWriteState cws; dkColorWriteStateDefaults(&cws);
        DkDepthStencilState ds; dkDepthStencilStateDefaults(&ds);
        ds.depthTestEnable = false; ds.depthWriteEnable = false;
        dkCmdBufBindRasterizerState(g_dk.cmdbuf, &ras);
        dkCmdBufBindColorState(g_dk.cmdbuf, &cs);
        dkCmdBufBindColorWriteState(g_dk.cmdbuf, &cws);
        dkCmdBufBindDepthStencilState(g_dk.cmdbuf, &ds);
        dkCmdBufBindVtxAttribState(g_dk.cmdbuf, nullptr, 0);
        dkCmdBufBindVtxBufferState(g_dk.cmdbuf, nullptr, 0);

        for (const auto& pr : preserves) {
            DkObj& o = g_dk.objs[pr.obj_idx];
            const DkImageView* tv = &o.view;
            g_dk.dbg_rt_site = "dyn_preserve"; g_dk.dbg_rt_hd = pr.obj_idx; g_dk.dbg_z_hd = 0;
            dkCmdBufBindRenderTargets(g_dk.cmdbuf, &tv, 1, nullptr);
            DkViewport dvp{0.0f, 0.0f, float(o.phys_w), float(o.phys_h), 0.0f, 1.0f};
            DkScissor dsc{0u, 0u, o.phys_w, o.phys_h};
            dkCmdBufSetViewports(g_dk.cmdbuf, 0, &dvp, 1);
            dkCmdBufSetScissors(g_dk.cmdbuf, 0, &dsc, 1);
            DkResHandle th = dkMakeTextureHandle(pr.old_did, g_dk.dummy_smp_idx);
            dkCmdBufBindTexture(g_dk.cmdbuf, DkStage_Fragment, 0, th);
            dkCmdBufDraw(g_dk.cmdbuf, DkPrimitive_TriangleStrip, 4, 1, 0, 0);
            o.dirty_write = false;
            o.write_seq++;
        }
        g_dk.cmd_dirty = true;
    }

    for (uint32_t i = 1; i < limit; i++) {
        DkObj& o = g_dk.objs[i];
        if (o.kind == OBJ_VIEW) {
            const uint32_t p = o.parent_surface;
            if (!p || p >= kMaxObjs) continue;
            const DkObj& src = g_dk.objs[p];
            if (!src.dyn_scalable || src.kind != OBJ_COLOR) continue;
            o.phys_w = src.phys_w;
            o.phys_h = src.phys_h;
            o.dyn_scalable = true;
            o.view = src.view;
            apply_rsx_swizzle(o.view, o.remap, o.rsx_fmt);
            if (o.desc_idx) {
                uint32_t nd = alloc_img_desc();
                if (nd) {
                    trash.push_back({ nullptr, o.desc_idx });
                    o.desc_idx = nd;
                }
                dkImageDescriptorInitialize(&g_dk.img_descs[o.desc_idx], &o.view, false, false);
            }
        } else if (o.kind == OBJ_SUBVIEW && o.dyn_scalable && o.mem) {
            const uint32_t p = o.parent_surface;
            if (!p || p >= kMaxObjs) continue;
            const DkObj& src = g_dk.objs[p];
            if (src.kind != OBJ_COLOR || !src.w || !src.h) continue;
            const uint32_t spw = src.phys_w ? src.phys_w : src.w;
            const uint32_t sph = src.phys_h ? src.phys_h : src.h;
            const uint32_t sw = std::max(1u, o.w * spw / src.w);
            const uint32_t sh = std::max(1u, o.h * sph / src.h);
            DkMemBlock fresh = alloc_img_mem(o, o.w, o.h, DkImageFlags_Usage2DEngine);
            if (fresh) {
                const uint32_t old_did = o.desc_idx;
                const uint32_t nd = old_did ? alloc_img_desc() : 0u;
                trash.push_back({ o.mem, nd ? old_did : 0u });
                o.mem = fresh;
                if (nd) o.desc_idx = nd;
                o.phys_w = sw;
                o.phys_h = sh;
                DkImageLayoutMaker lm;
                dkImageLayoutMakerDefaults(&lm, g_dk.device);
                lm.type = DkImageType_2D;
                lm.flags = DkImageFlags_Usage2DEngine;
                lm.format = o.fmt;
                lm.dimensions[0] = sw;
                lm.dimensions[1] = sh;
                DkImageLayout layout;
                dkImageLayoutInitialize(&layout, &lm);
                dkImageInitialize(&o.img, &layout, o.mem, 0);
                dkImageViewDefaults(&o.view, &o.img);
                apply_rsx_swizzle(o.view, o.remap, o.rsx_fmt);
                if (o.desc_idx) {
                    dkImageDescriptorInitialize(&g_dk.img_descs[o.desc_idx], &o.view, false, false);
                }
            }
            o.subview_copied_seq = 0;
        }
    }

    dkCmdBufBarrier(g_dk.cmdbuf, DkBarrier_Full,
                    DkInvalidateFlags_Descriptors | DkInvalidateFlags_Image |
                    DkInvalidateFlags_L2Cache | DkInvalidateFlags_Zcull);
    g_dk.dyn_need_desc_inv = true;
    g_dk.cmd_dirty = true;
    flush_sync(4u);

    for (const auto& tr : trash) {
        if (tr.mem) dkMemBlockDestroy(tr.mem);
        if (tr.desc_idx) free_img_desc(tr.desc_idx);
    }
    if (g_dk.dyn_stage_mem) {
        dkMemBlockDestroy(g_dk.dyn_stage_mem);
        g_dk.dyn_stage_mem = nullptr;
        g_dk.dyn_stage_size = 0;
    }

    ensure_cmd_recording();
    invalidate_draw_state_cache();
    g_dk.dyn_fence_ema_ms = 0.0f;
    g_dk.dyn_frame_ema_ms = 33.3f;
    g_dk.dyn_down_streak = 0u;
    g_dk.dyn_up_streak = 0u;
    g_dk.dyn_cooldown = 10u;
    g_dk.dyn_last_fence_ns = g_dk.perf_fence_ns;
    g_dk.dyn_last_pres_ns = armTicksToNs(armGetSystemTick());
    uint32_t tw = 1280u, th = 720u;
    compute_dyn_phys(1280u, 720u, new_tier, tw, th);
    fprintf(stderr, "[DYNRES] tier=%u (%ux%u) fence=%.2f fails=%u hold=%u draws=%u\n",
            new_tier, tw, th, g_dk.dyn_last_sample_fence_ms,
            g_dk.dyn_up_fails, g_dk.dyn_up_hold, g_dk.dyn_last_frame_draws);
}

const rsx_draw_backend g_dk_draw_backend = {
    nullptr,
    dk_be_init,
    dk_be_shutdown,
    dk_be_submit_and_wait,
    dk_be_texture_create,
    dk_be_texture_upload,
    dk_be_texture_release,
    dk_be_color_target_create,
    dk_be_color_target_release,
    dk_be_color_target_write,
    dk_be_surface_view,
    dk_be_depth_target_create,
    dk_be_depth_target_release,
    dk_be_depth_snapshot,
    dk_be_pipeline_create,
    dk_be_pipeline_release,
    dk_be_bind_targets,
    dk_be_bind_pipeline,
    dk_be_bind_vs_constants,
    dk_be_bind_ps_constants,
    dk_be_bind_textures,
    dk_be_bind_vertex_textures,
    dk_be_set_viewport,
    dk_be_set_scissor,
    dk_be_set_stencil_ref,
    dk_be_set_depth_bounds,
    dk_be_set_blend_color,
    dk_be_set_depth_bias,
    dk_be_draw,
    dk_be_clear_color,
    dk_be_clear_depth_stencil,
    dk_be_present,
    dk_be_readback,
    nullptr, /* depth_readback */
    dk_be_color_snapshot,
    nullptr, /* texture_create_3d */
    nullptr, /* texture_upload_3d */
    1,       /* texture_upload_ordered */
    dk_be_depth_as_color,
    dk_be_clear_color_rect,
    dk_be_clear_depth_stencil_rect,
    nullptr, /* depth_snapshot_into */
    dk_be_surface_subview,
    dk_be_draw_cached,
    dk_be_surface_blit,
    dk_be_draw_begin_upload,
    dk_be_draw_commit_upload,
    dk_be_texture_begin_upload,
    dk_be_texture_commit_upload,
    dk_be_draw_begin_upload_compact,
};

constexpr const char kBlitVsGlsl[] = R"(#version 460
layout(location = 0) out vec2 v_uv;
void main() {
    vec2 p = vec2(float(gl_VertexID & 1), float((gl_VertexID >> 1) & 1));
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
    v_uv = vec2(p.x, 1.0 - p.y);
}
)";

constexpr const char kBlitFsGlsl[] = R"(#version 460
layout(binding = 0) uniform sampler2D u_tex;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_col;
void main() {
    o_col = vec4(texture(u_tex, v_uv).rgb, 1.0);
}
)";

constexpr const char kCopyRgbaFsGlsl[] = R"(#version 460
layout(binding = 0) uniform sampler2D u_tex;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_col;
void main() {
    o_col = texture(u_tex, v_uv);
}
)";

// Lightweight 5-tap hardware-bilinear + AMD CAS (Contrast Adaptive Sharpening).
// Replaces heavy 12-tap EASU which stalled Tegra X1 @ 307 MHz (~19 ms/frame).
constexpr const char kFsrEasuFsGlsl[] = R"(#version 460
layout(binding = 0) uniform sampler2D u_tex;
layout(binding = 0, std140) uniform FsrConsts { vec4 u_dims; };
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_col;
void main() {
    vec2 px = u_dims.zw;
    vec3 c = texture(u_tex, v_uv).rgb;
    vec3 n = texture(u_tex, v_uv + vec2(0.0, -px.y)).rgb;
    vec3 s = texture(u_tex, v_uv + vec2(0.0,  px.y)).rgb;
    vec3 w = texture(u_tex, v_uv + vec2(-px.x, 0.0)).rgb;
    vec3 e = texture(u_tex, v_uv + vec2( px.x, 0.0)).rgb;
    vec3 mn = min(c, min(min(n, s), min(w, e)));
    vec3 mx = max(c, max(max(n, s), max(w, e)));
    vec3 amp = clamp(min(mn, 1.0 - mx) / max(mx, vec3(1e-4)), 0.0, 1.0);
    vec3 wt = sqrt(amp) * -0.16;
    vec3 res = (c + (n + s + w + e) * wt) / (1.0 + 4.0 * wt);
    o_col = vec4(clamp(res, mn, mx), 1.0);
}
)";

constexpr const char kFpsFsGlsl[] = R"(#version 460
layout(binding = 0) uniform sampler2D u_tex;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_col;
void main() {
    o_col = texture(u_tex, v_uv);
}
)";

constexpr const char kDepthCopyFsGlsl[] = R"(#version 460
layout(binding = 0) uniform sampler2D u_depth;
void main() {
    ivec2 sz = textureSize(u_depth, 0);
    ivec2 ip = clamp(ivec2(gl_FragCoord.xy), ivec2(0), sz - ivec2(1));
    gl_FragDepth = texelFetch(u_depth, ip, 0).r;
}
)";

// Pack 24-bit depth [0..1] into RGBA8 bytes matching rsx_texture_decode(A8R8G8B8, argb_as_rgba=0):
// R = Z[15:8], G = Z[7:0], B = 0, A = Z[23:16].
constexpr const char kDepthAsColorFsGlsl[] = R"(#version 460
layout(binding = 0) uniform sampler2D u_depth;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_col;
void main() {
    ivec2 sz = textureSize(u_depth, 0);
    ivec2 ip = clamp(ivec2(gl_FragCoord.xy), ivec2(0), sz - ivec2(1));
    float d = clamp(texelFetch(u_depth, ip, 0).r, 0.0, 1.0);
    uint v = uint(d * 16777215.0 + 0.5);
    o_col = vec4(
        float((v >>  8u) & 0xFFu) / 255.0,
        float( v         & 0xFFu) / 255.0,
        0.0,
        float((v >> 16u) & 0xFFu) / 255.0
    );
}
)";

} // namespace

extern "C" int rsx_deko3d_backend_init(u32 width, u32 height, const char* title)
{
    (void)title;
    if (g_dk.inited) return 0;

    g_dk.width  = width ? width : 1280u;
    g_dk.height = height ? height : 720u;

    if (rsx_dksh_compiler_init() != 0) {
        fprintf(stderr, "[deko3d] shader compiler init failed\n");
        return -1;
    }

    DkDeviceMaker dm;
    dkDeviceMakerDefaults(&dm);
    dm.cbDebug = dk_debug_cb;
    dm.flags = DkDeviceFlags_OriginUpperLeft | DkDeviceFlags_DepthZeroToOne;
    g_dk.device = dkDeviceCreate(&dm);
    if (!g_dk.device) return -1;

    DkQueueMaker qm;
    dkQueueMakerDefaults(&qm, g_dk.device);
    qm.flags = DkQueueFlags_Graphics | DkQueueFlags_HighPrio | DkQueueFlags_EnableZcull;
    qm.commandMemorySize = 1u << 20;
    qm.flushThreshold = qm.commandMemorySize / 8;
    g_dk.queue = dkQueueCreate(&qm);
    if (!g_dk.queue) return -1;

    auto make_block = [](uint32_t size, uint32_t flags) -> DkMemBlock {
        DkMemBlockMaker mm;
        dkMemBlockMakerDefaults(&mm, g_dk.device, align_up(size, DK_MEMBLOCK_ALIGNMENT));
        mm.flags = flags;
        return dkMemBlockCreate(&mm);
    };

    g_dk.upload_cpu_cached = false;
    for (uint32_t i = 0; i < kFrameSlots; i++) {
        g_dk.cmd_mem[i]       = make_block(kCmdMemSize, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached);
        g_dk.upload_mem[i]    = make_block(kUploadMemSize, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached);
        if (!g_dk.upload_mem[i]) {
            g_dk.upload_mem[i] = make_block(kUploadMemSize, DkMemBlockFlags_CpuCached | DkMemBlockFlags_GpuCached);
            if (g_dk.upload_mem[i]) g_dk.upload_cpu_cached = true;
        }
        g_dk.fence_pending[i] = false;
    }
    g_dk.cur_slot = 0;
    g_dk.vbo_cache_mem = make_block(kVboCacheSize, DkMemBlockFlags_CpuCached | DkMemBlockFlags_GpuCached);
    if (g_dk.vbo_cache_mem) {
        g_dk.vbo_cache_cpu_cached = true;
    } else {
        g_dk.vbo_cache_cpu_cached = false;
        g_dk.vbo_cache_mem = make_block(kVboCacheSize, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached);
    }
    g_dk.vbo_cache_used = 0;
    g_dk.vbo_cache_count = 0;
    memset(g_dk.vbo_cache, 0, sizeof(g_dk.vbo_cache));
    if (!g_dk.vbo_cache_mem) {
        fprintf(stderr, "[deko3d] warning: 64MB static VBO cache alloc failed, running without static cache\n");
    }
    g_dk.code_mem   = make_block(kCodeMemSize, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached | DkMemBlockFlags_Code);
    const uint32_t desc_bytes = kMaxImgDescs * sizeof(DkImageDescriptor) + kMaxSmpDescs * sizeof(DkSamplerDescriptor);
    g_dk.desc_mem   = make_block(desc_bytes, DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached);

    bool mem_ok = (g_dk.code_mem != nullptr) && (g_dk.desc_mem != nullptr);
    for (uint32_t i = 0; i < kFrameSlots; i++) {
        mem_ok = mem_ok && g_dk.cmd_mem[i] && g_dk.upload_mem[i];
    }
    if (!mem_ok) {
        fprintf(stderr, "[deko3d] memblock allocation failed\n");
        return -1;
    }

    g_dk.img_descs = static_cast<DkImageDescriptor*>(dkMemBlockGetCpuAddr(g_dk.desc_mem));
    g_dk.smp_descs = reinterpret_cast<DkSamplerDescriptor*>(
        static_cast<uint8_t*>(dkMemBlockGetCpuAddr(g_dk.desc_mem)) + kMaxImgDescs * sizeof(DkImageDescriptor));

    DkCmdBufMaker cbm;
    dkCmdBufMakerDefaults(&cbm, g_dk.device);
    cbm.cbAddMem = add_cmd_mem_cb;
    g_dk.cmdbuf = dkCmdBufCreate(&cbm);
    if (!g_dk.cmdbuf) return -1;

    /* Swapchain */
    DkImageLayoutMaker slm;
    dkImageLayoutMakerDefaults(&slm, g_dk.device);
    slm.type = DkImageType_2D;
    slm.flags = DkImageFlags_UsageRender | DkImageFlags_UsagePresent | DkImageFlags_HwCompression;
    slm.format = DkImageFormat_RGBA8_Unorm;
    slm.dimensions[0] = g_dk.width;
    slm.dimensions[1] = g_dk.height;
    DkImageLayout swap_layout;
    dkImageLayoutInitialize(&swap_layout, &slm);
    uint32_t swap_sz = align_up(static_cast<uint32_t>(dkImageLayoutGetSize(&swap_layout)), DK_MEMBLOCK_ALIGNMENT);

    DkImage const* swap_ptrs[kSwapImages]{};
    for (uint32_t i = 0; i < kSwapImages; i++) {
        g_dk.swap_mem[i] = make_block(swap_sz, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image);
        if (!g_dk.swap_mem[i]) return -1;
        dkImageInitialize(&g_dk.swap_imgs[i], &swap_layout, g_dk.swap_mem[i], 0);
        dkImageViewDefaults(&g_dk.swap_views[i], &g_dk.swap_imgs[i]);
        swap_ptrs[i] = &g_dk.swap_imgs[i];
    }

    DkSwapchainMaker scm;
    dkSwapchainMakerDefaults(&scm, g_dk.device, nwindowGetDefault(), swap_ptrs, kSwapImages);
    g_dk.swapchain = dkSwapchainCreate(&scm);
    if (!g_dk.swapchain) {
        fprintf(stderr, "[deko3d] dkSwapchainCreate failed\n");
        return -1;
    }
    dkSwapchainSetSwapInterval(g_dk.swapchain, 1);

    g_dk.inited = true;
    g_dk.free_img_descs.clear();
    g_dk.next_img_desc = 1;
    g_dk.next_smp_desc = 1;
    begin_cmd_recording();

    /* Default sampler & dummy 1x1 texture */
    DkSampler dsmp;
    dkSamplerDefaults(&dsmp);
    dsmp.minFilter = dsmp.magFilter = DkFilter_Linear;
    dsmp.wrapMode[0] = dsmp.wrapMode[1] = DkWrapMode_ClampToEdge;
    g_dk.dummy_smp_idx = alloc_smp_desc();
    dkSamplerDescriptorInitialize(&g_dk.smp_descs[g_dk.dummy_smp_idx], &dsmp);

    /* Compile present blit shaders */
    std::vector<uint8_t> bvs, bfs, cfs, efs, ffs;
    std::string blog;
    if (rsx_dksh_compile_glsl(RSX_DKSH_STAGE_VERTEX, kBlitVsGlsl, bvs, blog) &&
        rsx_dksh_compile_glsl(RSX_DKSH_STAGE_FRAGMENT, kBlitFsGlsl, bfs, blog)) {
        g_dk.blit_ready = load_dksh_shader(g_dk.blit_vs, bvs) && load_dksh_shader(g_dk.blit_fs, bfs);
    } else {
        fprintf(stderr, "[deko3d] blit shader compile failed: %s\n", blog.c_str());
    }
    if (g_dk.blit_ready && rsx_dksh_compile_glsl(RSX_DKSH_STAGE_FRAGMENT, kCopyRgbaFsGlsl, cfs, blog)) {
        g_dk.copy_rgba_ready = load_dksh_shader(g_dk.copy_rgba_fs, cfs);
    } else if (g_dk.blit_ready) {
        fprintf(stderr, "[deko3d] copy_rgba shader compile failed: %s\n", blog.c_str());
    }
    if (g_dk.blit_ready && rsx_dksh_compile_glsl(RSX_DKSH_STAGE_FRAGMENT, kFsrEasuFsGlsl, efs, blog)) {
        g_dk.fsr_ready = load_dksh_shader(g_dk.fsr_fs, efs);
    } else if (g_dk.blit_ready) {
        fprintf(stderr, "[deko3d] fsr easu shader compile failed: %s\n", blog.c_str());
    }
    {
        std::vector<uint8_t> dcpf;
        if (g_dk.blit_ready && rsx_dksh_compile_glsl(RSX_DKSH_STAGE_FRAGMENT, kDepthCopyFsGlsl, dcpf, blog)) {
            g_dk.depth_copy_ready = load_dksh_shader(g_dk.depth_copy_fs, dcpf);
        } else if (g_dk.blit_ready) {
            fprintf(stderr, "[deko3d] depth_copy shader compile failed: %s\n", blog.c_str());
        }
    }
    {
        std::vector<uint8_t> dcf;
        if (g_dk.blit_ready && rsx_dksh_compile_glsl(RSX_DKSH_STAGE_FRAGMENT, kDepthAsColorFsGlsl, dcf, blog)) {
            g_dk.depth_color_ready = load_dksh_shader(g_dk.depth_color_fs, dcf);
        } else if (g_dk.blit_ready) {
            fprintf(stderr, "[deko3d] depth_as_color shader compile failed: %s\n", blog.c_str());
        }
    }

    if (rsx_dksh_compile_glsl(RSX_DKSH_STAGE_FRAGMENT, kFpsFsGlsl, ffs, blog)) {
        DkImageLayoutMaker flm;
        dkImageLayoutMakerDefaults(&flm, g_dk.device);
        flm.type = DkImageType_2D;
        flm.flags = DkImageFlags_Usage2DEngine;
        flm.format = DkImageFormat_RGBA8_Unorm;
        flm.dimensions[0] = kFpsHudW;
        flm.dimensions[1] = kFpsHudH;
        DkImageLayout flayout;
        dkImageLayoutInitialize(&flayout, &flm);
        uint32_t fsz = align_up(static_cast<uint32_t>(dkImageLayoutGetSize(&flayout)), DK_MEMBLOCK_ALIGNMENT);
        g_dk.fps_mem = make_block(fsz, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image | DkMemBlockFlags_ZeroFillInit);
        g_dk.fps_desc_idx = alloc_img_desc();
        g_dk.fps_smp_idx = alloc_smp_desc();
        if (g_dk.fps_mem && g_dk.fps_desc_idx && g_dk.fps_smp_idx && load_dksh_shader(g_dk.fps_fs, ffs)) {
            dkImageInitialize(&g_dk.fps_img, &flayout, g_dk.fps_mem, 0);
            dkImageViewDefaults(&g_dk.fps_view, &g_dk.fps_img);
            dkImageDescriptorInitialize(&g_dk.img_descs[g_dk.fps_desc_idx], &g_dk.fps_view, false, false);
            DkSampler fsmp;
            dkSamplerDefaults(&fsmp);
            fsmp.minFilter = fsmp.magFilter = DkFilter_Nearest;
            dkSamplerDescriptorInitialize(&g_dk.smp_descs[g_dk.fps_smp_idx], &fsmp);
            g_dk.fps_last_ns = armTicksToNs(armGetSystemTick());
            g_dk.fps_last_flips = cellGcm_flip_request_count();
            g_dk.fps_value = 0.0f;
            g_dk.fps_text[0] = '\0';
            g_dk.fps_dirty = true;
            g_dk.fps_ready = true;
        }
    }

    if (g_dk.fps_ready) {
        DkImageLayoutMaker ulm;
        dkImageLayoutMakerDefaults(&ulm, g_dk.device);
        ulm.type = DkImageType_2D;
        ulm.flags = DkImageFlags_Usage2DEngine;
        ulm.format = DkImageFormat_RGBA8_Unorm;
        ulm.dimensions[0] = 960u;
        ulm.dimensions[1] = 540u;
        DkImageLayout ulayout;
        dkImageLayoutInitialize(&ulayout, &ulm);
        uint32_t usz = align_up(static_cast<uint32_t>(dkImageLayoutGetSize(&ulayout)), DK_MEMBLOCK_ALIGNMENT);
        g_dk.ui_mem = make_block(usz, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image | DkMemBlockFlags_ZeroFillInit);
        g_dk.ui_desc_idx = alloc_img_desc();
        g_dk.ui_smp_idx = alloc_smp_desc();
        if (g_dk.ui_mem && g_dk.ui_desc_idx && g_dk.ui_smp_idx) {
            dkImageInitialize(&g_dk.ui_img, &ulayout, g_dk.ui_mem, 0);
            dkImageViewDefaults(&g_dk.ui_view, &g_dk.ui_img);
            dkImageDescriptorInitialize(&g_dk.img_descs[g_dk.ui_desc_idx], &g_dk.ui_view, false, false);
            DkSampler usmp;
            dkSamplerDefaults(&usmp);
            usmp.minFilter = usmp.magFilter = DkFilter_Linear;
            dkSamplerDescriptorInitialize(&g_dk.smp_descs[g_dk.ui_smp_idx], &usmp);
            g_dk.ui_uploaded_ver = 0;
            g_dk.ui_ready = true;
        }
    }

    g_dk.dummy_tex_hd = dk_be_texture_create(nullptr, RSX_BE_FMT_R8G8B8A8, 1, 1, 1, 1, 0xAAE4u, 0x85u);
    static const uint8_t zero_px[4] = {0, 0, 0, 0};
    if (g_dk.dummy_tex_hd) dk_be_texture_upload(nullptr, g_dk.dummy_tex_hd, 0, 0, 1, 1, zero_px, 4, 1);

    rsx_draw_engine_set_backend(&g_dk_draw_backend);
    rsx_draw_engine_set_default(1);
    rsx_draw_engine_init(g_dk.width, g_dk.height);

    printf("[deko3d] initialized %ux%u swapchain + draw engine\n", g_dk.width, g_dk.height);
    return 0;
}

extern "C" void rsx_deko3d_backend_present(void)
{
    if (!g_dk.inited) return;
    {
        std::lock_guard<std::mutex> lk(g_dk.mu);
        ensure_cmd_recording();
    }
    if (rsx_draw_engine_enabled()) {
        rsx_draw_engine_present();
        if (g_dk.last_presented_surface == 0) {
            std::lock_guard<std::mutex> lk(g_dk.mu);
            present_surface_locked(0);
        }
    } else {
        std::lock_guard<std::mutex> lk(g_dk.mu);
        present_surface_locked(0);
    }
}

extern "C" void rsx_deko3d_backend_present_overlay_only(void)
{
    if (!g_dk.inited) return;
    std::lock_guard<std::mutex> lk(g_dk.mu);
    ensure_cmd_recording();
    present_surface_locked(0);
}

extern "C" void rsx_deko3d_backend_prepare_next_frame(void)
{
    if (!g_dk.inited) return;
    std::lock_guard<std::mutex> lk(g_dk.mu);
    ensure_cmd_recording();

    constexpr bool kEnableDynRes = true;
    if (!kEnableDynRes) return;

    const uint64_t now_ns = armTicksToNs(armGetSystemTick());
    if (g_dk.dyn_last_pres_ns == 0) {
        g_dk.dyn_last_pres_ns = now_ns;
        g_dk.dyn_last_fence_ns = g_dk.perf_fence_ns;
        return;
    }

    if (g_dk.dyn_cooldown > 0u) {
        g_dk.dyn_last_pres_ns = now_ns;
        g_dk.dyn_last_fence_ns = g_dk.perf_fence_ns;
        g_dk.dyn_cooldown--;
        return;
    }

    const uint64_t d_fence_ns = (g_dk.perf_fence_ns >= g_dk.dyn_last_fence_ns)
        ? (g_dk.perf_fence_ns - g_dk.dyn_last_fence_ns) : 0ull;
    g_dk.dyn_last_fence_ns = g_dk.perf_fence_ns;
    const float fence_ms = static_cast<float>(d_fence_ns) * 1e-6f;

    float dt_ms = static_cast<float>(now_ns - g_dk.dyn_last_pres_ns) * 1e-6f;
    g_dk.dyn_last_pres_ns = now_ns;
    if (dt_ms < 5.0f) dt_ms = 5.0f;
    if (dt_ms > 100.0f) dt_ms = 100.0f;

    g_dk.dyn_fence_ema_ms = g_dk.dyn_fence_ema_ms * 0.80f + fence_ms * 0.20f;
    g_dk.dyn_frame_ema_ms = g_dk.dyn_frame_ema_ms * 0.85f + dt_ms * 0.15f;
    g_dk.dyn_last_sample_fence_ms = fence_ms;
    if (g_dk.dyn_frames_since_up < 100000u) g_dk.dyn_frames_since_up++;

    static constexpr uint32_t kHoldTable[4] = { 36u, 180u, 450u, 900u };

    const bool frame_late = (dt_ms > 37.5f && dt_ms < 250.0f);
    const bool gpu_busy   = (fence_ms > 0.65f || g_dk.dyn_fence_ema_ms > 0.65f);
    const bool gpu_severe = (fence_ms > 5.0f && g_dk.dyn_fence_ema_ms > 2.0f && g_dk.dyn_frame_ema_ms > 34.5f);
    const bool need_down  = (g_dk.dyn_tier < kMaxDynTier) && (
        (gpu_busy && (g_dk.dyn_frame_ema_ms > 34.0f || frame_late)) ||
        (g_dk.dyn_frame_ema_ms > 36.5f && (fence_ms > 0.20f || g_dk.dyn_fence_ema_ms > 0.25f))
    );
    const bool gpu_clean = (fence_ms < 0.30f && g_dk.dyn_fence_ema_ms < 0.35f &&
                            !frame_late && g_dk.dyn_frame_ema_ms < 35.0f);

    if (need_down) {
        g_dk.dyn_down_streak += gpu_severe ? 2u : 1u;
        g_dk.dyn_up_streak = 0u;
        g_dk.dyn_light_scene_streak = 0u;
        if (g_dk.dyn_down_streak >= 3u) {
            const uint32_t step = (gpu_severe && g_dk.dyn_tier + 2u <= kMaxDynTier) ? 2u : 1u;
            g_dk.dyn_target_tier = std::min(kMaxDynTier, g_dk.dyn_tier + step);
            if (g_dk.dyn_probe_active && g_dk.dyn_frames_since_up < 240u) {
                g_dk.dyn_up_fails = std::min(3u, g_dk.dyn_up_fails + 1u);
                g_dk.dyn_up_hold = kHoldTable[g_dk.dyn_up_fails];
                g_dk.dyn_fail_draws = g_dk.dyn_last_frame_draws;
                g_dk.dyn_fail_verts = g_dk.dyn_last_frame_verts;
            }
            g_dk.dyn_probe_active = false;
            g_dk.dyn_down_streak = 0u;
            g_dk.dyn_up_streak = 0u;
            g_dk.dyn_fence_ema_ms = 0.0f;
            g_dk.dyn_frame_ema_ms = 33.3f;
            g_dk.dyn_cooldown = 10u;
        }
    } else {
        if (g_dk.dyn_down_streak > 0u && fence_ms < 0.35f && !frame_late) {
            g_dk.dyn_down_streak--;
        }
        if (g_dk.dyn_probe_active && g_dk.dyn_frames_since_up >= 240u &&
            g_dk.dyn_fence_ema_ms < 0.35f && g_dk.dyn_frame_ema_ms < 35.0f) {
            g_dk.dyn_probe_active = false;
            g_dk.dyn_up_fails = 0u;
            g_dk.dyn_up_hold = kHoldTable[0];
        }
        if (g_dk.dyn_tier > 0u && g_dk.dyn_up_fails > 0u && gpu_clean) {
            const bool workload_dropped =
                (g_dk.dyn_fail_draws > 20u && g_dk.dyn_last_frame_draws * 4u <= g_dk.dyn_fail_draws * 3u) ||
                (g_dk.dyn_fail_verts > 10000u && g_dk.dyn_last_frame_verts * 10u <= g_dk.dyn_fail_verts * 7u);
            if (workload_dropped) {
                if (++g_dk.dyn_light_scene_streak >= 16u) {
                    g_dk.dyn_up_fails = 0u;
                    g_dk.dyn_up_hold = kHoldTable[0];
                    g_dk.dyn_light_scene_streak = 0u;
                }
            } else {
                g_dk.dyn_light_scene_streak = 0u;
            }
        } else {
            g_dk.dyn_light_scene_streak = 0u;
        }

        if (g_dk.dyn_tier > 0u && gpu_clean) {
            g_dk.dyn_up_streak++;
            if (g_dk.dyn_up_streak >= g_dk.dyn_up_hold) {
                g_dk.dyn_target_tier = g_dk.dyn_tier - 1u;
                g_dk.dyn_frames_since_up = 0u;
                g_dk.dyn_probe_active = true;
                g_dk.dyn_down_streak = 0u;
                g_dk.dyn_up_streak = 0u;
                g_dk.dyn_cooldown = 14u;
            }
        } else if (fence_ms >= 0.50f || g_dk.dyn_fence_ema_ms >= 0.45f || g_dk.dyn_frame_ema_ms >= 36.2f) {
            g_dk.dyn_up_streak = 0u;
        } else if (g_dk.dyn_up_streak > 0u) {
            g_dk.dyn_up_streak = (g_dk.dyn_up_streak > 2u) ? (g_dk.dyn_up_streak - 2u) : 0u;
        }
    }
}

extern "C" int rsx_deko3d_backend_pump_messages(void)
{
    return appletMainLoop() ? 0 : -1;
}

extern "C" void rsx_deko3d_backend_shutdown(void)
{
    if (!g_dk.inited) return;
    rsx_draw_engine_shutdown();
    rsx_draw_engine_set_backend(nullptr);

    std::lock_guard<std::mutex> lk(g_dk.mu);
    flush_sync(5u);
    if (g_dk.queue) dkQueueWaitIdle(g_dk.queue);
    if (g_dk.dyn_stage_mem) {
        dkMemBlockDestroy(g_dk.dyn_stage_mem);
        g_dk.dyn_stage_mem = nullptr;
        g_dk.dyn_stage_size = 0;
    }
    for (uint32_t i = 1; i < kMaxObjs; i++) {
        if (g_dk.objs[i].kind != OBJ_NONE && g_dk.objs[i].mem) {
            dkMemBlockDestroy(g_dk.objs[i].mem);
            g_dk.objs[i] = DkObj{};
        }
    }
    if (g_dk.ui_mem) dkMemBlockDestroy(g_dk.ui_mem);
    g_dk.ui_mem = nullptr;
    g_dk.ui_ready = false;
    if (g_dk.fps_mem) dkMemBlockDestroy(g_dk.fps_mem);
    g_dk.fps_mem = nullptr;
    g_dk.fps_ready = false;
    if (g_dk.scratch_depth_mem) dkMemBlockDestroy(g_dk.scratch_depth_mem);
    if (g_dk.swapchain) dkSwapchainDestroy(g_dk.swapchain);
    for (uint32_t i = 0; i < kSwapImages; i++) {
        if (g_dk.swap_mem[i]) dkMemBlockDestroy(g_dk.swap_mem[i]);
    }
    for (uint32_t s = 0; s < kFrameSlots; s++) {
        for (const auto& r : g_dk.retired[s]) {
            if (r.mem) dkMemBlockDestroy(r.mem);
            if (r.desc_idx) free_img_desc(r.desc_idx);
        }
        g_dk.retired[s].clear();
        for (DkMemBlock b : g_dk.extra_cmd_mems[s]) {
            if (b) dkMemBlockDestroy(b);
        }
        g_dk.extra_cmd_mems[s].clear();
        g_dk.fence_pending[s] = false;
    }
    if (g_dk.vbo_cache_mem) dkMemBlockDestroy(g_dk.vbo_cache_mem);
    g_dk.vbo_cache_mem = nullptr;
    g_dk.vbo_cache_used = 0;
    g_dk.vbo_cache_count = 0;
    if (g_dk.cmdbuf) dkCmdBufDestroy(g_dk.cmdbuf);
    if (g_dk.readback_mem) dkMemBlockDestroy(g_dk.readback_mem);
    g_dk.readback_mem = nullptr;
    g_dk.readback_size = 0;
    if (g_dk.desc_mem) dkMemBlockDestroy(g_dk.desc_mem);
    for (uint32_t s = 0; s < kFrameSlots; s++) {
        if (g_dk.upload_mem[s]) dkMemBlockDestroy(g_dk.upload_mem[s]);
        g_dk.upload_mem[s] = nullptr;
        if (g_dk.cmd_mem[s]) dkMemBlockDestroy(g_dk.cmd_mem[s]);
        g_dk.cmd_mem[s] = nullptr;
    }
    if (g_dk.code_mem) dkMemBlockDestroy(g_dk.code_mem);
    if (g_dk.queue) dkQueueDestroy(g_dk.queue);
    if (g_dk.device) dkDeviceDestroy(g_dk.device);
    g_dk.free_img_descs.clear();
    g_dk.next_img_desc = 1;
    g_dk.next_smp_desc = 1;
    g_dk.inited = false;
    rsx_dksh_compiler_shutdown();
}

static void save_fps_hud_cfg_locked(void)
{
    if (!g_dk.cfg_path[0]) return;
    FILE* f = fopen(g_dk.cfg_path, "w");
    if (!f) return;
    fprintf(f, "show_fps=%d\n", g_dk.fps_enabled.load(std::memory_order_relaxed) ? 1 : 0);
    fclose(f);
}

extern "C" void rsx_deko3d_backend_set_config_dir(const char* dir)
{
    if (!dir || !*dir) return;
    std::lock_guard<std::mutex> lk(g_dk.cfg_mu);
    snprintf(g_dk.cfg_path, sizeof(g_dk.cfg_path), "%s/boku3_nx.cfg", dir);
    FILE* f = fopen(g_dk.cfg_path, "r");
    if (f) {
        char line[128];
        while (fgets(line, sizeof(line), f)) {
            int val = 0;
            if (sscanf(line, "show_fps=%d", &val) == 1) {
                const bool en = (val != 0);
                g_dk.fps_enabled.store(en, std::memory_order_relaxed);
                if (en) g_dk.fps_dirty.store(true, std::memory_order_relaxed);
            }
        }
        fclose(f);
        fprintf(stderr, "[boku3-nx] Loaded %s (show_fps=%d)\n",
                g_dk.cfg_path, g_dk.fps_enabled.load(std::memory_order_relaxed) ? 1 : 0);
    }
}

extern "C" void rsx_deko3d_backend_set_fps_hud(int enabled)
{
    const bool en = (enabled != 0);
    std::lock_guard<std::mutex> lk(g_dk.cfg_mu);
    g_dk.fps_enabled.store(en, std::memory_order_relaxed);
    if (en) g_dk.fps_dirty.store(true, std::memory_order_relaxed);
    save_fps_hud_cfg_locked();
    fprintf(stderr, "[boku3-nx] FPS HUD: %s\n", en ? "ON" : "OFF");
}

extern "C" int rsx_deko3d_backend_get_fps_hud(void)
{
    return g_dk.fps_enabled.load(std::memory_order_relaxed) ? 1 : 0;
}

extern "C" void rsx_deko3d_backend_toggle_fps_hud(void)
{
    std::lock_guard<std::mutex> lk(g_dk.cfg_mu);
    const bool en = !g_dk.fps_enabled.load(std::memory_order_relaxed);
    g_dk.fps_enabled.store(en, std::memory_order_relaxed);
    if (en) g_dk.fps_dirty.store(true, std::memory_order_relaxed);
    save_fps_hud_cfg_locked();
    fprintf(stderr, "[boku3-nx] FPS HUD: %s\n", en ? "ON" : "OFF");
}
