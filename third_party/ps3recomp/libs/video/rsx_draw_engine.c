/*
 * ps3recomp - platform-neutral RSX draw engine (see rsx_draw_engine.h)
 *
 * The orchestration carried across from libs/video/rsx_live_draw.c, the
 * NV4097 -> D3D12 engine a title has shipped on. Line numbers in the comments
 * below are that file's, so the two can be read side by side; the file itself
 * is vendored and stays exactly as it is.
 *
 * What is deliberately left out, because it is not renderer behaviour a title
 * needs: the shader disk cache, movie mode and its compositor, the a010
 * probe, and every YZ_PERF_PROFILE block.
 */
#include "rsx_draw_engine.h"

#include "rsx_fp_decompiler.h"
#include "rsx_primitives.h"
#include "rsx_restart_cuts.h"
#include "rsx_tiling.h"
#include "rsx_vertex_formats.h"
#include "rsx_vp_decompiler.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include "ps3emu/log_first.h"

/* Guest memory and the RSX offset resolvers, declared the way every backend
 * that reads guest data declares them (rsx_vertex_fetch.h). */
extern u8* vm_base;
u32 cellGcmResolveLocated(int local, u32 offset);
/* cellGcmSys.c: the display buffers registered before the engine came up. */
void cellGcm_replay_display_buffers_to_engine(void);
/* Non-zero only when the offset's page is in the IO table, so a caller can
 * tell IO-mapped main memory from "assume VRAM". */
u32 cellGcmResolveIO(u32 offset);
/* The guest VM's OOB guard: the size a host backed, or 0 for "the whole 32-bit
 * space is backed and no check is needed" (runtime/memory/vm.h). */
extern u32 ppu_vm_size;

static inline u64 eng_prof_ns(void)
{
#if defined(__SWITCH__)
    u64 ticks = 0;
    __asm__ volatile("mrs %0, cntpct_el0" : "=r"(ticks));
    /* Switch cntfrq_el0 is 19.2 MHz -> ns = ticks * 125 / 2.4 -> exact *1000/19.2 (~52.083ns) */
    return (ticks * 125ull) / 24ull * 10ull;
#elif defined(_WIN32)
    return 0ull;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (u64)ts.tv_sec * 1000000000ull + (u64)ts.tv_nsec;
#endif
}

typedef struct {
    u32 prim, nslots, stride, s0, s1, s2;
    u64 verts;
    u32 draws;
} eng_dc_top_entry;

static struct {
    u64 last_ns;
    u64 geom_key_ns, dc_fetch_ns, pipe_ns, tex_ns, state_ns, draw_ns;
    u64 dc_prep_ns, dc_begin_ns, dc_vtx_ns, dc_idx_ns;
    u32 zc_cnt[4];
    u32 zc2_skip[4];
    eng_dc_top_entry dc_top[8];
    u32 draws, hits, misses, inelig, gr_hits, gr_skips;
    u32 d_t, d_z, d_sc, d_ft, d_tp, d_nd, d_tx;
} s_eng_prof;

static void eng_prof_note_dc(const rsx_dispatch* rsx, u32 prim, const rsx_vertex_layout_plan* layout, u32 verts)
{
    u32 s0 = 0, s1 = 0, s2 = 0;
    if (layout->count > 0u) {
        rsx_dsp_vertex_attr d; rsx_dsp_get_vertex_attr(rsx, layout->attrs[0], &d);
        s0 = (d.type << 4) | (d.size & 0xFu);
    }
    if (layout->count > 1u) {
        rsx_dsp_vertex_attr d; rsx_dsp_get_vertex_attr(rsx, layout->attrs[1], &d);
        s1 = (d.type << 4) | (d.size & 0xFu);
    }
    if (layout->count > 2u) {
        rsx_dsp_vertex_attr d; rsx_dsp_get_vertex_attr(rsx, layout->attrs[2], &d);
        s2 = (d.type << 4) | (d.size & 0xFu);
    }
    int empty = -1, min_i = 0;
    for (int i = 0; i < 8; i++) {
        eng_dc_top_entry* e = &s_eng_prof.dc_top[i];
        if (!e->draws) { if (empty < 0) empty = i; continue; }
        if (e->prim == prim && e->nslots == layout->count && e->stride == layout->stride &&
            e->s0 == s0 && e->s1 == s1 && e->s2 == s2) {
            e->verts += verts;
            e->draws++;
            return;
        }
        if (e->verts < s_eng_prof.dc_top[min_i].verts) min_i = i;
    }
    int slot = (empty >= 0) ? empty : min_i;
    eng_dc_top_entry* e = &s_eng_prof.dc_top[slot];
    if (empty >= 0 || (u64)verts > e->verts) {
        e->prim = prim; e->nslots = layout->count; e->stride = layout->stride;
        e->s0 = s0; e->s1 = s1; e->s2 = s2; e->verts = verts; e->draws = 1u;
    }
}

static void eng_prof_maybe_print(void)
{
    if ((s_eng_prof.draws & 63u) != 0u) return;
    const u64 now = eng_prof_ns();
    if (!now) return;
    if (!s_eng_prof.last_ns) { s_eng_prof.last_ns = now; return; }
    if (now - s_eng_prof.last_ns < 1000000000ull) return;
    fprintf(stderr,
            "[PERF-ENG] draws=%u vbo=%u/%u/%u key=%.1f dc=%.1f pipe=%.1f tex=%.1f st=%.1f draw=%.1f gr=%u/%u drop=%u/%u/%u/%u/%u/%u/%u\n",
            s_eng_prof.draws, s_eng_prof.hits, s_eng_prof.misses, s_eng_prof.inelig,
            (double)s_eng_prof.geom_key_ns / 1e6, (double)s_eng_prof.dc_fetch_ns / 1e6,
            (double)s_eng_prof.pipe_ns / 1e6, (double)s_eng_prof.tex_ns / 1e6,
            (double)s_eng_prof.state_ns / 1e6, (double)s_eng_prof.draw_ns / 1e6,
            s_eng_prof.gr_hits, s_eng_prof.gr_skips,
            s_eng_prof.d_t, s_eng_prof.d_z, s_eng_prof.d_sc,
            s_eng_prof.d_ft, s_eng_prof.d_tp, s_eng_prof.d_nd, s_eng_prof.d_tx);
    const u32 zsum = s_eng_prof.zc_cnt[0] + s_eng_prof.zc_cnt[1] + s_eng_prof.zc_cnt[2] + s_eng_prof.zc_cnt[3];
    if (zsum) {
        int b0 = -1, b1 = -1;
        for (int i = 0; i < 8; i++) {
            if (!s_eng_prof.dc_top[i].draws) continue;
            if (b0 < 0 || s_eng_prof.dc_top[i].verts > s_eng_prof.dc_top[b0].verts) {
                b1 = b0; b0 = i;
            } else if (b1 < 0 || s_eng_prof.dc_top[i].verts > s_eng_prof.dc_top[b1].verts) {
                b1 = i;
            }
        }
        fprintf(stderr,
                "[PERF-DC] zc=%u/%u/%u/%u zc2s=%u/%u/%u/%u prep=%.1f begin=%.1f vtx=%.1f idx=%.1f",
                s_eng_prof.zc_cnt[0], s_eng_prof.zc_cnt[1], s_eng_prof.zc_cnt[2], s_eng_prof.zc_cnt[3],
                s_eng_prof.zc2_skip[0], s_eng_prof.zc2_skip[1], s_eng_prof.zc2_skip[2], s_eng_prof.zc2_skip[3],
                (double)s_eng_prof.dc_prep_ns / 1e6, (double)s_eng_prof.dc_begin_ns / 1e6,
                (double)s_eng_prof.dc_vtx_ns / 1e6, (double)s_eng_prof.dc_idx_ns / 1e6);
        if (b0 >= 0) {
            const eng_dc_top_entry* e = &s_eng_prof.dc_top[b0];
            fprintf(stderr, " top0=p%u/n%u/st%u(%02x,%02x,%02x):%ux%llu",
                    e->prim, e->nslots, e->stride, e->s0, e->s1, e->s2, e->draws, (unsigned long long)e->verts);
        }
        if (b1 >= 0) {
            const eng_dc_top_entry* e = &s_eng_prof.dc_top[b1];
            fprintf(stderr, " top1=p%u/n%u/st%u(%02x,%02x,%02x):%ux%llu",
                    e->prim, e->nslots, e->stride, e->s0, e->s1, e->s2, e->draws, (unsigned long long)e->verts);
        }
        fprintf(stderr, "\n");
    }
    s_eng_prof.last_ns = now;
    s_eng_prof.geom_key_ns = s_eng_prof.dc_fetch_ns = s_eng_prof.pipe_ns = 0;
    s_eng_prof.tex_ns = s_eng_prof.state_ns = s_eng_prof.draw_ns = 0;
    s_eng_prof.dc_prep_ns = s_eng_prof.dc_begin_ns = s_eng_prof.dc_vtx_ns = s_eng_prof.dc_idx_ns = 0;
    memset(s_eng_prof.zc_cnt, 0, sizeof(s_eng_prof.zc_cnt));
    memset(s_eng_prof.zc2_skip, 0, sizeof(s_eng_prof.zc2_skip));
    memset(s_eng_prof.dc_top, 0, sizeof(s_eng_prof.dc_top));
    s_eng_prof.draws = s_eng_prof.hits = s_eng_prof.misses = s_eng_prof.inelig = 0;
    s_eng_prof.gr_hits = s_eng_prof.gr_skips = 0;
    s_eng_prof.d_t = s_eng_prof.d_z = s_eng_prof.d_sc = 0;
    s_eng_prof.d_ft = s_eng_prof.d_tp = s_eng_prof.d_nd = s_eng_prof.d_tx = 0;
}

/* ------------------------------------------------------------------------- */

#define ENG_MAX_SURFACES   64
#define ENG_MAX_ZDEPTHS    64
#define ENG_MAX_TEXTURES   RSX_DRAW_ENGINE_TEXTURE_CACHE
#define ENG_MAX_VTEXTURES  64
#define ENG_MAX_PIPELINES  8192
#define ENG_PIPELINE_INDEX 16384u        /* open-addressed key index, 2x the table */
#define ENG_VP_MEMO        8
#define ENG_MAX_BATCHES    256
#define ENG_VERT_STRIDE    (RSX_DSP_NUM_VERTEX_ATTR * 16u)
#define ENG_INVALID        0xFFFFFFFFu
/* Guest textures larger than this are a misdecoded register, not an image;
 * rsx_live_draw.c rejects the same 4096 bound (2033). */
#define ENG_MAX_TEX_DIM    4096u
/* A surface declaration beyond this is a guest pointer read as clip
 * dimensions. rsx_live_draw.c's surface-guard (2625) preserves the existing
 * target rather than destroying a live one. */
#define ENG_MAX_SURFACE_DIM 8192u

/* VPConst: the transform constants, vp_posscale, vp_posoffset, and the Metal
 * translator's vp_pointsize row (rsx_vp_decompiler.h). */
#define ENG_VP_CB_BYTES    ((RSX_DSP_NUM_CONSTANTS + 3) * 16u)
#define ENG_FP_MAX_BYTES   0x10000u

#define M_ALPHA_TEST_ENABLE   0x0304
#define M_ALPHA_FUNC          0x0308
#define M_ALPHA_REF           0x030C
#define M_BLEND_ENABLE        0x0310
#define M_BLEND_SFACTOR       0x0314
#define M_BLEND_DFACTOR       0x0318
#define M_BLEND_COLOR         0x031C
#define M_BLEND_EQUATION      0x0320
#define M_BLEND_COLOR2        0x037C
#define M_COLOR_MASK          0x0324
#define M_STENCIL_TEST_ENABLE 0x0328
#define M_STENCIL_MASK        0x032C
#define M_STENCIL_FUNC        0x0330
#define M_STENCIL_FUNC_REF    0x0334
#define M_STENCIL_FUNC_MASK   0x0338
#define M_STENCIL_OP_FAIL     0x033C
#define M_STENCIL_OP_ZFAIL    0x0340
#define M_STENCIL_OP_ZPASS    0x0344
#define M_TWO_SIDED_STENCIL   0x0348
#define M_BACK_STENCIL_FUNC   0x0350
#define M_BACK_STENCIL_OP_FAIL  0x035C
#define M_BACK_STENCIL_OP_ZFAIL 0x0360
#define M_BACK_STENCIL_OP_ZPASS 0x0364
#define M_DEPTH_BOUNDS_ENABLE 0x0380
#define M_DEPTH_BOUNDS_MIN    0x0384
#define M_DEPTH_BOUNDS_MAX    0x0388
#define M_SCISSOR_HORIZONTAL  0x08C0
#define M_SCISSOR_VERTICAL    0x08C4
#define M_DEPTH_FUNC          0x0A6C
#define M_DEPTH_WRITE         0x0A70
#define M_DEPTH_TEST_ENABLE   0x0A74
#define M_ZSTENCIL_CLEAR      0x1D8C
#define M_POLY_OFFSET_POINT   0x0A60
#define M_POLY_OFFSET_LINE    0x0A64
#define M_POLY_OFFSET_FILL    0x0A68
#define M_POLY_OFFSET_FACTOR  0x0A78
#define M_POLY_OFFSET_BIAS    0x0A7C
#define M_ZMIN_MAX_CONTROL    0x1D78
/* Point state. NV4097_SET_POINT_SIZE 0x1EE0 is an f32 in pixels;
 * NV4097_SET_VERTEX_ATTRIB_OUTPUT_MASK 0x1FF4 (the NV40 VP_RESULT_EN) has a
 * bit per vertex-program output, and RSX_VP_OUTPUT_MASK_POINT_SIZE is the
 * point-size output's. Sources are listed at the vp_pointsize row,
 * rsx_vp_decompiler.h. */
#define M_POINT_SIZE            0x1EE0
#define M_VERTEX_OUTPUT_MASK    0x1FF4

/* ---- module state -------------------------------------------------------- */

typedef struct {
    u32 location, offset;
    u32 w, h;
    u32 pitch;              /* guest bytes per row, from SET_SURFACE_PITCH */
    u32 aa_grid;            /* samples per pixel, aa_sx | aa_sy << 8          */
    rsx_be_format fmt;
    u32 handle;
    u32 feedback;          /* last immutable own-target copy, engine-owned */
    u64 feedback_pass;     /* g.pass_serial that copy may still be shared in, or 0 */
    u64 color_serial;       /* g.write_serial of the last colour write, or 0 */
    int guest_dirty;        /* rendered since guest memory last got a copy   */
    u32 last_use;           /* g.frames when last bound, sampled or presented */
} eng_surface;

typedef struct {
    u32 location, offset;
    u32 w, h;
    u32 handle;
    u32 snapshot;          /* sampleable copy, or 0                        */
    u32 snap_w, snap_h;    /* the region that copy holds                    */
    int cleared;
    int had_write;
    int snapshot_valid;
    u64 depth_serial;      /* g.write_serial of the last depth write or clear */
    int guest_dirty;       /* written since guest memory last got a copy     */
    u32 zfmt, pitch;       /* SURFACE_FORMAT depth field and zeta pitch then */
    u32 used_w, used_h;    /* the clip that write went through              */
    u32 conv;              /* depth_as_color of the depth at conv_serial, or 0 */
    u32 conv_w, conv_h, conv_fmt;
    u64 conv_serial;
    u32 last_use;          /* g.frames when last bound or sampled             */
    u32 ext_w, ext_h;      /* the largest clip it was bound with: past it,
                            * nothing was drawn or cleared (eng_clear_rect) */
    u32 dbz_copy;          /* float copy for the emulated depth-bounds test */
    u32 dbz_w, dbz_h;
    u64 dbz_serial;        /* depth_serial that copy holds                 */
    u32 dbz_pass;          /* s_dbz_pass_id when that copy was taken       */

} eng_zdepth;

typedef struct {
    u32 location, offset, format, width, height, pitch, remap, cubemap;
    u32 handle;
    u64 content_hash;
    u64 sparse_hash;            /* eng_texture_sparse_hash, the per-frame check */
    u32 last_full_frame;        /* g.frames of the last full content hash */
    u32 last_hash_frame;
    u64 last_use_serial;
    u32 depth;                  /* slices of a 3D texture, else 1 */
    u32 levels;                 /* SET_TEXTURE_FORMAT mipmap count it was built with */
    int rewritten;              /* guest bytes rewritten by the engine itself */

} eng_texture;

typedef struct {
    u64 key;
    u32 handle;
    u8 fixed;
    u16 tex_used;           /* units the pixel program samples */
    u64 fp_hash;            /* eng_fp_debug_hash of the guest fragment program */
} eng_pipeline;

typedef struct { u32 first, count; } eng_batch;

/* A vertex program's identity hash, remembered with the exact bytes it was
 * computed from: the transform program changes only on upload, but every
 * draw re-derives the pipeline key from it. */
typedef struct {
    const u8* uc;
    u32 bytes;
    u64 seed, hash;
    int uses_branch_bits;
    u8 copy[RSX_DSP_VP_INSTR * 16u];
} eng_vp_memo;

#define ENG_FP_MEMO 64
#define ENG_FP_MEMO_WAYS 2
#define ENG_FP_MEMO_SETS (ENG_FP_MEMO / ENG_FP_MEMO_WAYS)
#define ENG_FP_MEMO_MAX_INSTR 128
typedef struct {
    const u8* uc;
    u32 max_bytes;
    u32 last_verified_frame;
    rsx_fp_scan_info info;
    u16 instr_offs[ENG_FP_MEMO_MAX_INSTR];
    u8 instr_bytes[ENG_FP_MEMO_MAX_INSTR * 16u];
} eng_fp_memo;

typedef struct {
    const u8* uc;
    u32 bytes;
    u32 input_mask;
    u8 copy[RSX_DSP_VP_INSTR * 16u];
} eng_vp_in_memo;

typedef struct {
    u32 location, offset, pitch, width, height;
    int valid;
} eng_display_buffer;

static struct {
    const rsx_draw_backend* be;
    int ready;
    int default_on;
    u32 width, height;

    rsx_dispatch rsx;
    rsx_dsp_texture decoded_textures[RSX_DSP_NUM_TEXTURES];
    u32 decoded_textures_valid;
    int tex_meta_valid;
    u32 cached_cube_mask;
    u32 cached_vol_mask;
    u32 cached_unnorm_mask;
    u32 cached_unnorm_dim[RSX_DSP_NUM_TEXTURES][3];

    eng_surface surfaces[ENG_MAX_SURFACES];
    u32 n_surfaces;
    eng_zdepth zdepths[ENG_MAX_ZDEPTHS];
    u32 n_zdepths;
    eng_texture textures[ENG_MAX_TEXTURES];
    u32 n_textures;
    eng_pipeline pipelines[ENG_MAX_PIPELINES];
    u32 n_pipelines;
    u16 pipeline_index[ENG_PIPELINE_INDEX];   /* pipelines[] slot + 1, 0 = empty */
    eng_vp_memo vp_memo[ENG_VP_MEMO];
    u32 vp_memo_next;
    eng_vp_in_memo vp_in_memo[ENG_VP_MEMO];
    u32 vp_in_memo_next;
    eng_fp_memo fp_memo[ENG_FP_MEMO];
    u32 fp_memo_rr[ENG_FP_MEMO_SETS];
    u32 last_vp_gen;
    u32 last_vp_start;
    u32 last_vp_instrs;
    u32 last_vp_input_mask;
    u64 last_vp_hash;
    int last_vp_branch_bits;
    eng_display_buffer display_buffers[8];

    u32 frames;
    u64 texture_use_serial;
    u32 guest_draws;
    u32 last_guest_draws;
    u32 last_present_surface;
    u32 last_flip_buffer;
    u64 write_serial;       /* orders colour and depth writes to one address */
    /* The pass the engine is in: a run of draws and clears into one unchanged
     * colour target set and zeta (eng_pass_note). pass_serial is bumped when
     * that set changes; an own-target feedback copy is shared inside one. */
    u64 pass_serial;
    u32 pass_n, pass_targets[RSX_BE_MAX_COLOR_TARGETS];
    u32 pass_zloc, pass_zoff;

    /* staging: decoded texture levels, the constant blocks, the index list */
    u8* tex_staging;
    u32 tex_staging_cap;
    u8* vp_cb;
    u8* fp_cb;
    u32 fp_cb_cap;
    u32* indices;
    u32 index_cap;

    rsx_fp_constant_block fp_constants;

    /* Backend shadow cache to skip redundant mutex/memcpy state calls. */
    int be_cache_valid;
    u32 last_const_gen;
    float last_xf[8];
    float last_ps[RSX_VP_POINT_SIZE_ROW_FLOATS];
    u8  last_fp_cb[256];
    u32 last_fp_bytes;
    u32 last_be_targets[RSX_BE_MAX_COLOR_TARGETS];
    u32 last_be_n_targets;
    u32 last_be_depth;
    u32 last_be_pipe;
    u32 last_be_tex_mask;
    u32 last_be_tex[RSX_BE_MAX_TEXTURES];
    rsx_be_sampler_desc last_be_samp[RSX_BE_MAX_TEXTURES];
    u32 last_be_vtex_mask;
    u32 last_be_vtex[RSX_BE_MAX_VERTEX_TEXTURES];
    rsx_be_sampler_desc last_be_vsamp[RSX_BE_MAX_VERTEX_TEXTURES];
    float last_be_vp[2];
    u32 last_be_sc[4];
    u32 last_be_sref;
    int have_last_be_dbz;
    float last_be_dbz[2];
    int have_last_be_bcol;
    float last_be_bcol[4];
    int have_last_be_bias;
    float last_be_bias_slope, last_be_bias_units;
    u32 last_be_bias_bits;

    rsx_dsp_surface cached_sf;
    int sf_valid;
    int target_cache_valid;
    int target_cache_depth_only;
    u32 target_cache_n;
    u32 target_cache_slots[RSX_BE_MAX_COLOR_TARGETS];
    u32 target_cache_zslot;
    u32 target_cache_w, target_cache_h;
    rsx_be_render_state cached_rs;
    int rs_valid;
    u32 rs_gen;
    u32 tex_meta_gen;

    u32 pipe_fast_epoch;
    struct {
        u32 epoch;
        int fixed;
        u32 vp_gen;
        u32 vp_start;
        u32 vp_instrs;
        u64 vp_hash;
        int vp_bb;
        u8  vp_bb_used;
        u32 fp_reg;
        u32 fp_ctrl;
        u64 fp_struct_hash;
        const eng_fp_memo* fp_memo;
        u32 srgb;
        u32 rs_gen;
        u32 tex_meta_gen;
        u32 layout_mask;
        u32 layout_stride;
        rsx_be_format rt_fmt;
        u32 rt_count;
        u32 ucp;
        u32 dbz;
        u32 wpos0;
        u32 wpos1;
        u32 handle;
        u32 tex_used;
        u64 fp_hash;
    } pipe_fast[64];
} g;

/* The decompilers' HLSL. The VP decompiler builds bodies up to 192 KB. */
static char s_vs_hlsl[256 * 1024];
static char s_ps_hlsl[256 * 1024];

/* The draw accumulator: one BEGIN_END group's batches, references and cuts. */
static struct {
    eng_batch arr[ENG_MAX_BATCHES];
    u32 n_arr;
    eng_batch idx[ENG_MAX_BATCHES];
    u32 n_idx;
    u32 n_packets;

    rsx_vertex_ref* refs;
    u32 n_refs, cap_refs, n_source_refs;
    int refs_remapped;
    rsx_vertex_remap ref_remap;

    u32* cuts;
    u32 n_cuts, cap_cuts;

    u8* verts;
    u64 verts_cap;
    u32 n_verts;

    /* Canonical ATTR0..15 float4 snapshots for register-based vertices.
     * Bounded separately from compact GPU staging; never fetch stale arrays. */
    float (*immediate)[RSX_DSP_NUM_VERTEX_ATTR][4];
    u32 n_immediate, cap_immediate;

    rsx_vertex_layout_plan layout;
    rsx_vertex_fetch_plan fetch_plan;
    int fetch_ok;

    /* INLINE_ARRAY stream for this group, when the vertices came down the
     * FIFO rather than from a vertex array. */
    const u8* inl;
    u32 inl_bytes;
    u32 inline_dropped_at_begin;
} dc;

/* ---- guest memory -------------------------------------------------------- */

/* rsx_dsp_* locations are RSX_LOCATION_LOCAL = 0 / _MAIN = 1;
 * cellGcmResolveLocated's argument is the opposite sense (1 = local), and
 * getting that backwards resolves every VRAM object through the IO table. */
static rsx_vertex_guest_ptr_fn s_guest_reader;
static void* s_guest_user;

void rsx_draw_engine_set_guest_memory(rsx_vertex_guest_ptr_fn reader, void* user)
{
    s_guest_reader = reader;
    s_guest_user = user;
}

static const u8* eng_guest_ptr(void* user, u32 location, u32 offset,
                               u32 min_bytes)
{
    (void)user;
    if (!min_bytes || min_bytes > (256u << 20)) return NULL;
    if (s_guest_reader) return s_guest_reader(s_guest_user, location, offset, min_bytes);
    if (!vm_base) return NULL;
    const u32 ea = cellGcmResolveLocated(location == RSX_LOCATION_LOCAL, offset);
    if (!ea) return NULL;
    if (ppu_vm_size && (u64)ea + min_bytes > ppu_vm_size) return NULL;
    return vm_base + ea;
}

/* Guest memory as the engine reaches it, for the tiled range copies (rsx_tiling.h). */
static u8* eng_tiled_ptr(void* user, u32 location, u32 offset, u32 len)
{
    return (u8*)eng_guest_ptr(user, location, offset, len);
}

static const rsx_tiled_mem s_eng_mem = { eng_tiled_ptr, NULL, NULL };

/* Whether [offset, offset + len) touches a tile bound over main memory. */
static int eng_tiled(u32 location, u32 offset, u32 len)
{
    rsx_tile t;
    return rsx_tiling_find(location, offset, len, &t);
}

static u8* s_detiled;
static u32 s_detiled_cap;

/* Guest bytes as the RSX reads them: through the tiling where a tile bound
 * over main memory covers them, as they lie elsewhere. The result lasts
 * until the next call. */
static const u8* eng_guest_linear(u32 location, u32 offset, u32 len)
{
    const u8* raw = eng_guest_ptr(NULL, location, offset, len);
    if (!raw || !eng_tiled(location, offset, len)) return raw;
    if (s_detiled_cap < len) {
        u8* n = (u8*)realloc(s_detiled, len);
        if (!n) return NULL;
        s_detiled = n;
        s_detiled_cap = len;
    }
    rsx_tiled_read(&s_eng_mem, location, offset, s_detiled, len);
    return s_detiled;
}

/* Detiled copies the vertex, index and program fetches of one draw read
 * (eng_fetch_ptr). The fetch plan keeps pointers into them for the whole
 * draw, so a chunk never moves; all are reused from the next draw on. */
#define ENG_ARENA_CHUNK (1u << 20)
typedef struct eng_arena_chunk {
    struct eng_arena_chunk* next;
    u32 cap, used;
    u8 data[];
} eng_arena_chunk;
static eng_arena_chunk* s_arena;

static u8* eng_arena_alloc(u32 bytes)
{
    bytes = (bytes + 15u) & ~15u;
    for (eng_arena_chunk* c = s_arena; c; c = c->next)
        if (c->cap - c->used >= bytes) {
            u8* p = c->data + c->used;
            c->used += bytes;
            return p;
        }
    const u32 cap = bytes > ENG_ARENA_CHUNK ? bytes : ENG_ARENA_CHUNK;
    eng_arena_chunk* c = (eng_arena_chunk*)malloc(sizeof(*c) + cap);
    if (!c) return NULL;
    c->next = s_arena;
    c->cap = cap;
    c->used = bytes;
    s_arena = c;
    return c->data;
}

static void eng_arena_reset(void)
{
    for (eng_arena_chunk* c = s_arena; c; c = c->next) c->used = 0;
}

/* [offset, offset + len) read through the tiling into the arena; what
 * guest memory does not back reads as zero. */
static const u8* eng_fetch_detiled(u32 location, u32 offset, u32 len)
{
    if ((u64)offset + len > 0x100000000ull) len = (u32)(0x100000000ull - offset);
    u8* p = len ? eng_arena_alloc(len) : NULL;
    if (p) rsx_tiled_read(&s_eng_mem, location, offset, p, len);
    return p;
}

/* eng_guest_ptr for the vertex, index and program fetches: a range that
 * touches a tiled main-memory region comes back detiled, valid until the
 * next draw. */
static const u8* eng_fetch_ptr(void* user, u32 location, u32 offset, u32 min_bytes)
{
    const u8* raw = eng_guest_ptr(user, location, offset, min_bytes);
    if (!raw || !eng_tiled(location, offset, min_bytes)) return raw;
    return eng_fetch_detiled(location, offset, min_bytes);
}

static u64 eng_fnv1a(const void* data, u32 n, u64 hash)
{
    const u8* p = (const u8*)data;
    for (u32 i = 0; i < n; i++) { hash ^= p[i]; hash *= 1099511628211ull; }
    return hash;
}

/* eng_fnv1a(uc, bytes, seed) for a vertex program, reused while the bytes
 * are unchanged. A byte compare is far cheaper than the byte-serial hash. */
static u64 eng_vp_hash_ex(const u8* uc, u32 bytes, u64 seed, int* out_branch_bits)
{
    if (bytes > sizeof g.vp_memo[0].copy) {
        if (out_branch_bits) *out_branch_bits = rsx_vp_uses_branch_bits(uc, bytes);
        return eng_fnv1a(uc, bytes, seed);
    }
    for (u32 i = 0; i < ENG_VP_MEMO; i++) {
        eng_vp_memo* m = &g.vp_memo[i];
        if (m->uc == uc && m->bytes == bytes && m->seed == seed &&
            !memcmp(m->copy, uc, bytes)) {
            if (out_branch_bits) *out_branch_bits = m->uses_branch_bits;
            return m->hash;
        }
    }
    eng_vp_memo* m = &g.vp_memo[g.vp_memo_next++ % ENG_VP_MEMO];
    m->uc = uc;
    m->bytes = bytes;
    m->seed = seed;
    memcpy(m->copy, uc, bytes);
    m->hash = eng_fnv1a(uc, bytes, seed);
    m->uses_branch_bits = rsx_vp_uses_branch_bits(uc, bytes);
    if (out_branch_bits) *out_branch_bits = m->uses_branch_bits;
    return m->hash;
}

static const rsx_fp_scan_info* eng_fp_scan_memo(const u8* uc, u32 max_bytes,
                                                rsx_fp_constant_block* out_consts)
{
    const u32 set = ((u32)((uintptr_t)uc >> 4)) & (ENG_FP_MEMO_SETS - 1u);
    eng_fp_memo* base = &g.fp_memo[set * ENG_FP_MEMO_WAYS];
    for (u32 w = 0; w < ENG_FP_MEMO_WAYS; w++) {
        eng_fp_memo* m = &base[w];
        if (m->uc == uc && m->max_bytes == max_bytes && m->info.structural_hash != 0) {
            const u32 ni = m->info.instr_count;
            int match = 1;
            if (m->last_verified_frame == g.frames && ni > 0u) {
                if (memcmp(uc + m->instr_offs[0], m->instr_bytes, 16u) != 0 ||
                    (ni > 1u && memcmp(uc + m->instr_offs[ni - 1u],
                                       m->instr_bytes + (ni - 1u) * 16u, 16u) != 0)) {
                    match = 0;
                }
            } else {
                for (u32 k = 0; k < ni; k++) {
                    if (memcmp(uc + m->instr_offs[k], m->instr_bytes + k * 16u, 16u) != 0) {
                        match = 0;
                        break;
                    }
                }
            }
            if (match) {
                m->last_verified_frame = g.frames;
                rsx_fp_recollect_constants(uc, &m->info, out_consts);
                return &m->info;
            }
        }
    }
    static rsx_fp_scan_info s_fallback_fp_info;
    rsx_fp_scan_info tmp;
    if (rsx_fp_scan_program(uc, max_bytes, 1469598103934665603ull, &tmp, out_consts) < 0 ||
        !tmp.structural_hash)
        return NULL;
    if (tmp.instr_count <= ENG_FP_MEMO_MAX_INSTR && tmp.offsets_complete) {
        const u32 way = g.fp_memo_rr[set] & (ENG_FP_MEMO_WAYS - 1u);
        g.fp_memo_rr[set] = way + 1u;
        eng_fp_memo* m = &base[way];
        m->uc = uc;
        m->max_bytes = max_bytes;
        m->last_verified_frame = g.frames;
        m->info = tmp;
        u32 off = 0, cidx = 0;
        for (u32 k = 0; k < tmp.instr_count; k++) {
            m->instr_offs[k] = (u16)off;
            memcpy(m->instr_bytes + k * 16u, uc + off, 16u);
            off += 16u;
            if (cidx < tmp.const_count && tmp.const_offsets[cidx] == off) {
                cidx++;
                off += 16u;
            }
        }
        return &m->info;
    }
    s_fallback_fp_info = tmp;
    return &s_fallback_fp_info;
}

static u32 eng_pipeline_slot(u64 key)
{
    return (u32)((key ^ (key >> 29)) * 0x9E3779B97F4A7C15ull >> 40) & (ENG_PIPELINE_INDEX - 1u);
}

/* ---- render state -------------------------------------------------------- */

/* PS3RECOMP_ENG_DEPTH_CLAMP=0: always clip at the near and far planes, as
 * before SET_ZMIN_MAX_CONTROL was honoured. */
static int eng_depth_clamp_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("PS3RECOMP_ENG_DEPTH_CLAMP");
        on = !(e && *e && atoi(e) == 0);
    }
    return on;
}

void rsx_draw_engine_decode_render_state(const rsx_dispatch* rsx,
                                         rsx_be_render_state* rs)
{
    memset(rs, 0, sizeof(*rs));
    rs->alpha_test_enable = rsx_dsp_reg(rsx, M_ALPHA_TEST_ENABLE) & 1;
    rs->alpha_func   = rsx_dsp_reg(rsx, M_ALPHA_FUNC);
    rs->alpha_ref_raw = rsx_dsp_reg(rsx, M_ALPHA_REF);
    rsx_dsp_surface sf;
    rsx_dsp_get_surface(rsx, &sf);
    rs->alpha_ref_format = sf.color_format;
    rs->rt_fp16 = sf.color_format == RSX_SURFACE_FMT_F_W16Z16Y16X16;
    rs->blend_enable = rsx_dsp_reg(rsx, M_BLEND_ENABLE) & 1;
    const u32 sfac = rsx_dsp_reg(rsx, M_BLEND_SFACTOR);
    const u32 dfac = rsx_dsp_reg(rsx, M_BLEND_DFACTOR);
    const u32 eq   = rsx_dsp_reg(rsx, M_BLEND_EQUATION);
    rs->sf_rgb = sfac & 0xFFFF; rs->sf_a = sfac >> 16;
    rs->df_rgb = dfac & 0xFFFF; rs->df_a = dfac >> 16;
    rs->eq_rgb = eq & 0xFFFF;   rs->eq_a = eq >> 16;
    rs->depth_test  = rsx_dsp_reg(rsx, M_DEPTH_TEST_ENABLE) & 1;
    rs->depth_write = rsx_dsp_reg(rsx, M_DEPTH_WRITE) & 1;
    rs->depth_func  = rsx_dsp_reg(rsx, M_DEPTH_FUNC);
    rs->cull_enable = rsx_dsp_reg(rsx, 0x183C) & 1;
    rs->cull_face   = rsx_dsp_reg(rsx, 0x1830);
    rs->front_face  = rsx_dsp_reg(rsx, 0x1834);
    /* The RAW register: a game-written 0 is a real "write no colour channel"
     * (a depth-prime pass), and rsx_dispatch_init seeds the nv40 reset value
     * so never-written reads as all-on. */
    rs->color_mask  = rsx_dsp_reg(rsx, M_COLOR_MASK);
    rs->color_mask_mrt = rsx_dsp_reg(rsx, 0x0370) & 0xFFF0u;
    rs->blend_mrt      = rsx_dsp_reg(rsx, 0x036C) & 0xEu;
    rs->stencil_enable    = rsx_dsp_reg(rsx, M_STENCIL_TEST_ENABLE) & 1;
    rs->stencil_two_sided = rsx_dsp_reg(rsx, M_TWO_SIDED_STENCIL) & 1;
    rs->s_func       = rsx_dsp_reg(rsx, M_STENCIL_FUNC);
    rs->s_func_mask  = rsx_dsp_reg(rsx, M_STENCIL_FUNC_MASK) & 0xFF;
    rs->s_write_mask = rsx_dsp_reg(rsx, M_STENCIL_MASK) & 0xFF;
    rs->s_fail       = rsx_dsp_reg(rsx, M_STENCIL_OP_FAIL);
    rs->s_zfail      = rsx_dsp_reg(rsx, M_STENCIL_OP_ZFAIL);
    rs->s_zpass      = rsx_dsp_reg(rsx, M_STENCIL_OP_ZPASS);
    rs->bs_func      = rsx_dsp_reg(rsx, M_BACK_STENCIL_FUNC);
    rs->bs_fail      = rsx_dsp_reg(rsx, M_BACK_STENCIL_OP_FAIL);
    rs->bs_zfail     = rsx_dsp_reg(rsx, M_BACK_STENCIL_OP_ZFAIL);
    rs->bs_zpass     = rsx_dsp_reg(rsx, M_BACK_STENCIL_OP_ZPASS);
    rs->depth_bounds_test = rsx_dsp_reg(rsx, M_DEPTH_BOUNDS_ENABLE) & 1;
    /* SET_ZMIN_MAX_CONTROL (cellGcmSetZMinMaxControl): bits 0-3 clip at the
     * near and far planes, 4-7 clamp the depth, 8-11 clip ignoring W; reset
     * value 1 (rsx_dispatch_init). As RPCS3's Vulkan renderer: clamp when the
     * clamp is on or near/far clipping is off. Shadow-map passes draw their
     * casters this way ("pancaking"): a caster between the light and the
     * cascade's near plane lands on depth 0 instead of being cut away, so
     * clipped, the shadows of tall objects vanish from the near cascade. */
    {
        const u32 z = rsx_dsp_reg(rsx, M_ZMIN_MAX_CONTROL);
        rs->depth_clamp = eng_depth_clamp_on() && ((z & 0xF0u) != 0 || (z & 0x0Fu) == 0);
    }
}

static inline const rsx_dsp_surface* eng_surface_cached_ptr(void)
{
    if (!g.sf_valid) {
        rsx_dsp_get_surface(&g.rsx, &g.cached_sf);
        g.sf_valid = 1;
    }
    return &g.cached_sf;
}

static inline void eng_get_surface_cached(rsx_dsp_surface* out)
{
    *out = *eng_surface_cached_ptr();
}

static inline const rsx_be_render_state* eng_render_state_cached_ptr(void)
{
    if (!g.rs_valid) {
        rsx_draw_engine_decode_render_state(&g.rsx, &g.cached_rs);
        g.rs_valid = 1;
    }
    return &g.cached_rs;
}

static inline void eng_get_render_state_cached(rsx_be_render_state* out)
{
    *out = *eng_render_state_cached_ptr();
}

static inline u64 eng_mix_u64_pair(u64 h, u32 a, u32 b)
{
    u64 v = ((u64)b << 32) | (u64)a;
    h ^= v;
    h *= 0x9E3779B97F4A7C15ull;
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ull;
    return h ^ (h >> 27);
}

u64 rsx_draw_engine_hash_render_state(const rsx_be_render_state* rs, u64 hash)
{
    /* Hash all 33 semantic fields explicitly (excluding alpha_ref_raw /
     * alpha_ref_format) without struct padding or byte-by-byte FNV loops. */
    hash = eng_mix_u64_pair(hash, rs->alpha_test_enable, rs->alpha_func);
    hash = eng_mix_u64_pair(hash, rs->blend_enable, rs->sf_rgb);
    hash = eng_mix_u64_pair(hash, rs->df_rgb, rs->sf_a);
    hash = eng_mix_u64_pair(hash, rs->df_a, rs->eq_rgb);
    hash = eng_mix_u64_pair(hash, rs->eq_a, rs->depth_test);
    hash = eng_mix_u64_pair(hash, rs->depth_write, rs->depth_func);
    hash = eng_mix_u64_pair(hash, rs->cull_enable, rs->cull_face);
    hash = eng_mix_u64_pair(hash, rs->front_face, rs->color_mask);
    hash = eng_mix_u64_pair(hash, rs->color_mask_mrt, rs->blend_mrt);
    hash = eng_mix_u64_pair(hash, rs->rt_fp16, rs->stencil_enable);
    hash = eng_mix_u64_pair(hash, rs->stencil_two_sided, rs->s_func);
    hash = eng_mix_u64_pair(hash, rs->s_func_mask, rs->s_write_mask);
    hash = eng_mix_u64_pair(hash, rs->s_fail, rs->s_zfail);
    hash = eng_mix_u64_pair(hash, rs->s_zpass, rs->bs_func);
    hash = eng_mix_u64_pair(hash, rs->bs_fail, rs->bs_zfail);
    hash = eng_mix_u64_pair(hash, rs->bs_zpass, rs->depth_bounds_test);
    return eng_mix_u64_pair(hash, rs->depth_clamp, 0x52535431u);
}

/* ---- topology expansion -------------------------------------------------- */

/* Every expansion is bounded by the restart cuts, so a strip that the guest
 * broke with the sentinel index gets no connecting triangle across the break.
 * Missing that decode is what upstream's aa7fb63 records as "the exploded
 * spiky mesh that occluded the scene". */
u32 rsx_draw_engine_topology_index_count(u32 primitive, u32 source_refs,
                                         const u32* cuts, u32 cut_count)
{
    const u32 segments = cut_count + 1;
    switch (primitive) {
    case RSX_PRIMITIVE_TRIANGLES:
        return source_refs - source_refs % 3u;
    case RSX_PRIMITIVE_TRIANGLE_STRIP:
    case RSX_PRIMITIVE_TRIANGLE_FAN:
    case RSX_PRIMITIVE_POLYGON: {
        u32 total = 0;
        for (u32 s = 0; s < segments; s++) {
            u32 begin, count;
            rsx_restart_segment_bounds(cuts, cut_count, source_refs, s,
                                       &begin, &count);
            (void)begin;
            if (count >= 3) total += (count - 2) * 3;
        }
        return total;
    }
    case RSX_PRIMITIVE_QUAD_STRIP: {
        /* Two vertices per quad after the first pair, so a segment of n
         * carries (n - 2) / 2 quads and an odd trailing vertex is dropped. */
        u32 total = 0;
        for (u32 s = 0; s < segments; s++) {
            u32 begin, count;
            rsx_restart_segment_bounds(cuts, cut_count, source_refs, s,
                                       &begin, &count);
            (void)begin;
            if (count >= 4) total += ((count - 2u) / 2u) * 6u;
        }
        return total;
    }
    case RSX_PRIMITIVE_QUADS:
        return (source_refs / 4u) * 6u;
    default:
        return 0;
    }
}

static u32 eng_topology_vertex(const u32* occurrence_to_unique, u32 occurrence)
{
    return occurrence_to_unique ? occurrence_to_unique[occurrence] : occurrence;
}

static inline void eng_wc_flush_u32(u32* dst, const u32* src, u32 count)
{
#if defined(__aarch64__) && defined(__ARM_NEON)
    u32 i = 0;
    for (; i + 16u <= count; i += 16u) {
        const uint32x4_t v0 = vld1q_u32(src + i);
        const uint32x4_t v1 = vld1q_u32(src + i + 4u);
        const uint32x4_t v2 = vld1q_u32(src + i + 8u);
        const uint32x4_t v3 = vld1q_u32(src + i + 12u);
        vst1q_u32(dst + i, v0);
        vst1q_u32(dst + i + 4u, v1);
        vst1q_u32(dst + i + 8u, v2);
        vst1q_u32(dst + i + 12u, v3);
    }
    for (; i + 4u <= count; i += 4u)
        vst1q_u32(dst + i, vld1q_u32(src + i));
    if (i < count)
        memcpy(dst + i, src + i, (size_t)(count - i) * 4u);
#else
    memcpy(dst, src, (size_t)count * 4u);
#endif
}

void rsx_draw_engine_write_topology_indices(u32 primitive, u32 source_refs,
                                            const u32* cuts, u32 cut_count,
                                            const u32* occurrence_to_unique,
                                            u32* indices)
{
    u32 write = 0;
    const u32 segments = cut_count + 1;
    switch (primitive) {
    case RSX_PRIMITIVE_TRIANGLES: {
        const u32 count = source_refs - source_refs % 3u;
        if (occurrence_to_unique) {
            eng_wc_flush_u32(indices, occurrence_to_unique, count);
        } else {
#if defined(__aarch64__) && defined(__ARM_NEON)
            u32 o = 0;
            const uint32x4_t vstep = vdupq_n_u32(4u);
            static const u32 kRamp[4] = { 0u, 1u, 2u, 3u };
            uint32x4_t v = vld1q_u32(kRamp);
            for (; o + 16u <= count; o += 16u) {
                uint32x4_t v1 = vaddq_u32(v, vstep);
                uint32x4_t v2 = vaddq_u32(v1, vstep);
                uint32x4_t v3 = vaddq_u32(v2, vstep);
                vst1q_u32(indices + o, v);
                vst1q_u32(indices + o + 4u, v1);
                vst1q_u32(indices + o + 8u, v2);
                vst1q_u32(indices + o + 12u, v3);
                v = vaddq_u32(v3, vstep);
            }
            for (; o + 4u <= count; o += 4u) {
                vst1q_u32(indices + o, v);
                v = vaddq_u32(v, vstep);
            }
            for (; o < count; o++) indices[o] = o;
#else
            for (u32 o = 0; o < count; o++) indices[o] = o;
#endif
        }
        break;
    }
    case RSX_PRIMITIVE_TRIANGLE_STRIP: {
        _Alignas(64) u32 buf[1024];
        u32 bn = 0;
        for (u32 s = 0; s < segments; s++) {
            u32 begin, count;
            rsx_restart_segment_bounds(cuts, cut_count, source_refs, s, &begin, &count);
            if (count < 3) continue;
            if (!occurrence_to_unique) {
                for (u32 i = 0; i + 2 < count; i++) {
                    buf[bn++] = begin + i + (i & 1u);
                    buf[bn++] = begin + i + 1u - (i & 1u);
                    buf[bn++] = begin + i + 2u;
                    if (bn >= 1008u) { eng_wc_flush_u32(indices + write, buf, bn); write += bn; bn = 0; }
                }
            } else {
                for (u32 i = 0; i + 2 < count; i++) {
                    buf[bn++] = occurrence_to_unique[begin + i + (i & 1u)];
                    buf[bn++] = occurrence_to_unique[begin + i + 1u - (i & 1u)];
                    buf[bn++] = occurrence_to_unique[begin + i + 2u];
                    if (bn >= 1008u) { eng_wc_flush_u32(indices + write, buf, bn); write += bn; bn = 0; }
                }
            }
        }
        if (bn) eng_wc_flush_u32(indices + write, buf, bn);
        break;
    }
    /* A polygon is a convex fan around its own first vertex, which is what
     * both of this tree's other renderers make of one. */
    case RSX_PRIMITIVE_TRIANGLE_FAN:
    case RSX_PRIMITIVE_POLYGON: {
        _Alignas(64) u32 buf[1024];
        u32 bn = 0;
        for (u32 s = 0; s < segments; s++) {
            u32 begin, count;
            rsx_restart_segment_bounds(cuts, cut_count, source_refs, s, &begin, &count);
            if (count < 3) continue;
            const u32 v0 = eng_topology_vertex(occurrence_to_unique, begin);
            for (u32 i = 1; i + 1 < count; i++) {
                buf[bn++] = v0;
                buf[bn++] = eng_topology_vertex(occurrence_to_unique, begin + i);
                buf[bn++] = eng_topology_vertex(occurrence_to_unique, begin + i + 1u);
                if (bn >= 1008u) { eng_wc_flush_u32(indices + write, buf, bn); write += bn; bn = 0; }
            }
        }
        if (bn) eng_wc_flush_u32(indices + write, buf, bn);
        break;
    }
    case RSX_PRIMITIVE_QUAD_STRIP: {
        _Alignas(64) u32 buf[1024];
        u32 bn = 0;
        for (u32 s = 0; s < segments; s++) {
            u32 begin, count;
            rsx_restart_segment_bounds(cuts, cut_count, source_refs, s, &begin, &count);
            if (count < 4) continue;
            for (u32 q = 0; q + 3 < count; q += 2) {
                const u32 a = eng_topology_vertex(occurrence_to_unique, begin + q);
                const u32 b = eng_topology_vertex(occurrence_to_unique, begin + q + 1u);
                const u32 c = eng_topology_vertex(occurrence_to_unique, begin + q + 2u);
                const u32 d = eng_topology_vertex(occurrence_to_unique, begin + q + 3u);
                buf[bn++] = a; buf[bn++] = b; buf[bn++] = c;
                buf[bn++] = b; buf[bn++] = d; buf[bn++] = c;
                if (bn >= 1008u) { eng_wc_flush_u32(indices + write, buf, bn); write += bn; bn = 0; }
            }
        }
        if (bn) eng_wc_flush_u32(indices + write, buf, bn);
        break;
    }
    case RSX_PRIMITIVE_QUADS: {
        _Alignas(64) u32 buf[1024];
        u32 bn = 0;
        const u32 nq = source_refs / 4u;
        if (!occurrence_to_unique) {
            u32 q = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
            if (nq >= 4u) {
                static const u32 kQ0[4] = {  0u,  1u,  2u,  2u };
                static const u32 kQ1[4] = {  3u,  0u,  4u,  5u };
                static const u32 kQ2[4] = {  6u,  6u,  7u,  4u };
                static const u32 kQ3[4] = {  8u,  9u, 10u, 10u };
                static const u32 kQ4[4] = { 11u,  8u, 12u, 13u };
                static const u32 kQ5[4] = { 14u, 14u, 15u, 12u };
                const uint32x4_t vstep = vdupq_n_u32(16u);
                uint32x4_t v0 = vld1q_u32(kQ0), v1 = vld1q_u32(kQ1), v2 = vld1q_u32(kQ2);
                uint32x4_t v3 = vld1q_u32(kQ3), v4 = vld1q_u32(kQ4), v5 = vld1q_u32(kQ5);
                for (; q + 4u <= nq; q += 4u) {
                    vst1q_u32(buf + bn,       v0);
                    vst1q_u32(buf + bn + 4u,  v1);
                    vst1q_u32(buf + bn + 8u,  v2);
                    vst1q_u32(buf + bn + 12u, v3);
                    vst1q_u32(buf + bn + 16u, v4);
                    vst1q_u32(buf + bn + 20u, v5);
                    bn += 24u;
                    v0 = vaddq_u32(v0, vstep); v1 = vaddq_u32(v1, vstep); v2 = vaddq_u32(v2, vstep);
                    v3 = vaddq_u32(v3, vstep); v4 = vaddq_u32(v4, vstep); v5 = vaddq_u32(v5, vstep);
                    if (bn >= 960u) { eng_wc_flush_u32(indices + write, buf, bn); write += bn; bn = 0; }
                }
            }
#endif
            for (; q < nq; q++) {
                const u32 base = q * 4u;
                buf[bn++] = base;        buf[bn++] = base + 1u; buf[bn++] = base + 2u;
                buf[bn++] = base + 2u;   buf[bn++] = base + 3u; buf[bn++] = base;
                if (bn >= 1008u) { eng_wc_flush_u32(indices + write, buf, bn); write += bn; bn = 0; }
            }
        } else {
            for (u32 q = 0; q < nq; q++) {
                const u32 base = q * 4u;
                const u32 i0 = occurrence_to_unique[base];
                const u32 i1 = occurrence_to_unique[base + 1u];
                const u32 i2 = occurrence_to_unique[base + 2u];
                const u32 i3 = occurrence_to_unique[base + 3u];
                buf[bn++] = i0; buf[bn++] = i1; buf[bn++] = i2;
                buf[bn++] = i2; buf[bn++] = i3; buf[bn++] = i0;
                if (bn >= 1008u) { eng_wc_flush_u32(indices + write, buf, bn); write += bn; bn = 0; }
            }
        }
        if (bn) eng_wc_flush_u32(indices + write, buf, bn);
        break;
    }
    default:
        break;
    }
}

/* Does this primitive become an indexed triangle list, and is the index buffer
 * needed at all? rsx_vertex_topology_plan answers that for the reference
 * engine, whose own expansion stops at quads. Quad strips and polygons are
 * this engine's, so their two cases are decided here rather than in the
 * shared helper, which the vendored rsx_live_draw.c also calls. */
static int eng_topology_rebuild(u32 primitive, int refs_remapped, int* indexed)
{
    if (primitive == RSX_PRIMITIVE_QUAD_STRIP ||
        primitive == RSX_PRIMITIVE_POLYGON) {
        (void)refs_remapped;
        *indexed = 1;
        return 1;
    }
    return rsx_vertex_topology_plan(primitive, refs_remapped, indexed);
}

/* ---- surfaces ------------------------------------------------------------ */

static rsx_be_format eng_surface_format(u32 color_format)
{
    switch (color_format & 0x1Fu) {
    case RSX_SURFACE_FMT_F_W16Z16Y16X16: return RSX_BE_FMT_R16G16B16A16F;
    case 0x0C: return RSX_BE_FMT_R32G32B32A32F;
    case 0x0D: return RSX_BE_FMT_R32F;
    default:   return RSX_BE_FMT_R8G8B8A8;
    }
}

/* Decode the guest's own bytes behind a colour surface into host R,G,B,A rows
 * so a freshly created target starts with what the title CPU-initialised it
 * to. Returns the staging pointer, or NULL when the bytes are unreadable or
 * the format is not one the decoder handles. */
static const void* eng_surface_seed(u32 location, u32 offset, u32 w, u32 h,
                                    rsx_be_format fmt, u32* out_row_bytes)
{
    *out_row_bytes = 0;
    if (fmt != RSX_BE_FMT_R8G8B8A8) return NULL;
    /* Only a surface in IO-mapped MAIN memory is seeded. RSX local memory is
     * reserved and not backed by this tree's guest VM -- runtime/memory/vm.h
     * maps the whole space PROT_NONE and commits main memory and the stacks,
     * leaving a runner to commit what its own title needs -- so reading a VRAM
     * surface's backing would fault long before it could help. Both halves are
     * checked: the DMA context says which space the offset is in, and the IO
     * table says the page is really mapped. */
    if (location != RSX_LOCATION_MAIN ||
        (!s_guest_reader && !cellGcmResolveIO(offset))) return NULL;
    rsx_tex_layout tl;
    /* A8R8G8B8 with the LN bit: a surface is linear, never swizzled. */
    rsx_texture_layout(0x85u | 0x20u, w, h, &tl);
    if (!tl.face_bytes || !tl.dst_row_bytes) return NULL;
    const u8* src = eng_guest_linear(location, offset, tl.face_bytes);
    if (!src) return NULL;
    const u32 bytes = tl.dst_row_bytes * tl.rows;
    if (g.tex_staging_cap < bytes) {
        u8* n = (u8*)realloc(g.tex_staging, bytes);
        if (!n) return NULL;
        g.tex_staging = n;
        g.tex_staging_cap = bytes;
    }
    rsx_texture_decode(g.tex_staging, tl.dst_row_bytes, src, w, h, &tl,
                       rsx_texture_argb_is_rgba());
    *out_row_bytes = tl.dst_row_bytes;
    return g.tex_staging;
}

/* The surface and zeta tables keep every target a title has rendered to, and
 * nothing used to take an entry out. A title that runs through enough scenes
 * fills both 64-entry tables, and a target created after that got no slot: a
 * shadow map was rendered nowhere and read back as zeros from guest memory, so
 * every shadow it casts was lost. A full table now gives up the entry used
 * longest ago, if that was before the previous frame; anything this frame or
 * the last one used stays, and with nothing older the table is too small for
 * the frame and the caller gets no slot, as before. What an evicted target
 * held and guest memory never got is gone, as it is for any address the
 * engine never saw. Returns the slot, or ENG_INVALID. */
#define ENG_EVICT_MIN_AGE 2u
static u32 eng_oldest_slot(const char* what, const u32* last_use, size_t stride, u32 n, u32 keep)
{
    u32 best = ENG_INVALID, best_use = 0;
    for (u32 i = 0; i < n; i++) {
        const u32 use = *(const u32*)((const u8*)last_use + i * stride);
        if (i == keep || g.frames - use < ENG_EVICT_MIN_AGE) continue;
        if (best == ENG_INVALID || use < best_use) { best = i; best_use = use; }
    }
    static u32 evict_logs = 0, full_logs = 0;
    if (best != ENG_INVALID ? PS3_LOG_FIRST(evict_logs, 4) : PS3_LOG_FIRST(full_logs, 8))
        fprintf(stderr, "[rsx engine] %s table full: %s\n", what,
                best == ENG_INVALID ? "every entry was used this frame or the last, none evicted"
                                    : "evicting the least recently used");
    return best;
}

/* PS3RECOMP_RSX_TARGET_CHURN=1 (diagnostic, off by default; read at engine
 * init): count colour and depth target creations per guest address,
 * aggregated by transition (kind, location, offset, old format and size ->
 * new format and size; a first creation at an address shows "new"), and
 * print the busiest twelve with per-second rates every two seconds and once
 * more at shutdown. A title that re-creates the same target every frame
 * shows up here as a steady rate. Numbers only. */
#define ENG_CHURN_ROWS 256u
#define ENG_CHURN_NONE 0xFFFFFFFFu
typedef struct {
    u32 kind, location, offset, ofmt, ow, oh, nfmt, nw, nh;
    unsigned long long n;
} eng_churn_row;
static int s_churn_on;
static eng_churn_row s_churn[ENG_CHURN_ROWS];
static unsigned long long s_churn_creates, s_churn_releases, s_churn_flips, s_churn_t0;

static unsigned long long eng_churn_now_ns(void)
{
    struct timespec ts;
#if defined(_WIN32)
    timespec_get(&ts, TIME_UTC);
#else
    clock_gettime(CLOCK_MONOTONIC, &ts);
#endif
    return (unsigned long long)ts.tv_sec * 1000000000ull + (unsigned long long)ts.tv_nsec;
}

static void eng_churn_reset(unsigned long long now)
{
    memset(s_churn, 0, sizeof s_churn);
    s_churn_creates = s_churn_releases = s_churn_flips = 0;
    s_churn_t0 = now;
}

/* Prints and resets when two seconds have passed, or always when `final`. */
static void eng_churn_report(int final)
{
    if (!s_churn_on) return;
    const unsigned long long now = eng_churn_now_ns();
    if (!final && now - s_churn_t0 < 2000000000ull) return;
    if (final && !s_churn_creates && !s_churn_flips) return;
    double secs = (double)(now - s_churn_t0) / 1e9;
    if (secs < 1e-3) secs = 1e-3;
    fprintf(stderr, "[target churn] %.1f s: engine flips=%llu creates=%llu (%.1f/s) releases=%llu (%.1f/s)\n",
            secs, s_churn_flips, s_churn_creates, (double)s_churn_creates / secs,
            s_churn_releases, (double)s_churn_releases / secs);
    for (int k = 0; k < 12; k++) {
        int best = -1;
        for (u32 i = 0; i < ENG_CHURN_ROWS; i++)
            if (s_churn[i].n && (best < 0 || s_churn[i].n > s_churn[best].n)) best = (int)i;
        if (best < 0) break;
        const eng_churn_row* r = &s_churn[best];
        if (r->ofmt == ENG_CHURN_NONE)
            fprintf(stderr, "[target churn]   %s %u:0x%08X new -> fmt %u %ux%u: %llu (%.1f/s)\n",
                    r->kind ? "depth" : "color", r->location, r->offset,
                    r->nfmt, r->nw, r->nh, r->n, (double)r->n / secs);
        else
            fprintf(stderr, "[target churn]   %s %u:0x%08X fmt %u %ux%u -> fmt %u %ux%u: %llu (%.1f/s)\n",
                    r->kind ? "depth" : "color", r->location, r->offset,
                    r->ofmt, r->ow, r->oh, r->nfmt, r->nw, r->nh, r->n, (double)r->n / secs);
        s_churn[best].n = 0;
    }
    eng_churn_reset(now);
}

/* A target was created at (location, offset). `ofmt` is ENG_CHURN_NONE when
 * no target of this address was replaced; `released` when an old target
 * (of this or an evicted address) was released for it. */
static void eng_churn_note(u32 kind, u32 location, u32 offset, u32 ofmt, u32 ow, u32 oh,
                           u32 nfmt, u32 nw, u32 nh, int released)
{
    if (!s_churn_on) return;
    eng_churn_report(0);   /* on time, whether or not flips reach the engine */
    s_churn_creates++;
    if (released) s_churn_releases++;
    for (u32 i = 0; i < ENG_CHURN_ROWS; i++) {
        eng_churn_row* r = &s_churn[i];
        if (!r->n) {
            *r = (eng_churn_row){kind, location, offset, ofmt, ow, oh, nfmt, nw, nh, 1};
            return;
        }
        if (r->kind == kind && r->location == location && r->offset == offset &&
            r->ofmt == ofmt && r->ow == ow && r->oh == oh &&
            r->nfmt == nfmt && r->nw == nw && r->nh == nh) { r->n++; return; }
    }
    /* Table full: the totals above still count it. */
}

/* The colour target for this (location, offset), created or reallocated when
 * the size or format moved. Returns a slot index, or ENG_INVALID.
 * rsx_live_draw.c's surface_get (2605-2690).
 *
 * A smaller clip on the same rows is the same memory, not a new surface: with
 * the same format and pitch, RSX draws into the top-left of what is already
 * there. God of War: Ascension renders its scene into a 1280x720 target, then
 * runs a 640x360 pass at the same address and pitch and copies the full
 * 1280x720 out for its SPU anti-aliasing; recreating the target at 640x360
 * lost the scene and left that quarter of the frame black.
 *
 * Only on the same sample grid, though: an antialiased target is stored at
 * sample resolution, so the same memory declared without antialiasing is a
 * different layout, and drawing it into the larger target would squeeze the
 * frame into its left part. */
static u32 eng_surface_get(u32 location, u32 offset, u32 want_w, u32 want_h,
                          rsx_be_format want_fmt, u32 pitch, u32 aa_grid)
{
    if (!want_w) want_w = g.width;
    if (!want_h) want_h = g.height;

    u32 slot = ENG_MAX_SURFACES;
    for (u32 i = 0; i < g.n_surfaces; i++)
        if (g.surfaces[i].location == location && g.surfaces[i].offset == offset) {
            const eng_surface* s = &g.surfaces[i];
            if (s->fmt == want_fmt &&
                ((s->w == want_w && s->h == want_h) ||
                 (pitch && s->pitch == pitch && s->aa_grid == aa_grid &&
                  s->w >= want_w && s->h >= want_h))) {
                g.surfaces[i].last_use = g.frames;
                return i;
            }
            slot = i;
            break;
        }

    /* Never destroy a usable render target because one malformed command
     * decoded a guest pointer as clip dimensions. */
    if (want_w > ENG_MAX_SURFACE_DIM || want_h > ENG_MAX_SURFACE_DIM) {
        static u32 logs = 0;
        if (PS3_LOG_FIRST(logs, 8))
            fprintf(stderr, "[rsx engine] rejected implausible surface 0x%X %ux%u;"
                            " keeping the %s target\n", offset, want_w, want_h,
                    slot < ENG_MAX_SURFACES ? "existing" : "absent");
        return slot < ENG_MAX_SURFACES ? slot : ENG_INVALID;
    }
    int evicted = 0;
    if (slot == ENG_MAX_SURFACES) {
        if (g.n_surfaces < ENG_MAX_SURFACES) {
            slot = g.n_surfaces;
        } else {
            slot = eng_oldest_slot("surface", &g.surfaces[0].last_use, sizeof(eng_surface),
                                   g.n_surfaces, g.last_present_surface);
            if (slot == ENG_INVALID) return ENG_INVALID;
            evicted = 1;
        }
    }

    u32 seed_row = 0;
    const void* seed = eng_surface_seed(location, offset, want_w, want_h,
                                        want_fmt, &seed_row);
    const u32 handle = g.be->color_target_create(g.be->user, want_fmt,
                                                 want_w, want_h, seed, seed_row);
    if (!handle)
        return (!evicted && slot < g.n_surfaces && g.surfaces[slot].handle) ? slot : ENG_INVALID;

    eng_surface* s = &g.surfaces[slot];
    if (s_churn_on) {
        const int same = slot < g.n_surfaces && s->handle &&
                         s->location == location && s->offset == offset;
        eng_churn_note(0, location, offset, same ? (u32)s->fmt : ENG_CHURN_NONE,
                       same ? s->w : 0, same ? s->h : 0, (u32)want_fmt, want_w, want_h,
                       slot < g.n_surfaces && s->handle != 0);
    }
    if (s->feedback) { g.be->texture_release(g.be->user, s->feedback); s->feedback = 0; }
    s->feedback_pass = 0;
    if (s->handle) g.be->color_target_release(g.be->user, s->handle);
    s->location = location; s->offset = offset;
    s->w = want_w; s->h = want_h; s->fmt = want_fmt; s->aa_grid = aa_grid;
    s->handle = handle;
    s->color_serial = 0;
    s->guest_dirty = 0;
    s->last_use = g.frames;
    if (slot == g.n_surfaces) g.n_surfaces++;
    g.target_cache_valid = 0;
    { static u32 logs = 0; if (PS3_LOG_FIRST(logs, 16))
        fprintf(stderr, "[rsx engine] surface %u:0x%08X %ux%u fmt %d%s\n",
                location, offset, want_w, want_h, (int)want_fmt,
                seed ? " (seeded from guest memory)" : ""); }
    return slot;
}

/* The colour targets SET_SURFACE_COLOR_TARGET names, as slots into
 * g.surfaces, with A first. One for an ordinary draw; an MRT set adds B, C
 * and D, each created at target A's size and format, which is the rule the
 * vtable path's target_for binds by. Resolution stops at the first member
 * that cannot be created, as that path stops at the first gap. Returns how
 * many were resolved, or 0. */
static int eng_is_depth_only(const rsx_dsp_surface* sf, u32 color_mask)
{
    if (sf->color_target == CELL_GCM_SURFACE_TARGET_NONE) return 1;
    const u32 sel = (sf->color_target == CELL_GCM_SURFACE_TARGET_1) ? 1u : 0u;
    if (color_mask == 0u && sf->zeta_offset != 0u &&
        sf->color_pitch[sel] <= 64u && sf->clip_w > 64u)
        return 1;
    return 0;
}

static u32 eng_current_target_set(u32 slots[RSX_BE_MAX_COLOR_TARGETS])
{
    rsx_dsp_surface sf;
    eng_get_surface_cached(&sf);
    /* SET_SURFACE_COLOR_TARGET 2 selects B alone; every other value starts at
     * A, and the MRT selectors add B, C and D on top of it. */
    const u32 sel = (sf.color_target == CELL_GCM_SURFACE_TARGET_1) ? 1u : 0u;
    const rsx_be_format fmt = eng_surface_format(sf.color_format);
    const u32 aa_grid = sf.aa_sx | (sf.aa_sy << 8);
    const u32 first = eng_surface_get(sf.color_location[sel], sf.color_offset[sel],
                                      sf.clip_w, sf.clip_h, fmt, sf.color_pitch[sel], aa_grid);
    if (first == ENG_INVALID) return 0;
    g.surfaces[first].pitch = sf.color_pitch[sel];
    slots[0] = first;
    u32 n = 1;

    static const u32 mrt_from[3] = {
        CELL_GCM_SURFACE_TARGET_MRT1, CELL_GCM_SURFACE_TARGET_MRT2,
        CELL_GCM_SURFACE_TARGET_MRT3
    };
    for (u32 i = 0; i < 3; i++) {
        if (sf.color_target < mrt_from[i]) break;
        /* At A's size, which may be larger than the clip (see above): the
         * framebuffer takes A's extent, and every attachment must cover it. */
        const u32 slot = eng_surface_get(sf.color_location[i + 1],
                                         sf.color_offset[i + 1],
                                         g.surfaces[first].w, g.surfaces[first].h, fmt,
                                         sf.color_pitch[i + 1], aa_grid);
        if (slot == ENG_INVALID) break;
        g.surfaces[slot].pitch = sf.color_pitch[i + 1];
        /* A set naming one buffer twice would attach the same target twice,
         * which no host API allows. */
        int seen = 0;
        for (u32 k = 0; k < n; k++) if (slots[k] == slot) seen = 1;
        if (seen) break;
        slots[n++] = slot;
    }
    return n;
}

/* ---- coherence with guest memory around 2D transfers ------------------- */

/* Bytes per pixel of a surface a 2D transfer can touch: A8R8G8B8, and the
 * FP16 RGBA target an HDR pass renders into (Twisted Metal copies its bloom
 * out of one for the SPU post-FX). 0 for any other format. */
static u32 eng_transfer_bpp(rsx_be_format fmt)
{
    switch (fmt) {
    case RSX_BE_FMT_R8G8B8A8:      return 4u;
    case RSX_BE_FMT_R16G16B16A16F: return 8u;
    default:                       return 0u;
    }
}

/* The surface holding guest bytes [offset, offset + pitch * h), with the byte
 * position of `offset` inside its row (*xb) and its row (*y). Only a surface
 * laid out with the transfer's own pitch qualifies: another pitch puts the
 * rows elsewhere. The CLOSEST base at or below the address wins: surfaces'
 * guest ranges overlap, and an FP16 target right after an RGBA8 one must not
 * resolve into the RGBA8 one's rows (rsx_live_draw.c's resolve takes the same
 * rule, and its comment records copying out of a stale surface at 0x0 before
 * it did). */
static u32 eng_surface_at(u32 location, u32 offset, u32 pitch, u32* xb, u32* y)
{
    u32 best = ENG_INVALID;
    for (u32 i = 0; i < g.n_surfaces; i++) {
        const eng_surface* s = &g.surfaces[i];
        if (!s->handle || s->location != location || offset < s->offset) continue;
        const u32 bpp = eng_transfer_bpp(s->fmt);
        if (!bpp || s->pitch != pitch) continue;
        const u32 d = offset - s->offset;
        if (d / pitch >= s->h || d % pitch >= s->w * bpp) continue;
        if (best != ENG_INVALID && g.surfaces[best].offset > s->offset) continue;
        best = i;
        *xb = d % pitch;
        *y = d / pitch;
    }
    return best;
}

static u8* s_coherence_rows;
static u32 s_coherence_cap;

/* RSX_ENGINE_COHERENCE_LOG=<n>: log the first n transfers the engine syncs,
 * with how many non-zero pixels moved -- the question when a composite comes
 * out black is whether the GPU surface had anything in it. */
static int eng_coherence_log(void)
{
    static int left = -1;
    if (left < 0) { const char* e = getenv("RSX_ENGINE_COHERENCE_LOG"); left = e ? atoi(e) : 0; }
    return left > 0 ? left-- : 0;
}

/* Pixels of `bpp` bytes whose colour (the first three quarters: R,G,B) is
 * not all zero. */
static u32 eng_nonzero_pixels(const u8* rows, u32 n, u32 bpp)
{
    u32 k = 0;
    for (u32 i = 0; i < n; i++, rows += bpp) {
        u8 any = 0;
        for (u32 b = 0; b < bpp * 3u / 4u; b++) any |= rows[b];
        k += any != 0;
    }
    return k;
}

static u8* eng_coherence_buffer(u32 bytes)
{
    if (s_coherence_cap < bytes) {
        u8* n = (u8*)realloc(s_coherence_rows, bytes);
        if (!n) return NULL;
        s_coherence_rows = n;
        s_coherence_cap = bytes;
    }
    return s_coherence_rows;
}

/* One row of 32-bit pixels between the backend's R,G,B,A and the guest's
 * A8R8G8B8 bytes (or straight through with TEX_RGBA). Copied a byte at a
 * time, with the TEX_RGBA test inside the loop, these two conversions were
 * about a quarter of the FIFO thread's time while Twisted Metal booted; at
 * the -O2 the runtime builds with, GCC vectorises neither form. Each pixel is
 * one 32-bit rotate instead: bytes s0..s3 load as s0 | s1<<8 | s2<<16 | s3<<24
 * on a little-endian host (ps3emu/endian.h), so rotating left by 8 gives
 * s3,s0,s1,s2 (to the guest) and right by 8 gives s1,s2,s3,s0 (from it). */
static void eng_row_convert(u8* dst, const u8* src, u32 w, int rgba, int to_guest)
{
    if (rgba) { memcpy(dst, src, (size_t)w * 4u); return; }
    for (u32 c = 0; c < w; c++) {
        u32 v;
        memcpy(&v, src + (size_t)c * 4u, 4);
        v = to_guest ? (v << 8) | (v >> 24) : (v >> 8) | (v << 24);
        memcpy(dst + (size_t)c * 4u, &v, 4);
    }
}

int rsx_draw_engine_blit(u32 src_location, u32 src_offset, u32 src_pitch,
                         u32 src_x, u32 src_y,
                         u32 dst_location, u32 dst_offset, u32 dst_pitch,
                         u32 dst_x, u32 dst_y, u32 w, u32 h)
{
    if (!g.ready || !g.be->surface_blit || !src_pitch || !dst_pitch || !w || !h)
        return 0;
    u32 sxb = 0, sy = 0;
    const u32 sslot = eng_surface_at(src_location,
                                     src_offset + src_y * src_pitch + src_x * 4u,
                                     src_pitch, &sxb, &sy);
    if (sslot == ENG_INVALID) return 0;
    eng_surface* ss = &g.surfaces[sslot];
    if (!ss->guest_dirty) return 0;
    const u32 sbpp = eng_transfer_bpp(ss->fmt);
    if (!sbpp || (sxb % sbpp) != 0) return 0;
    const u32 sx = sxb / sbpp;
    if (sx + w > ss->w || sy + h > ss->h) return 0;

    u32 dxb = 0, dy = 0;
    u32 dslot = eng_surface_at(dst_location,
                               dst_offset + dst_y * dst_pitch + dst_x * 4u,
                               dst_pitch, &dxb, &dy);
    if (dslot == ENG_INVALID && dst_location == RSX_LOCATION_LOCAL &&
        dst_x == 0 && dst_y == 0 && dst_pitch >= w * sbpp) {
        u32 want_w = w;
        if ((dst_pitch % sbpp) == 0 && (dst_pitch / sbpp) >= w && (dst_pitch / sbpp) <= 4096u)
            want_w = dst_pitch / sbpp;
        u32 want_h = (dst_pitch == src_pitch && src_y == 0 && ss->h >= h) ? ss->h : h;
        dslot = eng_surface_get(dst_location, dst_offset, want_w, want_h, ss->fmt, dst_pitch, ss->aa_grid);
        if (dslot != ENG_INVALID) {
            g.surfaces[dslot].pitch = dst_pitch;
            dxb = 0;
            dy = 0;
        }
    }
    if (dslot == ENG_INVALID || dslot == sslot) return 0;
    eng_surface* ds = &g.surfaces[dslot];
    const u32 dbpp = eng_transfer_bpp(ds->fmt);
    if (ds->fmt != ss->fmt || !dbpp || (dxb % dbpp) != 0) return 0;
    const u32 dx = dxb / dbpp;
    if (dx + w > ds->w || dy + h > ds->h) return 0;

    if (!g.be->surface_blit(g.be->user, ds->handle, dx, dy, ss->handle, sx, sy, w, h))
        return 0;
    g.be_cache_valid = 0;
    ds->last_use = g.frames;
    ds->color_serial = ++g.pass_serial;
    ds->guest_dirty = 1;
    ds->feedback_pass = 0;
    s_eng_prof.gr_skips++;
    return 1;
}

void rsx_draw_engine_guest_read(u32 location, u32 offset, u32 pitch, u32 w, u32 h)
{
    if (!g.ready || !g.be->readback || !pitch || !w || !h) return;
    u32 xb = 0, y = 0;
    const u32 slot = eng_surface_at(location, offset, pitch, &xb, &y);
    if (slot == ENG_INVALID) {
        if (eng_coherence_log())
            fprintf(stderr, "[rsx engine] guest_read %u:0x%08X %ux%u: no surface\n",
                    location, offset, w, h);
        return;
    }
    eng_surface* s = &g.surfaces[slot];
    if (!s->guest_dirty) {
        s_eng_prof.gr_skips++;
        return;
    }
    s_eng_prof.gr_hits++;
    { static u32 gr_logs = 0;
      if (PS3_LOG_FIRST(gr_logs, 16))
          fprintf(stderr, "[GR-HIT #%u] loc=%u off=0x%08X %ux%u pitch=%u -> surf[%u]=0x%08X (%ux%u pitch=%u)\n",
                  gr_logs, location, offset, w, h, pitch, slot, s->offset, s->w, s->h, s->pitch); }
    const u32 bpp = eng_transfer_bpp(s->fmt);
    /* The transfer counts 32-bit pixels, so w * 4 bytes per row; an FP16
     * surface pixel is two of them. Read back every surface pixel those bytes
     * touch, then store exactly the bytes. */
    u32 bytes = w * 4u;
    if (xb + bytes > s->w * bpp) bytes = s->w * bpp - xb;
    if (y + h > s->h) h = s->h - y;
    const u32 x = xb / bpp, skip = xb % bpp;
    const u32 n = (skip + bytes + bpp - 1u) / bpp;
    u8* rows = eng_coherence_buffer(n * bpp * h);
    if (!rows) return;
#ifndef __SWITCH__
    g.be->submit_and_wait(g.be->user, RSX_BE_FLUSH_GUEST_REFERENCE);
#endif
    g.be->readback(g.be->user, s->handle, x, y, n, h, rows, n * bpp);
    g.be_cache_valid = 0;
    if (x == 0 && y == 0 && n == s->w && h == s->h)
        s->guest_dirty = 0;
    if (eng_coherence_log())
        fprintf(stderr, "[rsx engine] guest_read %u:0x%08X %ux%u <- surface 0x%08X (%u bpp) at %u,%u:"
                        " %u non-zero pixels\n", location, offset, w, h, s->offset, bpp, x, y,
                eng_nonzero_pixels(rows, n * h, bpp));
    const int rgba = rsx_texture_argb_is_rgba();
    for (u32 r = 0; r < h; r++) {
        u8* dst = (u8*)eng_guest_ptr(NULL, location, offset + r * pitch, bytes);
        if (!dst) return;
        u8* src = rows + (size_t)r * n * bpp;
        if (bpp == 8u) {
            /* R,G,B,A halves, each stored big-endian: the layout
             * rsx_texture_decode reads W16_Z16_Y16_X16_FLOAT from. */
            for (u32 c = 0; c < n * 4u; c++) {
                const u8 t = src[2 * c]; src[2 * c] = src[2 * c + 1]; src[2 * c + 1] = t;
            }
        } else if (!rgba) {
            eng_row_convert(src, src, n, 0, 1);   /* in place: one pixel per load/store */
        }
        if (rsx_tiling_active()) rsx_tiled_write(&s_eng_mem, location, offset + r * pitch, src + skip, bytes);
        else                     memcpy(dst, src + skip, bytes);
    }
}

void rsx_draw_engine_guest_wrote(u32 location, u32 offset, u32 pitch, u32 w, u32 h)
{
    if (!g.ready || !g.be->color_target_write || !pitch || !w || !h) return;
    u32 x = 0, y = 0;
    const u32 slot = eng_surface_at(location, offset, pitch, &x, &y);
    /* color_target_write takes R,G,B,A bytes: an A8R8G8B8 surface only. */
    if (slot == ENG_INVALID || g.surfaces[slot].fmt != RSX_BE_FMT_R8G8B8A8) {
        if (eng_coherence_log())
            fprintf(stderr, "[rsx engine] guest_wrote %u:0x%08X %ux%u: no A8R8G8B8 surface\n",
                    location, offset, w, h);
        return;
    }
    x /= 4u;
    const eng_surface* s = &g.surfaces[slot];
    if (x + w > s->w) w = s->w - x;
    if (y + h > s->h) h = s->h - y;
    u8* rows = eng_coherence_buffer(w * 4u * h);
    if (!rows) return;
    const int rgba = rsx_texture_argb_is_rgba();
    for (u32 r = 0; r < h; r++) {
        const u8* src = eng_guest_linear(location, offset + r * pitch, w * 4u);
        if (!src) return;
        eng_row_convert(rows + (size_t)r * w * 4u, src, w, rgba, 0);
    }
    if (eng_coherence_log())
        fprintf(stderr, "[rsx engine] guest_wrote %u:0x%08X %ux%u -> surface 0x%08X at %u,%u:"
                        " %u non-zero pixels\n", location, offset, w, h, s->offset, x, y,
                eng_nonzero_pixels(rows, w * h, 4u));
    g.be->color_target_write(g.be->user, s->handle, x, y, w, h, rows, w * 4u);
    g.surfaces[slot].feedback_pass = 0;   /* a shared own-target copy no longer shows the target */
}

static u32 eng_current_surface(void)
{
    u32 slots[RSX_BE_MAX_COLOR_TARGETS];
    return eng_current_target_set(slots) ? slots[0] : ENG_INVALID;
}

/* ---- per-zeta depth ------------------------------------------------------ */

/* One depth target per guest zeta address. Sharing a single resource across a
 * title's shadow, scene and post passes cross-contaminates later depth tests;
 * upstream's ef3271b records that as "the black player-character mass". */
static void eng_zdepth_extend(eng_zdepth* z, u32 rt_w, u32 rt_h)
{
    if (!rt_w) rt_w = g.width;
    if (!rt_h) rt_h = g.height;
    if (rt_w > z->ext_w) z->ext_w = rt_w < z->w ? rt_w : z->w;
    if (rt_h > z->ext_h) z->ext_h = rt_h < z->h ? rt_h : z->h;
}

static u32 eng_zdepth_get(u32 location, u32 offset, u32 rt_w, u32 rt_h)
{
    /* The attachment must cover the whole canvas: an early pass declaring a
     * smaller clip than the live viewport otherwise gets a target the host
     * API rejects when a later, larger pass binds it. */
    u32 want_w = rt_w > g.width ? rt_w : g.width;
    u32 want_h = rt_h > g.height ? rt_h : g.height;
    if (want_w > ENG_MAX_SURFACE_DIM || want_h > ENG_MAX_SURFACE_DIM)
        return ENG_INVALID;

    u32 slot = ENG_MAX_ZDEPTHS;
    for (u32 i = 0; i < g.n_zdepths; i++) {
        eng_zdepth* z = &g.zdepths[i];
        if (z->location == location && z->offset == offset) {
            if (z->w >= want_w && z->h >= want_h) {
                z->last_use = g.frames;
                eng_zdepth_extend(z, rt_w, rt_h);
                return i;
            }
            slot = i;
            if (want_w < z->w) want_w = z->w;
            if (want_h < z->h) want_h = z->h;
            break;
        }
    }
    int evicted = 0;
    if (slot == ENG_MAX_ZDEPTHS) {
        if (g.n_zdepths < ENG_MAX_ZDEPTHS) {
            slot = g.n_zdepths;
        } else {
            slot = eng_oldest_slot("zeta", &g.zdepths[0].last_use, sizeof(eng_zdepth),
                                   g.n_zdepths, ENG_INVALID);
            if (slot == ENG_INVALID) return ENG_INVALID;
            evicted = 1;
        }
    }

    const u32 handle = g.be->depth_target_create(g.be->user, want_w, want_h);
    if (!handle)
        return (!evicted && slot < g.n_zdepths && g.zdepths[slot].handle) ? slot : ENG_INVALID;

    eng_zdepth* z = &g.zdepths[slot];
    if (s_churn_on) {
        const int same = slot < g.n_zdepths && z->handle &&
                         z->location == location && z->offset == offset;
        eng_churn_note(1, location, offset, same ? 0u : ENG_CHURN_NONE,
                       same ? z->w : 0, same ? z->h : 0, 0u, want_w, want_h,
                       slot < g.n_zdepths && z->handle != 0);
    }
    /* The old size's snapshot goes with it: it can never be valid again. */
    if (z->handle) g.be->depth_target_release(g.be->user, z->handle);
    if (z->conv) g.be->texture_release(g.be->user, z->conv);
    if (z->snapshot) g.be->texture_release(g.be->user, z->snapshot);
    if (z->dbz_copy && g.be->texture_release) g.be->texture_release(g.be->user, z->dbz_copy);
    z->dbz_copy = 0; z->dbz_w = z->dbz_h = 0; z->dbz_serial = 0;
    z->conv = 0;
    z->location = location; z->offset = offset;
    z->w = want_w; z->h = want_h;
    z->handle = handle;
    z->snapshot = 0;
    z->cleared = 0;
    z->had_write = 0;
    z->snapshot_valid = 0;
    z->depth_serial = 0;
    z->guest_dirty = 0;
    z->last_use = g.frames;
    z->ext_w = z->ext_h = 0;
    eng_zdepth_extend(z, rt_w, rt_h);

    if (slot == g.n_zdepths) g.n_zdepths++;
    g.target_cache_valid = 0;
    return slot;
}

/* A depth target read back as a texture, but only once the pass has executed
 * a depth-WRITING draw: a write-enable bit alone does not prove the pass
 * produced a usable depth map, and a clear-only zeta falls through to guest
 * memory instead (rsx_live_draw.c:6016-6018, 6265-6269). */
static u32 eng_zdepth_snapshot(u32 slot, u32 tex_w, u32 tex_h)
{
    eng_zdepth* z = &g.zdepths[slot];
    if (!z->handle || !z->had_write) return 0;
    /* The texture covers the top-left tex_w x tex_h of the zeta. The host
     * depth target is at least canvas-sized (eng_zdepth_get), so a 128x160
     * shadow map lives in the corner of a 1280x720 image; resolving all of it
     * stretched the texture's normalized coordinates over the whole canvas
     * and the lookups landed outside the map. The snapshot is the region the
     * texture names, copied 1:1 from the top-left (as the Vulkan backend's
     * copy already does). */
    const u32 w = (tex_w && tex_w < z->w) ? tex_w : z->w;
    const u32 h = (tex_h && tex_h < z->h) ? tex_h : z->h;
    if (z->snapshot_valid && z->snapshot && z->snap_w == w && z->snap_h == h)
        return z->snapshot;
    if (!g.be->depth_snapshot) return 0;
    const u32 tex = g.be->depth_snapshot(g.be->user, z->handle, w, h);
    if (!tex) return 0;
    /* The stale copy goes. A depth clear invalidates the snapshot and the
     * next read takes a new one, so a shadow map cleared and read every frame
     * used to leak one backend texture a frame per depth target, until the
     * backend's object table filled and new textures came back as 0. The
     * Metal backend keeps a released object until no recorded draw can still
     * name it; the Vulkan one hands back the same handle, refilled. */
    if (z->snapshot && z->snapshot != tex && g.be->texture_release)
        g.be->texture_release(g.be->user, z->snapshot);
    z->snapshot = tex;
    z->snap_w = w;
    z->snap_h = h;
    z->snapshot_valid = 1;
    return tex;
}

/* PS3RECOMP_ENG_DEPTH_VIA_GUEST=1 (read at engine init): a depth target read
 * as A8R8G8B8 or DEPTH16 goes through guest memory even when the backend can
 * convert it itself (eng_zdepth_as_color). */
static int s_depth_via_guest;

/* A Z24S8 depth target read as a linear A8R8G8B8 texture of its own pitch:
 * a deferred renderer rebuilding depth from the bytes. Storing it into guest
 * memory for that (eng_zdepth_to_guest) waits for the GPU, converts on the CPU
 * and decodes and uploads the texture again, every time the depth changed:
 * at several reads a frame that is most of the FIFO thread. The backend
 * converts it on the GPU instead, in command order, into the texels the
 * decode would give, and the unit samples a view of that with its own
 * crossbar. Guest memory is left as it was (guest_dirty stays set for any
 * other reader). That holds for the zeta still bound too: a title may read
 * its depth with depth writes off and the zeta left in place, and the
 * conversion, in command order, takes the depth as the draws so far left it,
 * which is what the store reads back.
 * A Z16 depth target read as a linear DEPTH16 texture of its own pitch, a
 * shadow map, takes the same way: without it every read of a freshly
 * rendered shadow map is a wait for the GPU plus a decode and an upload of
 * up to 2 MB. Returns the view, or 0 for the store through guest memory. */
static u32 eng_zdepth_as_color(u32 slot, const rsx_dsp_texture* t)
{
    eng_zdepth* z = &g.zdepths[slot];
    const u32 base_fmt = t->format & RSX_TEX_FMT_BASE_MASK & ~(u32)RSX_TEX_FMT_UNNORM;
    const int z16 = z->zfmt == 1u;      /* SURFACE_FORMAT Z16 */
    const int bytes = base_fmt == RSX_TEX_FMT_A8R8G8B8 && !z16 && !rsx_texture_argb_is_rgba();
    const int d16 = base_fmt == RSX_TEX_FMT_DEPTH16 && z16;
    if (s_depth_via_guest || !g.be->depth_as_color || !g.be->surface_view ||
        !z->handle || !(bytes || d16) || !(t->format & RSX_TEX_FMT_LINEAR) ||
        t->cubemap || t->dimension == 3 || t->mipmaps > 1)
        return 0;
    const u32 used_w = z->used_w < z->w ? z->used_w : z->w;
    const u32 used_h = z->used_h < z->h ? z->used_h : z->h;
    if (!t->width || !t->height || t->width > used_w || t->height > used_h ||
        t->pitch != z->pitch)
        return 0;
    if (!z->conv || z->conv_serial != z->depth_serial || z->conv_fmt != base_fmt ||
        z->conv_w != t->width || z->conv_h != t->height) {
        const u32 tex = g.be->depth_as_color(g.be->user, z->handle, t->width, t->height,
                                             base_fmt);
        if (!tex) return 0;
        if (z->conv && z->conv != tex) g.be->texture_release(g.be->user, z->conv);
        z->conv = tex;
        z->conv_w = t->width; z->conv_h = t->height; z->conv_fmt = base_fmt;
        z->conv_serial = z->depth_serial;
    }
    return g.be->surface_view(g.be->user, z->conv, t->remap & 0xFFFFu, t->format);
}

/* ---- textures ------------------------------------------------------------ */

static rsx_be_format eng_texfmt(rsx_texfmt f)
{
    switch (f) {
    case RSX_TEXFMT_R8:              return RSX_BE_FMT_R8;
    case RSX_TEXFMT_R8G8:            return RSX_BE_FMT_R8G8;
    case RSX_TEXFMT_R8G8B8A8:        return RSX_BE_FMT_R8G8B8A8;
    case RSX_TEXFMT_BC1:             return RSX_BE_FMT_BC1;
    case RSX_TEXFMT_BC2:             return RSX_BE_FMT_BC2;
    case RSX_TEXFMT_BC3:             return RSX_BE_FMT_BC3;
    case RSX_TEXFMT_R16:             return RSX_BE_FMT_R16;
    case RSX_TEXFMT_R16G16:          return RSX_BE_FMT_R16G16;
    case RSX_TEXFMT_R16G16F:         return RSX_BE_FMT_R16G16F;
    case RSX_TEXFMT_R16G16B16A16F:   return RSX_BE_FMT_R16G16B16A16F;
    case RSX_TEXFMT_R32F:            return RSX_BE_FMT_R32F;
    case RSX_TEXFMT_R32G32B32A32F:   return RSX_BE_FMT_R32G32B32A32F;
    default:                         return RSX_BE_FMT_R8;
    }
}

/* How many guest bytes a texture occupies: the whole mip chain, times six for
 * a cube map. That is what the content hash has to cover, or a title
 * animating one face or one lower level keeps its stale upload. */
static u32 eng_texture_span(u32 fmt, u32 w, u32 h, u32 levels, u32 pitch, int cube)
{
    if (cube) return rsx_texture_cube_face_stride(fmt, w, h, levels, pitch) * 6u;
    rsx_tex_level lv[RSX_MAX_TEXTURE_LEVELS];
    const u32 n = rsx_texture_mip_chain(fmt, w, h, levels, pitch, lv);
    if (!n) return 0;
    return lv[n - 1].offset + lv[n - 1].tl.face_bytes;
}

/* A 3D texture: each level is `depth` slices (halving with the level), one
 * face_bytes each -- consecutive for a linear image, one Morton block for a
 * swizzled one. */
static u32 eng_texture_span_3d(u32 fmt, u32 w, u32 h, u32 depth, u32 levels, u32 pitch)
{
    rsx_tex_level lv[RSX_MAX_TEXTURE_LEVELS];
    const u32 n = rsx_texture_mip_chain(fmt, w, h, levels, pitch, lv);
    if (!n) return 0;
    u32 total = 0, d = depth ? depth : 1u;
    for (u32 m = 0; m < n; m++) { total += lv[m].tl.face_bytes * d; if (d > 1) d >>= 1; }
    return total;
}

/* Slice z of a swizzled 3D level, de-interleaved into row-major rows of
 * w * bpp bytes, so the 2D decode can convert it as a linear image. */
static void eng_deswizzle_3d_slice(u8* dst, const u8* src, u32 w, u32 h, u32 d, u32 z, u32 bpp)
{
    u32 lw = 0, lh = 0, ld = 0;
    while ((1u << lw) < w) lw++;
    while ((1u << lh) < h) lh++;
    while ((1u << ld) < d) ld++;
    for (u32 y = 0; y < h; y++)
        for (u32 x = 0; x < w; x++)
            memcpy(dst + ((size_t)y * w + x) * bpp,
                   src + (size_t)rsx_swizzle_offset_3d(x, y, z, lw, lh, ld) * bpp, bpp);
}

/* Slice z of a block-compressed 3D level in NVIDIA's VTC layout
 * (https://registry.khronos.org/OpenGL/extensions/NV/NV_texture_compression_vtc.txt),
 * into dst in plain S3TC order. Slices go in groups of four, and each 4x4x4
 * block is four consecutive 4x4 blocks, one per layer; the d % 4 slices left
 * over form a last group of 4x4x1, 4x4x2 or 4x4x3 blocks. So block i of slice
 * z is at (4 * floor(z / 4) * blocks + i * n + z % 4) * block_bytes, n the
 * layer count of z's group. For full groups that is the spec's blockIndex; for
 * the last group the spec's formula stores the slices one after another, which
 * contradicts its prose for d % 4 >= 2, and the prose is followed. `blocks` is
 * the blocks in one slice. Only a volume whose width and height are powers of
 * two is stored this way; any other is slice after slice. */
static void eng_unvtc_3d_slice(u8* dst, const u8* src, u32 blocks, u32 d, u32 z, u32 block_bytes)
{
    const u32 group = z & ~3u;
    const u32 n = group + 4 <= d ? 4 : d - group;
    const u8* base = src + (size_t)group * blocks * block_bytes;
    for (u32 i = 0; i < blocks; i++)
        memcpy(dst + (size_t)i * block_bytes,
               base + ((size_t)i * n + (z & 3)) * block_bytes, block_bytes);
}

/* One hash per cached texture per presented frame. Word-at-a-time FNV over
 * the whole span is deliberately cheap: this is a mutation detector, not a
 * content id (rsx_live_draw.c:2002-2026). */
static u64 eng_texture_content_hash(u32 location, u32 offset, u32 span,
                                    int* readable)
{
    /* in tiled main memory, every byte the texture's texels are stored in */
    if (rsx_tiling_active()) rsx_tiling_footprint(location, offset, span, &offset, &span);
    const u8* src = span ? eng_guest_ptr(NULL, location, offset, span) : NULL;
    if (!src) { *readable = 0; return 0; }
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
    u32 c0 = span ^ 0x811c9dc5u, c1 = (span * 2654435761u) ^ 0xdeadbeefu;
    u32 c2 = span ^ 0x9e3779b9u, c3 = (span * 2246822519u) ^ 0xcafebabeu;
    u32 i = 0;
    for (; i + 32u <= span; i += 32u) {
        if ((i & 255u) == 0u && i + 512u <= span)
            __builtin_prefetch(src + i + 512u, 0, 0);
        u64 w0, w1, w2, w3;
        memcpy(&w0, src + i,       8u);
        memcpy(&w1, src + i +  8u, 8u);
        memcpy(&w2, src + i + 16u, 8u);
        memcpy(&w3, src + i + 24u, 8u);
        c0 = __crc32cd(c0, w0);
        c1 = __crc32cd(c1, w1);
        c2 = __crc32cd(c2, w2);
        c3 = __crc32cd(c3, w3);
    }
    for (; i + 8u <= span; i += 8u) {
        u64 word;
        memcpy(&word, src + i, sizeof(word));
        c0 = __crc32cd(c0, word);
        c1 = __crc32cd(c1, word ^ 0x9e3779b97f4a7c15ull);
    }
    for (; i < span; i++) {
        c0 = __crc32cb(c0, src[i]);
        c1 = __crc32cb(c1, src[i] ^ 0x5au);
    }
    *readable = 1;
    return ((u64)(c0 ^ c2)) | ((u64)(c1 ^ c3) << 32);
#else
    u64 hash = 1469598103934665603ull;
    u32 i = 0;
    for (; i + 8 <= span; i += 8) {
        u64 word;
        memcpy(&word, src + i, sizeof(word));
        hash ^= word;
        hash *= 1099511628211ull;
    }
    for (; i < span; i++) { hash ^= src[i]; hash *= 1099511628211ull; }
    *readable = 1;
    return hash;
#endif
}

/* The cheap per-frame change check: 64 bytes out of every 2 KB, plus the
 * last 64. A rewrite of the whole texture (a video frame, a UI redraw, a
 * streamed replacement) changes it at once; a small write between the
 * sampled blocks is left to the full hash, which every texture still gets
 * every ENG_TEXHASH_FULL_EVERY frames. */
#define ENG_TEXHASH_STRIDE      2048u
#define ENG_TEXHASH_FULL_EVERY  256u        /* a power of two */
#define ENG_TEXHASH_SMALL       1024u       /* at or below: full every frame */
static u64 eng_texture_sparse_hash(u32 location, u32 offset, u32 span,
                                   int* readable)
{
    if (rsx_tiling_active()) rsx_tiling_footprint(location, offset, span, &offset, &span);
    const u8* src = span ? eng_guest_ptr(NULL, location, offset, span) : NULL;
    if (!src) { *readable = 0; return 0; }
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
    u32 c0 = span ^ 0x811c9dc5u, c1 = (span * 2654435761u) ^ 0xdeadbeefu;
    for (u32 i = 0; i + 64 <= span; i += ENG_TEXHASH_STRIDE)
        for (u32 k = 0; k < 64; k += 8) {
            u64 word;
            memcpy(&word, src + i + k, sizeof(word));
            c0 = __crc32cd(c0, word);
            c1 = __crc32cd(c1, word ^ 0x9e3779b97f4a7c15ull);
        }
    for (u32 i = span > 64 ? span - 64 : 0; i < span; i++) {
        c0 = __crc32cb(c0, src[i]);
        c1 = __crc32cb(c1, src[i] ^ 0x5au);
    }
    *readable = 1;
    return ((u64)c0) | ((u64)c1 << 32);
#else
    u64 hash = 1469598103934665603ull;
    for (u32 i = 0; i + 64 <= span; i += ENG_TEXHASH_STRIDE)
        for (u32 k = 0; k < 64; k += 8) {
            u64 word;
            memcpy(&word, src + i + k, sizeof(word));
            hash = (hash ^ word) * 1099511628211ull;
        }
    for (u32 i = span > 64 ? span - 64 : 0; i < span; i++)
        hash = (hash ^ src[i]) * 1099511628211ull;
    *readable = 1;
    return hash;
#endif
}

/* Whether a cached texture gets the full hash at this use: always when it
 * is small or under PS3RECOMP_ENG_TEXHASH_FULL=1 (the old behaviour, read
 * at engine init), otherwise once ENG_TEXHASH_FULL_EVERY frames have passed
 * since its last one. New entries start staggered by slot, so the full
 * hashes of a scene's textures spread over the frames instead of landing on
 * the same one. */
static int s_texhash_full_always;
static int eng_texture_full_rehash(u32 span, u32 last_full_frame)
{
    return s_texhash_full_always || span <= ENG_TEXHASH_SMALL ||
           (u32)(g.frames - last_full_frame) >= ENG_TEXHASH_FULL_EVERY;
}

static int eng_staging_reserve(u32 bytes)
{
    if (g.tex_staging_cap >= bytes) return 1;
    u8* n = (u8*)realloc(g.tex_staging, bytes);
    if (!n) return 0;
    g.tex_staging = n;
    g.tex_staging_cap = bytes;
    return 1;
}

/* Decode a guest texture out of guest memory and hand every face and level to
 * the backend. Returns the backend handle, or 0. `into`, when nonzero, is an
 * existing 2D texture of exactly this key to rewrite instead of creating one
 * (rsx_draw_backend.texture_upload_ordered). */
static u32 eng_texture_upload(u32 location, u32 offset, u32 fmt, u32 w, u32 h,
                              u32 levels, u32 pitch, int cube, u32 remap, u32 depth,
                              u32 into)
{
    rsx_tex_level lv[RSX_MAX_TEXTURE_LEVELS];
    const u32 nlv = rsx_texture_mip_chain(fmt, w, h, levels, pitch, lv);
    if (!nlv || !lv[0].tl.face_bytes) return 0;
    /* A volume: every slice of every level decoded and uploaded on its own.
     * inFAMOUS 2's occlusion volumes read an 8x8x8 cone LUT; uploaded as its
     * first slice and sampled in 2D it darkened whole boxes round every prop.
     * A DXT volume too: a retail title's explosion smoke is a 256x256x16 DXT5
     * animation, and its first 64 KB read as one 2D image (four slices'
     * blocks interleaved) drew dark squares where the smoke was. */
    if (!into && depth > 1 && !cube && g.be->texture_create_3d && g.be->texture_upload_3d &&
        (lv[0].tl.compressed || lv[0].tl.bytes_per_texel)) {
        const u32 span = eng_texture_span_3d(fmt, w, h, depth, levels, pitch);
        const u8* src = eng_guest_linear(location, offset, span);
        if (!src) return 0;
        const u32 handle = g.be->texture_create_3d(g.be->user, eng_texfmt(lv[0].tl.fmt),
                                                   w, h, depth, nlv, remap, fmt);
        if (!handle) return 0;
        const u8* level_src = src;
        u32 d = depth;
        for (u32 m = 0; m < nlv; m++) {
            const rsx_tex_layout* tl = &lv[m].tl;
            const int vtc = tl->compressed && !(lv[m].w & (lv[m].w - 1u)) &&
                            !(lv[m].h & (lv[m].h - 1u));
            const u32 lin_bytes = tl->swizzled ? tl->row_bytes * tl->rows : 0u;
            if (!eng_staging_reserve(tl->dst_row_bytes * tl->rows + lin_bytes)) {
                g.be->texture_release(g.be->user, handle);
                return 0;
            }
            for (u32 z = 0; z < d; z++) {
                if (vtc) {
                    /* Block rows go up as they are (rsx_texture_decode only copies them). */
                    eng_unvtc_3d_slice(g.tex_staging, level_src, tl->face_bytes / tl->block_bytes, d, z,
                                       tl->block_bytes);
                } else if (tl->swizzled) {
                    u8* lin = g.tex_staging + tl->dst_row_bytes * tl->rows;
                    eng_deswizzle_3d_slice(lin, level_src, lv[m].w, lv[m].h, d, z, tl->bytes_per_texel);
                    rsx_tex_layout ltl = *tl; ltl.swizzled = 0;
                    rsx_texture_decode(g.tex_staging, tl->dst_row_bytes, lin, lv[m].w, lv[m].h,
                                       &ltl, rsx_texture_argb_is_rgba());
                } else {
                    rsx_texture_decode(g.tex_staging, tl->dst_row_bytes,
                                       level_src + (size_t)z * tl->face_bytes, lv[m].w, lv[m].h,
                                       tl, rsx_texture_argb_is_rgba());
                }
                g.be->texture_upload_3d(g.be->user, handle, z, m, lv[m].w, lv[m].h,
                                        g.tex_staging, tl->dst_row_bytes);
            }
            level_src += (size_t)tl->face_bytes * d;
            if (d > 1) d >>= 1;
        }
        return handle;
    }
    const u32 faces = cube ? 6u : 1u;
    const u32 face_stride = cube
        ? rsx_texture_cube_face_stride(fmt, w, h, levels, pitch) : 0u;
    const u32 span = eng_texture_span(fmt, w, h, levels, pitch, cube);
    const u8* src = eng_guest_linear(location, offset, span);
    if (!src) return 0;

    const u32 handle = into ? into
        : g.be->texture_create(g.be->user, eng_texfmt(lv[0].tl.fmt), w, h, nlv, faces, remap, fmt);
    if (!handle) return 0;

    for (u32 f = 0; f < faces; f++) {
        const u8* face = src + (size_t)f * face_stride;
        for (u32 m = 0; m < nlv; m++) {
            const rsx_tex_layout* tl = &lv[m].tl;
            const u32 upload_bytes = tl->dst_row_bytes * tl->rows;
            const int direct_ok =
                (!tl->swizzled && !tl->compressed &&
                 (tl->base_format == 0x85u || tl->base_format == 0x9Eu ||
                  tl->fmt == RSX_TEXFMT_R8 || tl->fmt == RSX_TEXFMT_R8G8) &&
                 lv[m].w >= 16u &&
                 g.be->texture_begin_upload != NULL &&
                 g.be->texture_commit_upload != NULL);
            u8* wc_dst = direct_ok
                ? (u8*)g.be->texture_begin_upload(g.be->user, handle, upload_bytes)
                : NULL;
            if (!wc_dst) {
                if (!eng_staging_reserve(upload_bytes)) {
                    if (!into) g.be->texture_release(g.be->user, handle);
                    return 0;
                }
            }
            u8* const dec_dst = wc_dst ? wc_dst : g.tex_staging;
            rsx_texture_decode(dec_dst, tl->dst_row_bytes,
                               face + lv[m].offset, lv[m].w, lv[m].h, tl,
                               rsx_texture_argb_is_rgba());
            if (f == 0 && m == 0 && location == RSX_LOCATION_MAIN && w == 1280 && h == 720) {
                static unsigned s_main_vid_log = 0;
                if (s_main_vid_log < 8) {
                    u8 maxSrc = 0, maxDst = 0;
                    const u8* s0 = face + lv[m].offset;
                    u32 src_avail = (lv[m].offset < span) ? (span - lv[m].offset) : 0u;
                    for (u32 k = 0; k + 3u < src_avail; k += 1021u) {
                        u8 r = s0[k], gch = s0[k + 1], b = s0[k + 2];
                        if (r > maxSrc) maxSrc = r;
                        if (gch > maxSrc) maxSrc = gch;
                        if (b > maxSrc) maxSrc = b;
                    }
                    if (!wc_dst) {
                        for (u32 k = 0; k < upload_bytes; k += 1021u) {
                            if (dec_dst[k] > maxDst) maxDst = dec_dst[k];
                        }
                    } else {
                        maxDst = maxSrc;
                    }
                    fprintf(stderr,
                            "[rsx engine] vidTex #%u ea=0x%08X off=0x%08X fmt=0x%02X remap=0x%04X pitch=%u into=%u hd=%u maxSrc=%u maxDst=%u\n",
                            ++s_main_vid_log, cellGcmResolveLocated(0, offset), offset, fmt,
                            remap & 0xFFFFu, pitch, into, handle, (unsigned)maxSrc, (unsigned)maxDst);
                }
            }
            if (wc_dst) {
                g.be->texture_commit_upload(g.be->user, handle, f, m, 0u, 0u,
                                            lv[m].w, lv[m].h, upload_bytes);
            } else {
                g.be->texture_upload(g.be->user, handle, f, m, lv[m].w, lv[m].h,
                                     g.tex_staging, tl->dst_row_bytes, tl->rows);
            }
        }
    }
    return handle;
}

/* The cache slot for a texture unit's bytes, keyed on where they are and what
 * the registers say they are. An already-cached entry is re-hashed at most
 * once per presented frame and re-decoded when the guest changed it, which is
 * what makes an animated UI or a video texture update at all. A miss with the
 * cache full evicts the least recently used entry rather than returning
 * nothing: returning white "made the recovered orphanage render as flat
 * green/black geometry" (rsx_live_draw.c:2326-2334). */
static u32 eng_texture_slot(u32 location, u32 offset, u32 fmt, u32 w, u32 h,
                            u32 levels, u32 pitch, int cube, u32 remap, u32 depth)
{
    if (!w || !h || w > ENG_MAX_TEX_DIM || h > ENG_MAX_TEX_DIM) return 0;
    if (!depth) depth = 1;

    static u16 s_slot_memo[8192];
    const u32 memo = (offset >> 4 ^ offset >> 16 ^ fmt * 0x9E37u ^ w * 31u ^ h ^
                      location << 11) & 8191u;
#define ENG_TEXTURE_KEY_MATCHES(e) ((e)->location == location && (e)->offset == offset && \
        (e)->format == fmt && (e)->width == w && (e)->height == h && \
        (e)->pitch == pitch && (e)->remap == remap && \
        (e)->cubemap == (u32)(cube != 0) && (e)->depth == depth)
    eng_texture* hit = NULL;
    if (s_slot_memo[memo] < g.n_textures && ENG_TEXTURE_KEY_MATCHES(&g.textures[s_slot_memo[memo]])) {
        hit = &g.textures[s_slot_memo[memo]];
        if (hit->handle && hit->last_hash_frame == g.frames) {
            hit->last_use_serial = ++g.texture_use_serial;
            return hit->handle;
        }
    }
    const u32 span = depth > 1 ? eng_texture_span_3d(fmt, w, h, depth, levels, pitch)
                               : eng_texture_span(fmt, w, h, levels, pitch, cube);
    if (!span) return 0;

    if (!hit) {
        for (u32 i = 0; i < g.n_textures; i++)
            if (ENG_TEXTURE_KEY_MATCHES(&g.textures[i])) {
                hit = &g.textures[i];
                s_slot_memo[memo] = (u16)i;
                break;
            }
    }
#undef ENG_TEXTURE_KEY_MATCHES
    if (hit) {
        eng_texture* e = hit;
        if (e->handle && e->last_hash_frame != g.frames) {
            /* Every cached texture used to be hashed in full every frame;
             * in a big scene that is hundreds of MB a second for the few
             * that change. Now the sparse check every frame, and the full
             * hash when it differs, when this entry's turn has come, for a
             * small texture, or after a write the engine saw. */
            int readable = 0;
            u64 hash = e->content_hash;
            const u64 sparse = eng_texture_sparse_hash(location, offset, span,
                                                       &readable);
            /* The engine just stored a surface or depth target over these
             * bytes: they are new, so upload without hashing them all. The
             * stored hash becomes unknown and the next ordinary check
             * re-uploads once rather than miss a change. */
            if (e->rewritten && readable) {
                hash = ~e->content_hash;
                e->rewritten = 0;
            } else if (readable && sparse != e->sparse_hash) {
                if (span <= ENG_TEXHASH_SMALL) {
                    hash = eng_texture_content_hash(location, offset, span, &readable);
                } else {
                    hash = sparse ^ ((u64)span << 32) ^ (~e->content_hash | 1ull);
                    if (hash == e->content_hash) hash ^= 2ull;
                }
                e->last_full_frame = g.frames;
            } else if (readable && eng_texture_full_rehash(span, e->last_full_frame)) {
                hash = eng_texture_content_hash(location, offset, span, &readable);
                e->last_full_frame = g.frames;
            }
            if (readable) e->sparse_hash = sparse;
            e->last_hash_frame = g.frames;
            if (readable && hash != e->content_hash) {
                /* In place when the backend orders the upload after the draws
                 * that sampled the old bytes; a volume keeps create-and-swap,
                 * and so does a different mip count (the key does not hold it,
                 * and the levels to upload would not all exist). */
                const u32 into = (g.be->texture_upload_ordered && depth <= 1 &&
                                  e->levels == levels) ? e->handle : 0u;
                const u32 fresh = eng_texture_upload(location, offset, fmt, w, h,
                                                     levels, pitch, cube, remap, depth, into);
                if (fresh && !into) {
                    g.be->texture_release(g.be->user, e->handle);
                    g.be_cache_valid = 0;
                    e->handle = fresh;
                    e->levels = levels;
                }
                if (fresh) e->content_hash = hash;
            }
        }
        e->last_use_serial = ++g.texture_use_serial;
        return e->handle;
    }

    u32 index;
    u32 evicted = 0;
    if (g.n_textures < ENG_MAX_TEXTURES) {
        index = g.n_textures++;
    } else {
        index = 0;
        for (u32 i = 1; i < g.n_textures; i++)
            if (g.textures[i].last_use_serial < g.textures[index].last_use_serial)
                index = i;
        evicted = g.textures[index].handle;
    }

    eng_texture e;
    memset(&e, 0, sizeof(e));
    e.location = location; e.offset = offset; e.format = fmt;
    e.width = w; e.height = h; e.pitch = pitch;
    e.remap = remap; e.cubemap = (u32)(cube != 0); e.depth = depth; e.levels = levels;
    e.last_hash_frame = g.frames;
    e.last_full_frame = g.frames - (index & (ENG_TEXHASH_FULL_EVERY - 1u));
    e.last_use_serial = ++g.texture_use_serial;
    { int readable = 0;
      e.content_hash = eng_texture_content_hash(location, offset, span, &readable);
      e.sparse_hash = eng_texture_sparse_hash(location, offset, span, &readable); }
    e.handle = eng_texture_upload(location, offset, fmt, w, h, levels, pitch,
                                  cube, remap, depth, 0u);
    if (e.handle && evicted) { g.be->texture_release(g.be->user, evicted); g.be_cache_valid = 0; }
    if (e.handle || !evicted) {
        g.textures[index] = e;
        s_slot_memo[memo] = (u16)index;
    }
    return e.handle;
}

/* ---- surfaces read through guest memory --------------------------------- */

/* A texture may name a surface's bytes in a format the surface was not
 * rendered in: a deferred renderer reads its D24S8 depth buffer as A8R8G8B8
 * to rebuild positions, samples its Z16 shadow map as DEPTH16, and reads back
 * as X32_FLOAT a float it packed into an RGBA8 target. On RSX that is only
 * memory. Here the surface is stored into guest memory in its own layout --
 * the bytes RSX would have left there -- and the texture is then decoded from
 * guest memory like any other, so every format the decoder knows reads them
 * the way RSX would. A surface is stored at most once per write to it. */

/* Re-hash, on their next use rather than next frame, the cached textures that
 * start inside [offset, offset + bytes): their bytes changed within this one. */
static void eng_textures_touch(u32 location, u32 offset, u32 bytes)
{
    for (u32 i = 0; i < g.n_textures; i++) {
        eng_texture* e = &g.textures[i];
        if (e->location == location && e->offset >= offset && e->offset - offset < bytes) {
            e->last_hash_frame = g.frames - 1u;
            e->last_full_frame = g.frames - ENG_TEXHASH_FULL_EVERY;   /* hash it all */
            e->rewritten = 1;
        }
    }
}

/* Formats that read an RGBA8 surface's 32-bit pixels as something else: the
 * host image cannot be sampled as them, the guest bytes can. */
static int eng_format_reinterprets_rgba8(u32 base_fmt)
{
    switch (base_fmt) {
    case RSX_TEX_FMT_DEPTH24_D8:
    case 0x91u:     /* DEPTH24_D8_FLOAT */
    case 0x92u:     /* DEPTH16          */
    case 0x93u:     /* DEPTH16_FLOAT    */
    case 0x95u:     /* Y16_X16          */
    case 0x9Cu:     /* X32_FLOAT        */
    case 0x9Fu:     /* Y16_X16_FLOAT    */
        return 1;
    default:
        return 0;
    }
}

/* Store a colour surface into guest memory, A,R,G,B per pixel at its own
 * pitch. Returns 0 when it cannot, and the caller samples as before. */
static int eng_surface_to_guest(u32 slot)
{
    eng_surface* s = &g.surfaces[slot];
    if (!s->guest_dirty) return 1;
    if (s->fmt != RSX_BE_FMT_R8G8B8A8 || s->pitch < s->w * 4u || !g.be->readback)
        return 0;
    rsx_draw_engine_guest_read(s->location, s->offset, s->pitch, s->w, s->h);
    s->guest_dirty = 0;
    eng_textures_touch(s->location, s->offset, s->pitch * s->h);
    return 1;
}

static float* s_depth_rows;
static u32 s_depth_cap;

/* One row of depth values, clamped to [0, 1] (NaN to 0), quantized and stored
 * big-endian: Z16 as 16 bits, Z24S8 as 24 bits of depth and a zero stencil
 * byte. The format test is hoisted out of the pixel loops and the clamps are
 * selects, so both loops vectorize; a large depth target can be read back
 * several times a frame. */
static void eng_depth_row_to_guest(u8* dst, const float* src, u32 w, u32 bpp)
{
    if (bpp == 2u) {
        for (u32 c = 0; c < w; c++) {
            float d = src[c];
            d = d > 0.0f ? d : 0.0f;
            d = d < 1.0f ? d : 1.0f;
            /* Exactly round(d * 0xFFFF), as depth_as_color takes it: in
             * float the product rounds first and a value within 0.002 of a
             * half could go the other way. */
            const u32 v = (u32)((double)d * 65535.0 + 0.5);
            dst[2u * c] = (u8)(v >> 8); dst[2u * c + 1u] = (u8)v;
        }
        return;
    }
    for (u32 c = 0; c < w; c++) {
        float d = src[c];
        d = d > 0.0f ? d : 0.0f;
        d = d < 1.0f ? d : 1.0f;
        /* Float32 rounding at this magnitude can turn depth 1 into
         * 0x1000000. Quantize in double before storing the 24-bit value. */
        const u32 v = (u32)((double)d * 16777215.0 + 0.5);
        dst[4u * c] = (u8)(v >> 16); dst[4u * c + 1u] = (u8)(v >> 8);
        dst[4u * c + 2u] = (u8)v; dst[4u * c + 3u] = 0;
    }
}

/* Store a depth target into guest memory as its zeta format lays it out:
 * Z16 as one big-endian 16-bit value, Z24S8 as a big-endian word with the
 * depth in the top 24 bits. The stencil byte is written as 0: the host depth
 * target keeps no stencil to copy. Returns 0 when it cannot. */
static int eng_zdepth_to_guest(u32 slot)
{
    eng_zdepth* z = &g.zdepths[slot];
    if (!z->guest_dirty) return 1;
    if (!g.be->depth_readback || !z->handle) return 0;
    const u32 bpp = (z->zfmt == 1u) ? 2u : 4u;      /* SURFACE_FORMAT Z16 = 1 */
    const u32 w = z->used_w < z->w ? z->used_w : z->w;
    const u32 h = z->used_h < z->h ? z->used_h : z->h;
    if (!w || !h || z->pitch < w * bpp) return 0;
    if (s_depth_cap < w * h) {
        float* n = (float*)realloc(s_depth_rows, (size_t)w * h * sizeof(float));
        if (!n) return 0;
        s_depth_rows = n;
        s_depth_cap = w * h;
    }
    g.be->submit_and_wait(g.be->user, RSX_BE_FLUSH_GUEST_REFERENCE);
    if (g.be->depth_readback(g.be->user, z->handle, 0, 0, w, h, s_depth_rows,
                             w * (u32)sizeof(float)) != 0)
        return 0;
    /* Rows of a zeta in tiled main memory are built here and stored through the tiling. */
    const int tiled = eng_tiled(z->location, z->offset, z->pitch * h);
    static u8* tile_row;
    static u32 tile_row_cap;
    if (tiled && tile_row_cap < w * bpp) {
        u8* n = (u8*)realloc(tile_row, w * bpp);
        if (!n) return 0;
        tile_row = n;
        tile_row_cap = w * bpp;
    }
    for (u32 r = 0; r < h; r++) {
        u8* const row = tiled ? tile_row
                              : (u8*)eng_guest_ptr(NULL, z->location, z->offset + r * z->pitch, w * bpp);
        if (!row) return 0;
        eng_depth_row_to_guest(row, s_depth_rows + (size_t)r * w, w, bpp);
        if (tiled) rsx_tiled_write(&s_eng_mem, z->location, z->offset + r * z->pitch, row, w * bpp);
    }
    z->guest_dirty = 0;
    eng_textures_touch(z->location, z->offset, z->pitch * h);
    if (eng_coherence_log())
        fprintf(stderr, "[rsx engine] depth 0x%08X (%s, pitch %u) %ux%u stored to guest memory\n",
                z->offset, bpp == 2u ? "Z16" : "Z24S8", z->pitch, w, h);
    return 1;
}

/* A depth write or clear through the current zeta, recorded with what the
 * guest-memory copy needs to lay it out. */
static void eng_zdepth_wrote(u32 slot, const rsx_dsp_surface* sf)
{
    eng_zdepth* z = &g.zdepths[slot];
    z->depth_serial = ++g.write_serial;
    z->guest_dirty = 1;
    z->zfmt = sf->depth_format;
    z->pitch = sf->zeta_pitch;
    z->used_w = sf->clip_w ? sf->clip_w : g.width;
    z->used_h = sf->clip_h ? sf->clip_h : g.height;
}

static void eng_surfaces_wrote(const u32* targets, u32 n_targets)
{
    const u64 serial = ++g.write_serial;
    for (u32 i = 0; i < n_targets; i++) {
        g.surfaces[targets[i]].color_serial = serial;
        g.surfaces[targets[i]].guest_dirty = 1;
    }
}

/* SET_TEXTURE_FILTER's min field is [18:16] (1 NEAREST, 2 LINEAR, then 3..6,
 * the four combinations of a nearest/linear minification with a
 * nearest/linear mip filter) and mag [26:24]; SET_TEXTURE_CONTROL0 carries
 * max LOD at [18:7] and min LOD at [30:19], both 4.8 fixed point. RSX's LOD
 * bias, SET_TEXTURE_FILTER [12:0], is not applied: the reference engine
 * leaves it at zero too. */
/* SET_TEXTURE_BORDER_COLOR as rsx_be_sampler_desc.border. The colour is
 * ARGB; a depth texture compares against its low 24 bits as depth. inFAMOUS
 * 2's sun shadow maps (DEPTH24_D8, wrap BORDER, a depth compare) set
 * 0x00FFFFFF, depth 1.0, so a lookup outside the map compares against the far
 * plane; read as transparent black it compared against 0 instead and flipped
 * the shadow term for everything the map does not cover.
 * PS3RECOMP_ENG_BORDER=0: always transparent black, the old behaviour. */
static u8 eng_border_class(u32 format, u32 border)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("PS3RECOMP_ENG_BORDER"); on = e ? atoi(e) : 1; }
    if (!on) return 0u;
    const u32 base = format & 0x9Fu;               /* without the LN/UN bits */
    if (base >= 0x90u && base <= 0x93u)            /* DEPTH24_D8(_FLOAT), DEPTH16(_FLOAT) */
        return (border & 0x00FFFFFFu) == 0x00FFFFFFu ? 2u : 0u;   /* 1.0 -> white, 0 -> black */
    if (border == 0x00000000u) return 0u;
    if (border == 0xFF000000u) return 1u;
    if (border == 0xFFFFFFFFu) return 2u;
    return 3u;                                     /* not expressible: edge clamp */
}

static void eng_decode_sampler(u32 filter, u32 wrap, u32 control0,
                               rsx_be_sampler_desc* out)
{
    const u32 minf = (filter >> 16) & 7u;
    const u32 magf = (filter >> 24) & 7u;
    out->min_linear  = (u8)(minf == 2 || minf == 4 || minf == 6);
    out->mag_linear  = (u8)(magf == 2);
    out->mip_present = (u8)(minf >= 3);
    out->mip_linear  = (u8)(minf == 5 || minf == 6);
    out->wrap_s = (u8)(wrap & 0xFu);
    out->wrap_t = (u8)((wrap >> 8) & 0xFu);
    out->wrap_r = (u8)((wrap >> 16) & 0xFu);
    out->min_lod = (float)((control0 >> 19) & 0xFFFu) / 256.0f;
    out->max_lod = out->mip_present ? (float)((control0 >> 7) & 0xFFFu) / 256.0f
                                    : 0.0f;
    if (out->max_lod < out->min_lod) out->max_lod = out->min_lod;
}

/* Test-only accounting for the pure register decode, with an uncached oracle.
 * This seam is absent from normal builds. */
#ifdef RSX_DRAW_ENGINE_TEXTURE_DECODE_TEST
static int s_texture_decode_bypass;
static u64 s_texture_decodes;
void rsx_draw_engine_test_texture_decode_bypass(int bypass)
{ s_texture_decode_bypass = bypass; s_texture_decodes = 0; }
u64 rsx_draw_engine_test_texture_decodes(void) { return s_texture_decodes; }
#endif

/* A texture descriptor depends only on its eight-word register block and
 * SIZE1 word. Keep this pure decode across draws; guest content, aliases,
 * uploads and bindings are still checked at every normal consumption point.
 * All writes to these registers enter through rsx_draw_engine_method. */
static void eng_method_pre_invalidate(u32 method, u32 arg)
{
    if (rsx_dsp_reg(&g.rsx, method) == arg) return;
    if (method >= 0x1A00u && method < 0x1C00u) {
        const u32 unit = (method - 0x1A00u) >> 5;
        g.decoded_textures_valid &= ~(1u << unit);
        g.tex_meta_valid = 0;
        const u32 reg = (method - 0x1A00u) & 0x1Cu;
        if (reg != 0x00u && reg != 0x1Cu) {
            g.tex_meta_gen++;
        }
        return;
    }
    if (method >= 0x1840u && method < 0x1880u) {
        const u32 unit = (method - 0x1840u) >> 2;
        g.decoded_textures_valid &= ~(1u << unit);
        g.tex_meta_valid = 0;
        g.tex_meta_gen++;
        return;
    }
    if (method == 0x018Cu || method == 0x0194u || method == 0x0198u ||
        method == 0x01B4u || method == 0x01B8u ||
        (method >= 0x0200u && method <= 0x022Cu) ||
        (method >= 0x0280u && method <= 0x028Cu)) {
        g.sf_valid = 0;
        g.target_cache_valid = 0;
        g.rs_valid = 0;
        g.rs_gen++;
        return;
    }
    if ((method >= 0x1680u && method < 0x16C0u) ||
        (method >= 0x1740u && method < 0x1780u) ||
        (method >= 0x1710u && method <= 0x171Cu) ||
        method == 0x1738u || method == 0x173Cu ||
        method == 0x1800u ||
        method == 0x1808u || method == 0x1814u || method == 0x1818u ||
        method == 0x181Cu || method == 0x1820u || method == 0x1824u ||
        (method >= 0x1C00u && method < 0x1D00u) ||
        (method >= 0x0A00u && method < 0x0A40u) ||
        method == 0x08C0u || method == 0x08C4u ||
        method == 0x0100u) {
        return;
    }
    if (method == 0x08E4u || method == 0x1D60u || method == 0x1EA0u ||
        method == 0x1E9Cu || method == 0x1DACu || method == 0x1DB0u ||
        method == 0x1D8Cu || method == 0x1D90u || method == 0x1D94u ||
        method == 0x1478u || method == 0x1FECu || method == 0x1FF8u) {
        return;
    }
    if (method >= 0x0900u && method < 0x0980u) {
        g.tex_meta_gen++;
        return;
    }
    if (method == M_COLOR_MASK) g.target_cache_valid = 0;
    g.rs_valid = 0;
    g.rs_gen++;
}

static void eng_get_texture(u32 unit, rsx_dsp_texture* out)
{
#ifdef RSX_DRAW_ENGINE_TEXTURE_DECODE_TEST
    if (s_texture_decode_bypass == 1) {
        s_texture_decodes++;
        rsx_dsp_get_texture(&g.rsx, unit, out);
        return;
    }
#endif
    if (!(g.decoded_textures_valid & (1u << unit))) {
#ifdef RSX_DRAW_ENGINE_TEXTURE_DECODE_TEST
        s_texture_decodes++;
#endif
        rsx_dsp_get_texture(&g.rsx, unit, &g.decoded_textures[unit]);
        g.decoded_textures_valid |= 1u << unit;
    }
    *out = g.decoded_textures[unit];
}

#ifdef RSX_DRAW_ENGINE_TEXTURE_DECODE_TEST
void rsx_draw_engine_test_get_texture(u32 unit, rsx_dsp_texture* out)
{ eng_get_texture(unit, out); }
#endif

/* ---- pipelines ----------------------------------------------------------- */

static u32 eng_vtex_mask(void)
{
    u32 mask = 0;
    for (u32 u = 0; u < RSX_DSP_NUM_VERTEX_TEXTURES; u++) {
        rsx_dsp_vertex_texture vt;
        rsx_dsp_get_vertex_texture(&g.rsx, u, &vt);
        if (vt.enabled && vt.width && vt.height) mask |= 1u << u;
    }
    return mask;
}

/* Units addressed in texels (RSX_TEX_FMT_UNNORM), with each one's size in
 * dim. No host sampling mode is unnormalised for these, so the fragment
 * program divides the coordinates instead, and the divisor makes the sizes
 * pipeline identity (rsx_live_draw.c keys them the same way). */
static u32 eng_unnorm_units(u32 dim[RSX_DSP_NUM_TEXTURES][3])
{
    u32 mask = 0;
    for (u32 u = 0; u < RSX_DSP_NUM_TEXTURES; u++) {
        rsx_dsp_texture t;
        eng_get_texture(u, &t);
        dim[u][0] = dim[u][1] = dim[u][2] = 0;
        if (!t.enabled || !(t.format & RSX_TEX_FMT_UNNORM) || !t.width || !t.height)
            continue;
        mask |= 1u << u;
        dim[u][0] = t.width;
        dim[u][1] = t.height;
        dim[u][2] = t.depth;
    }
    return mask;
}

/* Units bound to a 3D texture (SET_TEXTURE_FORMAT dimension 3 with a
 * depth), declared Texture3D and sampled with three coordinates. Only when
 * the backend can create one: otherwise the first slice stays a 2D texture
 * and the program samples it in 2D, as before. */
static u32 eng_volume_mask(void)
{
    if (!g.be->texture_create_3d || !g.be->texture_upload_3d) return 0;
    u32 mask = 0;
    for (u32 u = 0; u < RSX_DSP_NUM_TEXTURES; u++) {
        rsx_dsp_texture t;
        eng_get_texture(u, &t);
        if (t.enabled && !t.cubemap && t.dimension == 3 && t.depth > 1 && t.width && t.height)
            mask |= 1u << u;
    }
    return mask;
}

static u32 eng_cube_mask(void)
{
    u32 mask = 0;
    for (u32 u = 0; u < RSX_DSP_NUM_TEXTURES; u++) {
        rsx_dsp_texture t;
        eng_get_texture(u, &t);
        /* A cube face is square by construction, so a non-square image
         * cannot be one; the fragment program is compiled against this mask
         * and a texturecube slot filled with a 2D texture is a validation
         * failure, not a wrong pixel. */
        if (t.enabled && t.cubemap && t.width && t.width == t.height)
            mask |= 1u << u;
    }
    return mask;
}

static void eng_refresh_tex_meta(void)
{
    if (g.tex_meta_valid) return;
    const int allow_3d = (g.be->texture_create_3d && g.be->texture_upload_3d) ? 1 : 0;
    u32 cube = 0, vol = 0, unnorm = 0;
    for (u32 u = 0; u < RSX_DSP_NUM_TEXTURES; u++) {
        rsx_dsp_texture t;
        eng_get_texture(u, &t);
        if (!t.enabled || !t.width || !t.height) continue;
        if (t.cubemap && t.width == t.height)
            cube |= 1u << u;
        else if (allow_3d && t.dimension == 3 && t.depth > 1)
            vol |= 1u << u;
        if (t.format & RSX_TEX_FMT_UNNORM) {
            unnorm |= 1u << u;
            g.cached_unnorm_dim[u][0] = t.width;
            g.cached_unnorm_dim[u][1] = t.height;
            g.cached_unnorm_dim[u][2] = t.depth;
        }
    }
    g.cached_cube_mask = cube;
    g.cached_vol_mask = vol;
    g.cached_unnorm_mask = unnorm;
    g.tex_meta_valid = 1;
}

static int eng_get_vp_cached(const u8** out_uc, u32* out_instrs,
                             u32* out_input_mask, u64* out_hash,
                             int* out_branch_bits)
{
    const u32 start = rsx_dsp_vp_start(&g.rsx);
    if (start >= RSX_DSP_VP_INSTR) return 0;
    const u8* vp_uc = (const u8*)(g.rsx.vp + start * 4);
    if (g.last_vp_gen == g.rsx.vp_gen && g.last_vp_start == start && g.last_vp_instrs > 0) {
        if (out_uc) *out_uc = vp_uc;
        if (out_instrs) *out_instrs = g.last_vp_instrs;
        if (out_input_mask) *out_input_mask = g.last_vp_input_mask;
        if (out_hash) *out_hash = g.last_vp_hash;
        if (out_branch_bits) *out_branch_bits = g.last_vp_branch_bits;
        return 1;
    }

    const u32 vp_instrs = rsx_vp_program_size_instrs(vp_uc, (RSX_DSP_VP_INSTR - start) * 16u);
    if (!vp_instrs) return 0;
    const u32 bytes = vp_instrs * 16u;

    u32 mask = 0xFFFFu;
    int hit = 0;
    if (bytes <= sizeof g.vp_in_memo[0].copy) {
        for (u32 i = 0; i < ENG_VP_MEMO; i++) {
            eng_vp_in_memo* m = &g.vp_in_memo[i];
            if (m->uc == vp_uc && m->bytes == bytes && !memcmp(m->copy, vp_uc, bytes)) {
                mask = m->input_mask;
                hit = 1;
                break;
            }
        }
    }
    if (!hit) {
        rsx_vp_input_analysis analysis = { 0xFFFFu, 0 };
        if (rsx_vp_analyze_inputs(vp_uc, bytes, &analysis) == (int)vp_instrs &&
            analysis.exact && analysis.input_mask)
            mask = analysis.input_mask;
        if (bytes <= sizeof g.vp_in_memo[0].copy) {
            eng_vp_in_memo* m = &g.vp_in_memo[g.vp_in_memo_next++ % ENG_VP_MEMO];
            m->uc = vp_uc;
            m->bytes = bytes;
            m->input_mask = mask;
            memcpy(m->copy, vp_uc, bytes);
        }
    }

    int bb = 0;
    const u64 h = eng_vp_hash_ex(vp_uc, bytes, 1469598103934665603ull, &bb);
    g.last_vp_gen = g.rsx.vp_gen;
    g.last_vp_start = start;
    g.last_vp_instrs = vp_instrs;
    g.last_vp_input_mask = mask;
    g.last_vp_hash = h;
    g.last_vp_branch_bits = bb;

    if (out_uc) *out_uc = vp_uc;
    if (out_instrs) *out_instrs = vp_instrs;
    if (out_input_mask) *out_input_mask = mask;
    if (out_hash) *out_hash = h;
    if (out_branch_bits) *out_branch_bits = bb;
    return 1;
}

/* Are both of the guest's own programs resident? One answer, used by the
 * layout and by the pipeline, because they must not disagree: the built-in
 * program declares all sixteen inputs, so narrowing the layout for it would
 * leave the pipeline's vertex descriptor short of what the shader reads. */
static int eng_guest_programs(const u8** out_vp, u32* out_vp_instrs,
                              const u8** out_fp, u32* out_fp_size)
{
    const u8* vp_uc = NULL;
    u32 vp_instrs = 0;
    eng_get_vp_cached(&vp_uc, &vp_instrs, NULL, NULL, NULL);

    /* A zero SET_SHADER_PROGRAM is "none", not "the program at offset 0": the
     * register carries the location in its low two bits, so a real program can
     * never read back as zero. */
    const u8* fp_uc = NULL;
    u32 fp_size = 0;
    if (rsx_dsp_reg(&g.rsx, 0x08E4)) {
        u32 fp_loc = 0;
        const u32 fp_off = rsx_dsp_fragment_program(&g.rsx, &fp_loc);
        fp_uc = eng_guest_ptr(NULL, fp_loc, fp_off, 16);
        /* in tiled main memory: as far as the size scan may look, detiled */
        const int fp_tiled = fp_uc && eng_tiled(fp_loc, fp_off, ENG_FP_MAX_BYTES);
        if (fp_tiled) {
            fp_uc = eng_fetch_detiled(fp_loc, fp_off, ENG_FP_MAX_BYTES);
            fp_size = fp_uc ? rsx_fp_program_size(fp_uc, ENG_FP_MAX_BYTES) : 0;
        } else if (fp_uc) {
            const u32 set = ((u32)((uintptr_t)fp_uc >> 4)) & (ENG_FP_MEMO_SETS - 1u);
            eng_fp_memo* base = &g.fp_memo[set * ENG_FP_MEMO_WAYS];
            for (u32 w = 0; w < ENG_FP_MEMO_WAYS; w++) {
                eng_fp_memo* m = &base[w];
                const u32 ni = m->info.instr_count;
                if (m->uc == fp_uc && m->info.structural_hash != 0 &&
                    m->last_verified_frame == g.frames && ni > 0u &&
                    memcmp(fp_uc + m->instr_offs[0], m->instr_bytes, 16u) == 0 &&
                    (ni == 1u || memcmp(fp_uc + m->instr_offs[ni - 1u],
                                        m->instr_bytes + (ni - 1u) * 16u, 16u) == 0)) {
                    fp_size = m->max_bytes;
                    break;
                }
            }
            if (!fp_size) fp_size = rsx_fp_program_size(fp_uc, ENG_FP_MAX_BYTES);
            if (fp_size) fp_uc = eng_guest_ptr(NULL, fp_loc, fp_off, fp_size);
        }
        if (!fp_uc) fp_size = 0;
    }

    if (out_vp) *out_vp = vp_uc;
    if (out_vp_instrs) *out_vp_instrs = vp_instrs;
    if (out_fp) *out_fp = fp_uc;
    if (out_fp_size) *out_fp_size = fp_size;
    return vp_instrs && fp_size;
}

/* The layout the active vertex program actually reads. An uncertain analysis
 * falls back to all sixteen registers (rsx_live_draw.c:3625-3643). */
static void eng_vertex_layout(rsx_vertex_layout_plan* layout)
{
    u32 mask = 0xFFFFu;
    if (rsx_dsp_reg(&g.rsx, 0x08E4)) {
        u32 vp_mask = 0xFFFFu;
        if (eng_get_vp_cached(NULL, NULL, &vp_mask, NULL, NULL))
            mask = vp_mask;
    }
    rsx_vertex_layout_plan_init(layout, mask);
}

/* What a draw runs before a title has loaded programs of its own.
 *
 * The reference engine has no fallback and drops such a draw, because a title
 * always has both programs resident by the time it draws anything. A general
 * toolkit does not get to assume that: the host harness's fixed-function modes
 * are exactly this case, and so is the first frame of a title that clears and
 * flips before its first SET_TRANSFORM_PROGRAM. It is written in the same HLSL
 * shape the decompilers emit -- ATTRn inputs, the COLOR0/TEXCOORD varyings, the
 * VPConst block and the viewport epilogue -- so it goes through the one
 * pipeline_create the backend already implements rather than needing a second
 * entry point for a built-in shader.
 *
 * Vertex constant rows 0..3 are the transform when the guest programmed them
 * and identity when it did not: an all-zero matrix would collapse every vertex
 * onto the origin. */
static const char* const kEngFixedVS =
"struct VSInput {\n"
"    float4 a0:ATTR0;  float4 a1:ATTR1;  float4 a2:ATTR2;  float4 a3:ATTR3;\n"
"    float4 a4:ATTR4;  float4 a5:ATTR5;  float4 a6:ATTR6;  float4 a7:ATTR7;\n"
"    float4 a8:ATTR8;  float4 a9:ATTR9;  float4 a10:ATTR10; float4 a11:ATTR11;\n"
"    float4 a12:ATTR12; float4 a13:ATTR13; float4 a14:ATTR14; float4 a15:ATTR15;\n"
"};\n"
"struct VSOutput {\n"
"    float4 pos:SV_Position; float4 col0:COLOR0; float4 col1:COLOR1;\n"
"    float4 fog:FOG;\n"
"    float4 t0:TEXCOORD0; float4 t1:TEXCOORD1; float4 t2:TEXCOORD2; float4 t3:TEXCOORD3;\n"
"    float4 t4:TEXCOORD4; float4 t5:TEXCOORD5; float4 t6:TEXCOORD6; float4 t7:TEXCOORD7;\n"
"    float4 t8:TEXCOORD8; float4 t9:TEXCOORD9;\n"
RSX_VP_HLSL_PSIZE_MEMBER
"};\n"
"cbuffer VPConst : register(b0) {\n"
"    float4 vp_c[512];\n"
"    float4 vp_posscale;\n"
"    float4 vp_posoffset;\n"
RSX_VP_HLSL_PSIZE_ROW
"};\n"
RSX_VP_HLSL_PSIZE_FUNC
"VSOutput main(VSInput input) {\n"
"    float4 _p = float4(dot(vp_c[0], input.a0), dot(vp_c[1], input.a0),\n"
"                       dot(vp_c[2], input.a0), dot(vp_c[3], input.a0));\n"
"    float _m = dot(abs(vp_c[0]), 1.0) + dot(abs(vp_c[1]), 1.0)\n"
"             + dot(abs(vp_c[2]), 1.0) + dot(abs(vp_c[3]), 1.0);\n"
"    if (_m == 0.0) _p = input.a0;\n"
"    VSOutput Out;\n"
"    Out.pos = float4(_p.xyz * vp_posscale.xyz + _p.w * vp_posoffset.xyz, _p.w);\n"
"    Out.col0 = input.a3; Out.col1 = float4(0,0,0,1); Out.fog = (float4)0;\n"
"    Out.t0 = input.a8; Out.t1 = (float4)0; Out.t2 = (float4)0; Out.t3 = (float4)0;\n"
"    Out.t4 = (float4)0; Out.t5 = (float4)0; Out.t6 = (float4)0; Out.t7 = (float4)0;\n"
"    Out.t8 = (float4)0; Out.t9 = (float4)0;\n"
/* No vertex program, so no o[6]: always the guest's register, whatever the
 * output mask a previous program left says. */
RSX_VP_HLSL_PSIZE_STORE("vp_pointsize.x")
"    return Out;\n"
"}\n";

static const char* const kEngFixedPS =
"struct PSInput {\n"
"    float4 position : SV_POSITION; float4 col0 : COLOR0; float4 col1 : COLOR1;\n"
"    float4 fog : FOG;\n"
"    float4 tc0:TEXCOORD0; float4 tc1:TEXCOORD1; float4 tc2:TEXCOORD2; float4 tc3:TEXCOORD3;\n"
"    float4 tc4:TEXCOORD4; float4 tc5:TEXCOORD5; float4 tc6:TEXCOORD6; float4 tc7:TEXCOORD7;\n"
"};\n"
"float4 main(PSInput input) : SV_TARGET { return input.col0; }\n";

/* The texture units a translated pixel program samples. Every sampling call
 * the decompiler emits names its unit's sampler, rsx_samp[N], whatever the
 * texture's own spelling (rsx_tex[N] or, with a cube unit, rsx_texN); the
 * declaration's rsx_samp[16] is out of range and so not counted. */
static u32 eng_sampled_units(const char* ps)
{
    u32 mask = 0;
    for (const char* q = ps; (q = strstr(q, "rsx_samp[")) != NULL; q += 9) {
        const unsigned long u = strtoul(q + 9, NULL, 10);
        if (u < RSX_BE_MAX_TEXTURES) mask |= 1u << u;
    }
    return mask;
}

/* The pipeline for this draw, built once per distinct key. A negative result
 * is cached too (handle 0), so a program pair that will not translate is not
 * retried on every draw of every frame. `out_tex_used` gets the units the
 * pixel program samples: all of them for the built-in pair, which keeps
 * every enabled unit bound as before. */
/* Up to 16 comma-separated hex hashes from an environment variable. */
static u32 eng_parse_hash_list(const char* name, u64 out[16])
{
    const char* e = getenv(name);
    u32 n = 0;
    while (e && *e && n < 16) {
        char* end;
        const u64 v = strtoull(e, &end, 16);
        if (end == e) break;
        if (v) out[n++] = v;
        if (*end != ',') break;
        e = end + 1;
    }
    return n;
}

/* The per-draw fragment-program debug knobs; nonzero drops the draw.
 *
 * RSX_ENGINE_SKIP_FP=<hex>[,<hex>...] drops every draw through those
 * fragment programs: which pass paints a wrong smear, halo or black band is
 * found by removing passes one at a time.
 *
 * RSX_ENGINE_REGDUMP_FP=<hex>[,<hex>...] prints the non-zero words of the
 * whole RSX register file at the first draw through each of those programs,
 * so the state of a broken pass can be diffed register by register against a
 * working one -- which state it sets that the engine does not honour. */
static int eng_debug_fp(u64 fp_hash, u32 pipeline)
{
    static int init;
    static u64 skip[16], dump[16];
    static u32 n_skip, n_dump, dumped;
    if (!init) {
        init = 1;
        n_skip = eng_parse_hash_list("RSX_ENGINE_SKIP_FP", skip);
        n_dump = eng_parse_hash_list("RSX_ENGINE_REGDUMP_FP", dump);
    }
    for (u32 i = 0; i < n_dump; i++) {
        if (dump[i] != fp_hash || (dumped & (1u << i))) continue;
        dumped |= 1u << i;
        fprintf(stderr, "[rsx regdump] fp %016llx pipe %u frame %u begin\n",
                (unsigned long long)fp_hash, pipeline, g.frames);
        for (u32 r = 0; r < RSX_DSP_NUM_REGS; r++)
            if (g.rsx.regs[r])
                fprintf(stderr, "[rsx regdump] 0x%04X = 0x%08X\n", r * 4u, g.rsx.regs[r]);
        fprintf(stderr, "[rsx regdump] fp %016llx end\n", (unsigned long long)fp_hash);
    }
    for (u32 i = 0; i < n_skip; i++)
        if (skip[i] == fp_hash) return 1;
    return 0;
}

/* User clip planes. NV4097_SET_USER_CLIP_PLANE_CONTROL (0x1478) holds one
 * 4-bit op per plane (bits 0..23, planes 0..5): 0 disabled, 1 ENABLE_LT, 2
 * ENABLE_GE. The vertex program writes the six distances into o[5].yzw and
 * o[6].yzw (o[5].x is fog, o[6].x the point size). As RPCS3 does
 * (fill_user_clip_data + the VP reg_table): GE keeps d >= 0 (factor +1), LT
 * keeps d <= 0 (factor -1), a disabled plane never clips. A planar
 * reflection clips its mirrored scene at the mirror plane this way; ignored,
 * everything behind the plane was drawn into the reflection.
 * Returns the op per plane, two bits each (0 = no plane enabled), the form
 * rsx_vp_apply_user_clip takes. PS3RECOMP_ENG_USER_CLIP=0 ignores the
 * register (the old behaviour). */
static u32 eng_user_clip_key(void)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("PS3RECOMP_ENG_USER_CLIP"); on = e ? atoi(e) : 1; }
    if (!on) return 0;
    const u32 ctl = rsx_dsp_reg(&g.rsx, 0x1478u);
    u32 key = 0;
    for (u32 p = 0; p < 6; p++) {
        const u32 op = (ctl >> (p * 4u)) & 0xFu;
        if (op == 1u || op == 2u) key |= op << (p * 2u);
    }
    return key;
}

/* A guest fragment program's name for the debug knobs: its structural hash
 * (inline constants excluded) seeded with the FNV offset basis, the value
 * RSX_FP_DEBUG matches in the decompiler. Unlike a backend pipeline handle it
 * does not depend on the order programs are first drawn in, so a program
 * found in one run is named the same in the next. 0 for the built-in one. */
static u64 eng_fp_debug_hash(const u8* fp_uc, u32 fp_size)
{
    return fp_uc && fp_size
        ? rsx_fp_structural_hash(fp_uc, fp_size, 1469598103934665603ull) : 0;
}

/* The depth-bounds test (SET_DEPTH_BOUNDS_TEST_ENABLE 0x0380, MIN 0x0384,
 * MAX 0x0388) on a backend without one (no set_depth_bounds: Metal). A
 * fragment survives only where the depth ALREADY STORED at its pixel lies in
 * [min, max]; the fragment's own depth plays no part. Deferred renderers
 * bound their light volumes and per-cascade shadow passes with it; ignored,
 * those passes reach every pixel their geometry covers. The fragment program
 * does the test instead: a float copy of the depth buffer, taken before the
 * draw (so a bounded draw that also writes depth is tested against the
 * depth before it, as one draw on the hardware is), goes on a texture unit
 * the program does not sample, and rsx_fp_apply_depth_bounds reads it at the
 * pixel and discards. The bounds go in the float4 after fp_alpha. A bound of
 * [0, 1] is no bound. s_dbz says what eng_pipeline_get, the texture binding
 * and the constants need for the current draw. The modes are below
 * (eng_depth_bounds_mode). */
static struct { u32 unit; u32 copy; float mn, mx; } s_dbz;   /* unit + 1, or 0 */

/* PS3RECOMP_ENG_DEPTH_BOUNDS, for a backend without a depth-bounds test of
 * its own. Each snapshot is a pass of its own on a tile-based GPU: Metal ends
 * the render pass it falls in, stores and reloads every attachment around a
 * resolve pass, so its count is the cost.
 *   0: off. The test is ignored, as before the emulation existed.
 *   1 (the default): exact. A new snapshot whenever depth was written since
 *      the last one, into the same texture where the backend can
 *      (depth_snapshot_into) rather than a new allocation each time.
 *   2: per pass. At most one snapshot per render pass (a run of draws on the
 *      same colour targets and zeta), taken at its first bounded draw: depth
 *      written later in the same pass is not seen by its later bounded
 *      draws. Exact for the usual deferred shape (geometry writes depth,
 *      then bounded lights or material passes that do not), and it bounds
 *      the cost at one pass split per pass.
 * s_dbz_mode is file-level so the GPU test can switch modes in one process. */
static int s_dbz_mode = -1;
static int eng_depth_bounds_mode(void)
{
    if (s_dbz_mode < 0) {
        const char* e = getenv("PS3RECOMP_ENG_DEPTH_BOUNDS");
        const int v = e && *e ? atoi(e) : 1;   /* default: exact */
        s_dbz_mode = v == 0 || v == 2 ? v : 1;
    }
    return s_dbz_mode;
}
static int eng_depth_bounds_on(void) { return eng_depth_bounds_mode() != 0; }

/* The render pass a draw belongs to, for mode 2: its colour targets and zeta.
 * Tracked on every draw (so returning to an earlier target set is a new
 * pass) and restarted at every present. */
static u64 s_dbz_pass_key;
static u32 s_dbz_pass_id;
static void eng_dbz_pass_note(const u32* targets, u32 n_targets, u32 zslot)
{
    u64 k = eng_fnv1a(targets, n_targets * sizeof *targets, 1469598103934665603ull);
    k = eng_fnv1a(&zslot, sizeof zslot, k);
    if (k != s_dbz_pass_key) { s_dbz_pass_key = k; s_dbz_pass_id++; }
}

/* RSX_ENG_DBZ_STATS=1: what the emulation costs, per frame, averaged and
 * printed every 60 frames: draws with the test on, those whose bounds were
 * the whole range (skipped), snapshots taken and reused, and the distinct
 * non-trivial bounds the frames used (up to 8 listed). */
static struct {
    int on; u32 flips, draws, trivial, snaps, reused;
    u32 n_pairs; float pairs[8][2];
} s_dbz_stats = { -1 };
static void eng_dbz_stats_pair(float mn, float mx)
{
    for (u32 i = 0; i < s_dbz_stats.n_pairs; i++)
        if (s_dbz_stats.pairs[i][0] == mn && s_dbz_stats.pairs[i][1] == mx) return;
    if (s_dbz_stats.n_pairs < 8) {
        s_dbz_stats.pairs[s_dbz_stats.n_pairs][0] = mn;
        s_dbz_stats.pairs[s_dbz_stats.n_pairs][1] = mx;
        s_dbz_stats.n_pairs++;
    }
}
static void eng_dbz_stats_frame(void)
{
    if (s_dbz_stats.on < 0) s_dbz_stats.on = getenv("RSX_ENG_DBZ_STATS") ? 1 : 0;
    if (!s_dbz_stats.on || ++s_dbz_stats.flips < 60) return;
    const float n = (float)s_dbz_stats.flips;
    fprintf(stderr, "[rsx engine dbz] per frame over %u frames: bounded draws %.1f, whole-range %.1f, "
            "snapshots %.1f, reused %.1f; bounds seen:", s_dbz_stats.flips,
            s_dbz_stats.draws / n, s_dbz_stats.trivial / n, s_dbz_stats.snaps / n, s_dbz_stats.reused / n);
    for (u32 i = 0; i < s_dbz_stats.n_pairs; i++)
        fprintf(stderr, " [%.4f,%.4f]", s_dbz_stats.pairs[i][0], s_dbz_stats.pairs[i][1]);
    fprintf(stderr, "%s\n", s_dbz_stats.n_pairs == 8 ? " ..." : "");
    s_dbz_stats.flips = s_dbz_stats.draws = s_dbz_stats.trivial = 0;
    s_dbz_stats.snaps = s_dbz_stats.reused = s_dbz_stats.n_pairs = 0;
}

static void eng_depth_bounds_prepare(u32 zslot, const rsx_be_render_state* rs,
                                     const u32* targets, u32 n_targets)
{
    s_dbz.unit = 0; s_dbz.copy = 0;
    if (g.be->set_depth_bounds || !g.be->depth_snapshot || !rs->depth_bounds_test ||
        zslot == ENG_INVALID || !eng_depth_bounds_on())
        return;
    eng_dbz_pass_note(targets, n_targets, zslot);
    float mn, mx;
    { const u32 a = rsx_dsp_reg(&g.rsx, M_DEPTH_BOUNDS_MIN), b = rsx_dsp_reg(&g.rsx, M_DEPTH_BOUNDS_MAX);
      memcpy(&mn, &a, 4); memcpy(&mx, &b, 4); }
    /* Saturated into the depth range, as the hardware does (RPCS3
     * clamp_depth_bounds_value); NaN reads as 0. */
    mn = mn > 0.0f ? (mn < 1.0f ? mn : 1.0f) : 0.0f;
    mx = mx > 0.0f ? (mx < 1.0f ? mx : 1.0f) : 0.0f;
    if (s_dbz_stats.on > 0) s_dbz_stats.draws++;
    if (mn <= 0.0f && mx >= 1.0f) { if (s_dbz_stats.on > 0) s_dbz_stats.trivial++; return; }
    if (s_dbz_stats.on > 0) eng_dbz_stats_pair(mn, mx);
    const u8* vp_uc = NULL; const u8* fp_uc = NULL; u32 vp_instrs = 0, fp_size = 0;
    if (!eng_guest_programs(&vp_uc, &vp_instrs, &fp_uc, &fp_size)) return;
    /* A unit the program neither samples nor has declared as a cube or a
     * volume (rsx_fp_apply_depth_bounds reads it as a Texture2D). */
    const u32 busy = rsx_fp_texture_units(fp_uc, fp_size) | eng_cube_mask() | eng_volume_mask();
    int unit = -1;
    for (int u = RSX_BE_MAX_TEXTURES - 1; u >= 0 && unit < 0; u--)
        if (!((busy >> u) & 1u)) unit = u;
    eng_zdepth* z = &g.zdepths[zslot];
    if (unit < 0 || !z->handle) {
        static u32 said;
        if (PS3_LOG_FIRST(said, 4))
            fprintf(stderr, "[rsx engine] depth bounds %.4f..%.4f not applied: %s\n",
                    mn, mx, unit < 0 ? "no free texture unit" : "no depth target");
        return;
    }
    const int same_size = z->dbz_copy && z->dbz_w == z->w && z->dbz_h == z->h;
    const int current = same_size &&
        (z->dbz_serial == z->depth_serial ||
         (eng_depth_bounds_mode() == 2 && z->dbz_pass == s_dbz_pass_id));
    if (!current) {
        if (s_dbz_stats.on > 0) s_dbz_stats.snaps++;
        u32 tex = 0;
        if (same_size && g.be->depth_snapshot_into)   /* reuse the copy's texture */
            tex = g.be->depth_snapshot_into(g.be->user, z->handle, z->dbz_copy);
        if (!tex) tex = g.be->depth_snapshot(g.be->user, z->handle, z->w, z->h);
        if (!tex) return;
        if (z->dbz_copy && z->dbz_copy != tex && g.be->texture_release)
            g.be->texture_release(g.be->user, z->dbz_copy);
        z->dbz_copy = tex; z->dbz_w = z->w; z->dbz_h = z->h;
        z->dbz_serial = z->depth_serial;
        z->dbz_pass = s_dbz_pass_id;
    }
    else if (s_dbz_stats.on > 0) s_dbz_stats.reused++;
    s_dbz.unit = (u32)unit + 1u; s_dbz.copy = z->dbz_copy;
    s_dbz.mn = mn; s_dbz.mx = mx;
}

static inline const eng_fp_memo* eng_find_fp_memo_ptr(const u8* uc, u32 max_bytes, u64 struct_hash)
{
    const u32 set = ((u32)((uintptr_t)uc >> 4)) & (ENG_FP_MEMO_SETS - 1u);
    const eng_fp_memo* base = &g.fp_memo[set * ENG_FP_MEMO_WAYS];
    for (u32 w = 0; w < ENG_FP_MEMO_WAYS; w++) {
        const eng_fp_memo* m = &base[w];
        if (m->uc == uc && m->max_bytes == max_bytes && m->info.structural_hash == struct_hash)
            return m;
    }
    return NULL;
}

static u32 eng_pipeline_get(const rsx_vertex_layout_plan* layout,
                            const rsx_be_render_state* rs,
                            rsx_be_format rt_fmt, u32 rt_count, int* out_fixed,
                            u32* out_tex_used, u64* out_fp_hash)
{
    *out_fixed = 1;
    *out_tex_used = 0;
    *out_fp_hash = 0;
    const u8* vp_uc = NULL;
    const u8* fp_uc = NULL;
    u32 vp_instrs = 0, fp_size = 0;
    /* No resident program pair means the built-in one; see kEngFixedVS. */
    const int fixed = !eng_guest_programs(&vp_uc, &vp_instrs, &fp_uc, &fp_size);

    const u32 fp_ctrl  = rsx_dsp_shader_control(&g.rsx);
    const u32 srgb_output = !fixed && rsx_fp_srgb_output_enabled(
        rsx_dsp_reg(&g.rsx, 0x1FECu), fp_ctrl,
        rsx_dsp_reg(&g.rsx, 0x0208u) & 0x1Fu);
    const u32 vp_start = fixed ? 0u : rsx_dsp_vp_start(&g.rsx);
    const u32 fp_reg = fixed ? 0u : rsx_dsp_reg(&g.rsx, 0x08E4u);
    const u32 ucp = fixed ? 0 : eng_user_clip_key();
    const u32 dbz = fixed ? 0 : s_dbz.unit;   /* eng_depth_bounds_prepare: unit + 1 */
    const rsx_dsp_surface* sf_p = eng_surface_cached_ptr();
    const u32 wpos_grid[2] = { sf_p->aa_sx ? sf_p->aa_sx : 1u, sf_p->aa_sy ? sf_p->aa_sy : 1u };

    const u32 pslot = (vp_start ^ (fp_reg >> 4) ^ (fp_ctrl & 0x4Eu) ^ layout->mask ^
                       (g.rs_gen & 0xFFu) ^ (g.tex_meta_gen & 0xFFu)) & 63u;
    if (g.pipe_fast[pslot].epoch == g.pipe_fast_epoch &&
        g.pipe_fast[pslot].fixed == fixed &&
        g.pipe_fast[pslot].vp_gen == g.rsx.vp_gen &&
        g.pipe_fast[pslot].vp_start == vp_start &&
        g.pipe_fast[pslot].vp_instrs == vp_instrs &&
        (!g.pipe_fast[pslot].vp_bb_used || g.pipe_fast[pslot].vp_bb == (int)rsx_dsp_reg(&g.rsx, 0x1FF8u)) &&
        g.pipe_fast[pslot].fp_reg == fp_reg &&
        g.pipe_fast[pslot].fp_ctrl == fp_ctrl &&
        g.pipe_fast[pslot].srgb == srgb_output &&
        g.pipe_fast[pslot].rs_gen == g.rs_gen &&
        g.pipe_fast[pslot].tex_meta_gen == g.tex_meta_gen &&
        g.pipe_fast[pslot].layout_mask == layout->mask &&
        g.pipe_fast[pslot].layout_stride == layout->stride &&
        g.pipe_fast[pslot].rt_fmt == rt_fmt &&
        g.pipe_fast[pslot].rt_count == rt_count &&
        g.pipe_fast[pslot].ucp == ucp &&
        g.pipe_fast[pslot].dbz == dbz &&
        g.pipe_fast[pslot].wpos0 == wpos_grid[0] &&
        g.pipe_fast[pslot].wpos1 == wpos_grid[1]) {
        if (fixed) {
            g.fp_constants.count = 0;
            *out_fixed = 1;
            *out_tex_used = g.pipe_fast[pslot].tex_used;
            *out_fp_hash = g.pipe_fast[pslot].fp_hash;
            return g.pipe_fast[pslot].handle;
        }
        const eng_fp_memo* fm = g.pipe_fast[pslot].fp_memo;
        if (fm && fm->uc == fp_uc && fm->max_bytes == fp_size &&
            fm->last_verified_frame == g.frames &&
            fm->info.structural_hash == g.pipe_fast[pslot].fp_struct_hash) {
            const u32 ni = fm->info.instr_count;
            if (ni == 0u ||
                (memcmp(fp_uc + fm->instr_offs[0], fm->instr_bytes, 16u) == 0 &&
                 (ni <= 1u || memcmp(fp_uc + fm->instr_offs[ni - 1u],
                                     fm->instr_bytes + (ni - 1u) * 16u, 16u) == 0))) {
                if (fm->info.const_count != 0u || !fm->info.offsets_complete)
                    rsx_fp_recollect_constants(fp_uc, &fm->info, &g.fp_constants);
                else
                    g.fp_constants.count = 0;
                *out_fixed = 0;
                *out_tex_used = g.pipe_fast[pslot].tex_used;
                *out_fp_hash = g.pipe_fast[pslot].fp_hash;
                return g.pipe_fast[pslot].handle;
            }
        }
    }

    /* BRB/CLB outcomes are baked into the program: the branch bits are
     * identity only for a program that tests them. */
    int vp_branch_bits_used = 0;
    u64 vp_key_hash = 0;
    if (!fixed) {
        if (g.last_vp_gen == g.rsx.vp_gen && vp_uc == (const u8*)(g.rsx.vp + g.last_vp_start * 4) &&
            g.last_vp_instrs == vp_instrs) {
            vp_key_hash = g.last_vp_hash;
            vp_branch_bits_used = g.last_vp_branch_bits;
        } else {
            vp_key_hash = eng_vp_hash_ex(vp_uc, vp_instrs * 16u,
                                         1469598103934665603ull, &vp_branch_bits_used);
        }
    }
    const u32 vp_branch_bits = vp_branch_bits_used ? rsx_dsp_reg(&g.rsx, 0x1FF8u) : 0;

    const rsx_fp_scan_info* fp_info = NULL;
    const eng_fp_memo* fp_memo = NULL;
    g.fp_constants.count = 0;
    if (!fixed) {
        fp_info = eng_fp_scan_memo(fp_uc, fp_size, &g.fp_constants);
        if (!fp_info) return 0;
        fp_memo = eng_find_fp_memo_ptr(fp_uc, fp_size, fp_info->structural_hash);
    }

    const u64 fp_struct_hash = fixed ? 0ull : fp_info->structural_hash;

    eng_refresh_tex_meta();
    const u32 cube_mask = g.cached_cube_mask;
    const u32 vol_mask = g.cached_vol_mask;
    const u32 vtex_mask = eng_vtex_mask();

    rsx_fp_shadow_desc shadow[RSX_DSP_NUM_TEXTURES] = {{0}};
    u8 gamma_masks[RSX_DSP_NUM_TEXTURES] = {0};
    u8 expand_masks[RSX_DSP_NUM_TEXTURES] = {0};
    u32 shadow_mask = 0;
    u32 gamma_units = 0;
    u32 expand_units = 0;
    const u32 sampled_units = fixed ? 0 : fp_info->sampled_units;
    for (u32 m = sampled_units; m; m &= m - 1u) {
        const u32 u = (u32)__builtin_ctz(m);
        rsx_dsp_texture t;
        eng_get_texture(u, &t);
        rsx_fp_shadow_desc_from_texture(&shadow[u], t.format, t.dimension,
            t.cubemap, t.mipmaps, t.filter, t.wrap, t.control0);
        if (shadow[u].enabled) shadow_mask |= 1u << u;
        if (t.enabled) {
            if (fp_info->gamma_eligible_units & (1u << u)) {
                gamma_masks[u] = rsx_texture_gamma_mask(t.format, t.remap, t.filter, t.wrap);
                if (gamma_masks[u]) gamma_units |= 1u << u;
            }
            if (fp_info->expand_eligible_units & (1u << u)) {
                expand_masks[u] = rsx_texture_expand_mask(t.format, t.remap, t.filter, t.wrap);
                if (expand_masks[u]) expand_units |= 1u << u;
            }
        }
    }

    u32 unnorm_dim[RSX_DSP_NUM_TEXTURES][3];
    /* Shadow helpers normalize against the bound resource themselves. Only
     * sampled ordinary UN units need baked dimensions or cache identity. */
    const u32 unnorm_mask = g.cached_unnorm_mask &
        (fixed ? 0xFFFFu : sampled_units) & ~shadow_mask;
    if (unnorm_mask) {
        for (u32 u = 0; u < RSX_DSP_NUM_TEXTURES; u++) {
            if (unnorm_mask & (1u << u)) {
                unnorm_dim[u][0] = g.cached_unnorm_dim[u][0];
                unnorm_dim[u][1] = g.cached_unnorm_dim[u][1];
                unnorm_dim[u][2] = g.cached_unnorm_dim[u][2];
            } else {
                unnorm_dim[u][0] = unnorm_dim[u][1] = unnorm_dim[u][2] = 0;
            }
        }
    }

    /* An antialiased target is held at its sample grid; WPOS must still count
     * pixels (rsx_fp_apply_wpos_grid). */
    const int wpos_scaled = !fixed && (wpos_grid[0] > 1u || wpos_grid[1] > 1u);

    /* Identity: the vertex program's own bytes, the fragment program's
     * STRUCTURE (its inline constants are hoisted into the buffered block, so
     * a constant change must not be a new pipeline), the export-width bit of
     * SHADER_CONTROL, the cube and vertex-texture masks, the input layout,
     * and the structural render state. */
    u64 key = 1469598103934665603ull;
    if (fixed) {
        static const u32 fixed_tag = 0x4E464958u;   /* "XIFN" */
        key = eng_fnv1a(&fixed_tag, sizeof fixed_tag, key);
    } else {
        key = vp_key_hash;
        if (vp_branch_bits_used) key = eng_fnv1a(&vp_branch_bits, sizeof vp_branch_bits, key);
        key = eng_fnv1a(&fp_info->structural_hash, sizeof fp_info->structural_hash, key);
        const u32 fp_ctrl_key = fp_ctrl & 0x4Eu; /* colour width and fragment depth export */
        key = eng_fnv1a(&fp_ctrl_key, sizeof fp_ctrl_key, key);
        if (srgb_output) key = eng_fnv1a(&srgb_output, sizeof srgb_output, key);
        if (gamma_units) key = eng_fnv1a(gamma_masks, sizeof gamma_masks, key);
        if (expand_units) key = eng_fnv1a(expand_masks, sizeof expand_masks, key);
        key = eng_fnv1a(&cube_mask, sizeof cube_mask, key);
        if (vol_mask) key = eng_fnv1a(&vol_mask, sizeof vol_mask, key);
        if (shadow_mask) {
            key = eng_fnv1a(&shadow_mask, sizeof shadow_mask, key);
            key = eng_fnv1a(shadow, sizeof shadow, key);
        }
        key = eng_fnv1a(&vtex_mask, sizeof vtex_mask, key);
        if (ucp) key = eng_fnv1a(&ucp, sizeof ucp, key);
        if (dbz) { const u32 tag = 0x5A424400u | dbz; key = eng_fnv1a(&tag, sizeof tag, key); }
        key = eng_fnv1a(&unnorm_mask, sizeof unnorm_mask, key);
        if (unnorm_mask) key = eng_fnv1a(unnorm_dim, sizeof unnorm_dim, key);
        if (wpos_scaled) key = eng_fnv1a(wpos_grid, sizeof wpos_grid, key);
    }
    key = eng_fnv1a(&layout->mask, sizeof layout->mask, key);
    key = eng_fnv1a(&layout->stride, sizeof layout->stride, key);
    key = eng_fnv1a(&rt_fmt, sizeof rt_fmt, key);
    /* How many colour attachments the pass will have is pipeline identity:
     * a host API matches the two against each other. */
    key = eng_fnv1a(&rt_count, sizeof rt_count, key);
    key = rsx_draw_engine_hash_render_state(rs, key);

    u32 slot = eng_pipeline_slot(key);
    for (; g.pipeline_index[slot]; slot = (slot + 1u) & (ENG_PIPELINE_INDEX - 1u)) {
        const eng_pipeline* p = &g.pipelines[g.pipeline_index[slot] - 1u];
        if (p->key == key) {
            *out_fixed = p->fixed;
            *out_tex_used = p->tex_used;
            *out_fp_hash = p->fp_hash;
            g.pipe_fast[pslot].epoch = g.pipe_fast_epoch;
            g.pipe_fast[pslot].fixed = p->fixed;
            g.pipe_fast[pslot].vp_gen = g.rsx.vp_gen;
            g.pipe_fast[pslot].vp_start = vp_start;
            g.pipe_fast[pslot].vp_instrs = vp_instrs;
            g.pipe_fast[pslot].vp_hash = vp_key_hash;
            g.pipe_fast[pslot].vp_bb = (int)vp_branch_bits;
            g.pipe_fast[pslot].vp_bb_used = (u8)(vp_branch_bits_used ? 1u : 0u);
            g.pipe_fast[pslot].fp_reg = fp_reg;
            g.pipe_fast[pslot].fp_ctrl = fp_ctrl;
            g.pipe_fast[pslot].fp_struct_hash = fp_struct_hash;
            g.pipe_fast[pslot].fp_memo = fp_memo;
            g.pipe_fast[pslot].srgb = srgb_output;
            g.pipe_fast[pslot].rs_gen = g.rs_gen;
            g.pipe_fast[pslot].tex_meta_gen = g.tex_meta_gen;
            g.pipe_fast[pslot].layout_mask = layout->mask;
            g.pipe_fast[pslot].layout_stride = layout->stride;
            g.pipe_fast[pslot].rt_fmt = rt_fmt;
            g.pipe_fast[pslot].rt_count = rt_count;
            g.pipe_fast[pslot].ucp = ucp;
            g.pipe_fast[pslot].dbz = dbz;
            g.pipe_fast[pslot].wpos0 = wpos_grid[0];
            g.pipe_fast[pslot].wpos1 = wpos_grid[1];
            g.pipe_fast[pslot].handle = p->handle;
            g.pipe_fast[pslot].tex_used = p->tex_used;
            g.pipe_fast[pslot].fp_hash = p->fp_hash;
            return p->handle;
        }
    }
    if (g.n_pipelines >= ENG_MAX_PIPELINES) {
        static u32 full_logs = 0;
        if (PS3_LOG_FIRST(full_logs, 8))
            fprintf(stderr, "[rsx engine] PIPE-FAIL pipeline table full (%u)\n", g.n_pipelines);
        return 0;
    }

    u32 handle = 0;
    int vi = 1, fi = 1;
    u32 nconst = 0;
    u32 dbz_bit = 0;
    const char* fail_stage = NULL;
    if (fixed) {
        snprintf(s_vs_hlsl, sizeof s_vs_hlsl, "%s", kEngFixedVS);
        snprintf(s_ps_hlsl, sizeof s_ps_hlsl, "%s", kEngFixedPS);
    } else {
        rsx_vp_set_branch_bits(vp_branch_bits);
        vi = rsx_vp_decompile_compact_ex(vp_uc, vp_instrs * 16u, vtex_mask,
                                         layout->mask, s_vs_hlsl,
                                         sizeof s_vs_hlsl);
        if (vi <= 0) {
            fail_stage = "vp_decomp";
        } else if (ucp && rsx_vp_apply_user_clip(s_vs_hlsl, sizeof s_vs_hlsl, ucp) < 0) {
            vi = -1;
            fail_stage = "vp_ucp";
            static u32 said;
            if (PS3_LOG_FIRST(said, 8))
                fprintf(stderr, "[rsx engine] user clip planes 0x%06X: vertex program text not in the"
                                " decompiler's form, draw skipped\n", rsx_dsp_reg(&g.rsx, 0x1478u));
        }
        fi = rsx_fp_decompile_buffered_shadow_color_expand_vol_ex(fp_uc, fp_size, fp_ctrl, cube_mask, vol_mask,
                shadow_mask ? shadow : NULL, gamma_masks, expand_units ? expand_masks : NULL,
                s_ps_hlsl, sizeof s_ps_hlsl, &nconst);
        if (fi <= 0) {
            if (!fail_stage) fail_stage = "fp_decomp";
        } else if (nconst != g.fp_constants.count) {
            fi = -1;
            if (!fail_stage) fail_stage = "fp_nconst";
        } else if (wpos_scaled &&
                   rsx_fp_apply_wpos_grid(s_ps_hlsl, sizeof s_ps_hlsl, wpos_grid[0], wpos_grid[1]) < 0) {
            fi = -1;
            if (!fail_stage) fail_stage = "fp_wpos";
        } else if (rsx_fp_apply_unnorm_scale(s_ps_hlsl, sizeof s_ps_hlsl, unnorm_mask,
                                             (const u32 (*)[3])unnorm_dim, cube_mask,
                                             vol_mask) < 0) {
            fi = -1;
            if (!fail_stage) fail_stage = "fp_unnorm";
        } else if (srgb_output &&
                   rsx_fp_apply_srgb_output(s_ps_hlsl, sizeof s_ps_hlsl) < 0) {
            fi = -1;
            if (!fail_stage) fail_stage = "fp_srgb";
        } else if (rs->alpha_test_enable &&
                   rsx_fp_apply_alpha_test_buffered(s_ps_hlsl, sizeof s_ps_hlsl,
                                                    rs->alpha_func) < 0) {
            fi = -1;
            if (!fail_stage) fail_stage = "fp_atest";
        }
        if (fi > 0 && dbz) {
            if (rsx_fp_apply_depth_bounds(s_ps_hlsl, sizeof s_ps_hlsl, dbz - 1u) > 0) {
                dbz_bit = 1u << (dbz - 1u);   /* read with Load: no rsx_samp[] names it */
            } else {
                static u32 said;   /* drawn unbounded rather than dropped */
                if (PS3_LOG_FIRST(said, 8))
                    fprintf(stderr, "[rsx engine] depth bounds not applied to a fragment program"
                                    " (unexpected text)\n");
            }
        }
    }
    if (vi > 0 && fi > 0)
        handle = g.be->pipeline_create(g.be->user, s_vs_hlsl, s_ps_hlsl, rs,
                                       layout, layout->stride, rt_fmt, rt_count);
    const u64 fp_hash = fixed ? 0 : eng_fp_debug_hash(fp_uc, fp_size);
    /* RSX_ENGINE_SHADER_DUMP=<existing dir>: each new pipeline's two programs
     * as <dir>/pipe<handle>.vs.hlsl and .ps.hlsl, the handle being the one
     * RSX_ENGINE_PASS_DUMP's index names, and a guest fragment program's own
     * ucode as .fp.bin with its address and debug hash (the value
     * RSX_FP_DEBUG, RSX_ENGINE_SKIP_FP and RSX_ENGINE_REGDUMP_FP take) in
     * .fp.txt. A failed pipeline is pipe0. */
    {
        const char* dir = getenv("RSX_ENGINE_SHADER_DUMP");
        if (dir && *dir) {
            char path[1024];
            FILE* f;
            snprintf(path, sizeof path, "%s/pipe%u.vs.hlsl", dir, handle);
            if ((f = fopen(path, "w"))) { fputs(s_vs_hlsl, f); fclose(f); }
            snprintf(path, sizeof path, "%s/pipe%u.ps.hlsl", dir, handle);
            if ((f = fopen(path, "w"))) { fputs(s_ps_hlsl, f); fclose(f); }
            if (!fixed && fp_uc && fp_size) {
                u32 fp_loc = 0;
                const u32 fp_off = rsx_dsp_fragment_program(&g.rsx, &fp_loc);
                snprintf(path, sizeof path, "%s/pipe%u.fp.bin", dir, handle);
                if ((f = fopen(path, "wb"))) { fwrite(fp_uc, 1, fp_size, f); fclose(f); }
                snprintf(path, sizeof path, "%s/pipe%u.fp.txt", dir, handle);
                if ((f = fopen(path, "w"))) {
                    fprintf(f, "location %u offset 0x%08X size %u ctrl 0x%08X\n"
                               "fp %016llx\n",
                            fp_loc, fp_off, fp_size, fp_ctrl,
                            (unsigned long long)fp_hash);
                    fclose(f);
                }
            }
        }
    }
    { static u32 logs = 0; if (PS3_LOG_FIRST(logs, 32))
        fprintf(stderr, "[rsx engine] pipeline %016llx: %s vp %d, fp %d,"
                        " %u constants, fp %016llx -> %s\n",
                (unsigned long long)key, fixed ? "built-in" : "guest",
                vi, fi, nconst, (unsigned long long)fp_hash,
                handle ? "ok" : "FAILED (draw dropped)"); }
    if (!handle) {
        if (!fail_stage) fail_stage = "be_pipe";
        static u32 fail_logs = 0;
        if (PS3_LOG_FIRST(fail_logs, 64))
            fprintf(stderr,
                    "[rsx engine] PIPE-FAIL #%u stage=%s key=%016llx %s vp=%d fp=%d "
                    "nconst=%u/%u fp_hash=%016llx mask=%04X stride=%u rt=%u/%u "
                    "cube=%X vol=%X unnorm=%X srgb=%d atest=%d\n",
                    fail_logs, fail_stage, (unsigned long long)key,
                    fixed ? "fixed" : "guest", vi, fi, nconst, g.fp_constants.count,
                    (unsigned long long)fp_hash, layout->mask, layout->stride,
                    (u32)rt_fmt, rt_count, cube_mask, vol_mask, unnorm_mask,
                    srgb_output, rs->alpha_test_enable);
    }

    g.pipelines[g.n_pipelines].key = key;
    g.pipelines[g.n_pipelines].fp_hash = fp_hash;
    g.pipelines[g.n_pipelines].handle = handle;
    g.pipelines[g.n_pipelines].fixed = (u8)fixed;
    g.pipelines[g.n_pipelines].tex_used =
        (u16)(fixed ? 0xFFFFu : (eng_sampled_units(s_ps_hlsl) | dbz_bit));
    *out_tex_used = g.pipelines[g.n_pipelines].tex_used;
    *out_fp_hash = fp_hash;
    g.pipeline_index[slot] = (u16)(g.n_pipelines + 1u);
    g.n_pipelines++;
    *out_fixed = fixed;
    g.pipe_fast[pslot].epoch = g.pipe_fast_epoch;
    g.pipe_fast[pslot].fixed = fixed;
    g.pipe_fast[pslot].vp_gen = g.rsx.vp_gen;
    g.pipe_fast[pslot].vp_start = vp_start;
    g.pipe_fast[pslot].vp_instrs = vp_instrs;
    g.pipe_fast[pslot].vp_hash = vp_key_hash;
    g.pipe_fast[pslot].vp_bb = (int)vp_branch_bits;
    g.pipe_fast[pslot].vp_bb_used = (u8)(vp_branch_bits_used ? 1u : 0u);
    g.pipe_fast[pslot].fp_reg = fp_reg;
    g.pipe_fast[pslot].fp_ctrl = fp_ctrl;
    g.pipe_fast[pslot].fp_struct_hash = fp_struct_hash;
    g.pipe_fast[pslot].fp_memo = fp_memo;
    g.pipe_fast[pslot].srgb = srgb_output;
    g.pipe_fast[pslot].rs_gen = g.rs_gen;
    g.pipe_fast[pslot].tex_meta_gen = g.tex_meta_gen;
    g.pipe_fast[pslot].layout_mask = layout->mask;
    g.pipe_fast[pslot].layout_stride = layout->stride;
    g.pipe_fast[pslot].rt_fmt = rt_fmt;
    g.pipe_fast[pslot].rt_count = rt_count;
    g.pipe_fast[pslot].ucp = ucp;
    g.pipe_fast[pslot].dbz = dbz;
    g.pipe_fast[pslot].wpos0 = wpos_grid[0];
    g.pipe_fast[pslot].wpos1 = wpos_grid[1];
    g.pipe_fast[pslot].handle = handle;
    g.pipe_fast[pslot].tex_used = *out_tex_used;
    g.pipe_fast[pslot].fp_hash = fp_hash;
    return handle;
}

/* ---- draw accumulation --------------------------------------------------- */

static void dc_reset(void)
{
    dc.n_arr = dc.n_idx = dc.n_packets = 0;
    dc.n_refs = dc.n_source_refs = dc.n_verts = dc.n_cuts = 0;
    dc.refs_remapped = 0;
    dc.fetch_ok = 1;
    dc.inl = NULL;
    dc.inl_bytes = 0;
    dc.n_immediate = 0;
}

static int dc_push_ref(u32 vertex_id, u32 base_index)
{
    if (dc.n_refs >= dc.cap_refs) {
        const u32 next = dc.cap_refs ? dc.cap_refs * 2u : 4096u;
        rsx_vertex_ref* r = (rsx_vertex_ref*)realloc(dc.refs,
                                                     (size_t)next * sizeof(*r));
        if (!r) return 0;
        dc.refs = r;
        dc.cap_refs = next;
    }
    dc.refs[dc.n_refs].vertex_id = vertex_id;
    dc.refs[dc.n_refs].base_index = base_index;
    dc.n_refs++;
    return 1;
}

/* Room for `more` references past dc.n_refs, grown as dc_push_ref grows. */
static int dc_reserve_refs(u32 more)
{
    const u64 want = (u64)dc.n_refs + more;
    if (want <= dc.cap_refs) return 1;
    if (want > 0xFFFFFFFFull) return 0;
    u64 next = dc.cap_refs ? dc.cap_refs : 4096u;
    while (next < want) next *= 2u;
    if (next > 0xFFFFFFFFull) next = want;
    rsx_vertex_ref* r = (rsx_vertex_ref*)realloc(dc.refs, (size_t)next * sizeof(*r));
    if (!r) return 0;
    dc.refs = r;
    dc.cap_refs = (u32)next;
    return 1;
}

/* A run of big-endian indices appended as references in one pass: the
 * capacity is reserved up front and the loop works on locals, which the
 * per-index dc_push_ref (reloading dc after every store) could not. A
 * restart sentinel still cuts the strip where it stands. */
static int dc_push_index_run(const u8* run, u32 count, int is_u32, u32 base_index,
                             int restart_en, u32 restart_val)
{
    if (!dc_reserve_refs(count)) return 0;
    rsx_vertex_ref* out = dc.refs;
    u32 n = dc.n_refs;
    if (is_u32) {
        for (u32 i = 0; i < count; i++) {
            const u8* p = run + (size_t)i * 4u;
            const u32 index = ((u32)p[0] << 24) | ((u32)p[1] << 16) | ((u32)p[2] << 8) | p[3];
            if (restart_en && index == restart_val) {
                dc.n_refs = n;
                if (!rsx_restart_cut_push(&dc.cuts, &dc.n_cuts, &dc.cap_cuts, n)) return 0;
                continue;
            }
            out[n].vertex_id = index; out[n].base_index = base_index; n++;
        }
    } else if (!restart_en) {
#if defined(__aarch64__) && defined(__ARM_NEON)
        u32 i = 0;
        const uint32x4_t vbase = vdupq_n_u32(base_index);
        for (; i + 8u <= count; i += 8u) {
            const uint8x16_t raw = vld1q_u8(run + (size_t)i * 2u);
            const uint16x8_t u16 = vreinterpretq_u16_u8(vrev16q_u8(raw));
            const uint32x4x2_t pair0 = {{ vmovl_u16(vget_low_u16(u16)), vbase }};
            const uint32x4x2_t pair1 = {{ vmovl_u16(vget_high_u16(u16)), vbase }};
            vst2q_u32(&out[n + i].vertex_id, pair0);
            vst2q_u32(&out[n + i + 4u].vertex_id, pair1);
        }
        for (; i < count; i++) {
            out[n + i].vertex_id = (u32)((run[2u * i] << 8) | run[2u * i + 1u]);
            out[n + i].base_index = base_index;
        }
#else
        for (u32 i = 0; i < count; i++) {
            out[n + i].vertex_id = (u32)((run[2u * i] << 8) | run[2u * i + 1u]);
            out[n + i].base_index = base_index;
        }
#endif
        n += count;
    } else {
#if defined(__aarch64__) && defined(__ARM_NEON)
        u32 i = 0;
        if (restart_val <= 0xFFFFu) {
            const uint32x4_t vbase = vdupq_n_u32(base_index);
            const uint16x8_t vrest = vdupq_n_u16((uint16_t)restart_val);
            for (; i + 8u <= count; i += 8u) {
                const uint8x16_t raw = vld1q_u8(run + (size_t)i * 2u);
                const uint16x8_t u16 = vreinterpretq_u16_u8(vrev16q_u8(raw));
                if (vmaxvq_u16(vceqq_u16(u16, vrest)) == 0u) {
                    const uint32x4x2_t pair0 = {{ vmovl_u16(vget_low_u16(u16)), vbase }};
                    const uint32x4x2_t pair1 = {{ vmovl_u16(vget_high_u16(u16)), vbase }};
                    vst2q_u32(&out[n].vertex_id, pair0);
                    vst2q_u32(&out[n + 4u].vertex_id, pair1);
                    n += 8u;
                } else {
                    for (u32 k = 0; k < 8u; k++) {
                        const u32 index = (u32)((run[2u * (i + k)] << 8) | run[2u * (i + k) + 1u]);
                        if (index == restart_val) {
                            dc.n_refs = n;
                            if (!rsx_restart_cut_push(&dc.cuts, &dc.n_cuts, &dc.cap_cuts, n)) return 0;
                            continue;
                        }
                        out[n].vertex_id = index; out[n].base_index = base_index; n++;
                    }
                }
            }
        }
        for (; i < count; i++) {
            const u32 index = (u32)((run[2u * i] << 8) | run[2u * i + 1u]);
            if (index == restart_val) {
                dc.n_refs = n;
                if (!rsx_restart_cut_push(&dc.cuts, &dc.n_cuts, &dc.cap_cuts, n)) return 0;
                continue;
            }
            out[n].vertex_id = index; out[n].base_index = base_index; n++;
        }
#else
        for (u32 i = 0; i < count; i++) {
            const u32 index = (u32)((run[2u * i] << 8) | run[2u * i + 1u]);
            if (index == restart_val) {
                dc.n_refs = n;
                if (!rsx_restart_cut_push(&dc.cuts, &dc.n_cuts, &dc.cap_cuts, n)) return 0;
                continue;
            }
            out[n].vertex_id = index; out[n].base_index = base_index; n++;
        }
#endif
    }
    dc.n_refs = n;
    return 1;
}

static int dc_reserve_verts(u64 bytes)
{
    if (bytes <= dc.verts_cap) return 1;
    u64 next = dc.verts_cap ? dc.verts_cap : (1u << 20);
    while (next < bytes) next *= 2u;
    u8* v = (u8*)realloc(dc.verts, (size_t)next);
    if (!v) return 0;
    dc.verts = v;
    dc.verts_cap = next;
    return 1;
}

static inline void eng_neon_u16_minmax(const u8* run, u32 count,
                                       u32* out_min, u32* out_max)
{
    u32 i = 0;
    u32 lmin = 0xFFFFFFFFu, lmax = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (count >= 8u) {
        uint16x8_t rmin = vdupq_n_u16(0xFFFFu);
        uint16x8_t rmax = vdupq_n_u16(0u);
        for (; i + 8u <= count; i += 8u) {
            const uint16x8_t v = vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8(run + (size_t)i * 2u)));
            rmin = vminq_u16(rmin, v);
            rmax = vmaxq_u16(rmax, v);
        }
        lmin = vminvq_u16(rmin);
        lmax = vmaxvq_u16(rmax);
    }
#endif
    for (; i < count; i++) {
        const u32 raw = (u32)((run[2u * i] << 8) | run[2u * i + 1u]);
        if (raw < lmin) lmin = raw;
        if (raw > lmax) lmax = raw;
    }
    *out_min = lmin;
    *out_max = lmax;
}

static inline void eng_neon_u16_sub_to_u32(const u8* run, u32 count,
                                           u32 rmin_u16, u32* out)
{
    u32 i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (count >= 8u) {
        const uint16x8_t voff = vdupq_n_u16((u16)rmin_u16);
        for (; i + 8u <= count; i += 8u) {
            const uint16x8_t v = vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8(run + (size_t)i * 2u)));
            const uint16x8_t d = vsubq_u16(v, voff);
            vst1q_u32(out + i,      vmovl_u16(vget_low_u16(d)));
            vst1q_u32(out + i + 4u, vmovl_u16(vget_high_u16(d)));
        }
    }
#endif
    for (; i < count; i++)
        out[i] = (u32)((run[2u * i] << 8) | run[2u * i + 1u]) - rmin_u16;
}

static inline void eng_neon_u32_minmax(const u8* run, u32 count,
                                       u32* out_min, u32* out_max)
{
    u32 i = 0;
    u32 lmin = 0xFFFFFFFFu, lmax = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (count >= 4u) {
        uint32x4_t rmin = vdupq_n_u32(0xFFFFFFFFu);
        uint32x4_t rmax = vdupq_n_u32(0u);
        for (; i + 4u <= count; i += 4u) {
            const uint32x4_t v = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(run + (size_t)i * 4u)));
            rmin = vminq_u32(rmin, v);
            rmax = vmaxq_u32(rmax, v);
        }
        lmin = vminvq_u32(rmin);
        lmax = vmaxvq_u32(rmax);
    }
#endif
    for (; i < count; i++) {
        u32 raw;
        memcpy(&raw, run + (size_t)i * 4u, 4u);
        raw = __builtin_bswap32(raw);
        if (raw < lmin) lmin = raw;
        if (raw > lmax) lmax = raw;
    }
    *out_min = lmin;
    *out_max = lmax;
}

static inline void eng_neon_u32_sub_to_u32(const u8* run, u32 count,
                                           u32 rmin_u32, u32* out)
{
    u32 i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (count >= 16u) {
        const uint32x4_t voff = vdupq_n_u32(rmin_u32);
        for (; i + 16u <= count; i += 16u) {
            const u8* p = run + (size_t)i * 4u;
            const uint32x4_t d0 = vsubq_u32(vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p))), voff);
            const uint32x4_t d1 = vsubq_u32(vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 16u))), voff);
            const uint32x4_t d2 = vsubq_u32(vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 32u))), voff);
            const uint32x4_t d3 = vsubq_u32(vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 48u))), voff);
            vst1q_u32(out + i,       d0);
            vst1q_u32(out + i + 4u,  d1);
            vst1q_u32(out + i + 8u,  d2);
            vst1q_u32(out + i + 12u, d3);
        }
    }
    if (count - i >= 4u) {
        const uint32x4_t voff = vdupq_n_u32(rmin_u32);
        for (; i + 4u <= count; i += 4u) {
            const uint32x4_t d = vsubq_u32(
                vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(run + (size_t)i * 4u))), voff);
            vst1q_u32(out + i, d);
        }
    }
#endif
    for (; i < count; i++) {
        u32 raw;
        memcpy(&raw, run + (size_t)i * 4u, 4u);
        out[i] = __builtin_bswap32(raw) - rmin_u32;
    }
}

static int dc_ensure_occ(u32 count)
{
    if (count <= dc.ref_remap.occurrence_capacity) return 1;
    u32 next = dc.ref_remap.occurrence_capacity ? dc.ref_remap.occurrence_capacity : 1024u;
    while (next < count) next *= 2u;
    u32* p = (u32*)realloc(dc.ref_remap.occurrence_to_unique, (size_t)next * sizeof(u32));
    if (!p) return 0;
    dc.ref_remap.occurrence_to_unique = p;
    dc.ref_remap.occurrence_capacity = next;
    return 1;
}

static int dc_reserve_indices(u32 count)
{
    if (count <= g.index_cap) return 1;
    u32 next = g.index_cap ? g.index_cap : 4096u;
    while (next < count) next *= 2u;
    u32* p = (u32*)realloc(g.indices, (size_t)next * sizeof(u32));
    if (!p) return 0;
    g.indices = p;
    g.index_cap = next;
    return 1;
}

/* Turn this group's batches into a reference list, recording a CUT rather
 * than fetching a phantom vertex wherever the restart sentinel appears, then
 * collapse repeated references and fetch each unique vertex once.
 * rsx_live_draw.c's fetch_batches_hoisted (4165-4292). */
static void dc_fetch_ex(const rsx_vertex_layout_plan* layout, int allow_remap, int defer_vtx)
{
    if (dc.n_immediate) {
        dc.n_source_refs = dc.n_immediate;
        if (!dc_reserve_verts((u64)dc.n_immediate * layout->stride)) {
            dc.fetch_ok = 0;
            return;
        }
        for (u32 v = 0; v < dc.n_immediate; v++)
            for (u32 slot = 0; slot < layout->count; slot++)
                memcpy(dc.verts + (u64)v * layout->stride + slot * 16u,
                       dc.immediate[v][layout->attrs[slot]], 16u);
        dc.n_verts = dc.n_immediate;
        return;
    }
    if (!defer_vtx && dc.fetch_ok && dc.n_arr == 1u && !dc.n_idx && !dc.inl_bytes && dc.arr[0].count) {
        const u32 first = dc.arr[0].first;
        const u32 count = dc.arr[0].count;
        dc.n_source_refs = count;
        dc.n_refs = count;
        dc.refs_remapped = 0;
        dc.layout = *layout;
        rsx_vertex_fetch_plan_init(&dc.fetch_plan, &g.rsx, layout, eng_fetch_ptr, NULL);
        rsx_vertex_fetch_plan_prepare_range(&dc.fetch_plan, first, count);
        if (!dc_reserve_verts((u64)count * layout->stride)) {
            dc.fetch_ok = 0;
            return;
        }
        if (!rsx_vertex_fetch_range(&dc.fetch_plan, first, count,
                                    layout->stride ? dc.verts : NULL)) {
            dc.fetch_ok = 0;
            return;
        }
        dc.n_verts = count;
        return;
    }
    if (!defer_vtx && allow_remap && dc.fetch_ok && !dc.n_arr && dc.n_idx == 1u &&
        !dc.inl_bytes && dc.idx[0].count) {
        const u32 base_index = rsx_dsp_vertex_data_base_index(&g.rsx);
        rsx_dsp_index_array ia;
        rsx_dsp_get_index_array(&g.rsx, &ia);
        const int restart_en = rsx_dsp_restart_index_enabled(&g.rsx, ia.is_u32);
        const u32 restart_val = rsx_dsp_restart_index(&g.rsx);
        if (!ia.is_u32) {
            const u32 icount = dc.idx[0].count;
            const u32 ia_loc = ia.location ? RSX_LOCATION_MAIN : RSX_LOCATION_LOCAL;
            const u64 start = (u64)ia.offset + (u64)dc.idx[0].first * 2u;
            const u64 bytes = (u64)icount * 2u;
            const u8* run = NULL;
            if (start <= 0xFFFFFFFFull && bytes <= 0xFFFFFFFFull && start + bytes <= 0x100000000ull)
                run = eng_fetch_ptr(NULL, ia_loc, (u32)start, (u32)bytes);
            if (run) {
                u32 raw_min = 0, raw_max = 0;
                eng_neon_u16_minmax(run, icount, &raw_min, &raw_max);
                const u32 span = raw_max - raw_min + 1u;
                if ((!restart_en || restart_val < raw_min || restart_val > raw_max) &&
                    base_index + raw_max <= 0x000FFFFFu && span <= 32768u &&
                    (span <= icount + (icount >> 2) || span <= 64u)) {
                    if (!dc_ensure_occ(icount)) { dc.fetch_ok = 0; return; }
                    eng_neon_u16_sub_to_u32(run, icount, raw_min, dc.ref_remap.occurrence_to_unique);
                    dc.n_source_refs = icount;
                    dc.n_refs = span;
                    dc.refs_remapped = 1;
                    dc.layout = *layout;
                    rsx_vertex_fetch_plan_init(&dc.fetch_plan, &g.rsx, layout, eng_fetch_ptr, NULL);
                    rsx_vertex_fetch_plan_prepare_range(&dc.fetch_plan, raw_min + base_index, span);
                    if (!dc_reserve_verts((u64)span * layout->stride)) { dc.fetch_ok = 0; return; }
                    if (!rsx_vertex_fetch_range(&dc.fetch_plan, raw_min + base_index, span,
                                                layout->stride ? dc.verts : NULL)) {
                        dc.fetch_ok = 0;
                        return;
                    }
                    dc.n_verts = span;
                    return;
                }
            }
        }
    }
    for (u32 b = 0; b < dc.n_arr && dc.fetch_ok; b++)
        for (u32 i = 0; i < dc.arr[b].count && dc.fetch_ok; i++)
            if (!dc_push_ref(dc.arr[b].first + i, 0)) dc.fetch_ok = 0;

    if (dc.n_idx && dc.fetch_ok) {
        const u32 base_index = rsx_dsp_vertex_data_base_index(&g.rsx);
        rsx_dsp_index_array ia;
        rsx_dsp_get_index_array(&g.rsx, &ia);
        const u32 esz = ia.is_u32 ? 4u : 2u;
        const int restart_en = rsx_dsp_restart_index_enabled(&g.rsx, ia.is_u32);
        const u32 restart_val = rsx_dsp_restart_index(&g.rsx);
        /* The index array's location field is a DMA selector, not the
         * rsx_dsp location enum: 0 selects local memory. */
        const u32 ia_loc = ia.location ? RSX_LOCATION_MAIN : RSX_LOCATION_LOCAL;

        for (u32 b = 0; b < dc.n_idx && dc.fetch_ok; b++) {
            const u32 first = dc.idx[b].first, count = dc.idx[b].count;
            const u64 start = (u64)ia.offset + (u64)first * esz;
            const u64 bytes = (u64)count * esz;
            const u8* run = NULL;
            if (count && start <= 0xFFFFFFFFull && bytes <= 0xFFFFFFFFull &&
                start + bytes <= 0x100000000ull)
                run = eng_fetch_ptr(NULL, ia_loc, (u32)start, (u32)bytes);
            if (run) {
                if (!dc_push_index_run(run, count, ia.is_u32, base_index, restart_en, restart_val))
                    dc.fetch_ok = 0;
                continue;
            }
            for (u32 i = 0; i < count && dc.fetch_ok; i++) {
                const u8* p = run ? run + (size_t)i * esz
                    : eng_fetch_ptr(NULL, ia_loc, ia.offset + (first + i) * esz, esz);
                if (!p) { dc.fetch_ok = 0; break; }
                const u32 index = ia.is_u32
                    ? (((u32)p[0] << 24) | ((u32)p[1] << 16) | ((u32)p[2] << 8) | p[3])
                    : (u32)((p[0] << 8) | p[1]);
                if (restart_en && index == restart_val) {
                    if (!rsx_restart_cut_push(&dc.cuts, &dc.n_cuts, &dc.cap_cuts,
                                              dc.n_refs))
                        dc.fetch_ok = 0;
                    continue;
                }
                if (!dc_push_ref(index, base_index)) dc.fetch_ok = 0;
            }
        }
    }
    if (!dc.fetch_ok) return;

    dc.n_source_refs = dc.n_refs;
    /* Only a topology this engine rebuilds through an index buffer may share
     * repeated references. A line strip or a point list is drawn in the order
     * it arrived, so collapsing duplicates would reorder it. */
    if (allow_remap && dc.n_refs > 1 && (dc.n_idx > 0 || dc.n_arr > 1)) {
        u32 unique = dc.n_refs;
        if (rsx_vertex_remap_build(&dc.ref_remap, dc.refs, dc.n_refs, &unique)) {
            dc.refs_remapped = unique < dc.n_refs;
            dc.n_refs = unique;
        }
    }

    dc.layout = *layout;
    rsx_vertex_fetch_plan_init(&dc.fetch_plan, &g.rsx, layout, eng_fetch_ptr, NULL);
    rsx_vertex_fetch_plan_set_inline(&dc.fetch_plan, &g.rsx, dc.inl, dc.inl_bytes);
    rsx_vertex_fetch_plan_prepare(&dc.fetch_plan, dc.refs, dc.n_refs);
    if (defer_vtx) {
        dc.n_verts = dc.n_refs;
        return;
    }
    if (!dc_reserve_verts((u64)dc.n_refs * layout->stride)) {
        dc.fetch_ok = 0;
        return;
    }
    if (!rsx_vertex_fetch_many(&dc.fetch_plan, dc.refs, dc.n_refs,
                               layout->stride ? dc.verts : NULL)) {
        dc.fetch_ok = 0;
        return;
    }
    dc.n_verts = dc.n_refs;
}

static void dc_fetch(const rsx_vertex_layout_plan* layout, int allow_remap)
{
    dc_fetch_ex(layout, allow_remap, 0);
}

/* ---- sink ---------------------------------------------------------------- */

static void sink_begin(void* user, const rsx_dispatch* r, u32 prim)
{
    (void)user; (void)prim;
    dc_reset();
    dc.inline_dropped_at_begin = r->inline_dropped;
}

/* A malformed/unbounded group must not render a truncated primitive. */
#define ENG_MAX_IMMEDIATE_VERTICES 4096u
static void sink_immediate_vertex(void* user, const rsx_dispatch* r)
{
    (void)user;
    dc.n_packets++;
    if (!dc.fetch_ok) return;
    if (dc.n_immediate == ENG_MAX_IMMEDIATE_VERTICES) {
        dc.fetch_ok = 0;
        return;
    }
    if (dc.n_immediate == dc.cap_immediate) {
        const u32 next = dc.cap_immediate ? dc.cap_immediate * 2u : 64u;
        void* p = realloc(dc.immediate, (size_t)next * sizeof(*dc.immediate));
        if (!p) { dc.fetch_ok = 0; return; }
        dc.immediate = p;
        dc.cap_immediate = next;
    }
    for (u32 attr = 0; attr < RSX_DSP_NUM_VERTEX_ATTR; attr++) {
        float* value = dc.immediate[dc.n_immediate][attr];
        rsx_dsp_vertex_default(r, attr, value);
        /* The legacy default getter treats all-zero words as unwritten.
         * Direct and folded constants may explicitly set W/alpha to zero. */
        const u32 base = (0x1C00u + attr * 16u) >> 2;
        if (r->seen[base] || r->seen[base + 1] ||
            r->seen[base + 2] || r->seen[base + 3])
            memcpy(value, &r->regs[base], 16u);
    }
    dc.n_immediate++;
}

static void sink_draw_arrays(void* user, const rsx_dispatch* r, u32 first, u32 count)
{
    (void)user; (void)r;
    dc.n_packets++;
    if (dc.n_arr > 0 && !dc.inl_bytes &&
        dc.arr[dc.n_arr - 1u].first + dc.arr[dc.n_arr - 1u].count == first) {
        dc.arr[dc.n_arr - 1u].count += count;
        return;
    }
    if (dc.n_arr >= ENG_MAX_BATCHES) return;
    dc.arr[dc.n_arr].first = first;
    dc.arr[dc.n_arr].count = count;
    dc.n_arr++;
}

/* INLINE_ARRAY delivers one finished stream rather than a (first, count)
 * range; queue it as an ordinary consecutive batch and let the fetch plan
 * read the vertices out of it (rsx_vertex_fetch_plan_set_inline). */
static void sink_inline_array(void* user, const rsx_dispatch* r,
                              const u8* data, u32 bytes)
{
    (void)user;
    /* Record source presence even when its declaration or length is invalid,
     * so mixed immediate/inline groups cannot draw a partial prefix. */
    dc.inl = data;
    dc.inl_bytes = bytes;
    const u32 stride = rsx_vertex_inline_layout(r, NULL);
    if (!stride || bytes < stride) return;
    dc.n_packets++;
    if (dc.n_arr >= ENG_MAX_BATCHES) return;
    dc.arr[dc.n_arr].first = 0;
    dc.arr[dc.n_arr].count = bytes / stride;
    dc.n_arr++;
}

static void sink_draw_index(void* user, const rsx_dispatch* r, u32 first, u32 count)
{
    (void)user; (void)r;
    dc.n_packets++;
    if (dc.n_idx > 0 &&
        dc.idx[dc.n_idx - 1u].first + dc.idx[dc.n_idx - 1u].count == first) {
        dc.idx[dc.n_idx - 1u].count += count;
        return;
    }
    if (dc.n_idx >= ENG_MAX_BATCHES) return;
    dc.idx[dc.n_idx].first = first;
    dc.idx[dc.n_idx].count = count;
    dc.n_idx++;
}

/* Which texture units this draw binds, and from where: a unit naming a
 * registered colour surface samples that live target rather than guest
 * memory (every post-process, shadow and reflection in a PS3 title is a
 * render-to-texture read back through a texture unit), a unit naming a
 * tracked zeta in DEPTH24_D8 samples its snapshot, and everything else is a
 * guest upload (rsx_live_draw.c:5986-6062). */
/* A direct copy is valid only for the entire matching physical sample
 * layout. Reinterpreted, swizzled, mipmapped and subrectangle aliases need a
 * different conversion and must not silently sample stale guest bytes. */
static int eng_color_feedback_compatible(const eng_surface* s,
                                          const rsx_dsp_texture* t,
                                          const rsx_dsp_surface* sf)
{
    const u32 base = t->format & 0x9fu;
    u32 bpp = 0, color = 0;
    switch (s->fmt) {
    case RSX_BE_FMT_R8G8B8A8:        if (base == 0x85u || base == 0x9Eu) { bpp = 4; color = 8; } break;
    case RSX_BE_FMT_R16G16B16A16F:   if (base == 0x9au) { bpp = 8; color = 11; } break;
    case RSX_BE_FMT_R32G32B32A32F:   if (base == 0x9bu) { bpp = 16; color = 12; } break;
    case RSX_BE_FMT_R32F:            if (base == 0x9cu) { bpp = 4; color = 13; } break;
    default: break;
    }
    if (!bpp || sf->color_format != color || sf->raster_type != 1 ||
        !(t->format & 0x20u) || t->dimension != 2 ||
        t->cubemap || t->mipmaps > 1 || t->depth > 1 ||
        t->width != s->w || t->height != s->h) return 0;
    const u64 row = (u64)s->w * bpp;
    const u64 sp = s->pitch ? s->pitch : row;
    const u64 tp = t->pitch ? t->pitch : row;
    return row && sp >= row && tp == sp;
}

static u32 eng_color_feedback_failure(u32 unit, const eng_surface* s,
                                       const rsx_dsp_texture* t)
{
    static u32 logs;
    rsx_dsp_surface sf;
    rsx_dsp_get_surface(&g.rsx, &sf);
    if (PS3_LOG_FIRST(logs, 8))
        fprintf(stderr, "[rsx engine] rejected colour feedback unit %u: "
                "target %ux%u fmt%u pitch%u, texture %ux%u fmt%02X pitch%u "
                "dim%u levels%u cube%u color%u raster%u\n", unit, s->w, s->h, (u32)s->fmt,
                s->pitch, t->width, t->height, t->format, t->pitch,
                t->dimension, t->mipmaps, t->cubemap, sf.color_format, sf.raster_type);
    return ENG_INVALID;
}

/* PS3RECOMP_ENG_FEEDBACK_PER_PASS=1 (off by default): own-target samples in
 * one pass share a snapshot (eng_feedback_shared). Without it every such
 * sample takes its own. */
static int eng_feedback_per_pass(void)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("PS3RECOMP_ENG_FEEDBACK_PER_PASS"); on = e && *e && atoi(e) != 0; }
    return on;
}

/* Note the colour target set and zeta a draw or clear goes to: a change from
 * the last one starts a new pass (g.pass_serial). The zeta is told apart by
 * its location and offset registers, which is all a clear has to hand without
 * creating the target; a change of the zeta's format alone does not start a
 * pass. */
static void eng_pass_note(const u32* targets, u32 n_targets)
{
    const rsx_dsp_surface* sf = eng_surface_cached_ptr();
    int same = g.pass_serial && g.pass_n == n_targets &&
               g.pass_zloc == sf->zeta_location && g.pass_zoff == sf->zeta_offset;
    for (u32 k = 0; same && k < n_targets; k++) same = g.pass_targets[k] == targets[k];
    if (same) return;
    g.pass_serial++;
    g.pass_n = n_targets;
    memcpy(g.pass_targets, targets, n_targets * sizeof(u32));
    g.pass_zloc = sf->zeta_location;
    g.pass_zoff = sf->zeta_offset;
}

/* Whether surface `s`'s own-target copy may serve another sample. Only with
 * PS3RECOMP_ENG_FEEDBACK_PER_PASS=1; by default it never does.
 *
 * A host pass cannot sample a colour attachment it is writing (Metal), so a
 * draw that samples the target it draws into reads a copy of it, and the copy
 * used to be taken again for every such draw. A frame that draws a few
 * hundred sprites into a full-size scene target, with two fragment programs
 * sampling that target, then copies the whole target a few hundred times.
 *
 * Opted in, the copy is made once per pass and shared by every own-target
 * sample in it, so it shows the target as it was at the pass's first such
 * draw, not as the draws before it in the same pass left it. A new pass (the
 * colour set or zeta changed, or a frame was presented), a clear of the
 * target and a guest write into it each retire the copy. The copy is
 * released only when replaced or with its surface, never while a queued draw
 * could still name it: a backend retires a released handle only after the
 * draws recorded against it are encoded. */
static int eng_feedback_shared(const eng_surface* s)
{
    return eng_feedback_per_pass() && s->feedback && s->feedback_pass &&
           s->feedback_pass == g.pass_serial;
}

static struct {
    u32 frame;
    u32 pass_serial;
    u32 n_surfaces;
    u32 n_zdepths;
    u32 handle;
    u8  is_non_rt;
    rsx_dsp_texture t;
    rsx_be_sampler_desc samp;
} s_sink_tex_memo[RSX_BE_MAX_TEXTURES];

static u32 sink_bind_textures(const u32* target_slots, u32 n_targets,
                              u32 current_zslot, u32 tex_used,
                              u32 textures[RSX_BE_MAX_TEXTURES],
                              rsx_be_sampler_desc samplers[RSX_BE_MAX_TEXTURES],
                              u32 comp_info[RSX_BE_MAX_TEXTURES][5])
{
    u32 mask = 0;
    u32 feedback[RSX_BE_MAX_COLOR_TARGETS] = {0};
    eng_pass_note(target_slots, n_targets);
    if (comp_info) memset(comp_info, 0, sizeof(u32) * RSX_BE_MAX_TEXTURES * 5u);
    if (!(tex_used & 0xFFFFu)) return 0;
    for (u32 tm = tex_used & 0xFFFFu; tm; ) {
        const u32 u = (u32)__builtin_ctz(tm);
        tm &= tm - 1u;
        rsx_dsp_texture t;
        eng_get_texture(u, &t);
        /* A unit left enabled by an earlier draw but not sampled by this
         * program is skipped: resolving it would cost a cache check, and an
         * aliased surface a store to guest memory, for nothing. */
        if (!t.enabled) continue;
        if (!comp_info) {
            if (s_sink_tex_memo[u].is_non_rt && s_sink_tex_memo[u].handle &&
                s_sink_tex_memo[u].frame == g.frames &&
                s_sink_tex_memo[u].pass_serial == g.pass_serial &&
                s_sink_tex_memo[u].n_surfaces == g.n_surfaces &&
                s_sink_tex_memo[u].n_zdepths == g.n_zdepths &&
                memcmp(&s_sink_tex_memo[u].t, &t, sizeof(t)) == 0) {
                mask |= 1u << u;
                textures[u] = s_sink_tex_memo[u].handle;
                samplers[u] = s_sink_tex_memo[u].samp;
                continue;
            }
        }
        s_sink_tex_memo[u].is_non_rt = 0;
        mask |= 1u << u;
        textures[u] = 0;
        eng_decode_sampler(t.filter, t.wrap, t.control0, &samplers[u]);
        samplers[u].border = eng_border_class(t.format, t.border_color);

        int sampled = -1, own = 0, surface_at = -1;
        /* DXT data is never a render target's output: no surface colour
         * format is block-compressed, so whatever a compressed texture names
         * came from memory. Matching it against a target at the same offset
         * found the current colour target and dropped the draw as an
         * incompatible feedback read (a 16x16 DXT1 texture over a 1280x720
         * target in Resistance: Fall of Man). Neither colour nor depth
         * surfaces are looked up for it. */
        const u32 base_fmt = t.format & RSX_TEX_FMT_BASE_MASK & ~(u32)RSX_TEX_FMT_UNNORM;
        const int compressed = base_fmt == RSX_TEX_FMT_DXT1 ||
                               base_fmt == RSX_TEX_FMT_DXT23 ||
                               base_fmt == RSX_TEX_FMT_DXT45;
        for (u32 i = 0; i < g.n_surfaces && !compressed; i++) {
            if (!g.surfaces[i].handle || g.surfaces[i].location != t.location ||
                g.surfaces[i].offset != t.offset)
                continue;
            surface_at = (int)i;
            g.surfaces[i].last_use = g.frames;
            /* A current attachment requires an ordered immutable copy; it
             * cannot be sampled directly while the host pass writes it. */
            for (u32 k = 0; k < n_targets; k++) if (target_slots[k] == i) own = 1;
            if (own) break;
            sampled = (int)i;
            break;
        }
        /* The depth at this address, when it was written after any colour
         * there: a depth-only pass names its zeta as a colour target too. */
        int zsrc = -1;
        for (u32 i = 0; i < g.n_zdepths && !compressed; i++) {
            const eng_zdepth* z = &g.zdepths[i];
            if (z->location != t.location || z->offset != t.offset || !z->depth_serial)
                continue;
            if (surface_at < 0 || z->depth_serial > g.surfaces[surface_at].color_serial) {
                zsrc = (int)i;
                g.zdepths[i].last_use = g.frames;
            }
            break;
        }
        if (zsrc >= 0) {
            /* DEPTH24_D8 keeps the backend's own snapshot when it has one;
             * anything else goes through guest memory. */
            if (base_fmt == RSX_TEX_FMT_DEPTH24_D8 && current_zslot != (u32)zsrc) {
                const u32 snap = eng_zdepth_snapshot((u32)zsrc, t.width, t.height);
                if (snap) { textures[u] = snap; continue; }
            }
            const u32 conv = eng_zdepth_as_color((u32)zsrc, &t);
            if (conv) { textures[u] = conv; continue; }
            if (eng_zdepth_to_guest((u32)zsrc)) {
                textures[u] = eng_texture_slot(t.location, t.offset, t.format,
                                               t.width, t.height, t.mipmaps, t.pitch,
                                               (int)t.cubemap, t.remap & 0xFFFFu,
                                       (t.dimension == 3 && !t.cubemap) ? t.depth : 1u);
                continue;
            }
        }
        if (own && zsrc < 0 && g.be->color_snapshot) {
            eng_surface* s = &g.surfaces[surface_at];
            const rsx_dsp_surface* sf_p = eng_surface_cached_ptr();
            if (!eng_color_feedback_compatible(s, &t, sf_p))
                return eng_color_feedback_failure(u, s, &t);
            u32 k = 0;
            while (k < n_targets && target_slots[k] != (u32)surface_at) k++;
            if (k == n_targets) return eng_color_feedback_failure(u, s, &t);
            if (!feedback[k] && eng_feedback_shared(s)) feedback[k] = s->feedback;
            if (!feedback[k]) {
                const u32 copy = g.be->color_snapshot(g.be->user, s->handle);
                if (!copy) return eng_color_feedback_failure(u, s, &t);
                if (s->feedback && s->feedback != copy)
                    g.be->texture_release(g.be->user, s->feedback);
                s->feedback = feedback[k] = copy;
                s->feedback_pass = g.pass_serial;
            }
            if (g.be->surface_subview && t.width && t.height &&
                (t.width < s->w || t.height < s->h) &&
                t.width <= s->w && t.height <= s->h) {
                const u32 sv = g.be->surface_subview(
                    g.be->user, feedback[k], t.width, t.height,
                    t.remap & 0xffffu, t.format);
                if (sv) { textures[u] = sv; continue; }
            }
            if (g.be->surface_view) {
                textures[u] = g.be->surface_view(g.be->user, feedback[k],
                                               t.remap & 0xffffu, t.format);
                if (!textures[u]) return eng_color_feedback_failure(u, s, &t);
            } else if ((t.remap & 0xffffu) == 0xaae4u) {
                textures[u] = feedback[k];
            } else {
                return eng_color_feedback_failure(u, s, &t);
            }
            continue;
        }
        if (sampled >= 0 && zsrc < 0 &&
            g.surfaces[sampled].fmt == RSX_BE_FMT_R8G8B8A8 &&
            eng_format_reinterprets_rgba8(base_fmt) &&
            eng_surface_to_guest((u32)sampled)) {
            textures[u] = eng_texture_slot(t.location, t.offset, t.format,
                                           t.width, t.height, t.mipmaps, t.pitch,
                                           (int)t.cubemap, t.remap & 0xFFFFu,
                                       (t.dimension == 3 && !t.cubemap) ? t.depth : 1u);
            continue;
        }
        if (sampled >= 0) {
            const eng_surface* ss = &g.surfaces[sampled];
            u32 sv = 0;
            if (g.be->surface_subview && t.width && t.height &&
                (t.width < ss->w || t.height < ss->h) &&
                t.width <= ss->w && t.height <= ss->h) {
                sv = g.be->surface_subview(
                    g.be->user, ss->handle, t.width, t.height,
                    t.remap & 0xFFFFu, t.format);
                if (sv) {
                    if (comp_info) {
                        comp_info[u][0] = ss->w; comp_info[u][1] = ss->h;
                        comp_info[u][2] = t.width; comp_info[u][3] = t.height;
                        comp_info[u][4] = (t.format & RSX_TEX_FMT_UNNORM) ? 3u : 1u;
                    }
                    textures[u] = sv;
                    continue;
                }
            }
            if (comp_info) {
                comp_info[u][0] = ss->w; comp_info[u][1] = ss->h;
                comp_info[u][2] = t.width; comp_info[u][3] = t.height;
                comp_info[u][4] = (t.format & RSX_TEX_FMT_UNNORM) ? 2u : 0u;
            }
            const u32 view = g.be->surface_view
                ? g.be->surface_view(g.be->user, ss->handle,
                                     t.remap & 0xFFFFu, t.format)
                : 0;
            textures[u] = view ? view : ss->handle;
            continue;
        }
        if (base_fmt == RSX_TEX_FMT_DEPTH24_D8) {
            for (u32 i = 0; i < g.n_zdepths; i++)
                if (g.zdepths[i].location == t.location &&
                    g.zdepths[i].offset == t.offset && current_zslot != i) {
                    g.zdepths[i].last_use = g.frames;
                    const u32 snap = eng_zdepth_snapshot(i, t.width, t.height);
                    if (snap) textures[u] = snap;
                    break;
                }
            if (textures[u]) continue;
        }
        textures[u] = eng_texture_slot(t.location, t.offset, t.format,
                                       t.width, t.height, t.mipmaps, t.pitch,
                                       (int)t.cubemap, t.remap & 0xFFFFu,
                                       (t.dimension == 3 && !t.cubemap) ? t.depth : 1u);
        if (textures[u]) {
            s_sink_tex_memo[u].frame       = g.frames;
            s_sink_tex_memo[u].pass_serial = g.pass_serial;
            s_sink_tex_memo[u].n_surfaces  = g.n_surfaces;
            s_sink_tex_memo[u].n_zdepths   = g.n_zdepths;
            s_sink_tex_memo[u].handle      = textures[u];
            s_sink_tex_memo[u].t           = t;
            s_sink_tex_memo[u].samp        = samplers[u];
            s_sink_tex_memo[u].is_non_rt   = 1u;
        }
    }
    return mask;
}

static u32 sink_bind_vertex_textures(
    u32 vtex_mask, u32 textures[RSX_BE_MAX_VERTEX_TEXTURES],
    rsx_be_sampler_desc samplers[RSX_BE_MAX_VERTEX_TEXTURES])
{
    u32 bound = 0;
    for (u32 u = 0; u < RSX_BE_MAX_VERTEX_TEXTURES; u++) {
        if (!((vtex_mask >> u) & 1u)) continue;
        rsx_dsp_vertex_texture vt;
        rsx_dsp_get_vertex_texture(&g.rsx, u, &vt);
        eng_decode_sampler(vt.filter, vt.wrap, vt.control0, &samplers[u]);
        samplers[u].border = eng_border_class(vt.format, vt.border_color);
        /* A vertex unit has no crossbar, so its remap is the identity. */
        textures[u] = eng_texture_slot(vt.location, vt.offset, vt.format,
                                       vt.width, vt.height, vt.mipmaps,
                                       vt.pitch, 0, 0xAAE4u, 1u);
        if (textures[u]) bound |= 1u << u;
    }
    return bound;
}

/* ---- per-pass capture (diagnostic) --------------------------------------- */

/* RSX_ENGINE_PASS_DUMP=<existing dir>: capture the draws pass by pass, from
 * the first draw RSX_ENGINE_PASS_DUMP_AFTER seconds after the engine's first
 * one or, without that, from the frame after the first presented frame of at
 * least RSX_ENGINE_PASS_DUMP_MINDRAWS guest draws (default 1).
 *
 * A pass is a run of draws and clears into one target set and zeta. When the
 * set changes, each colour target of the pass that ended is read back to
 * <dir>/passNNN_tK.ppm, its zeta to <dir>/passNNN_z.pgm (stretched from its
 * smallest to its largest value), and <dir>/passes.txt gets one line: the
 * targets, the zeta and its depth range, the draw and clear counts, each
 * clear's scissor, and the first draw's state and textures. Each texture
 * names the colour surface (S) and the depth target (Z) at its address with
 * the serial of their last write -- the newer one is what was sampled -- or G
 * for guest memory. Each presented surface goes to <dir>/presentNNN.ppm,
 * named after the pass count, and the capture runs on across presents until
 * RSX_ENGINE_PASS_DUMP_MAX passes (default 64). RSX_ENGINE_PASS_DUMP_DRAWS=1
 * also writes one line per draw to <dir>/draws.txt: its pipeline, colour
 * mask, blend, depth state and the textures it samples.
 *
 * The question it answers is which pass of a multi-pass frame first comes out
 * wrong. */
static struct {
    int state;              /* 0 unread, 1 waiting, 2 capturing, 3 done/off */
    const char* dir;
    u32 min_draws;
    u32 after_s;
    u32 max_passes;
    time_t start;
    FILE* index;
    FILE* draws_log;        /* RSX_ENGINE_PASS_DUMP_DRAWS: one line a draw */
    u32 pass;
    int open;
    u32 n_targets, targets[RSX_BE_MAX_COLOR_TARGETS], zslot;
    u32 draws, clears;
    char first[2048];
} s_pd;

static int pd_open_index(void)
{
    char path[1024];
    snprintf(path, sizeof path, "%s/passes.txt", s_pd.dir);
    s_pd.index = fopen(path, "w");
    if (!s_pd.index) { s_pd.state = 3; return 0; }
    if (getenv("RSX_ENGINE_PASS_DUMP_DRAWS")) {
        snprintf(path, sizeof path, "%s/draws.txt", s_pd.dir);
        s_pd.draws_log = fopen(path, "w");
    }
    s_pd.state = 2;
    s_pd.open = 0;
    return 1;
}

static int pd_capturing(void)
{
    if (s_pd.state == 0) {
        s_pd.dir = getenv("RSX_ENGINE_PASS_DUMP");
        const char* m = getenv("RSX_ENGINE_PASS_DUMP_MINDRAWS");
        s_pd.min_draws = m ? (u32)strtoul(m, NULL, 0) : 1u;
        const char* a = getenv("RSX_ENGINE_PASS_DUMP_AFTER");
        s_pd.after_s = a ? (u32)strtoul(a, NULL, 0) : 0u;
        const char* x = getenv("RSX_ENGINE_PASS_DUMP_MAX");
        s_pd.max_passes = x ? (u32)strtoul(x, NULL, 0) : 64u;
        s_pd.start = time(NULL);
        s_pd.state = (s_pd.dir && *s_pd.dir) ? 1 : 3;
    }
    if (s_pd.state == 1 && s_pd.after_s &&
        difftime(time(NULL), s_pd.start) >= (double)s_pd.after_s && pd_open_index())
        fprintf(s_pd.index, "from a draw of frame %u, %u s in\n", g.frames, s_pd.after_s);
    return s_pd.state == 2;
}

static float pd_half(u16 h)
{
    const u32 e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    float v;
    if (e == 0)       v = (float)m / 16777216.0f;              /* m * 2^-24 */
    else if (e == 31) v = m ? 0.0f : 65504.0f;
    else {
        v = (1.0f + (float)m / 1024.0f);
        for (u32 i = e; i > 15; i--) v *= 2.0f;
        for (u32 i = e; i < 15; i++) v *= 0.5f;
    }
    return (h & 0x8000u) ? -v : v;
}

static u8 pd_unit(float v)
{
    if (!(v > 0.0f)) return 0;
    if (v >= 1.0f) return 255;
    return (u8)(v * 255.0f + 0.5f);
}

/* One colour surface to a binary PPM, alpha dropped, floats clamped to [0,1]. */
static void pd_write_surface(u32 slot, const char* path)
{
    const eng_surface* s = &g.surfaces[slot];
    u32 bpp;
    switch (s->fmt) {
    case RSX_BE_FMT_R8G8B8A8:      bpp = 4;  break;
    case RSX_BE_FMT_R16G16B16A16F: bpp = 8;  break;
    case RSX_BE_FMT_R32G32B32A32F: bpp = 16; break;
    case RSX_BE_FMT_R32F:          bpp = 4;  break;
    default: return;
    }
    if (!s->handle || !s->w || !s->h || !g.be->readback) return;
    u8* raw = (u8*)malloc((size_t)s->w * s->h * bpp);
    u8* rgb = (u8*)malloc((size_t)s->w * s->h * 3u);
    FILE* f = (raw && rgb) ? fopen(path, "wb") : NULL;
    if (f) {
        memset(raw, 0, (size_t)s->w * s->h * bpp);
        g.be->submit_and_wait(g.be->user, RSX_BE_FLUSH_GUEST_REFERENCE);
        g.be->readback(g.be->user, s->handle, 0, 0, s->w, s->h, raw, s->w * bpp);
        for (size_t i = 0; i < (size_t)s->w * s->h; i++) {
            const u8* p = raw + i * bpp;
            u8* o = rgb + i * 3u;
            if (s->fmt == RSX_BE_FMT_R8G8B8A8) {
                o[0] = p[0]; o[1] = p[1]; o[2] = p[2];
            } else if (s->fmt == RSX_BE_FMT_R16G16B16A16F) {
                for (u32 c = 0; c < 3; c++) {
                    u16 h; memcpy(&h, p + c * 2u, 2);
                    o[c] = pd_unit(pd_half(h));
                }
            } else if (s->fmt == RSX_BE_FMT_R32G32B32A32F) {
                for (u32 c = 0; c < 3; c++) {
                    float v; memcpy(&v, p + c * 4u, 4);
                    o[c] = pd_unit(v);
                }
            } else {
                float v; memcpy(&v, p, 4);
                o[0] = o[1] = o[2] = pd_unit(v);
            }
        }
        fprintf(f, "P6\n%u %u\n255\n", s->w, s->h);
        fwrite(rgb, 1, (size_t)s->w * s->h * 3u, f);
        fclose(f);
    }
    free(raw);
    free(rgb);
}

/* A depth target to a greyscale PPM, stretched from its smallest to its
 * largest value so a shallow range still shows; the range goes to the index. */
static void pd_write_depth(u32 zslot, const char* path, float* lo_out, float* hi_out)
{
    const eng_zdepth* z = &g.zdepths[zslot];
    *lo_out = *hi_out = -1.0f;
    if (!g.be->depth_readback || !z->handle) return;
    const u32 w = z->used_w && z->used_w < z->w ? z->used_w : z->w;
    const u32 h = z->used_h && z->used_h < z->h ? z->used_h : z->h;
    float* d = (float*)malloc((size_t)w * h * sizeof(float));
    u8* px = (u8*)malloc((size_t)w * h);
    FILE* f = (d && px) ? fopen(path, "wb") : NULL;
    if (f) {
        g.be->submit_and_wait(g.be->user, RSX_BE_FLUSH_GUEST_REFERENCE);
        if (g.be->depth_readback(g.be->user, z->handle, 0, 0, w, h, d, w * 4u) == 0) {
            float lo = 1.0f, hi = 0.0f;
            for (size_t i = 0; i < (size_t)w * h; i++) {
                if (d[i] < lo) lo = d[i];
                if (d[i] > hi) hi = d[i];
            }
            const float span = hi > lo ? hi - lo : 1.0f;
            for (size_t i = 0; i < (size_t)w * h; i++)
                px[i] = (u8)((d[i] - lo) / span * 255.0f);
            fprintf(f, "P5\n%u %u\n255\n", w, h);
            fwrite(px, 1, (size_t)w * h, f);
            *lo_out = lo; *hi_out = hi;
        }
        fclose(f);
    }
    free(d);
    free(px);
}

static void pd_close_pass(void)
{
    if (!s_pd.open) return;
    char path[1024];
    fprintf(s_pd.index, "pass %03u: draws %u clears %u |", s_pd.pass, s_pd.draws,
            s_pd.clears);
    for (u32 k = 0; k < s_pd.n_targets; k++) {
        const eng_surface* s = &g.surfaces[s_pd.targets[k]];
        fprintf(s_pd.index, " %c 0x%08X fmt %d %ux%u p%u", 'A' + (int)k, s->offset,
                (int)s->fmt, s->w, s->h, s->pitch);
        snprintf(path, sizeof path, "%s/pass%03u_t%u.ppm", s_pd.dir, s_pd.pass, k);
        pd_write_surface(s_pd.targets[k], path);
    }
    if (s_pd.zslot != ENG_INVALID) {
        float lo, hi;
        snprintf(path, sizeof path, "%s/pass%03u_z.pgm", s_pd.dir, s_pd.pass);
        pd_write_depth(s_pd.zslot, path, &lo, &hi);
        const eng_zdepth* z = &g.zdepths[s_pd.zslot];
        fprintf(s_pd.index, " | zeta 0x%08X p%u depth %.9g..%.9g (%ux%u, written %ux%u)",
                z->offset, z->pitch, lo, hi, z->w, z->h, z->used_w, z->used_h);
    }
    fprintf(s_pd.index, " |%s\n", s_pd.first);
    fflush(s_pd.index);
    s_pd.pass++;
    s_pd.open = 0;
    if (s_pd.pass >= s_pd.max_passes) {
        fprintf(s_pd.index, "stopped after %u passes\n", s_pd.pass);
        fclose(s_pd.index);
        s_pd.index = NULL;
        if (s_pd.draws_log) { fclose(s_pd.draws_log); s_pd.draws_log = NULL; }
        s_pd.state = 3;
        fprintf(stderr, "[rsx engine] pass dump: %u passes written to %s\n",
                s_pd.pass, s_pd.dir);
    }
}

/* PS3RECOMP_ENG_POLY_OFFSET=0: draw without the guest's polygon offset (the
 * behaviour before it was honoured). */
static int eng_poly_offset_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("PS3RECOMP_ENG_POLY_OFFSET");
        on = !(e && *e && atoi(e) == 0);
    }
    return on;
}

/* A draw (or, with rs NULL, a clear) into this target set: close the pass
 * when the set changed, and describe the first draw of a new one. */
static void pd_note(const u32* targets, u32 n_targets, u32 zslot,
                    const rsx_be_render_state* rs, u32 pipeline, u32 tex_mask)
{
    if (!pd_capturing()) return;
    int same = s_pd.open && s_pd.n_targets == n_targets && s_pd.zslot == zslot;
    for (u32 k = 0; same && k < n_targets; k++) same = s_pd.targets[k] == targets[k];
    if (!same) {
        pd_close_pass();
        s_pd.open = 1;
        s_pd.n_targets = n_targets;
        memcpy(s_pd.targets, targets, n_targets * sizeof(u32));
        s_pd.zslot = zslot;
        s_pd.draws = s_pd.clears = 0;
        s_pd.first[0] = 0;
    }
    if (!rs) {
        s_pd.clears++;
        const u32 h = rsx_dsp_reg(&g.rsx, M_SCISSOR_HORIZONTAL);
        const u32 v = rsx_dsp_reg(&g.rsx, M_SCISSOR_VERTICAL);
        const size_t n = strlen(s_pd.first);
        snprintf(s_pd.first + n, sizeof s_pd.first - n,
                 " [clear after %u draws, scissor %u,%u %ux%u]",
                 s_pd.draws, h & 0xFFFFu, v & 0xFFFFu, h >> 16, v >> 16);
        return;
    }
    if (s_pd.draws_log) {
        fprintf(s_pd.draws_log, "pass %03u draw %u: pipe %u cmask %08X blend %u %X/%X"
                " dt %u dw %u at %u |", s_pd.pass, s_pd.draws, pipeline, rs->color_mask,
                rs->blend_enable, rs->sf_rgb, rs->df_rgb, rs->depth_test, rs->depth_write,
                rs->alpha_test_enable);
        if (rsx_dsp_reg(&g.rsx, M_POLY_OFFSET_FILL) & 1u) {
            const u32 f = rsx_dsp_reg(&g.rsx, M_POLY_OFFSET_FACTOR);
            const u32 b = rsx_dsp_reg(&g.rsx, M_POLY_OFFSET_BIAS);
            float ff, fb;
            memcpy(&ff, &f, sizeof ff);
            memcpy(&fb, &b, sizeof fb);
            fprintf(s_pd.draws_log, " po %g/%g", ff, fb);
        }
        for (u32 u = 0; u < RSX_BE_MAX_TEXTURES; u++) {
            if (!(tex_mask & (1u << u))) continue;
            rsx_dsp_texture t;
            eng_get_texture(u, &t);
            fprintf(s_pd.draws_log, " t%u %u:0x%08X f%02X %ux%u", u, t.location, t.offset,
                    t.format & 0xFFu, t.width, t.height);
        }
        fprintf(s_pd.draws_log, "\n");
    }
    if (s_pd.draws++) return;

    rsx_dsp_surface sf;
    rsx_dsp_viewport vp;
    rsx_dsp_get_surface(&g.rsx, &sf);
    rsx_dsp_get_viewport(&g.rsx, &vp);
    size_t at = strlen(s_pd.first);
    at += (size_t)snprintf(s_pd.first + at, sizeof s_pd.first - at,
        " rt_sel %u cfmt %u zfmt %u clip %ux%u | pipe %u dt %u dw %u df %u cmask %08X"
        " blend %u %X/%X stencil %u vpz %g+%g |",
        sf.color_target, sf.color_format, sf.depth_format, sf.clip_w, sf.clip_h,
        pipeline, rs->depth_test, rs->depth_write, rs->depth_func, rs->color_mask,
        rs->blend_enable, rs->sf_rgb, rs->df_rgb, rs->stencil_enable,
        vp.scale[2], vp.translate[2]);
    for (u32 u = 0; u < RSX_BE_MAX_TEXTURES && at < sizeof s_pd.first; u++) {
        if (!(tex_mask & (1u << u))) continue;
        rsx_dsp_texture t;
        eng_get_texture(u, &t);
        /* S<n> a colour surface, Z<n> a depth target, each with the serial
         * of its last write: the newer one is what the binding sampled. */
        char src[48] = "G";
        size_t sl = 0;
        for (u32 i = 0; i < g.n_surfaces; i++)
            if (g.surfaces[i].handle && g.surfaces[i].location == t.location &&
                g.surfaces[i].offset == t.offset) {
                sl = (size_t)snprintf(src, sizeof src, "S%u@%llu", i,
                                      (unsigned long long)g.surfaces[i].color_serial);
                break;
            }
        for (u32 i = 0; i < g.n_zdepths; i++)
            if (g.zdepths[i].location == t.location && g.zdepths[i].offset == t.offset) {
                snprintf(src + sl, sizeof src - sl, "%sZ%u@%llu", sl ? "," : "", i,
                         (unsigned long long)g.zdepths[i].depth_serial);
                break;
            }
        at += (size_t)snprintf(s_pd.first + at, sizeof s_pd.first - at,
            " t%u %u:0x%08X f%02X %ux%u p%u%s r%04X zf%u %s", u, t.location, t.offset,
            t.format & 0xFFu, t.width, t.height, t.pitch, t.cubemap ? " cube" : "",
            t.remap & 0xFFFFu, t.wrap >> 28, src);
    }
}

/* Called on every present: arm on the first frame heavy enough when no delay
 * was asked for, and while capturing, close the pass in progress and write
 * the presented surface. */
static void pd_present(u32 presented)
{
    if (s_pd.state == 0) pd_capturing();
    if (s_pd.state == 1 && !s_pd.after_s && g.guest_draws >= s_pd.min_draws) {
        if (pd_open_index())
            fprintf(s_pd.index, "frame %u (after a frame of %u guest draws)\n",
                    g.frames + 1, g.guest_draws);
        return;
    }
    if (s_pd.state == 2) {
        char path[1024];
        pd_close_pass();
        if (s_pd.state != 2) return;               /* that pass was the last */
        snprintf(path, sizeof path, "%s/present%03u.ppm", s_pd.dir, s_pd.pass);
        pd_write_surface(presented, path);
        fprintf(s_pd.index, "present%03u: surface %u 0x%08X, %u guest draws\n",
                s_pd.pass, presented, g.surfaces[presented].offset, g.guest_draws);
        fflush(s_pd.index);
    }
}

/* The guest scissor intersected with a w x h target, as out[x, y, w, h] in
 * the target's sample grid. The nv40 reset is a full 4096x4096 window and a
 * never-written register reads 0 here, which is no scissor: only a real game
 * scissor narrows anything (the scissor intersection in rsx_live_draw.c's
 * sink_end_impl). A register the game WROTE with a zero width or height is a
 * different thing, an empty scissor, and comes back as a zero-sized rectangle:
 * the draw is dropped (sink_end) and a clear does nothing. A game's empty
 * gauge fill (a long quad cut down to the gauge's value) is exactly that, and
 * drawn unclipped it ran to the edge of the screen. The D3D12 path takes the
 * scissor as written when either register was; here only a register written
 * with a zero dimension makes it empty, so a title that writes one register
 * and never the other keeps drawing as before. */
static void eng_scissor_rect(const rsx_dsp_surface* sf, u32 w, u32 h, u32 out[4])
{
    u32 sx = 0, sy = 0, sw = w, sh = h;
    const u32 hr = rsx_dsp_reg(&g.rsx, M_SCISSOR_HORIZONTAL);
    const u32 vr = rsx_dsp_reg(&g.rsx, M_SCISSOR_VERTICAL);
    /* The scissor is in pixels: scale it to the sample grid. */
    const u32 gx = (hr & 0xFFFFu) * sf->aa_sx, gw = (hr >> 16) * sf->aa_sx;
    const u32 gy = (vr & 0xFFFFu) * sf->aa_sy, gh = (vr >> 16) * sf->aa_sy;
    const int written_empty =
        (gw == 0 && g.rsx.seen[M_SCISSOR_HORIZONTAL >> 2]) ||
        (gh == 0 && g.rsx.seen[M_SCISSOR_VERTICAL >> 2]);
    if (written_empty) {
        sw = sh = 0;
    } else if (gw > 0 && gh > 0) {
        u32 right = sx + sw, bottom = sy + sh;
        if (gx > sx) sx = gx;
        if (gy > sy) sy = gy;
        if (gx + gw < right)  right = gx + gw;
        if (gy + gh < bottom) bottom = gy + gh;
        sw = right > sx ? right - sx : 0;
        sh = bottom > sy ? bottom - sy : 0;
    }
    out[0] = sx; out[1] = sy; out[2] = sw; out[3] = sh;
}

/* What a CLEAR_SURFACE may write in a w x h target: the surface clip from
 * the origin, then the scissor, as for a draw. Returns 0 when nothing is
 * left, 1 for the whole target, 2 for part of it (out[] the rectangle).
 *
 * Resistance: Fall of Man's co-op split screen renders both views into one
 * 2x1 antialiased 1280x720 scene target: the scissor on the left half (0,0
 * 640x720), a colour and depth clear and player 1's view, then the scissor
 * on the right half (640,0 640x720), a clear and player 2's view. Cleared
 * whole, the second clear wiped player 1's view, and only the HUD, drawn
 * later into the display buffer, was left on that side. */
static int eng_clear_rect(const rsx_dsp_surface* sf, u32 w, u32 h, u32 out[4])
{
    const u32 cw = sf->clip_w && sf->clip_w < w ? sf->clip_w : w;
    const u32 ch = sf->clip_h && sf->clip_h < h ? sf->clip_h : h;
    eng_scissor_rect(sf, cw, ch, out);
    if (!out[2] || !out[3]) return 0;
    /* Only a scissor narrower than the clip makes a clear partial. A clip
     * smaller than the target alone (a 1280x720 composite pass clearing the
     * 2560x720 zeta of a 2x1 antialiased scene, every frame) stays a whole
     * clear as before: as a partial one it cost every frame a pass of its
     * own, and Resistance's campaign fell from ~30 fps to ~1. */
    const int whole = out[0] == 0 && out[1] == 0 && out[2] >= cw && out[3] >= ch;
    if (whole) { out[0] = out[1] = 0; out[2] = w; out[3] = h; return 1; }
    /* PS3RECOMP_ENG_RECT_CLEAR=0: every clear whole, as before. */
    static int on = -1;
    if (on < 0) { const char* e = getenv("PS3RECOMP_ENG_RECT_CLEAR"); on = !(e && *e && atoi(e) == 0); }
    if (!on) { out[0] = out[1] = 0; out[2] = w; out[3] = h; return 1; }
    return 2;
}

static void eng_log_rect_clear(const char* what, const u32 rc[4], u32 w, u32 h)
{
    static u32 logs = 0;
    if (PS3_LOG_FIRST(logs, 8))
        fprintf(stderr, "[rsx engine] %s clear limited to %u,%u %ux%u of a %ux%u target\n",
                what, rc[0], rc[1], rc[2], rc[3], w, h);
}

/* The vp_pointsize row for the draw being recorded; see rsx_vp_decompiler.h. */
static void eng_point_row(float row[RSX_VP_POINT_SIZE_ROW_FLOATS])
{
    const u32 bits = rsx_dsp_reg(&g.rsx, M_POINT_SIZE);
    float size;
    memcpy(&size, &bits, sizeof size);
    row[0] = size;
    row[1] = (rsx_dsp_reg(&g.rsx, M_VERTEX_OUTPUT_MASK) & RSX_VP_OUTPUT_MASK_POINT_SIZE) ? 1.0f : 0.0f;
    row[2] = RSX_VP_POINT_SIZE_MAX;
    row[3] = 0.0f;
}

static inline u64 eng_mix64(u64 x)
{
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}

static void eng_hash_u64(u64* h0, u64* h1, u64 v)
{
    *h0 = eng_mix64(*h0 ^ v);
    *h1 = eng_mix64(*h1 + v * 0x9e3779b97f4a7c15ull);
}

static void eng_hash_bytes(u64* h0, u64* h1, const u8* p, u32 len)
{
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
    u32 c0 = (u32)(*h0) ^ len, c1 = (u32)(*h0 >> 32);
    u32 c2 = (u32)(*h1) ^ (len * 2654435761u), c3 = (u32)(*h1 >> 32);
    u32 i = 0;
    while (i + 32u <= len) {
        u64 w0, w1, w2, w3;
        memcpy(&w0, p + i, 8u);
        memcpy(&w1, p + i + 8u, 8u);
        memcpy(&w2, p + i + 16u, 8u);
        memcpy(&w3, p + i + 24u, 8u);
        c0 = __crc32cd(c0, w0);
        c1 = __crc32cd(c1, w1);
        c2 = __crc32cd(c2, w2);
        c3 = __crc32cd(c3, w3);
        i += 32u;
    }
    while (i + 8u <= len) {
        u64 w;
        memcpy(&w, p + i, 8u);
        c0 = __crc32cd(c0, w);
        c1 = __crc32cd(c1, w ^ 0x9e3779b97f4a7c15ull);
        c2 = __crc32cd(c2, w ^ 0xbf58476d1ce4e5b9ull);
        c3 = __crc32cd(c3, w ^ 0x94d049bb133111ebull);
        i += 8u;
    }
    if (i < len) {
        u64 tail = 0;
        memcpy(&tail, p + i, len - i);
        c0 = __crc32cd(c0, tail);
        c1 = __crc32cd(c1, tail ^ 0x9e3779b97f4a7c15ull);
        c2 = __crc32cd(c2, tail ^ 0xbf58476d1ce4e5b9ull);
        c3 = __crc32cd(c3, tail ^ 0x94d049bb133111ebull);
    }
    *h0 = eng_mix64(((u64)c0) | ((u64)c1 << 32));
    *h1 = eng_mix64(((u64)c2) | ((u64)c3 << 32));
#else
    u64 a = *h0 ^ ((u64)len << 32);
    u64 b = *h1 + len;
    u32 i = 0;
    while (i + 8u <= len) {
        u64 w;
        memcpy(&w, p + i, 8u);
        a = (a ^ w) * 0x9e3779b97f4a7c15ull;
        b = ((b << 13) | (b >> 51)) ^ w;
        i += 8u;
    }
    if (i < len) {
        u64 tail = 0;
        memcpy(&tail, p + i, len - i);
        a = (a ^ tail) * 0x9e3779b97f4a7c15ull;
        b = ((b << 13) | (b >> 51)) ^ tail;
    }
    *h0 = eng_mix64(a);
    *h1 = eng_mix64(b);
#endif
}

typedef struct {
    u32       loc;
    u32       start;
    u32       end;
    const u8* ptr;
} eng_geom_span;

static void eng_hash_bytes_sparse(u64* h0, u64* h1, const u8* p, u32 len)
{
    if (len <= 64u) {
        eng_hash_bytes(h0, h1, p, len);
        return;
    }
    u64 w0, w1, w2, w3, w4, w5;
    const u8* mid = p + (len >> 1) - 8u;
    const u8* tail = p + len - 16u;
    memcpy(&w0, p, 8u);
    memcpy(&w1, p + 8u, 8u);
    memcpy(&w2, mid, 8u);
    memcpy(&w3, mid + 8u, 8u);
    memcpy(&w4, tail, 8u);
    memcpy(&w5, tail + 8u, 8u);
    u64 a = *h0 ^ ((u64)len << 32) ^ w0 ^ (w2 * 0x9e3779b97f4a7c15ull) ^ w4;
    u64 b = *h1 + w1 + (w3 ^ 0xbf58476d1ce4e5b9ull) + w5;
    *h0 = eng_mix64(a);
    *h1 = eng_mix64(b);
}

typedef struct {
    u64 hdr_h0, hdr_h1;
    const u8* ptr[4];
    u32 len[4];
    u8  n;
} eng_spot_cache;

static int eng_geom_cache_key_with_spot(u32 prim, int rebuild,
                                        const rsx_vertex_layout_plan* layout,
                                        u64* out_lo, u64* out_hi,
                                        int sparse_only, u32* io_vmin, u32* io_vmax,
                                        eng_spot_cache* out_sc)
{
    u64 mh0 = 0x243f6a8885a308d3ull;
    u64 mh1 = 0x13198a2e03707344ull;
    eng_hash_u64(&mh0, &mh1, ((u64)prim << 32) | (u32)(rebuild ? 1 : 0));
    eng_hash_u64(&mh0, &mh1, ((u64)layout->count << 32) | layout->stride);
    eng_hash_bytes(&mh0, &mh1, layout->attrs, layout->count);

    const u32 base_offset = rsx_dsp_vertex_data_base_offset(&g.rsx);
    const u32 base_index  = rsx_dsp_vertex_data_base_index(&g.rsx);
    const u32 div_mask    = rsx_dsp_reg(&g.rsx, 0x1FC0);
    eng_hash_u64(&mh0, &mh1, ((u64)base_offset << 32) | base_index);
    eng_hash_u64(&mh0, &mh1, div_mask);

    u32 vmin = 0xFFFFFFFFu, vmax = 0u;
    eng_hash_u64(&mh0, &mh1, ((u64)dc.n_arr << 32) | dc.n_idx);
    for (u32 b = 0; b < dc.n_arr; b++) {
        eng_hash_u64(&mh0, &mh1, ((u64)dc.arr[b].first << 32) | dc.arr[b].count);
        if (dc.arr[b].count) {
            const u32 lo = (dc.arr[b].first) & 0x000FFFFFu;
            const u32 hi = (dc.arr[b].first + dc.arr[b].count - 1u) & 0x000FFFFFu;
            if (lo < vmin) vmin = lo;
            if (hi > vmax) vmax = hi;
            if (dc.arr[b].first < dc.arr[b].first + dc.arr[b].count - 1u && hi < lo) return 0;
        }
    }
    if (dc.n_arr && !dc.n_idx) {
        if (vmin > vmax || (vmax - vmin) > 131072u) return 0;
    }

    rsx_dsp_index_array ia;
    u32 ia_loc = 0, restart_val = 0, esz = 2u;
    int restart_en = 0;
    if (dc.n_idx) {
        rsx_dsp_get_index_array(&g.rsx, &ia);
        esz = ia.is_u32 ? 4u : 2u;
        restart_en = rsx_dsp_restart_index_enabled(&g.rsx, ia.is_u32);
        restart_val = rsx_dsp_restart_index(&g.rsx);
        ia_loc = ia.location ? RSX_LOCATION_MAIN : RSX_LOCATION_LOCAL;
        eng_hash_u64(&mh0, &mh1, ((u64)(ia.is_u32 ? 1u : 0u) << 33) |
                                  ((u64)(restart_en ? 1u : 0u) << 32) | restart_val);
        eng_hash_u64(&mh0, &mh1, ((u64)ia_loc << 32) | ia.offset);
        for (u32 b = 0; b < dc.n_idx; b++) {
            const u32 first = dc.idx[b].first, count = dc.idx[b].count;
            eng_hash_u64(&mh0, &mh1, ((u64)first << 32) | count);
            if (!count) continue;
            const u64 start = (u64)ia.offset + (u64)first * esz;
            const u64 bytes = (u64)count * esz;
            if (start > 0xFFFFFFFFull || bytes > (4ull << 20) || start + bytes > 0x100000000ull)
                return 0;
        }
    }

    rsx_dsp_vertex_attr descs[RSX_DSP_NUM_VERTEX_ATTR];
    u32 elem_sizes[RSX_DSP_NUM_VERTEX_ATTR];
    u32 fstrides[RSX_DSP_NUM_VERTEX_ATTR];
    for (u32 slot = 0; slot < layout->count; slot++) {
        const u32 attr = layout->attrs[slot];
        rsx_dsp_get_vertex_attr(&g.rsx, attr, &descs[slot]);
        eng_hash_u64(&mh0, &mh1, ((u64)descs[slot].type << 48) | ((u64)descs[slot].size << 40) |
                                  ((u64)descs[slot].stride << 24) | ((u64)descs[slot].frequency << 8) |
                                  (descs[slot].location & 0xFFu));
        eng_hash_u64(&mh0, &mh1, descs[slot].offset);
        if (!descs[slot].type || !descs[slot].size) {
            float defv[4];
            rsx_vertex_fetch_default(&g.rsx, attr, defv);
            eng_hash_bytes(&mh0, &mh1, (const u8*)defv, 16u);
            elem_sizes[slot] = 0u;
            fstrides[slot] = 0u;
            continue;
        }
        const u32 elem_size = rsx_vertex_attrib_size(descs[slot].type, descs[slot].size);
        if (!elem_size) return 0;
        elem_sizes[slot] = elem_size;
        fstrides[slot] = descs[slot].stride ? descs[slot].stride : elem_size;
    }

    u64 h0 = mh0, h1 = mh1;
    if (out_sc) {
        out_sc->hdr_h0 = mh0;
        out_sc->hdr_h1 = mh1;
        out_sc->n = 0u;
    }
    const int use_io_bounds = (sparse_only && io_vmin && io_vmax && *io_vmin <= *io_vmax);
    if (dc.n_idx) {
        for (u32 b = 0; b < dc.n_idx; b++) {
            const u32 first = dc.idx[b].first, count = dc.idx[b].count;
            if (!count) continue;
            const u32 start = (u32)((u64)ia.offset + (u64)first * esz);
            const u32 bytes = count * esz;
            const u8* run = eng_fetch_ptr(NULL, ia_loc, start, bytes);
            if (!run) return 0;
            if (sparse_only) {
                eng_hash_bytes_sparse(&h0, &h1, run, bytes);
                if (out_sc) {
                    if (out_sc->n < 4u) {
                        out_sc->ptr[out_sc->n] = run;
                        out_sc->len[out_sc->n] = bytes;
                        out_sc->n++;
                    } else {
                        out_sc->n = 255u;
                    }
                }
            } else {
                eng_hash_bytes(&h0, &h1, run, bytes);
            }
            if (use_io_bounds) continue;
            if (ia.is_u32) {
                for (u32 i = 0; i < count; i++) {
                    const u8* p = run + (size_t)i * 4u;
                    const u32 raw = ((u32)p[0] << 24) | ((u32)p[1] << 16) | ((u32)p[2] << 8) | p[3];
                    if (restart_en && raw == restart_val) continue;
                    const u32 el = (raw + base_index) & 0x000FFFFFu;
                    if (el < vmin) vmin = el;
                    if (el > vmax) vmax = el;
                }
            } else {
                if (base_index <= 0xF0000u) {
                    u32 lmin = 0, lmax = 0;
                    eng_neon_u16_minmax(run, count, &lmin, &lmax);
                    if (!restart_en || restart_val < lmin || restart_val > lmax) {
                        const u32 lo = lmin + base_index;
                        const u32 hi = lmax + base_index;
                        if (lo < vmin) vmin = lo;
                        if (hi > vmax) vmax = hi;
                    } else {
                        for (u32 i = 0; i < count; i++) {
                            const u32 raw = (u32)((run[2u * i] << 8) | run[2u * i + 1u]);
                            if (raw == restart_val) continue;
                            const u32 el = (raw + base_index) & 0x000FFFFFu;
                            if (el < vmin) vmin = el;
                            if (el > vmax) vmax = el;
                        }
                    }
                } else
                {
                    for (u32 i = 0; i < count; i++) {
                        const u32 raw = (u32)((run[2u * i] << 8) | run[2u * i + 1u]);
                        if (restart_en && raw == restart_val) continue;
                        const u32 el = (raw + base_index) & 0x000FFFFFu;
                        if (el < vmin) vmin = el;
                        if (el > vmax) vmax = el;
                    }
                }
            }
        }
    }

    if (use_io_bounds) {
        vmin = *io_vmin;
        vmax = *io_vmax;
    } else if (io_vmin && io_vmax) {
        *io_vmin = vmin;
        *io_vmax = vmax;
    }
    if (vmin > vmax || (vmax - vmin) > 131072u) return 0;

    eng_geom_span spans[RSX_DSP_NUM_VERTEX_ATTR];
    u32 n_spans = 0;
    for (u32 slot = 0; slot < layout->count; slot++) {
        if (!elem_sizes[slot]) continue;
        const u32 attr = layout->attrs[slot];
        const u32 elem_size = elem_sizes[slot];
        const u32 fstride = fstrides[slot];
        const u32 modulo = (div_mask >> attr) & 1u;
        const int plain = rsx_vertex_freq_plain(descs[slot].frequency, modulo);
        u32 afirst = vmin, alast = vmax;
        if (!plain) {
            if (!descs[slot].frequency) { afirst = 0; alast = 0; }
            else if (!modulo) { afirst = vmin / descs[slot].frequency; alast = vmax / descs[slot].frequency; }
            else { afirst = 0; alast = descs[slot].frequency - 1u; if (alast > 4096u) return 0; }
        }
        const u64 prefix = rsx_dsp_resolve_vertex_offset(base_offset, descs[slot].offset);
        const u64 start = prefix + (u64)afirst * fstride;
        const u64 end = prefix + (u64)alast * fstride + elem_size;
        if (start > 0xFFFFFFFFull || end > 0x100000000ull || end <= start ||
            (end - start) > (8ull << 20))
            return 0;
        const u8* ptr = eng_fetch_ptr(NULL, descs[slot].location, (u32)start, (u32)(end - start));
        if (!ptr) return 0;
        spans[n_spans].loc = descs[slot].location;
        spans[n_spans].start = (u32)start;
        spans[n_spans].end = (u32)end;
        spans[n_spans].ptr = ptr;
        n_spans++;
    }

    for (u32 i = 1; i < n_spans; i++) {
        eng_geom_span key = spans[i];
        u32 j = i;
        while (j > 0 && (spans[j - 1].loc > key.loc ||
               (spans[j - 1].loc == key.loc && spans[j - 1].start > key.start))) {
            spans[j] = spans[j - 1];
            j--;
        }
        spans[j] = key;
    }

    for (u32 i = 0; i < n_spans; ) {
        const u32 loc = spans[i].loc;
        const u32 s = spans[i].start;
        u32 e = spans[i].end;
        const u32 orig_e = e;
        const u8* base_ptr = spans[i].ptr;
        i++;
        while (i < n_spans && spans[i].loc == loc && spans[i].start <= e) {
            if (spans[i].end > e) e = spans[i].end;
            i++;
        }
        if (e != orig_e) {
            base_ptr = eng_fetch_ptr(NULL, loc, s, e - s);
            if (!base_ptr) return 0;
        }
        const u32 slen = e - s;
        if (sparse_only) {
            eng_hash_bytes_sparse(&h0, &h1, base_ptr, slen);
            if (out_sc) {
                if (out_sc->n < 4u) {
                    out_sc->ptr[out_sc->n] = base_ptr;
                    out_sc->len[out_sc->n] = slen;
                    out_sc->n++;
                } else {
                    out_sc->n = 255u;
                }
            }
        } else {
            eng_hash_bytes(&h0, &h1, base_ptr, slen);
        }
    }

    if (out_sc && out_sc->n == 255u) out_sc->n = 0u;
    if (!(h0 | h1)) h0 = 1ull;
    *out_lo = h0;
    *out_hi = h1;
    return 1;
}

static int eng_geom_cache_key_ex(u32 prim, int rebuild,
                                 const rsx_vertex_layout_plan* layout,
                                 u64* out_lo, u64* out_hi,
                                 int sparse_only, u32* io_vmin, u32* io_vmax)
{
    return eng_geom_cache_key_with_spot(prim, rebuild, layout, out_lo, out_hi,
                                        sparse_only, io_vmin, io_vmax, NULL);
}

static inline int eng_geom_cache_key(u32 prim, int rebuild,
                                     const rsx_vertex_layout_plan* layout,
                                     u64* out_lo, u64* out_hi)
{
    return eng_geom_cache_key_ex(prim, rebuild, layout, out_lo, out_hi, 0, NULL, NULL);
}

static void sink_end(void* user, const rsx_dispatch* r)
{
#ifdef RSX_DRAW_ENGINE_TEXTURE_DECODE_TEST
    /* Reproduce the measured fork's existing within-draw-only memo as a
     * second baseline, without changing normal builds. */
    if (s_texture_decode_bypass == 2) g.decoded_textures_valid = 0;
#endif
    (void)user; (void)r;
    if (!g.ready) return;
    if (!dc.n_packets || !dc.fetch_ok) { s_eng_prof.d_t++; return; }
    eng_arena_reset();
    /* Mixed geometry sources have no defined concatenation here. Reject the
     * whole group instead of drawing partial/misordered geometry. */
    if (dc.n_immediate && (dc.n_arr || dc.n_idx || dc.inl_bytes ||
                          r->inline_dropped != dc.inline_dropped_at_begin)) {
        s_eng_prof.d_t++;
        return;
    }

    const u32 prim = g.rsx.current_primitive;
    /* Everything that becomes triangles -- lists, strips, fans, quads, quad
     * strips and polygons -- is REBUILT into one triangle list through an
     * index buffer. A host strip topology cannot express a restart cut, which
     * is the whole reason the reference engine rebuilds them, and rebuilding
     * is also what lets repeated references share an uploaded vertex. Points
     * and lines pass through as the guest issued them, and anything left that
     * would need an expansion this engine does not have is dropped rather
     * than drawn as something else. */
    rsx_topology topology = RSX_TOPOLOGY_TRIANGLES;
    int scratch = 0;
    const int rebuild = eng_topology_rebuild(prim, 0, &scratch) != 0;
    if (!rebuild) {
        if (rsx_primitive_needs_expansion(prim)) { s_eng_prof.d_t++; return; }
        topology = rsx_primitive_topology(prim);
        if (topology == RSX_TOPOLOGY_UNSUPPORTED) { s_eng_prof.d_t++; return; }
    }

    rsx_dsp_surface sf;
    eng_get_surface_cached(&sf);
    rsx_be_render_state rs;
    eng_get_render_state_cached(&rs);

    const int depth_only = eng_is_depth_only(&sf, rs.color_mask);
    u32 targets[RSX_BE_MAX_COLOR_TARGETS] = {0};
    u32 n_targets = 0;
    u32 zslot = ENG_INVALID;
    u32 surf_w = 0, surf_h = 0;
    if (g.target_cache_valid && g.target_cache_depth_only == depth_only) {
        if (depth_only) {
            zslot = g.target_cache_zslot;
            if (zslot == ENG_INVALID) { s_eng_prof.d_z++; return; }
            g.zdepths[zslot].last_use = g.frames;
            eng_zdepth_extend(&g.zdepths[zslot], sf.clip_w, sf.clip_h);
            surf_w = g.target_cache_w;
            surf_h = g.target_cache_h;
        } else {
            n_targets = g.target_cache_n;
            if (!n_targets) { s_eng_prof.d_z++; return; }
            for (u32 i = 0; i < n_targets; i++) {
                targets[i] = g.target_cache_slots[i];
                g.surfaces[targets[i]].last_use = g.frames;
            }
            surf_w = g.target_cache_w;
            surf_h = g.target_cache_h;
            zslot = g.target_cache_zslot;
            if (zslot != ENG_INVALID) {
                g.zdepths[zslot].last_use = g.frames;
                eng_zdepth_extend(&g.zdepths[zslot], sf.clip_w, sf.clip_h);
            }
        }
    } else {
        if (depth_only) {
            zslot = eng_zdepth_get(sf.zeta_location, sf.zeta_offset, sf.clip_w, sf.clip_h);
            if (zslot == ENG_INVALID) { s_eng_prof.d_z++; return; }
            surf_w = g.zdepths[zslot].w;
            surf_h = g.zdepths[zslot].h;
        } else {
            n_targets = eng_current_target_set(targets);
            if (!n_targets) { s_eng_prof.d_z++; return; }
            surf_w = g.surfaces[targets[0]].w;
            surf_h = g.surfaces[targets[0]].h;
            zslot = eng_zdepth_get(sf.zeta_location, sf.zeta_offset, sf.clip_w, sf.clip_h);
        }
        g.target_cache_valid = 1;
        g.target_cache_depth_only = depth_only;
        g.target_cache_n = n_targets;
        for (u32 i = 0; i < n_targets; i++) g.target_cache_slots[i] = targets[i];
        g.target_cache_zslot = zslot;
        g.target_cache_w = surf_w;
        g.target_cache_h = surf_h;
    }

    /* An empty scissor (eng_scissor_rect: a written zero width or height, or
     * one wholly outside the target) draws nothing. The backend reads a zero
     * rectangle as "no scissor", so the draw is dropped here, before the
     * vertices are fetched or any texture is bound (a draw that samples its own
     * target would copy the whole target first). Not counted in guest_draws:
     * it drew nothing. */
    {
        u32 sc[4];
        eng_scissor_rect(&sf, surf_w, surf_h, sc);
        if (!sc[2] || !sc[3]) { s_eng_prof.d_sc++; return; }
    }

    static u32 s_eng_prof_seq = 0;
    const int prof_on = ((s_eng_prof_seq++ & 15u) == 0u);
    const u64 tp0 = prof_on ? eng_prof_ns() : 0ull;
    rsx_vertex_layout_plan layout;
    eng_vertex_layout(&layout);

    u64 geom_key_lo = 0, geom_key_hi = 0;
    const int base_cache_eligible =
        g.be->draw_cached && !dc.n_immediate && !dc.inl_bytes &&
        r->inline_dropped == dc.inline_dropped_at_begin &&
        layout.count > 0 && layout.stride > 0 && (dc.n_arr || dc.n_idx);
    int cache_eligible = 0;
    int cache_hit = 0;
    if (base_cache_eligible) {
        struct dyn_vbo_entry {
            u64 sig;
            u64 last_tag;
            u64 last_sp_tag;
            u64 cached_lo;
            u64 cached_hi;
            u64 spot_lo;
            u64 spot_hi;
            u64 reg_sig;
            eng_spot_cache sc;
            u32 cached_vmin;
            u32 cached_vmax;
            u16 bypass_left;
            u16 static_hits;
            u16 reverify_cnt;
            u8  same_streak;
            u8  diff_streak;
            u8  has_full_tag;
        };
        static struct dyn_vbo_entry s_dyn_vbo[4096][4];
        static u8 s_dyn_vbo_rr[4096];
        const u32 attr0_off = rsx_dsp_reg(&g.rsx, 0x1680u + layout.attrs[0] * 4u);
        const u32 base_off  = rsx_dsp_vertex_data_base_offset(&g.rsx);
        const u32 base_idx  = rsx_dsp_vertex_data_base_index(&g.rsx);
        const u32 div_m     = rsx_dsp_reg(&g.rsx, 0x1FC0u);
        u64 dyn_sig = ((u64)prim << 48) ^ ((u64)(rebuild ? 1u : 0u) << 47)
                    ^ ((u64)layout.count << 40) ^ ((u64)layout.stride << 32)
                    ^ ((u64)dc.n_arr << 24) ^ ((u64)dc.n_idx << 16)
                    ^ (u64)attr0_off ^ ((u64)base_off * 0x9e3779b97f4a7c15ull);
        if (dc.n_arr) dyn_sig ^= ((u64)dc.arr[0].first << 32) | dc.arr[0].count;
        else          dyn_sig ^= ((u64)dc.idx[0].first << 32) | dc.idx[0].count;
        if (!dyn_sig) dyn_sig = 1ull;
        const u32 bucket = (u32)(dyn_sig ^ (dyn_sig >> 32)) & 4095u;
        struct dyn_vbo_entry* dv = NULL;
        for (u32 w = 0; w < 4u; w++) {
            if (s_dyn_vbo[bucket][w].sig == dyn_sig) { dv = &s_dyn_vbo[bucket][w]; break; }
        }
        u64 cur_reg_sig = 0ull;
        if (dv && dc.n_arr <= 1u && dc.n_idx <= 1u) {
            cur_reg_sig = ((u64)base_off << 32) ^ (u64)base_idx
                        ^ ((u64)div_m * 0xbf58476d1ce4e5b9ull)
                        ^ (dc.n_idx ? (((u64)rsx_dsp_reg(&g.rsx, 0x181Cu) << 32) |
                                        (u64)rsx_dsp_reg(&g.rsx, 0x1820u)) : 0ull);
            for (u32 s = 0; s < layout.count; s++) {
                const u32 a = layout.attrs[s];
                cur_reg_sig = eng_mix64(cur_reg_sig ^
                    (((u64)rsx_dsp_reg(&g.rsx, 0x1680u + a * 4u) << 32) |
                      (u64)rsx_dsp_reg(&g.rsx, 0x1740u + a * 4u)));
            }
        }
        if (dv && dv->bypass_left > 0u) {
            dv->bypass_left--;
        } else {
            if (dv && dv->static_hits >= 4u && ((++dv->reverify_cnt) & 1023u) != 0u) {
                u64 s_lo = 0, s_hi = 0;
                int spot_ok = 0;
                if (dv->sc.n > 0u && dv->sc.n <= 4u && cur_reg_sig && cur_reg_sig == dv->reg_sig) {
                    s_lo = dv->sc.hdr_h0;
                    s_hi = dv->sc.hdr_h1;
                    for (u8 k = 0; k < dv->sc.n; k++) {
                        eng_hash_bytes_sparse(&s_lo, &s_hi, dv->sc.ptr[k], dv->sc.len[k]);
                    }
                    if (!(s_lo | s_hi)) s_lo = 1ull;
                    spot_ok = 1;
                } else {
                    spot_ok = eng_geom_cache_key_ex(prim, rebuild, &layout, &s_lo, &s_hi,
                                                    1, &dv->cached_vmin, &dv->cached_vmax);
                }
                if (spot_ok && s_lo == dv->spot_lo && s_hi == dv->spot_hi) {
                    geom_key_lo = dv->cached_lo;
                    geom_key_hi = dv->cached_hi;
                    cache_eligible = 1;
                    cache_hit = g.be->draw_cached(g.be->user, geom_key_lo, geom_key_hi,
                                                  topology, layout.stride, NULL, 0, NULL, 0);
                    if (!cache_hit) {
                        dv->static_hits = 0u;
                        dv->sc.n = 0u;
                        cache_eligible = 0;
                    }
                }
            }
            if (!cache_hit) {
                int skip_full_hash = 0;
                if (!dv || (dv->static_hits == 0u && dv->same_streak <= 1u)) {
                    u64 sp_lo = 0, sp_hi = 0;
                    u32 sp_vmin = 0xFFFFFFFFu, sp_vmax = 0u;
                    const int sp_ok = eng_geom_cache_key_ex(prim, rebuild, &layout,
                                                            &sp_lo, &sp_hi, 1,
                                                            &sp_vmin, &sp_vmax);
                    if (sp_ok) {
                        u64 sp_tag = sp_lo ^ (sp_lo >> 17) ^ sp_hi;
                        if (!sp_tag) sp_tag = 1ull;
                        if (!dv) {
                            const u8 rr = s_dyn_vbo_rr[bucket] & 3u;
                            s_dyn_vbo_rr[bucket] = (u8)((rr + 1u) & 3u);
                            dv = &s_dyn_vbo[bucket][rr];
                            memset(dv, 0, sizeof(*dv));
                            dv->sig = dyn_sig;
                            dv->last_sp_tag = sp_tag;
                            dv->same_streak = 1u;
                            cache_eligible = 0;
                            skip_full_hash = 1;
                        } else if (dv->last_sp_tag != sp_tag) {
                            dv->last_sp_tag = sp_tag;
                            dv->has_full_tag = 0u;
                            dv->same_streak = 1u;
                            dv->static_hits = 0u;
                            dv->cached_lo = 0ull;
                            dv->cached_hi = 0ull;
                            if (dv->diff_streak < 255u) dv->diff_streak++;
                            if (dv->diff_streak >= 2u) dv->bypass_left = 240u;
                            cache_eligible = 0;
                            skip_full_hash = 1;
                        }
                    } else {
                        if (!dv) {
                            const u8 rr = s_dyn_vbo_rr[bucket] & 3u;
                            s_dyn_vbo_rr[bucket] = (u8)((rr + 1u) & 3u);
                            dv = &s_dyn_vbo[bucket][rr];
                            memset(dv, 0, sizeof(*dv));
                            dv->sig = dyn_sig;
                            dv->diff_streak = 1u;
                        } else {
                            dv->last_sp_tag = 0ull;
                            dv->has_full_tag = 0u;
                            dv->same_streak = 0u;
                            dv->static_hits = 0u;
                            dv->cached_lo = 0ull;
                            dv->cached_hi = 0ull;
                            if (dv->diff_streak < 255u) dv->diff_streak++;
                            if (dv->diff_streak >= 2u) dv->bypass_left = 240u;
                        }
                        cache_eligible = 0;
                        skip_full_hash = 1;
                    }
                }
                if (!skip_full_hash) {
                u32 full_vmin = 0xFFFFFFFFu, full_vmax = 0u;
                cache_eligible = eng_geom_cache_key_ex(prim, rebuild, &layout,
                                                       &geom_key_lo, &geom_key_hi,
                                                       0, &full_vmin, &full_vmax);
                cache_hit = cache_eligible &&
                    g.be->draw_cached(g.be->user, geom_key_lo, geom_key_hi,
                                      topology, layout.stride, NULL, 0, NULL, 0);
                if (cache_hit) {
                    if (!dv) {
                        const u8 rr = s_dyn_vbo_rr[bucket] & 3u;
                        s_dyn_vbo_rr[bucket] = (u8)((rr + 1u) & 3u);
                        dv = &s_dyn_vbo[bucket][rr];
                        memset(dv, 0, sizeof(*dv));
                        dv->sig = dyn_sig;
                    }
                    dv->diff_streak = 0u;
                    dv->bypass_left = 0u;
                    {
                        u64 hit_tag = geom_key_lo ^ (geom_key_lo >> 17) ^ geom_key_hi;
                        if (!hit_tag) hit_tag = 1ull;
                        dv->last_tag = hit_tag;
                        dv->has_full_tag = 1u;
                    }
                    if (dv->cached_lo == geom_key_lo && dv->cached_hi == geom_key_hi) {
                        if (dv->static_hits < 65535u) dv->static_hits++;
                    } else {
                        dv->cached_lo = geom_key_lo;
                        dv->cached_hi = geom_key_hi;
                        dv->static_hits = 1u;
                        dv->sc.n = 0u;
                    }
                    if (dv->static_hits >= 4u &&
                        (dv->static_hits == 4u || (dv->reverify_cnt & 1023u) == 0u)) {
                        dv->cached_vmin = full_vmin;
                        dv->cached_vmax = full_vmax;
                        dv->sc.n = 0u;
                        if (dc.n_arr <= 1u && dc.n_idx <= 1u && !cur_reg_sig) {
                            cur_reg_sig = ((u64)base_off << 32) ^ (u64)base_idx
                                        ^ ((u64)div_m * 0xbf58476d1ce4e5b9ull)
                                        ^ (dc.n_idx ? (((u64)rsx_dsp_reg(&g.rsx, 0x181Cu) << 32) |
                                                        (u64)rsx_dsp_reg(&g.rsx, 0x1820u)) : 0ull);
                            for (u32 s = 0; s < layout.count; s++) {
                                const u32 a = layout.attrs[s];
                                cur_reg_sig = eng_mix64(cur_reg_sig ^
                                    (((u64)rsx_dsp_reg(&g.rsx, 0x1680u + a * 4u) << 32) |
                                      (u64)rsx_dsp_reg(&g.rsx, 0x1740u + a * 4u)));
                            }
                        }
                        dv->reg_sig = cur_reg_sig;
                        if (!eng_geom_cache_key_with_spot(prim, rebuild, &layout,
                                                          &dv->spot_lo, &dv->spot_hi,
                                                          1, &dv->cached_vmin, &dv->cached_vmax,
                                                          (dc.n_arr <= 1u && dc.n_idx <= 1u) ? &dv->sc : NULL)) {
                            dv->static_hits = 0u;
                            dv->sc.n = 0u;
                        }
                    }
                } else if (cache_eligible) {
                    u64 seen_tag = geom_key_lo ^ (geom_key_lo >> 17) ^ geom_key_hi;
                    if (!seen_tag) seen_tag = 1ull;
                    if (!dv) {
                        const u8 rr = s_dyn_vbo_rr[bucket] & 3u;
                        s_dyn_vbo_rr[bucket] = (u8)((rr + 1u) & 3u);
                        dv = &s_dyn_vbo[bucket][rr];
                        memset(dv, 0, sizeof(*dv));
                        dv->sig = dyn_sig;
                        dv->last_tag = seen_tag;
                        dv->has_full_tag = 1u;
                        dv->same_streak = 1u;
                        /* 1st sighting goes through zero-copy upload. */
                        cache_eligible = 0;
                    } else if (!dv->has_full_tag) {
                        /* Sparse precheck matched across 2 consecutive frames: admit into VBO cache now. */
                        dv->last_tag = seen_tag;
                        dv->has_full_tag = 1u;
                        dv->diff_streak = 0u;
                        dv->static_hits = 0u;
                        dv->same_streak = 2u;
                    } else if (dv->last_tag == seen_tag) {
                        /* Exact same geometry back-to-back: admit on Frame 2. */
                        dv->diff_streak = 0u;
                        dv->static_hits = 0u;
                        if (dv->same_streak < 2u) dv->same_streak++;
                    } else {
                        /* Geometry changed: reset same_streak, bypass on 2nd consecutive change. */
                        dv->last_tag = seen_tag;
                        dv->has_full_tag = 1u;
                        dv->same_streak = 1u;
                        dv->static_hits = 0u;
                        dv->cached_lo = 0ull;
                        dv->cached_hi = 0ull;
                        if (dv->diff_streak < 255u) dv->diff_streak++;
                        if (dv->diff_streak >= 2u) dv->bypass_left = 240u;
                        cache_eligible = 0;
                    }
                }
                }
            }
        }
    }
    const u64 tp1 = prof_on ? eng_prof_ns() : 0ull;
    if (prof_on) s_eng_prof.geom_key_ns += ((tp1 - tp0) << 4);
    if (cache_hit) s_eng_prof.hits++;
    else if (cache_eligible) s_eng_prof.misses++;
    else s_eng_prof.inelig++;

    int indexed = 0;
    u32 n_draw = 0;
    int zc_mode = 0, zc_idx_is_u32 = 0;
    u32 zc_first_elem = 0, zc_vcount = 0, zc_raw_min = 0, zc_icount = 0;
    const u8* zc_idx_run = NULL;
    if (!cache_hit && !cache_eligible &&
        g.be->draw_begin_upload && g.be->draw_commit_upload && layout.stride > 0) {
        if (dc.n_arr == 1u && !dc.n_idx && !dc.inl_bytes && !dc.n_immediate && dc.arr[0].count) {
            const u32 count = dc.arr[0].count;
            n_draw = count;
            if (rebuild) {
                if (!eng_topology_rebuild(prim, 0, &indexed)) { s_eng_prof.d_ft++; return; }
                n_draw = indexed
                    ? rsx_draw_engine_topology_index_count(prim, count, NULL, 0)
                    : (count - count % 3u);
            }
            if (!n_draw) { s_eng_prof.d_ft++; return; }
            zc_mode = 1;
            zc_first_elem = dc.arr[0].first;
            zc_vcount = indexed ? count : n_draw;
        } else if (rebuild && !dc.n_arr && !dc.inl_bytes && !dc.n_immediate && dc.n_idx) {
            if (dc.n_idx != 1u) {
                s_eng_prof.zc2_skip[0]++;
            } else if (dc.idx[0].count) {
                const u32 base_index = rsx_dsp_vertex_data_base_index(&g.rsx);
                rsx_dsp_index_array ia;
                rsx_dsp_get_index_array(&g.rsx, &ia);
                const int restart_en = rsx_dsp_restart_index_enabled(&g.rsx, ia.is_u32);
                const u32 restart_val = rsx_dsp_restart_index(&g.rsx);
                const u32 icount = dc.idx[0].count;
                const u32 ia_loc = ia.location ? RSX_LOCATION_MAIN : RSX_LOCATION_LOCAL;
                const u32 esz = ia.is_u32 ? 4u : 2u;
                const u64 start = (u64)ia.offset + (u64)dc.idx[0].first * esz;
                const u64 bytes = (u64)icount * esz;
                if (start <= 0xFFFFFFFFull && bytes <= 0xFFFFFFFFull &&
                    start + bytes <= 0x100000000ull) {
                    zc_idx_run = eng_fetch_ptr(NULL, ia_loc, (u32)start, (u32)bytes);
                }
                if (!zc_idx_run) {
                    s_eng_prof.zc2_skip[1]++;
                } else {
                    u32 raw_max = 0;
                    if (ia.is_u32) eng_neon_u32_minmax(zc_idx_run, icount, &zc_raw_min, &raw_max);
                    else           eng_neon_u16_minmax(zc_idx_run, icount, &zc_raw_min, &raw_max);
                    const u64 span64 = (raw_max >= zc_raw_min) ? ((u64)raw_max - (u64)zc_raw_min + 1ull) : 0xFFFFFFFFull;
                    if (restart_en && restart_val >= zc_raw_min && restart_val <= raw_max) {
                        s_eng_prof.zc2_skip[2]++;
                    } else if ((u64)base_index + raw_max <= 0x000FFFFFull && span64 <= 65536ull &&
                               (span64 <= (u64)icount * 2ull || span64 <= 128ull)) {
                        if (!eng_topology_rebuild(prim, 1, &indexed)) { s_eng_prof.d_ft++; return; }
                        n_draw = rsx_draw_engine_topology_index_count(prim, icount, NULL, 0);
                        if (!n_draw) { s_eng_prof.d_ft++; return; }
                        zc_mode = 2;
                        zc_idx_is_u32 = ia.is_u32;
                        zc_first_elem = zc_raw_min + base_index;
                        zc_vcount = (u32)span64;
                        zc_icount = icount;
                    } else {
                        s_eng_prof.zc2_skip[3]++;
                    }
                }
            }
        }
        if (zc_mode) {
            dc.layout = layout;
            rsx_vertex_fetch_plan_init(&dc.fetch_plan, &g.rsx, &layout, eng_fetch_ptr, NULL);
            rsx_vertex_fetch_plan_prepare_range(&dc.fetch_plan, zc_first_elem, zc_vcount);
        }
    }
    if (!cache_hit && !zc_mode) {
        const int can_defer_vtx =
            (!cache_eligible && !dc.n_immediate && !dc.inl_bytes &&
             g.be->draw_begin_upload && g.be->draw_commit_upload && layout.stride > 0);
        dc_fetch_ex(&layout, rebuild, can_defer_vtx);
        if (!dc.n_verts || !dc.fetch_ok) { s_eng_prof.d_ft++; return; }

        n_draw = dc.n_source_refs;
        if (rebuild) {
            if (!eng_topology_rebuild(prim, dc.refs_remapped, &indexed)) { s_eng_prof.d_ft++; return; }
            n_draw = indexed
                ? rsx_draw_engine_topology_index_count(prim, dc.n_source_refs,
                                                       dc.cuts, dc.n_cuts)
                : dc.n_source_refs - dc.n_source_refs % 3u;
        }
        if (!n_draw) { s_eng_prof.d_ft++; return; }
        if (can_defer_vtx) {
            zc_mode = 3;
            zc_vcount = indexed ? dc.n_verts : n_draw;
        }
    }
    const u64 tp2 = prof_on ? eng_prof_ns() : 0ull;
    if (prof_on) {
        s_eng_prof.dc_fetch_ns += ((tp2 - tp1) << 4);
        if (!cache_hit && zc_mode == 3) s_eng_prof.dc_prep_ns += ((tp2 - tp1) << 4);
    }

    rsx_dsp_viewport vp;
    rsx_dsp_get_viewport(&g.rsx, &vp);

    /* A guest program pair that will not translate has no fallback: the draw
     * is dropped, as the reference engine drops it. Substituting the built-in
     * program would draw the geometry in the wrong colours, which is harder to
     * see than a missing object and hides the translation failure. */
    int pipeline_is_fixed = 1;
    u32 tex_used = 0;
    u64 fp_hash = 0;
    eng_depth_bounds_prepare(zslot, &rs, targets, n_targets);
    const u32 pipeline = eng_pipeline_get(&layout, &rs,
                                          depth_only ? RSX_BE_FMT_R8G8B8A8
                                                     : eng_surface_format(sf.color_format),
                                          n_targets, &pipeline_is_fixed, &tex_used,
                                          &fp_hash);
    const u64 tp3 = prof_on ? eng_prof_ns() : 0ull;
    if (prof_on) s_eng_prof.pipe_ns += ((tp3 - tp2) << 4);
    if (!pipeline) { s_eng_prof.d_tp++; return; }
    if (fp_hash && eng_debug_fp(fp_hash, pipeline)) { s_eng_prof.d_tp++; return; }

    /* Textures before any pipeline or target binding: a cache refresh can
     * replace a resource, and the backend is free to submit while doing it. */
    u32 textures[RSX_BE_MAX_TEXTURES];
    rsx_be_sampler_desc samplers[RSX_BE_MAX_TEXTURES];
    u32 vtextures[RSX_BE_MAX_VERTEX_TEXTURES];
    rsx_be_sampler_desc vsamplers[RSX_BE_MAX_VERTEX_TEXTURES];
    u32 comp_info[RSX_BE_MAX_TEXTURES][5];
    static u32 s_vp_trace_nseen = 0;
    static u32 s_vp_comp_nseen = 0;
    static int s_vp_trace_en = -1;
    if (s_vp_trace_en < 0) {
        const char* e = getenv("RSX_VP_TRACE");
        s_vp_trace_en = (e && atoi(e) != 0) ? 1 : 0;
    }
    /* The depth-bounds copy's unit is not the guest's: its texture state,
     * whatever an earlier draw left there, is not resolved. */
    const u32 dbz_bit = s_dbz.unit ? 1u << (s_dbz.unit - 1u) : 0u;
    u32 tex_mask = sink_bind_textures(targets, n_targets, zslot, tex_used & ~dbz_bit,
                                      textures, samplers,
                                      (s_vp_trace_en && s_vp_comp_nseen < 32u) ? comp_info : NULL);
    if (tex_mask == ENG_INVALID) { s_eng_prof.d_tx++; return; }
    if (dbz_bit && (tex_used & dbz_bit)) {
        textures[s_dbz.unit - 1u] = s_dbz.copy;
        memset(&samplers[s_dbz.unit - 1u], 0, sizeof samplers[0]);
        tex_mask |= dbz_bit;
    }
    const u32 raw_vtex_mask = eng_vtex_mask();
    u32 vtex_mask = 0u;
    if (raw_vtex_mask) {
        memset(vtextures, 0, sizeof vtextures);
        memset(vsamplers, 0, sizeof vsamplers);
        vtex_mask = sink_bind_vertex_textures(raw_vtex_mask, vtextures, vsamplers);
    }
    const u64 tp4 = prof_on ? eng_prof_ns() : 0ull;
    if (prof_on) s_eng_prof.tex_ns += ((tp4 - tp3) << 4);

    if (indexed && !zc_mode) {
        if (!dc_reserve_indices(n_draw)) { s_eng_prof.d_ft++; return; }
        rsx_draw_engine_write_topology_indices(
            prim, dc.n_source_refs, dc.cuts, dc.n_cuts,
            dc.refs_remapped ? dc.ref_remap.occurrence_to_unique : NULL,
            g.indices);
    }

    /* The transform constant block, then the viewport epilogue the vertex
     * program's tail multiplies by: RSX window coordinates mapped into the
     * host's clip space (rsx_live_draw.c:6143-6156). */
    const float W = sf.clip_w ? (float)sf.clip_w : (float)g.width;
    const float H = sf.clip_h ? (float)sf.clip_h : (float)g.height;
    /* The guest viewport is in pixels; an antialiased surface's clip is in
     * samples (aa_sx x aa_sy per pixel), so map NDC over the pixel extent. */
    const float Wv = W / (float)sf.aa_sx;
    const float Hv = H / (float)sf.aa_sy;
    float xf[8] = { 1, 1, 1, 0, 0, 0, 0, 0 };
    if (vp.scale[0] != 0.0f || vp.translate[0] != 0.0f) {
        xf[0] = vp.scale[0] / (Wv * 0.5f);
        xf[1] = -(vp.scale[1] / (Hv * 0.5f));
        xf[2] = vp.scale[2];
        xf[4] = (vp.translate[0] - Wv * 0.5f) / (Wv * 0.5f);
        xf[5] = -((vp.translate[1] - Hv * 0.5f) / (Hv * 0.5f));
        xf[6] = vp.translate[2];
    }
    int vs_cb_dirty = !g.be_cache_valid;
    if (g.last_const_gen != g.rsx.const_gen) {
        const u64 valid_mask = (~0ull >> (64u - ((RSX_DSP_NUM_CONSTANTS + 7u) / 8u)));
        u64 cm = g.rsx.const_dirty_mask & valid_mask;
        g.rsx.const_dirty_mask = 0;
        g.last_const_gen = g.rsx.const_gen;
        while (cm) {
            const u32 c = (u32)__builtin_ctzll(cm);
            cm &= cm - 1ull;
            const u32 slot0 = c * 8u;
            const u32 nslots_grp = (slot0 + 8u <= RSX_DSP_NUM_CONSTANTS)
                ? 8u : (RSX_DSP_NUM_CONSTANTS - slot0);
            const size_t cbytes = (size_t)nslots_grp * 16u;
            u8* dst_c = g.vp_cb + (size_t)slot0 * 16u;
            const void* src_c = &g.rsx.constants[slot0][0];
            if (memcmp(dst_c, src_c, cbytes) != 0) {
                memcpy(dst_c, src_c, cbytes);
                vs_cb_dirty = 1;
            }
        }
    }
    if (!g.be_cache_valid || memcmp(g.last_xf, xf, sizeof xf) != 0) {
        memcpy(g.last_xf, xf, sizeof xf);
        memcpy(g.vp_cb + RSX_DSP_NUM_CONSTANTS * 16u, xf, sizeof xf);
        vs_cb_dirty = 1;
    }
    if (s_vp_trace_en && (s_vp_trace_nseen < 32u || s_vp_comp_nseen < 32u)) {
        /* Log unique (rt, clip, vp, xf, sc) tuples to explain viewport/crop transitions. */
        struct vp_sig {
            u32 rt_w, rt_h, clip_w, clip_h;
            u32 aa_sx, aa_sy;
            u32 sc0, sc1, sc2, sc3;
            float s0, s1, t0, t1, xf0, xf1, xf4, xf5;
        };
        static struct vp_sig s_seen[32];
        u32 sc_dbg[4] = {0, 0, 0, 0};
        eng_scissor_rect(&sf, surf_w, surf_h, sc_dbg);
        struct vp_sig cur = {
            surf_w, surf_h, sf.clip_w, sf.clip_h,
            sf.aa_sx, sf.aa_sy,
            sc_dbg[0], sc_dbg[1], sc_dbg[2], sc_dbg[3],
            vp.scale[0], vp.scale[1], vp.translate[0], vp.translate[1],
            xf[0], xf[1], xf[4], xf[5]
        };
        if (s_vp_trace_nseen < 32u) {
            int dup = 0;
            for (u32 i = 0; i < s_vp_trace_nseen; i++) {
                if (memcmp(&s_seen[i], &cur, sizeof(cur)) == 0) { dup = 1; break; }
            }
            if (!dup) {
                s_seen[s_vp_trace_nseen++] = cur;
                fprintf(stderr,
                        "[VP-TRACE #%u] flips=%u gdraws=%llu rt=%ux%u clip=%ux%u aa=%ux%u "
                        "vp_s=(%.1f,%.1f) vp_t=(%.1f,%.1f) xf=(%.3f,%.3f,%.3f,%.3f) sc=(%u,%u,%u,%u)\n",
                        s_vp_trace_nseen, g.be ? 0u : 0u, (unsigned long long)g.guest_draws,
                        cur.rt_w, cur.rt_h, cur.clip_w, cur.clip_h, cur.aa_sx, cur.aa_sy,
                        cur.s0, cur.s1, cur.t0, cur.t1, cur.xf0, cur.xf1, cur.xf4, cur.xf5,
                        cur.sc0, cur.sc1, cur.sc2, cur.sc3);
            }
        }
        /* Also trace draws that sample a live render target so we can pinpoint any crop/subview mismatch. */
        if (s_vp_comp_nseen < 32u) {
            for (u32 cu = 0; cu < RSX_BE_MAX_TEXTURES; cu++) {
                if (!comp_info[cu][0]) continue;
                struct comp_sig { u32 rw, rh, cw, ch, sw, sh, tw, th, fl, u; float x0, x1, x4, x5; };
                static struct comp_sig s_cseen[32];
                struct comp_sig ccur = {
                    cur.rt_w, cur.rt_h, cur.clip_w, cur.clip_h,
                    comp_info[cu][0], comp_info[cu][1], comp_info[cu][2], comp_info[cu][3], comp_info[cu][4], cu,
                    xf[0], xf[1], xf[4], xf[5]
                };
                int cdup = 0;
                for (u32 k = 0; k < s_vp_comp_nseen; k++) {
                    if (memcmp(&s_cseen[k], &ccur, sizeof(ccur)) == 0) { cdup = 1; break; }
                }
                if (!cdup && s_vp_comp_nseen < 32u) {
                    s_cseen[s_vp_comp_nseen++] = ccur;
                    fprintf(stderr,
                            "[VP-COMP #%u] dst=%ux%u clip=%ux%u xf=(%.3f,%.3f,%.3f,%.3f) sc=(%u,%u,%u,%u) "
                            "u=%u surf=%ux%u tex=%ux%u subview=%u unnorm=%u nv=%u stride=%u\n",
                            s_vp_comp_nseen, ccur.rw, ccur.rh, ccur.cw, ccur.ch,
                            ccur.x0, ccur.x1, ccur.x4, ccur.x5,
                            cur.sc0, cur.sc1, cur.sc2, cur.sc3,
                            cu, ccur.sw, ccur.sh, ccur.tw, ccur.th,
                            ccur.fl & 1u, (ccur.fl >> 1) & 1u, dc.n_verts, dc.layout.stride);
                    if (dc.verts && dc.layout.stride >= 16u && dc.n_verts) {
                        const u32 nv = dc.n_verts < 4u ? dc.n_verts : 4u;
                        const u32 nf = dc.layout.stride / 4u;
                        const float* fv = (const float*)dc.verts;
                        const float* cf = (const float*)g.vp_cb;
                        for (u32 vi = 0; vi < nv; vi++) {
                            const float* p = fv + (size_t)vi * nf;
                            fprintf(stderr, "  [VP-COMP#%u v%u] %.3f %.3f %.3f %.3f",
                                    s_vp_comp_nseen, vi, p[0], p[1], p[2], p[3]);
                            if (nf >= 8u)
                                fprintf(stderr, " | %.3f %.3f %.3f %.3f", p[4], p[5], p[6], p[7]);
                            fprintf(stderr, "\n");
                        }
                        fprintf(stderr, "  [VP-COMP#%u c0..c1] (%.3f,%.3f,%.3f,%.3f) (%.3f,%.3f,%.3f,%.3f)\n",
                                s_vp_comp_nseen, cf[0], cf[1], cf[2], cf[3], cf[4], cf[5], cf[6], cf[7]);
                    }
                }
            }
        }
    }
    {
        float ps[RSX_VP_POINT_SIZE_ROW_FLOATS];
        eng_point_row(ps);
        if (!g.be_cache_valid || memcmp(g.last_ps, ps, sizeof ps) != 0) {
            memcpy(g.last_ps, ps, sizeof ps);
            memcpy(g.vp_cb + (RSX_DSP_NUM_CONSTANTS + 2) * 16u, ps, sizeof ps);
            vs_cb_dirty = 1;
        }
    }

    /* The buffered fragment constants, then fp_alpha: the layout
     * rsx_fp_decompile_buffered_ex compiled the shader against. */
    const u32 nslots = g.fp_constants.count ? g.fp_constants.count : 1u;
    /* + fp_dbounds after fp_alpha for a depth-bounded draw. */
    const u32 fp_bytes = (nslots + (s_dbz.unit ? 2u : 1u)) * 16u;
    if (g.fp_cb_cap < fp_bytes) {
        u8* n = (u8*)realloc(g.fp_cb, fp_bytes);
        if (!n) { s_eng_prof.d_nd++; return; }
        g.fp_cb = n;
        g.fp_cb_cap = fp_bytes;
    }
    if (g.fp_constants.count)
        memcpy(g.fp_cb, g.fp_constants.values, g.fp_constants.count * 16u);
    else
        memset(g.fp_cb, 0, 16u);
    { float* alpha = (float*)(g.fp_cb + nslots * 16u);
      alpha[0] = rsx_fp_alpha_ref(rs.alpha_ref_raw, rs.alpha_ref_format);
      /* Window convention for WPOS (rsx_fp_decompiler.c, _rsx_wpos): SET_SHADER_WINDOW
       * height in bits 0-11, origin (1 = BOTTOM) in 12-15, pixel centers (1 = INTEGER)
       * in 16-19. */
      const u32 win = rsx_dsp_reg(&g.rsx, 0x1D88);
      alpha[1] = ((win >> 12) & 0xFu) ? (float)(win & 0xFFFu) : 0.0f;
      alpha[2] = ((win >> 16) & 0xFu) ? -0.5f : 0.0f;
      alpha[3] = 0.0f;
      if (s_dbz.unit) { alpha[4] = s_dbz.mn; alpha[5] = s_dbz.mx; alpha[6] = alpha[7] = 0.0f; } }

    pd_note(targets, n_targets, zslot, &rs, pipeline, tex_mask);

    /* The depth attachment is cleared the first time it is bound, so a title
     * that never clears its shadow zeta still tests against something. */
    const u32 depth_handle = (zslot != ENG_INVALID) ? g.zdepths[zslot].handle : 0;
    if (zslot != ENG_INVALID && !g.zdepths[zslot].cleared) {
        g.be->clear_depth_stencil(g.be->user, depth_handle,
                                  RSX_BE_CLEAR_DEPTH | RSX_BE_CLEAR_STENCIL,
                                  1.0f, 0);
        g.zdepths[zslot].cleared = 1;
        g.zdepths[zslot].had_write = 0;
    }

    u32 handles[RSX_BE_MAX_COLOR_TARGETS];
    for (u32 i = 0; i < n_targets; i++) handles[i] = g.surfaces[targets[i]].handle;
    if (!g.be_cache_valid || n_targets != g.last_be_n_targets || depth_handle != g.last_be_depth ||
        (n_targets && memcmp(handles, g.last_be_targets, n_targets * sizeof(u32)) != 0)) {
        g.be->bind_targets(g.be->user, n_targets ? handles : NULL, n_targets, depth_handle);
        if (n_targets) memcpy(g.last_be_targets, handles, n_targets * sizeof(u32));
        g.last_be_n_targets = n_targets;
        g.last_be_depth = depth_handle;
    }
    if (!g.be_cache_valid || pipeline != g.last_be_pipe) {
        g.be->bind_pipeline(g.be->user, pipeline);
        g.last_be_pipe = pipeline;
    }
    if (vs_cb_dirty) {
        g.be->bind_vs_constants(g.be->user, g.vp_cb, ENG_VP_CB_BYTES);
    }
    if (!g.be_cache_valid || fp_bytes != g.last_fp_bytes ||
        fp_bytes > sizeof(g.last_fp_cb) || memcmp(g.last_fp_cb, g.fp_cb, fp_bytes) != 0) {
        g.be->bind_ps_constants(g.be->user, g.fp_cb, fp_bytes);
        g.last_fp_bytes = fp_bytes;
        if (fp_bytes <= sizeof(g.last_fp_cb)) memcpy(g.last_fp_cb, g.fp_cb, fp_bytes);
    }
    {
        int tex_dirty = !g.be_cache_valid || tex_mask != g.last_be_tex_mask;
        for (u32 tm = tex_mask & 0xFFFFu; !tex_dirty && tm; ) {
            const u32 u = (u32)__builtin_ctz(tm);
            tm &= tm - 1u;
            if (textures[u] != g.last_be_tex[u] ||
                memcmp(&samplers[u], &g.last_be_samp[u], sizeof(rsx_be_sampler_desc)) != 0)
                tex_dirty = 1;
        }
        if (tex_dirty) {
            g.be->bind_textures(g.be->user, textures, samplers, tex_mask);
            g.last_be_tex_mask = tex_mask;
            for (u32 tm = tex_mask & 0xFFFFu; tm; ) {
                const u32 u = (u32)__builtin_ctz(tm);
                tm &= tm - 1u;
                g.last_be_tex[u] = textures[u];
                g.last_be_samp[u] = samplers[u];
            }
        }
    }
    if (!g.be_cache_valid || vtex_mask || g.last_be_vtex_mask) {
        g.be->bind_vertex_textures(g.be->user, vtextures, vsamplers, vtex_mask);
        g.last_be_vtex_mask = vtex_mask;
    }
    if (!g.be_cache_valid || W != g.last_be_vp[0] || H != g.last_be_vp[1]) {
        g.be->set_viewport(g.be->user, 0.0f, 0.0f, W, H);
        g.last_be_vp[0] = W;
        g.last_be_vp[1] = H;
    }

    {
        u32 sc[4];
        eng_scissor_rect(&sf, surf_w, surf_h, sc);
        if (!g.be_cache_valid || memcmp(sc, g.last_be_sc, sizeof sc) != 0) {
            g.be->set_scissor(g.be->user, sc[0], sc[1], sc[2], sc[3]);
            memcpy(g.last_be_sc, sc, sizeof sc);
        }
    }
    /* Dynamic, and deliberately outside the pipeline key. */
    {
        const u32 sref = rsx_dsp_reg(&g.rsx, M_STENCIL_FUNC_REF) & 0xFFu;
        if (!g.be_cache_valid || sref != g.last_be_sref) {
            g.be->set_stencil_ref(g.be->user, sref);
            g.last_be_sref = sref;
        }
    }
    /* The bounds too: a deferred renderer moves them between its light and
     * sky passes without changing anything else. Raw floats, as written. */
    if (g.be->set_depth_bounds) {
        const u32 lo = rsx_dsp_reg(&g.rsx, M_DEPTH_BOUNDS_MIN);
        const u32 hi = rsx_dsp_reg(&g.rsx, M_DEPTH_BOUNDS_MAX);
        float fmin, fmax;
        memcpy(&fmin, &lo, sizeof fmin);
        memcpy(&fmax, &hi, sizeof fmax);
        if (!g.be_cache_valid || !g.have_last_be_dbz ||
            memcmp(&fmin, &g.last_be_dbz[0], 4u) != 0 ||
            memcmp(&fmax, &g.last_be_dbz[1], 4u) != 0) {
            g.be->set_depth_bounds(g.be->user, fmin, fmax);
            g.last_be_dbz[0] = fmin;
            g.last_be_dbz[1] = fmax;
            g.have_last_be_dbz = 1;
        }
    }
    /* And the blend constant, which the CONSTANT_COLOR / CONSTANT_ALPHA
     * factors multiply by: A8R8G8B8 in SET_BLEND_COLOR, or on a half-float
     * target 16 bits a channel, R and G there and B and A in _COLOR2. A title
     * fades decals and weights its bloom passes with it. */
    if (g.be->set_blend_color) {
        const u32 c  = rsx_dsp_reg(&g.rsx, M_BLEND_COLOR);
        const u32 c2 = rsx_dsp_reg(&g.rsx, M_BLEND_COLOR2);
        float k[4];
        if (rs.rt_fp16) {
            k[0] = (float)(c & 0xFFFFu) / 65535.0f;  k[1] = (float)(c >> 16) / 65535.0f;
            k[2] = (float)(c2 & 0xFFFFu) / 65535.0f; k[3] = (float)(c2 >> 16) / 65535.0f;
        } else {
            k[0] = (float)((c >> 16) & 0xFFu) / 255.0f; k[1] = (float)((c >> 8) & 0xFFu) / 255.0f;
            k[2] = (float)(c & 0xFFu) / 255.0f;         k[3] = (float)(c >> 24) / 255.0f;
        }
        if (!g.be_cache_valid || !g.have_last_be_bcol ||
            memcmp(k, g.last_be_bcol, sizeof k) != 0) {
            g.be->set_blend_color(g.be->user, k);
            memcpy(g.last_be_bcol, k, sizeof k);
            g.have_last_be_bcol = 1;
        }
    }

    /* Polygon offset: dynamic state, like the stencil reference. The
     * enable that applies is the one for what the primitive rasterises as. */
    if (g.be->set_depth_bias) {
        float slope = 0.0f, units = 0.0f;
        const u32 en = topology == RSX_TOPOLOGY_POINTS ? M_POLY_OFFSET_POINT
                     : (topology == RSX_TOPOLOGY_LINES || topology == RSX_TOPOLOGY_LINE_STRIP)
                       ? M_POLY_OFFSET_LINE : M_POLY_OFFSET_FILL;
        if (eng_poly_offset_on() && (rsx_dsp_reg(&g.rsx, en) & 1u)) {
            const u32 f = rsx_dsp_reg(&g.rsx, M_POLY_OFFSET_FACTOR);
            const u32 b = rsx_dsp_reg(&g.rsx, M_POLY_OFFSET_BIAS);
            memcpy(&slope, &f, sizeof slope);
            memcpy(&units, &b, sizeof units);
            if (slope != slope) slope = 0.0f;   /* NaN */
            if (units != units) units = 0.0f;
        }
        const u32 dbits = sf.depth_format == 1u ? 16u : 24u;
        if (!g.be_cache_valid || !g.have_last_be_bias ||
            slope != g.last_be_bias_slope || units != g.last_be_bias_units ||
            dbits != g.last_be_bias_bits) {
            g.be->set_depth_bias(g.be->user, slope, units, dbits);
            g.last_be_bias_slope = slope;
            g.last_be_bias_units = units;
            g.last_be_bias_bits = dbits;
            g.have_last_be_bias = 1;
        }
    }
    g.be_cache_valid = 1;

    const u64 tp5 = prof_on ? eng_prof_ns() : 0ull;
    if (prof_on) s_eng_prof.state_ns += ((tp5 - tp4) << 4);
    u64 draw_t0 = tp5;

    if (cache_hit) {
        if (!g.be->draw_cached(g.be->user, geom_key_lo, geom_key_hi,
                               topology, layout.stride, NULL, 0xFFFFFFFFu, NULL, 0)) {
            s_eng_prof.d_nd++;
            return;
        }
    } else if (cache_eligible && g.be->draw_cached) {
        const u32 uploaded = indexed ? dc.n_verts : n_draw;
        if (!g.be->draw_cached(g.be->user, geom_key_lo, geom_key_hi,
                               topology, layout.stride, dc.verts, uploaded,
                               indexed ? g.indices : NULL, indexed ? n_draw : 0)) {
            g.be->draw(g.be->user, topology, dc.verts, uploaded, layout.stride,
                       indexed ? g.indices : NULL, indexed ? n_draw : 0);
        }
    } else if (zc_mode) {
        void* vcpu = NULL;
        u32* icpu = NULL;
        void* ccpu = NULL;
        rsx_compact_vtx_plan cp;
        int use_compact = 0;
        u32 draw_stride = layout.stride;
        u32 vbytes = zc_vcount * layout.stride;
        const u32 ibytes = indexed ? n_draw * 4u : 0u;
        s_eng_prof.zc_cnt[zc_mode & 3u]++;
        if (prof_on) eng_prof_note_dc(&g.rsx, prim, &layout, zc_vcount);
        if (g.be->draw_begin_upload_compact && zc_vcount >= 64u &&
            rsx_vertex_compact_plan_build(&dc.fetch_plan, &cp)) {
            const u32 cvbytes = zc_vcount * cp.compact_stride;
            const u32 ccbytes = cp.const_count * 16u;
            if (g.be->draw_begin_upload_compact(g.be->user, cvbytes, ibytes, ccbytes,
                                                cp.attribs, cp.slot_count, cp.compact_stride,
                                                &vcpu, indexed ? &icpu : NULL,
                                                ccbytes ? &ccpu : NULL)) {
                use_compact = 1;
                draw_stride = cp.compact_stride;
                vbytes = cvbytes;
                if (ccbytes && ccpu)
                    memcpy(ccpu, cp.const_vals, ccbytes);
            }
        } else if (zc_vcount >= 4096u) {
            static u32 s_no_compact_logs = 0;
            if (PS3_LOG_FIRST(s_no_compact_logs, 8)) {
                fprintf(stderr, "[COMPACT-SKIP] prim=%u zc_mode=%d vtx=%u nslots=%u stride=%u:",
                        prim, zc_mode, zc_vcount, layout.count, layout.stride);
                for (u32 s = 0; s < layout.count; s++) {
                    const u32 attr = layout.attrs[s];
                    const rsx_vertex_fetch_attr* f = &dc.fetch_plan.attr[attr];
                    fprintf(stderr, " s%u(a%u,t%u,n%u,f%u,m%u,st%u)",
                            s, attr, f->desc.type, f->desc.size, f->desc.frequency,
                            (dc.fetch_plan.divider_mask >> attr) & 1u, f->stable_base ? 1u : 0u);
                }
                fprintf(stderr, "\n");
            }
        }
        if (use_compact ||
            g.be->draw_begin_upload(g.be->user, vbytes, ibytes,
                                    &vcpu, indexed ? &icpu : NULL)) {
            const u64 dt_v0 = prof_on ? eng_prof_ns() : 0ull;
            if (prof_on) s_eng_prof.dc_begin_ns += ((dt_v0 - tp5) << 4);
            if (zc_mode == 3) {
                const int v_ok = use_compact
                    ? rsx_vertex_pack_compact_many(&dc.fetch_plan, &cp, dc.refs, zc_vcount, (u8*)vcpu)
                    : rsx_vertex_fetch_many_wc(&dc.fetch_plan, dc.refs, zc_vcount, (u8*)vcpu);
                if (!v_ok) {
                    s_eng_prof.d_ft++;
                    return;
                }
                const u64 dt_i0 = prof_on ? eng_prof_ns() : 0ull;
                if (prof_on) s_eng_prof.dc_vtx_ns += ((dt_i0 - dt_v0) << 4);
                if (indexed) {
                    rsx_draw_engine_write_topology_indices(
                        prim, dc.n_source_refs, dc.cuts, dc.n_cuts,
                        dc.refs_remapped ? dc.ref_remap.occurrence_to_unique : NULL,
                        icpu);
                    if (prof_on) s_eng_prof.dc_idx_ns += ((eng_prof_ns() - dt_i0) << 4);
                }
            } else {
                const int v_ok = use_compact
                    ? rsx_vertex_pack_compact_range(&dc.fetch_plan, &cp, zc_first_elem, zc_vcount, (u8*)vcpu)
                    : rsx_vertex_fetch_range_wc(&dc.fetch_plan, zc_first_elem, zc_vcount, (u8*)vcpu);
                if (!v_ok) {
                    s_eng_prof.d_ft++;
                    return;
                }
                const u64 dt_i0 = prof_on ? eng_prof_ns() : 0ull;
                if (prof_on) s_eng_prof.dc_vtx_ns += ((dt_i0 - dt_v0) << 4);
                if (indexed) {
                    if (zc_mode == 1) {
                        rsx_draw_engine_write_topology_indices(
                            prim, zc_vcount, NULL, 0, NULL, icpu);
                    } else if (prim == RSX_PRIMITIVE_TRIANGLES) {
                        if (zc_idx_is_u32)
                            eng_neon_u32_sub_to_u32(zc_idx_run, n_draw, zc_raw_min, icpu);
                        else
                            eng_neon_u16_sub_to_u32(zc_idx_run, n_draw, zc_raw_min, icpu);
                    } else {
                        if (!dc_ensure_occ(zc_icount)) { s_eng_prof.d_ft++; return; }
                        if (zc_idx_is_u32)
                            eng_neon_u32_sub_to_u32(zc_idx_run, zc_icount, zc_raw_min,
                                                    dc.ref_remap.occurrence_to_unique);
                        else
                            eng_neon_u16_sub_to_u32(zc_idx_run, zc_icount, zc_raw_min,
                                                    dc.ref_remap.occurrence_to_unique);
                        rsx_draw_engine_write_topology_indices(
                            prim, zc_icount, NULL, 0,
                            dc.ref_remap.occurrence_to_unique, icpu);
                    }
                    if (prof_on) s_eng_prof.dc_idx_ns += ((eng_prof_ns() - dt_i0) << 4);
                }
            }
            draw_t0 = prof_on ? eng_prof_ns() : 0ull;
            if (prof_on) s_eng_prof.dc_fetch_ns += ((draw_t0 - tp5) << 4);
            g.be->draw_commit_upload(g.be->user, topology, zc_vcount,
                                     draw_stride, indexed ? n_draw : 0u);
        } else {
            if (zc_mode == 3) {
                if (!dc_reserve_verts((u64)zc_vcount * layout.stride)) { s_eng_prof.d_ft++; return; }
                if (!rsx_vertex_fetch_many(&dc.fetch_plan, dc.refs, zc_vcount,
                                           layout.stride ? dc.verts : NULL)) {
                    s_eng_prof.d_ft++;
                    return;
                }
            } else {
                dc_fetch(&layout, rebuild);
                if (!dc.n_verts || !dc.fetch_ok) { s_eng_prof.d_ft++; return; }
            }
            if (indexed) {
                if (!dc_reserve_indices(n_draw)) { s_eng_prof.d_ft++; return; }
                rsx_draw_engine_write_topology_indices(
                    prim, dc.n_source_refs, dc.cuts, dc.n_cuts,
                    dc.refs_remapped ? dc.ref_remap.occurrence_to_unique : NULL,
                    g.indices);
            }
            draw_t0 = prof_on ? eng_prof_ns() : 0ull;
            if (prof_on) s_eng_prof.dc_fetch_ns += ((draw_t0 - tp5) << 4);
            const u32 uploaded = indexed ? dc.n_verts : n_draw;
            g.be->draw(g.be->user, topology, dc.verts, uploaded, layout.stride,
                       indexed ? g.indices : NULL, indexed ? n_draw : 0);
        }
    } else {
        const u32 uploaded = indexed ? dc.n_verts : n_draw;
        g.be->draw(g.be->user, topology, dc.verts, uploaded, layout.stride,
                   indexed ? g.indices : NULL, indexed ? n_draw : 0);
    }
    if (prof_on) s_eng_prof.draw_ns += ((eng_prof_ns() - draw_t0) << 4);
    s_eng_prof.draws++;
    eng_prof_maybe_print();
    /* Counted only when the draw ran the guest's OWN programs, which is what
     * the test hook means: a draw through the built-in pair is a draw, not
     * evidence that the decompile-translate-compile path worked. */
    if (!pipeline_is_fixed) g.guest_draws++;

    if (n_targets && rs.color_mask) eng_surfaces_wrote(targets, n_targets);
    if (zslot != ENG_INVALID && rs.depth_test && rs.depth_write) {
        g.zdepths[zslot].had_write = 1;
        eng_zdepth_wrote(zslot, &sf);
    }
}

static void sink_clear(void* user, const rsx_dispatch* r, u32 mask)
{
    (void)user; (void)r;
    if (!g.ready) return;
    rsx_dsp_surface sf;
    rsx_dsp_get_surface(&g.rsx, &sf);
    const u32 color_bits = RSX_CLEAR_COLOR_R | RSX_CLEAR_COLOR_G |
                           RSX_CLEAR_COLOR_B | RSX_CLEAR_COLOR_A;
    const u32 sel = (sf.color_target == CELL_GCM_SURFACE_TARGET_1) ? 1u : 0u;
    const int dummy_color = (sf.color_target == CELL_GCM_SURFACE_TARGET_NONE) ||
                            (sf.zeta_offset != 0u && sf.color_pitch[sel] <= 64u && sf.clip_w > 64u);
    u32 targets[RSX_BE_MAX_COLOR_TARGETS] = {0};
    const u32 n_targets = ((mask & color_bits) && !dummy_color)
                        ? eng_current_target_set(targets) : 0u;
    if (!n_targets && !(mask & (RSX_CLEAR_DEPTH | RSX_CLEAR_STENCIL))) return;
    eng_pass_note(targets, n_targets);
    if (pd_capturing()) {
        pd_note(targets, n_targets,
                eng_zdepth_get(sf.zeta_location, sf.zeta_offset, sf.clip_w, sf.clip_h),
                NULL, 0, 0);
    }

    if (n_targets && (mask & color_bits)) {
        const u32 c = rsx_dsp_clear_color(&g.rsx);
        const float rgba[4] = {
            (float)((c >> 16) & 0xFF) / 255.0f,
            (float)((c >>  8) & 0xFF) / 255.0f,
            (float)( c        & 0xFF) / 255.0f,
            (float)((c >> 24) & 0xFF) / 255.0f,
        };
        /* Every target the set names, not only A: a deferred pass clears its
         * whole G-buffer in one CLEAR_SURFACE, and B, C and D would otherwise
         * keep whatever the last frame left in them. Each only where the
         * clip and the scissor let the clear through (eng_clear_rect). */
        int wrote = 0;
        for (u32 i = 0; i < n_targets; i++) {
            const eng_surface* s = &g.surfaces[targets[i]];
            u32 rc[4];
            const int part = eng_clear_rect(&sf, s->w, s->h, rc);
            if (!part) continue;
            if (part == 2 && g.be->clear_color_rect) {
                eng_log_rect_clear("colour", rc, s->w, s->h);
                g.be->clear_color_rect(g.be->user, s->handle, rgba,
                                       rc[0], rc[1], rc[2], rc[3]);
            } else
                g.be->clear_color(g.be->user, s->handle, rgba);
            wrote = 1;
            g.surfaces[targets[i]].feedback_pass = 0;   /* its content was replaced */
        }
        if (wrote) { eng_surfaces_wrote(targets, n_targets); g.be_cache_valid = 0; }
    }
    if (mask & (RSX_CLEAR_DEPTH | RSX_CLEAR_STENCIL)) {
        const u32 zslot = eng_zdepth_get(sf.zeta_location, sf.zeta_offset,
                                         sf.clip_w, sf.clip_h);
        if (zslot == ENG_INVALID) return;
        /* A depth target is at least the canvas (eng_zdepth_get), so a
         * shadow map's clip is smaller than it all the same; a clear that
         * covers everything the zeta was ever bound with is a whole clear,
         * which the backend folds into the next pass. */
        const eng_zdepth* z = &g.zdepths[zslot];
        u32 rc[4];
        const int part = eng_clear_rect(&sf, z->w, z->h, rc);
        if (!part) return;
        const int partial = part == 2 && g.be->clear_depth_stencil_rect &&
                            !(rc[0] == 0 && rc[1] == 0 &&
                              rc[2] >= z->ext_w && rc[3] >= z->ext_h);
        u32 flags = 0;
        if (mask & RSX_CLEAR_DEPTH)   flags |= RSX_BE_CLEAR_DEPTH;
        if (mask & RSX_CLEAR_STENCIL) flags |= RSX_BE_CLEAR_STENCIL;
        /* ZSTENCIL_CLEAR_VALUE is laid out as the zeta is: depth24 << 8 |
         * stencil8 for Z24S8, a bare depth16 for Z16 (SURFACE_FORMAT depth
         * field 1). Read as Z24S8, a Z16 surface's 0xFFFF -- its far plane --
         * would clear it to 255/16777215, nearly the near plane, and every
         * LESS or LEQUAL draw into it would then fail. The nv40 reset
         * 0xFFFFFF00 seeded by rsx_dispatch_init clears to 1.0 / 0, and the
         * FIFO walker writes it again at every flip, as the RSX does. A 0 is
         * the near plane: a title that sets 0 and never writes the register
         * again gets the far plane back from the next flip, not from here. */
        const u32 zs = rsx_dsp_reg(&g.rsx, M_ZSTENCIL_CLEAR);
        const int z16 = sf.depth_format == 1u;
        const float depth = z16 ? (float)(zs & 0xFFFFu) / 65535.0f
                                : (float)(zs >> 8) / 16777215.0f;
        const u32 handle = g.zdepths[zslot].handle;
        if (partial) {
            eng_log_rect_clear("depth", rc, z->w, z->h);
            /* The rest of a target nothing initialised yet starts as the
             * first bind would leave it (sink_end). */
            if (!g.zdepths[zslot].cleared)
                g.be->clear_depth_stencil(g.be->user, handle,
                                          RSX_BE_CLEAR_DEPTH | RSX_BE_CLEAR_STENCIL,
                                          1.0f, 0);
            g.be->clear_depth_stencil_rect(g.be->user, handle, flags, depth,
                                           z16 ? 0 : (u8)(zs & 0xFFu),
                                           rc[0], rc[1], rc[2], rc[3]);
        } else {
            g.be->clear_depth_stencil(g.be->user, handle, flags,
                                      depth, z16 ? 0 : (u8)(zs & 0xFFu));
        }
        g.zdepths[zslot].cleared = 1;
        if (mask & RSX_CLEAR_DEPTH) {
            /* A clear invalidates the older published depth image; the next
             * texture consumer resolves the newly written pass exactly once.
             * Past a partial clear the rest still holds what was drawn. */
            if (!partial) g.zdepths[zslot].had_write = 0;
            g.zdepths[zslot].snapshot_valid = 0;
            eng_zdepth_wrote(zslot, &sf);
        }
        g.be_cache_valid = 0;
    }
}

/* Resolve a flip's buffer id to a REGISTERED surface rather than whatever is
 * currently bound: the live target at that instant is often an offscreen
 * shadow or post-process surface, and copying it presents black despite the
 * scene's draws having executed (rsx_live_draw.c:7557-7570). */
static u32 eng_present_surface(u32 buffer_id)
{
    if (buffer_id < 8 && g.display_buffers[buffer_id].valid) {
        const eng_display_buffer* d = &g.display_buffers[buffer_id];
        for (u32 i = 0; i < g.n_surfaces; i++)
            if (g.surfaces[i].handle && g.surfaces[i].location == d->location &&
                g.surfaces[i].offset == d->offset)
                return i;
    }
    return eng_current_surface();
}

/* Per-frame bookkeeping, run from every present once per guest flip: the
 * FIFO flip method (sink_flip), a flip the GCM layer names
 * (rsx_draw_engine_note_flip, the path a title that flips through the host
 * frame clock takes) or a host present of a named buffer each advance
 * s_eng_flip_serial, and a second present of the same flip does not count.
 * With no flip ever noted, every present is a frame. */
static u32 s_eng_flip_serial, s_eng_hooked_serial;
static void eng_frame_hooks(void)
{
    if (s_eng_flip_serial && s_eng_flip_serial == s_eng_hooked_serial) return;
    s_eng_hooked_serial = s_eng_flip_serial;
    eng_dbz_stats_frame();
}

static void eng_present(u32 buffer_id)
{
    if (!g.ready) return;
    u32 target = eng_present_surface(buffer_id);
    if (target == ENG_INVALID) return;
    g.surfaces[target].last_use = g.frames;
    if (getenv("PS3RECOMP_METAL_FRAME_DUMP") && g.frames % 120 == 0) {
        u32 current = eng_current_surface();
        fprintf(stderr, "[rsx capture] frame=%u buffer=%u selected=%u current=%u draws=%u surfaces=%u\n",
                g.frames, buffer_id, target, current, g.guest_draws, g.n_surfaces);
        for (u32 i = 0; i < g.n_surfaces; ++i)
            fprintf(stderr, "[rsx capture] surface %u loc=%u offset=%08X size=%ux%u handle=%u\n",
                    i, g.surfaces[i].location, g.surfaces[i].offset,
                    g.surfaces[i].w, g.surfaces[i].h, g.surfaces[i].handle);
    }
    {
        static u64 s_pres_serial[ENG_MAX_SURFACES];
        static u32 s_stale_logs = 0;
        if (g.frames == 0u) memset(s_pres_serial, 0, sizeof s_pres_serial);
        u64 cur_ser = g.surfaces[target].color_serial;
        if (cur_ser == 0ull || cur_ser == s_pres_serial[target]) {
            /* If the requested flip buffer has not been drawn since its last present
             * (often a black/unwritten swap buffer across intro/cutscene transitions),
             * prefer another registered display buffer that has fresh draws. */
            u64 best_ser = 0ull;
            u32 best_idx = ENG_INVALID;
            for (u32 b = 0; b < 8u; b++) {
                if (b == buffer_id || !g.display_buffers[b].valid) continue;
                const eng_display_buffer* db = &g.display_buffers[b];
                for (u32 si = 0; si < g.n_surfaces; si++) {
                    if (g.surfaces[si].handle && g.surfaces[si].location == db->location &&
                        g.surfaces[si].offset == db->offset) {
                        const u64 sser = g.surfaces[si].color_serial;
                        if (sser != 0ull && sser > s_pres_serial[si] && sser > best_ser) {
                            best_ser = sser;
                            best_idx = si;
                        }
                        break;
                    }
                }
            }
            if (best_idx != ENG_INVALID) {
                target = best_idx;
                g.surfaces[target].last_use = g.frames;
                cur_ser = best_ser;
            } else if (PS3_LOG_FIRST(s_stale_logs, 16)) {
                fprintf(stderr,
                        "[rsx engine] WARN present stale surf=%u buf=%u loc=%u off=0x%08X "
                        "%ux%u serial=%llu prev=%llu draws=%u/%u cur=%u\n",
                        target, buffer_id, g.surfaces[target].location, g.surfaces[target].offset,
                        g.surfaces[target].w, g.surfaces[target].h,
                        (unsigned long long)cur_ser, (unsigned long long)s_pres_serial[target],
                        g.guest_draws, g.last_guest_draws, eng_current_surface());
            }
        }
        pd_present(target);
        g.last_present_surface = target;
        s_pres_serial[target] = cur_ser;
    }
    g.be->present(g.be->user, g.surfaces[target].handle);
    g.be_cache_valid = 0;
    g.sf_valid = 0;
    g.target_cache_valid = 0;
    g.rs_valid = 0;
    g.pipe_fast_epoch++;
    if (!g.pipe_fast_epoch) {
        memset(g.pipe_fast, 0, sizeof g.pipe_fast);
        g.pipe_fast_epoch = 1u;
    }
    g.frames++;
    g.pass_serial++;    /* a frame ends every pass: no copy is shared into the next */
    s_dbz_pass_key = 0;   /* a present ends the pass (eng_dbz_pass_note) */
    eng_frame_hooks();
    eng_prof_maybe_print();
    g.last_guest_draws = g.guest_draws;
    g.guest_draws = 0;
}

/* PS3RECOMP_RSX_SINGLE_PRESENT=1 (opt-in): one present per flip. The engine
 * presents a flip when the FIFO reaches its flip method (sink_flip, the lowest
 * latency). A host frame clock that then calls rsx_draw_engine_present for the
 * same flip only blits and presents the same image again, and with a blocking
 * present holds its thread (often the FIFO thread) for an extra refresh. With
 * the switch, a host present that follows a flip-time present with no newer
 * flip in between is skipped and counted. Host presents with no flip-time
 * present before them still present. Unset, both presents happen as before. */
static int s_single_present = -1;
static int s_flip_presented;
static unsigned long long s_single_present_skipped;
static int eng_single_present(void)
{
    if (s_single_present < 0) {
        const char* e = getenv("PS3RECOMP_RSX_SINGLE_PRESENT");
        s_single_present = e && !strcmp(e, "1");
    }
    return s_single_present;
}

static void sink_flip(void* user, const rsx_dispatch* r, u32 arg)
{
    (void)user; (void)r;
    g.last_flip_buffer = arg & 7u;
    if (s_churn_on) { s_churn_flips++; eng_churn_report(0); }
    s_eng_flip_serial++;
    eng_present(g.last_flip_buffer);
    g.be_cache_valid = 0;
    if (eng_single_present()) s_flip_presented = 1;
}

/* ---- public API ---------------------------------------------------------- */

void rsx_draw_engine_set_backend(const rsx_draw_backend* backend)
{
    g.be = backend;
}

void rsx_draw_engine_set_default(int on)
{
    g.default_on = on;
}

int rsx_draw_engine_enabled(void)
{
    static int cached = -1;
    static int env_seen = 0;
    static int env_on = 0;
    if (!env_seen) {
        const char* e = getenv("PS3RECOMP_RSX_ENGINE");
        env_seen = 1;
        if (e && *e) env_on = (strcmp(e, "dispatch") == 0) ? 1 : -1;
    }
    /* The environment is authoritative in both directions; without it the
     * backend's own default decides. Cached after the first backend has
     * registered, so the FIFO walker pays one compare. */
    const int on = env_on > 0 ? 1 : (env_on < 0 ? 0 : g.default_on);
    if (!g.be) return 0;
    if (cached < 0) cached = on;
    return cached;
}

int rsx_draw_engine_init(u32 width, u32 height)
{
    if (!g.be) return -1;
    g.width  = width  ? width  : 1280;
    g.height = height ? height : 720;
    { const char* e = getenv("PS3RECOMP_ENG_TEXHASH_FULL");
      s_texhash_full_always = e && *e && strcmp(e, "0") != 0; }
    { const char* e = getenv("PS3RECOMP_ENG_DEPTH_VIA_GUEST");
      s_depth_via_guest = e && *e && strcmp(e, "0") != 0; }
    { const char* e = getenv("PS3RECOMP_RSX_TARGET_CHURN");
      s_churn_on = e && !strcmp(e, "1");
      eng_churn_reset(s_churn_on ? eng_churn_now_ns() : 0); }
    g.vp_cb = (u8*)calloc(1, ENG_VP_CB_BYTES);
    if (!g.vp_cb) return -1;
    if (g.be->init && g.be->init(g.be->user, g.width, g.height) != 0) {
        free(g.vp_cb); g.vp_cb = NULL;
        return -1;
    }
    rsx_dispatch_sink sink;
    memset(&sink, 0, sizeof sink);
    sink.clear            = sink_clear;
    sink.begin            = sink_begin;
    sink.end              = sink_end;
    sink.draw_arrays      = sink_draw_arrays;
    sink.draw_index_array = sink_draw_index;
    sink.inline_array     = sink_inline_array;
    sink.immediate_vertex = sink_immediate_vertex;
    sink.flip             = sink_flip;
    rsx_dispatch_init(&g.rsx, &sink);
    g.decoded_textures_valid = 0;
    g.tex_meta_valid = 0;
    g.be_cache_valid = 0;
    g.sf_valid = 0;
    g.target_cache_valid = 0;
    g.rs_valid = 0;
    g.rs_gen = 1u;
    g.tex_meta_gen = 1u;
    g.pipe_fast_epoch = 1u;
    memset(g.pipe_fast, 0, sizeof g.pipe_fast);
    memset(s_sink_tex_memo, 0, sizeof s_sink_tex_memo);
    g.last_const_gen = 0;
    g.last_vp_gen = 0;
    g.ready = 1;
    /* Display buffers the title registered before the backend came up. */
    cellGcm_replay_display_buffers_to_engine();
    fprintf(stderr, "[rsx engine] register-file draw engine up (%ux%u)\n",
            g.width, g.height);
    return 0;
}

void rsx_draw_engine_shutdown(void)
{
    if (!g.be) return;
    eng_churn_report(1);
    s_churn_on = 0;
    if (g.ready && g.be->submit_and_wait)
        g.be->submit_and_wait(g.be->user, RSX_BE_FLUSH_SHUTDOWN);
    for (u32 i = 0; i < g.n_textures; i++)
        if (g.textures[i].handle) g.be->texture_release(g.be->user, g.textures[i].handle);
    for (u32 i = 0; i < g.n_pipelines; i++)
        if (g.pipelines[i].handle) g.be->pipeline_release(g.be->user, g.pipelines[i].handle);
    for (u32 i = 0; i < g.n_surfaces; i++) {
        if (g.surfaces[i].feedback) g.be->texture_release(g.be->user, g.surfaces[i].feedback);
        if (g.surfaces[i].handle) g.be->color_target_release(g.be->user, g.surfaces[i].handle);
    }
    for (u32 i = 0; i < g.n_zdepths; i++) {
        if (g.zdepths[i].conv) g.be->texture_release(g.be->user, g.zdepths[i].conv);
        if (g.zdepths[i].dbz_copy) g.be->texture_release(g.be->user, g.zdepths[i].dbz_copy);
        if (g.zdepths[i].handle) g.be->depth_target_release(g.be->user, g.zdepths[i].handle);
    }
    if (g.ready && g.be->shutdown) g.be->shutdown(g.be->user);

    rsx_draw_engine_set_guest_memory(NULL, NULL);
    free(dc.refs); free(dc.cuts); free(dc.verts); free(dc.immediate);
    rsx_vertex_remap_destroy(&dc.ref_remap);
    memset(&dc, 0, sizeof dc);
    memset(s_sink_tex_memo, 0, sizeof s_sink_tex_memo);
    free(g.tex_staging); free(g.vp_cb); free(g.fp_cb); free(g.indices);
    const rsx_draw_backend* be = g.be;
    memset(&g, 0, sizeof g);
    g.be = be;
}

void rsx_draw_engine_on_target_resize(void)
{
    if (!g.ready || !g.be) return;
    for (u32 i = 0; i < g.n_surfaces; i++) {
        if (g.surfaces[i].feedback) {
            if (g.be->texture_release)
                g.be->texture_release(g.be->user, g.surfaces[i].feedback);
            g.surfaces[i].feedback = 0;
        }
    }
    for (u32 i = 0; i < g.n_zdepths; i++) {
        eng_zdepth* z = &g.zdepths[i];
        if (z->snapshot) {
            if (g.be->texture_release)
                g.be->texture_release(g.be->user, z->snapshot);
            z->snapshot = 0;
        }
        z->snapshot_valid = 0;
        if (z->conv) {
            if (g.be->texture_release)
                g.be->texture_release(g.be->user, z->conv);
            z->conv = 0;
        }
        z->conv_serial = 0;
        if (z->dbz_copy) {
            if (g.be->texture_release)
                g.be->texture_release(g.be->user, z->dbz_copy);
            z->dbz_copy = 0;
        }
        z->dbz_serial = 0;
        z->dbz_w = 0;
        z->dbz_h = 0;
    }
    g.pass_serial++;
}

void rsx_draw_engine_method(u32 method, u32 arg)
{
    if (!g.ready) return;
    /* The subchannel is a binding slot, not an engine selector, and a title
     * whose SPU-built command lists bind NV4097 elsewhere would otherwise
     * store its state in the wrong register bank.  Standard NV4097 methods
     * (< 0x2000) strip the subchannel with & 0x1FFC.  Driver methods
     * (0xE9xx, 0xEBxx) encode the subchannel bits as part of the address;
     * preserve them with the wider mask. */
    u32 m = (method >= 0xE000u) ? (method & 0xFFFCu) : (method & 0x1FFCu);
    eng_method_pre_invalidate(m, arg);
    rsx_dispatch_method(&g.rsx, m, arg);
}

static inline u32 eng_be32(const u8* p)
{
    u32 v;
    memcpy(&v, p, 4u);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    return v;
#else
    return __builtin_bswap32(v);
#endif
}

static inline void eng_copy_be32_words(u32* dst, const u8* src, u32 count)
{
    u32 i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    for (; i + 4u <= count; i += 4u) {
        const uint8x16_t v = vld1q_u8(src + (size_t)i * 4u);
        vst1q_u32(dst + i, vreinterpretq_u32_u8(vrev32q_u8(v)));
    }
#endif
    for (; i < count; i++)
        dst[i] = eng_be32(src + (size_t)i * 4u);
}

void rsx_draw_engine_method_burst(u32 method_full, int inc, const u8* be_words, u32 count)
{
    if (!g.ready || !count) return;
    const u32 m0 = (method_full >= 0xE000u) ? (method_full & 0xFFFCu) : (method_full & 0x1FFCu);

    if (!inc && m0 == 0x1818u && (u64)g.rsx.inline_len + (u64)count * 4ull <= RSX_DSP_INLINE_MAX_BYTES) {
        memcpy(g.rsx.inline_data + g.rsx.inline_len, be_words, (size_t)count * 4u);
        g.rsx.inline_len += count * 4u;
        g.rsx.seen[0x1818u >> 2] += count;
        g.rsx.regs[0x1818u >> 2] = eng_be32(be_words + (size_t)(count - 1u) * 4u);
        return;
    }

    static int s_const_log = -1;
    if (s_const_log < 0) s_const_log = getenv("RSX_CONST_LOG") != NULL ? 1 : 0;
    if (!s_const_log && inc) {
        if (m0 == 0x1EFCu && count <= 33u) {
            const u32 base_slot = eng_be32(be_words);
            g.rsx.regs[0x1EFCu >> 2] = base_slot;
            g.rsx.seen[0x1EFCu >> 2]++;
            const u32 wcount = count - 1u;
            const u32 dst_word = base_slot * 4u;
            const u32 max_words = RSX_DSP_NUM_CONSTANTS * 4u;
            const u32 copy_n = (dst_word < max_words)
                ? ((dst_word + wcount <= max_words) ? wcount : (max_words - dst_word)) : 0u;
            u32* dst = &g.rsx.constants[0][0] + dst_word;
            if (copy_n) {
                eng_copy_be32_words(dst, be_words + 4u, copy_n);
                memcpy(&g.rsx.regs[0x1F00u >> 2], dst, (size_t)copy_n * 4u);
                const u32 s0 = base_slot < RSX_DSP_NUM_CONSTANTS ? base_slot : (RSX_DSP_NUM_CONSTANTS - 1u);
                const u32 s1 = (dst_word + copy_n - 1u) >> 2;
                const u32 b0 = s0 >> 3;
                const u32 b1 = (s1 < RSX_DSP_NUM_CONSTANTS ? s1 : (RSX_DSP_NUM_CONSTANTS - 1u)) >> 3;
                u64 dm = (~0ull << b0);
                if (b1 < 63u) dm &= (1ull << (b1 + 1u)) - 1ull;
                g.rsx.const_dirty_mask |= dm;
                g.rsx.const_gen++;
            }
            for (u32 i = copy_n; i < wcount; i++)
                g.rsx.regs[(0x1F00u >> 2) + i] = eng_be32(be_words + (size_t)(i + 1u) * 4u);
            for (u32 i = 0u; i < wcount; i++)
                g.rsx.seen[(0x1F00u >> 2) + i]++;
            return;
        }
        if (m0 >= 0x1F00u && m0 < 0x1F80u && ((m0 - 0x1F00u) >> 2) + count <= 32u) {
            const u32 word0 = (m0 - 0x1F00u) >> 2;
            const u32 dst_word = g.rsx.regs[0x1EFCu >> 2] * 4u + word0;
            const u32 max_words = RSX_DSP_NUM_CONSTANTS * 4u;
            const u32 copy_n = (dst_word < max_words)
                ? ((dst_word + count <= max_words) ? count : (max_words - dst_word)) : 0u;
            u32* dst = &g.rsx.constants[0][0] + dst_word;
            const u32 r0 = m0 >> 2;
            if (copy_n) {
                eng_copy_be32_words(dst, be_words, copy_n);
                memcpy(&g.rsx.regs[r0], dst, (size_t)copy_n * 4u);
                const u32 s0 = dst_word >> 2;
                const u32 s1 = (dst_word + copy_n - 1u) >> 2;
                const u32 b0 = (s0 < RSX_DSP_NUM_CONSTANTS ? s0 : (RSX_DSP_NUM_CONSTANTS - 1u)) >> 3;
                const u32 b1 = (s1 < RSX_DSP_NUM_CONSTANTS ? s1 : (RSX_DSP_NUM_CONSTANTS - 1u)) >> 3;
                u64 dm = (~0ull << b0);
                if (b1 < 63u) dm &= (1ull << (b1 + 1u)) - 1ull;
                g.rsx.const_dirty_mask |= dm;
                g.rsx.const_gen++;
            }
            for (u32 i = copy_n; i < count; i++)
                g.rsx.regs[r0 + i] = eng_be32(be_words + (size_t)i * 4u);
            for (u32 i = 0u; i < count; i++)
                g.rsx.seen[r0 + i]++;
            return;
        }
        if (m0 >= 0x0B80u && m0 < 0x0C00u && ((m0 - 0x0B80u) >> 2) + count <= 32u) {
            const u32 lane0 = ((m0 - 0x0B80u) >> 2) & 3u;
            u32* load = &g.rsx.regs[0x1E9Cu >> 2];
            const u32 pos0 = (*load) * 4u + lane0;
            const u32 copy_n = (pos0 < RSX_DSP_VP_WORDS)
                ? ((pos0 + count <= RSX_DSP_VP_WORDS) ? count : (RSX_DSP_VP_WORDS - pos0)) : 0u;
            u32* dst = g.rsx.vp + pos0;
            const u32 r0 = m0 >> 2;
            if (copy_n) {
                eng_copy_be32_words(dst, be_words, copy_n);
                memcpy(&g.rsx.regs[r0], dst, (size_t)copy_n * 4u);
                g.rsx.vp_gen++;
            }
            for (u32 i = copy_n; i < count; i++)
                g.rsx.regs[r0 + i] = eng_be32(be_words + (size_t)i * 4u);
            for (u32 i = 0u; i < count; i++)
                g.rsx.seen[r0 + i]++;
            *load += (lane0 + count) >> 2;
            return;
        }
    }
    if ((inc || count == 1u) && method_full < 0xE000u && count) {
        const u32 endm = m0 + (count - 1u) * 4u;
        const u32 r0 = m0 >> 2;
        if (m0 == 0x0100u || m0 == 0x1800u || (m0 >= 0x1710u && endm <= 0x171Cu)) {
            if (count == 1u) {
                g.rsx.regs[r0] = eng_be32(be_words);
                g.rsx.seen[r0]++;
                return;
            }
            eng_copy_be32_words(&g.rsx.regs[r0], be_words, count);
            for (u32 i = 0u; i < count; i++) g.rsx.seen[r0 + i]++;
            return;
        }
        if (m0 == 0x1808u && count == 1u) {
            const u32 arg = eng_be32(be_words);
            g.rsx.regs[0x1808u >> 2] = arg;
            g.rsx.seen[0x1808u >> 2]++;
            if (arg) {
                g.rsx.in_begin_end = 1;
                g.rsx.current_primitive = arg;
                g.rsx.inline_len = 0;
                sink_begin(NULL, &g.rsx, arg);
            } else {
                g.rsx.in_begin_end = 0;
                if (g.rsx.inline_len)
                    sink_inline_array(NULL, &g.rsx, g.rsx.inline_data, g.rsx.inline_len);
                g.rsx.inline_len = 0;
                sink_end(NULL, &g.rsx);
            }
            return;
        }
        if (m0 == 0x1814u && count == 1u) {
            const u32 arg = eng_be32(be_words);
            g.rsx.regs[0x1814u >> 2] = arg;
            g.rsx.seen[0x1814u >> 2]++;
            sink_draw_arrays(NULL, &g.rsx, arg & 0xFFFFFFu, (arg >> 24) + 1u);
            return;
        }
        if (m0 == 0x1824u && count == 1u) {
            const u32 arg = eng_be32(be_words);
            g.rsx.regs[0x1824u >> 2] = arg;
            g.rsx.seen[0x1824u >> 2]++;
            sink_draw_index(NULL, &g.rsx, arg & 0xFFFFFFu, (arg >> 24) + 1u);
            return;
        }
        if ((m0 >= 0x1680u && endm < 0x16C0u) ||
            (m0 >= 0x1740u && endm < 0x1780u) ||
            (m0 >= 0x1738u && endm <= 0x173Cu) ||
            (m0 >= 0x0A00u && endm < 0x0A40u) ||
            (m0 >= 0x08C0u && endm <= 0x08C4u) ||
            (m0 >= 0x181Cu && endm <= 0x1820u) ||
            (m0 >= 0x1C00u && endm < 0x1D00u) ||
            (m0 == 0x08E4u && endm == 0x08E4u) ||
            (m0 == 0x1D60u && endm == 0x1D60u) ||
            (m0 == 0x1EA0u && endm == 0x1EA0u) ||
            (m0 == 0x1478u && endm == 0x1478u) ||
            (m0 == 0x1FECu && endm == 0x1FECu) ||
            (m0 == 0x1FF8u && endm == 0x1FF8u)) {
            eng_copy_be32_words(&g.rsx.regs[r0], be_words, count);
            for (u32 i = 0u; i < count; i++) g.rsx.seen[r0 + i]++;
            return;
        }
        if (m0 >= 0x1840u && endm < 0x1880u) {
            u32 unit = (m0 - 0x1840u) >> 2;
            int any_changed = 0;
            for (u32 i = 0u; i < count; i++, unit++) {
                const u32 v = eng_be32(be_words + (size_t)i * 4u);
                if (g.rsx.regs[r0 + i] != v) {
                    g.rsx.regs[r0 + i] = v;
                    g.decoded_textures_valid &= ~(1u << unit);
                    any_changed = 1;
                }
                g.rsx.seen[r0 + i]++;
            }
            if (any_changed) {
                g.tex_meta_valid = 0;
                g.tex_meta_gen++;
            }
            return;
        }
        if ((m0 >= 0x0300u && endm < 0x03B8u) ||
            (m0 >= 0x0A60u && endm < 0x0A80u) ||
            (m0 >= 0x1D78u && endm <= 0x1D88u) ||
            (m0 >= 0x1FF0u && endm <= 0x1FF4u)) {
            int any_changed = 0;
            for (u32 i = 0u; i < count; i++) {
                const u32 v = eng_be32(be_words + (size_t)i * 4u);
                if (g.rsx.regs[r0 + i] != v) {
                    g.rsx.regs[r0 + i] = v;
                    any_changed = 1;
                    if (m0 + i * 4u == M_COLOR_MASK) g.target_cache_valid = 0;
                }
                g.rsx.seen[r0 + i]++;
            }
            if (any_changed) {
                g.rs_valid = 0;
                g.rs_gen++;
            }
            return;
        }
        if (m0 >= 0x1A00u && endm < 0x1C00u &&
            ((m0 - 0x1A00u) >> 5) == ((endm - 0x1A00u) >> 5)) {
            const u32 unit = (m0 - 0x1A00u) >> 5;
            const u32 reg0 = (m0 - 0x1A00u) & 0x1Cu;
            int any_changed = 0, meta_changed = 0;
            for (u32 i = 0u; i < count; i++) {
                const u32 v = eng_be32(be_words + (size_t)i * 4u);
                if (g.rsx.regs[r0 + i] != v) {
                    any_changed = 1;
                    const u32 r = reg0 + i * 4u;
                    if (r != 0x00u && r != 0x1Cu) meta_changed = 1;
                    g.rsx.regs[r0 + i] = v;
                }
                g.rsx.seen[r0 + i]++;
            }
            if (any_changed) {
                g.decoded_textures_valid &= ~(1u << unit);
                g.tex_meta_valid = 0;
                if (meta_changed) g.tex_meta_gen++;
            }
            return;
        }
    }

    if (!inc && method_full < 0xE000u && m0 == 0x1814u && count) {
        const u32 r0 = 0x1814u >> 2;
        u32 last_arg = g.rsx.regs[r0];
        g.rsx.seen[r0] += count;
        for (u32 i = 0u; i < count; i++) {
            last_arg = eng_be32(be_words + (size_t)i * 4u);
            sink_draw_arrays(NULL, &g.rsx, last_arg & 0xFFFFFFu, (last_arg >> 24) + 1u);
        }
        g.rsx.regs[r0] = last_arg;
        return;
    }
    if (!inc && method_full < 0xE000u && m0 == 0x1824u && count) {
        const u32 r0 = 0x1824u >> 2;
        u32 last_arg = g.rsx.regs[r0];
        g.rsx.seen[r0] += count;
        for (u32 i = 0u; i < count; i++) {
            last_arg = eng_be32(be_words + (size_t)i * 4u);
            sink_draw_index(NULL, &g.rsx, last_arg & 0xFFFFFFu, (last_arg >> 24) + 1u);
        }
        g.rsx.regs[r0] = last_arg;
        return;
    }

    if (!inc) {
        for (u32 i = 0; i < count; i++) {
            const u32 arg = eng_be32(be_words + (size_t)i * 4u);
            eng_method_pre_invalidate(m0, arg);
            rsx_dispatch_method(&g.rsx, m0, arg);
        }
    } else {
        for (u32 i = 0; i < count; i++) {
            const u32 mi = method_full + i * 4u;
            const u32 m = (mi >= 0xE000u) ? (mi & 0xFFFCu) : (mi & 0x1FFCu);
            const u32 arg = eng_be32(be_words + (size_t)i * 4u);
            eng_method_pre_invalidate(m, arg);
            rsx_dispatch_method(&g.rsx, m, arg);
        }
    }
}

void rsx_draw_engine_set_display_buffer(u32 buffer_id, u32 location, u32 offset,
                                        u32 pitch, u32 width, u32 height)
{
    if (buffer_id >= 8) return;
    eng_display_buffer* d = &g.display_buffers[buffer_id];
    d->location = location;
    d->offset = offset;
    d->pitch = pitch;
    d->width = width;
    d->height = height;
    d->valid = width && height;
}

void rsx_draw_engine_flush(void)
{
    if (g.ready && g.be->submit_and_wait)
        g.be->submit_and_wait(g.be->user, RSX_BE_FLUSH_GUEST_REFERENCE);
}

void rsx_draw_engine_present(void)
{
    /* A host that drives the flip itself gets whichever buffer the guest's
     * own last flip named, and display buffer 0 before there has been one:
     * a runner that both consumes 0xE944 and calls here would otherwise
     * re-present a double-buffered title's OTHER scanout. Presenting twice is
     * harmless either way -- the engine never clears the surface, so a second
     * present just blits the same image again (PS3RECOMP_RSX_SINGLE_PRESENT
     * skips it). */
    if (eng_single_present() && s_flip_presented) {
        s_flip_presented = 0;
        if (++s_single_present_skipped % 600ull == 0)
            fprintf(stderr, "[rsx engine] single present: %llu host re-presents skipped\n",
                    s_single_present_skipped);
        return;
    }
    eng_present(g.last_flip_buffer);
}

void rsx_draw_engine_present_buffer(u32 buffer_id)
{
    g.last_flip_buffer = buffer_id & 7u;
    s_eng_flip_serial++;
    eng_present(g.last_flip_buffer);
}

void rsx_draw_engine_note_flip(u32 buffer_id)
{
    g.last_flip_buffer = buffer_id & 7u;
    s_eng_flip_serial++;
}

u32 rsx_draw_engine_guest_draws(void)
{
    return g.last_guest_draws;
}

u32 rsx_draw_engine_readback_center(void)
{
    if (!g.ready || !g.be->readback) return 0;
    const u32 slot = g.last_present_surface;
    if (slot >= g.n_surfaces) return 0;
    const eng_surface* s = &g.surfaces[slot];
    if (!s->handle || s->fmt != RSX_BE_FMT_R8G8B8A8 || !s->w || !s->h) return 0;
    u8 px[4] = { 0, 0, 0, 0 };
    g.be->readback(g.be->user, s->handle, s->w / 2u, s->h / 2u, 1, 1, px, 4);
    /* Decoded rows are R,G,B,A; the guest's own clear colour is A8R8G8B8, and
     * a host comparing the two wants them in the same order. */
    return ((u32)px[3] << 24) | ((u32)px[0] << 16) |
           ((u32)px[1] << 8)  |  (u32)px[2];
}
