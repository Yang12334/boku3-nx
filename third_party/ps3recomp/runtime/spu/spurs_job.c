/* spurs_job.c — stage and enter a SPURS jobchain job the way Sony's jm2 does.
 *
 * A job binary is not an SPU ELF and not a policy module: it is a raw image
 * built by the SDK's job_elf-to-bin, linked against Sony's job_start_w_crt.o.
 * That CRT is what every job entry actually runs first — it saves r3/r4, runs
 * the ctors, and calls
 *
 *     void cellSpursJobMain2(CellSpursJobContext2 *jobContext,   // r3
 *                            CellSpursJob256      *job);         // r4
 *
 * (target/spu/include/cell/spurs/job_chain.h). Both are LOCAL STORE pointers,
 * so the manager must have laid the whole working set out in LS before entry.
 * Entering a job without that context is what left LBP's job parked with zero
 * DMA traffic: it reads its ioBuffer pointer out of a zeroed context and stalls.
 *
 * The layout is pinned by _cellSpursCheckJob() in
 * target/common/include/cell/spurs/job_descriptor.h, which sums the exact LS a
 * job consumes. For a jobchain it runs with align = 1024, isScratchStackUnified
 * = 1, maxUsableMemorySize = CELL_SPURS_MAX_SIZE_JOB_MEMORY (234 KB):
 *
 *     align1024(sizeBinary<<4)                                   binary + bss
 *   + align1024(sizeInOrInOut)                                   ioBuffer
 *   + align1024(sizeOut)                                         oBuffer
 *   + align1024((sizeScratch<<4) + (sizeStack ? sizeStack<<4 : 8192))
 *                                                                scratch + stack
 *   + per cache entry: align1024(size)                           cacheBuffer[0..3]
 *
 * We reproduce that arithmetic rather than invent a layout, so a job that
 * range-checks its own buffers sees what it would on hardware.
 *
 * Load address: the job binary is position-independent (job_start_w_crt derives
 * its load delta with a brsl-to-next / subtract-link-time-address idiom), so jm2
 * may place it anywhere. We place it at LS 0 — the lifted C is keyed to
 * link-time addresses, which makes the delta zero and the lifted branch targets
 * exact.
 */

#include "spu_coherency.h"
#include "spu_workload.h"
#include "spu_context.h"

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "ps3emu/log_first.h"
#include "ps3emu/ps3_env_once.h"   /* ps3_env_once: each switch looked up once */

static inline uint64_t spurs_now_ns(void)
{
#if defined(_WIN32)
    return 0;
#elif defined(__SWITCH__) && defined(__aarch64__)
    uint64_t tick;
    __asm__ __volatile__("mrs %x[data], cntpct_el0" : [data] "=r"(tick));
    return (tick * 625ull) / 12ull;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
#endif
}

extern uint8_t* vm_base;
extern int spu_run_with_halt(void (*)(spu_context*), spu_context*);

/* ---- guest reads (big-endian) ------------------------------------------ */
static uint32_t g32(uint32_t ea)
{
    const uint8_t* p = vm_base + ea;
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  | (uint32_t)p[3];
}
static uint16_t g16(uint32_t ea)
{
    const uint8_t* p = vm_base + ea;
    return (uint16_t)(((uint32_t)p[0] << 8) | (uint32_t)p[1]);
}
static uint64_t g64(uint32_t ea)
{
    return ((uint64_t)g32(ea) << 32) | (uint64_t)g32(ea + 4);
}

/* ---- local-store writes (big-endian) ----------------------------------- */
static void ls32(uint8_t* ls, uint32_t o, uint32_t v)
{
    ls[o] = (uint8_t)(v >> 24); ls[o+1] = (uint8_t)(v >> 16);
    ls[o+2] = (uint8_t)(v >> 8); ls[o+3] = (uint8_t)v;
}
static void ls16(uint8_t* ls, uint32_t o, uint16_t v)
{
    ls[o] = (uint8_t)(v >> 8); ls[o+1] = (uint8_t)v;
}

/* CellSpursJobHeader, 48 B — job_descriptor.h */
enum {
    JH_EA_BINARY           = 0x00,   /* be u64; low bit = CACHE_INHIBIT flag */
    JH_SIZE_BINARY         = 0x08,   /* be u16; bytes >> 4                   */
    JH_SIZE_DMA_LIST       = 0x0A,   /* be u16; input list size in BYTES     */
    JH_EA_HIGH_INPUT       = 0x0C,
    JH_USE_INOUT_BUFFER    = 0x10,
    JH_SIZE_IN_OR_INOUT    = 0x14,
    JH_SIZE_OUT            = 0x18,
    JH_SIZE_STACK          = 0x1C,   /* be u16; quadwords */
    JH_SIZE_SCRATCH        = 0x1E,   /* be u16; quadwords */
    JH_EA_HIGH_CACHE       = 0x20,
    JH_SIZE_CACHE_DMA_LIST = 0x24,   /* be u32; bytes */
    JH_JOB_TYPE            = 0x2C,
    JH_SIZE                = 0x30,
};

/* CellSpursJobContext2, 48 B — job_context_types.h. SPU pointers are 32-bit LS
 * offsets and the struct lives in local store, so every field is big-endian. */
enum {
    JC_IO_BUFFER          = 0x00,
    JC_CACHE_BUFFER       = 0x04,   /* void *cacheBuffer[4] */
    JC_SIZE_JOB_DESC      = 0x14,   /* sizeJobDescriptor:4 + pad:28 */
    JC_NUM_IO_BUFFER      = 0x18,
    JC_NUM_CACHE_BUFFER   = 0x1A,
    JC_O_BUFFER           = 0x1C,
    JC_S_BUFFER           = 0x20,
    JC_DMA_TAG            = 0x24,
    JC_EA_JOB_DESCRIPTOR  = 0x28,   /* be u64 */
    JC_SIZE               = 0x30,
};

#define ALIGN1024(x)  (((x) + 1023u) & ~1023u)
#define JOB_DMA_TAG   20u          /* "one of: {20,21}" — job_context_types.h */
#define JOB_STACK_DEFAULT 8192u    /* _cellSpursCheckJob's sizeStack==0 default */

/* Local store of the most recent job, kept alive past the run.
 *
 * A title can poll the SPU that runs a job chain with sys_spu_thread_read_LS,
 * identifying it by the CHAIN HANDLE rather than an lv2 thread id -- Tokyo
 * Jungle reads its bus counts that way, 45k polls of offset 0 in a 45 s run.
 * The job context is a stack local, so by the time the PPU looks there is
 * nothing to read and every poll fails. Retain the store and let the syscall
 * resolve a chain handle to it. */
static uint8_t  s_job_ls[SPU_LS_SIZE];
static int      s_job_ls_valid;
static volatile int s_job_ls_lock = 0;
uint32_t        g_spurs_job_ls_handle;   /* set by the chain walker */

const uint8_t* spurs_job_ls_for_handle(uint32_t handle)
{
    uint32_t cur = __atomic_load_n(&g_spurs_job_ls_handle, __ATOMIC_RELAXED);
    if (!__atomic_load_n(&s_job_ls_valid, __ATOMIC_ACQUIRE) || !handle || handle != cur) return 0;
    return s_job_ls;
}

/* Last outbound mailbox posted by a finished job (see below). */
/* THREAD-LOCAL. A job's answer is read back by the completion event that
 * follows it, and jc_execute signals immediately after each job -- but the walk
 * runs on whichever guest thread drives the chain, and more than one can be in
 * flight. As plain globals these were clobbered between a job finishing and its
 * own completion being pushed, so a query could be answered with an unrelated
 * job's mailbox. Per-thread keeps each job paired with its own answer. */
/* __declspec(thread) for MSVC only: MinGW GCC ignores it, which would make
 * these process-wide. spurs_job.c and cellSpurs.c must agree. */
#if defined(_MSC_VER)
#  define SPURS_JOB_TLS __declspec(thread)
#else
#  define SPURS_JOB_TLS __thread
#endif
SPURS_JOB_TLS uint32_t g_spurs_job_mbox, g_spurs_job_mbox_intr;
/* The command this job ran, read from its own command block. Only a query
 * expects an answer back through the completion event. */
SPURS_JOB_TLS uint32_t g_spurs_job_cmd;
SPURS_JOB_TLS int g_spurs_job_mbox_valid;
extern SPURS_JOB_TLS int g_spurs_job_user_event_sent;
/* The SPU number a job sees (cellSpursGetCurrentSpuId, kernel LS 0x1C8). A host
 * thread that runs jobs concurrently with others must claim its own: titles
 * key per-SPU resources on it (Edge output rings, one RSX label per SPU), and
 * two jobs that both think they are SPU 0 corrupt each other's ring. */
SPURS_JOB_TLS uint32_t g_spurs_job_spu_num;
void spurs_job_set_spu_num(uint32_t n) { g_spurs_job_spu_num = n; }

typedef struct spurs_tls_job_ctx {
    spu_context ctx;
    int in_use;
} spurs_tls_job_ctx;
static SPURS_JOB_TLS spurs_tls_job_ctx* s_tls_job_ctx = NULL;

static uint64_t s_spurs_perf_jobs = 0;
static uint64_t s_spurs_perf_ns = 0;
static uint64_t s_spurs_perf_prep_ns = 0;
static uint64_t s_spurs_perf_exec_ns = 0;
static uint64_t s_spurs_perf_rel_ns = 0;
static uint64_t s_spurs_perf_last_ns = 0;
#define SPURS_PERF_IMG_SLOTS 256u
static uint64_t s_spurs_img_calls[SPURS_PERF_IMG_SLOTS];
static uint64_t s_spurs_img_ns[SPURS_PERF_IMG_SLOTS];

typedef int (*spurs_fast_job_hook_fn)(int image_id, uint32_t job_ea, uint32_t job_desc_size);
static spurs_fast_job_hook_fn s_fast_job_hook = NULL;

void spurs_job_register_fast_hook(spurs_fast_job_hook_fn fn)
{
    __atomic_store_n(&s_fast_job_hook, fn, __ATOMIC_RELEASE);
}

static void spurs_perf_record(int image_id, uint64_t job_t0_ns, uint64_t job_t1_ns,
                              uint64_t job_t2_ns, uint64_t job_now_ns)
{
    if (!job_now_ns) return;
    const uint64_t tot_ns = job_now_ns - job_t0_ns;
    const uint64_t prep_ns = (job_t1_ns >= job_t0_ns) ? (job_t1_ns - job_t0_ns) : 0;
    const uint64_t exec_ns = (job_t2_ns >= job_t1_ns) ? (job_t2_ns - job_t1_ns) : 0;
    const uint64_t rel_ns  = (job_now_ns >= job_t2_ns) ? (job_now_ns - job_t2_ns) : 0;
    const unsigned img_slot = (image_id >= 0 && image_id < (int)SPURS_PERF_IMG_SLOTS)
                              ? (unsigned)image_id : 0u;
    uint64_t jobs = __atomic_add_fetch(&s_spurs_perf_jobs, 1, __ATOMIC_RELAXED);
    __atomic_add_fetch(&s_spurs_perf_ns, tot_ns, __ATOMIC_RELAXED);
    __atomic_add_fetch(&s_spurs_perf_prep_ns, prep_ns, __ATOMIC_RELAXED);
    __atomic_add_fetch(&s_spurs_perf_exec_ns, exec_ns, __ATOMIC_RELAXED);
    __atomic_add_fetch(&s_spurs_perf_rel_ns, rel_ns, __ATOMIC_RELAXED);
    __atomic_add_fetch(&s_spurs_img_calls[img_slot], 1, __ATOMIC_RELAXED);
    __atomic_add_fetch(&s_spurs_img_ns[img_slot], tot_ns, __ATOMIC_RELAXED);
    uint64_t prev = __atomic_load_n(&s_spurs_perf_last_ns, __ATOMIC_RELAXED);
    if (!prev) {
        __atomic_compare_exchange_n(&s_spurs_perf_last_ns, &prev, job_now_ns, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
    } else if ((jobs & 0x3Fu) == 0u && job_now_ns - prev >= 1000000000ull) {
        if (__atomic_compare_exchange_n(&s_spurs_perf_last_ns, &prev, job_now_ns, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            uint64_t jc = __atomic_exchange_n(&s_spurs_perf_jobs, 0, __ATOMIC_RELAXED);
            uint64_t jns = __atomic_exchange_n(&s_spurs_perf_ns, 0, __ATOMIC_RELAXED);
            uint64_t pns = __atomic_exchange_n(&s_spurs_perf_prep_ns, 0, __ATOMIC_RELAXED);
            uint64_t ens = __atomic_exchange_n(&s_spurs_perf_exec_ns, 0, __ATOMIC_RELAXED);
            uint64_t rns = __atomic_exchange_n(&s_spurs_perf_rel_ns, 0, __ATOMIC_RELAXED);
            uint64_t c_snap[SPURS_PERF_IMG_SLOTS], n_snap[SPURS_PERF_IMG_SLOTS];
            for (unsigned k = 0; k < SPURS_PERF_IMG_SLOTS; k++) {
                c_snap[k] = __atomic_exchange_n(&s_spurs_img_calls[k], 0, __ATOMIC_RELAXED);
                n_snap[k] = __atomic_exchange_n(&s_spurs_img_ns[k], 0, __ATOMIC_RELAXED);
            }
            int top_idx[4] = { -1, -1, -1, -1 };
            for (int t = 0; t < 4; t++) {
                int best = -1;
                for (unsigned k = 0; k < SPURS_PERF_IMG_SLOTS; k++) {
                    if (!c_snap[k]) continue;
                    int used = 0;
                    for (int u = 0; u < t; u++) if (top_idx[u] == (int)k) used = 1;
                    if (used) continue;
                    if (best < 0 || n_snap[k] > n_snap[best]) best = (int)k;
                }
                top_idx[t] = best;
            }
            fprintf(stderr, "[PERF-SPURS] jobs=%llu spurs_ms=%.1f (prep=%.1f exec=%.1f rel=%.1f) top:",
                    (unsigned long long)jc, (double)jns / 1000000.0,
                    (double)pns / 1000000.0, (double)ens / 1000000.0, (double)rns / 1000000.0);
            for (int t = 0; t < 4 && top_idx[t] >= 0; t++) {
                int id = top_idx[t];
                fprintf(stderr, " img%d=%llux%.1fms", id,
                        (unsigned long long)c_snap[id], (double)n_snap[id] / 1000000.0);
            }
            fputc('\n', stderr);
        }
    }
}

int spu_run_spurs_job(spu_lifted_entry_fn entry, int image_id,
                      uint32_t job_ea, uint32_t job_desc_size)
{
    if (!entry || !job_ea) return -1;
    const uint64_t job_t0_ns = spurs_now_ns();

    {
        spurs_fast_job_hook_fn hook = __atomic_load_n(&s_fast_job_hook, __ATOMIC_ACQUIRE);
        if (hook && hook(image_id, job_ea, job_desc_size)) {
            g_spurs_job_user_event_sent = 0;
            g_spurs_job_mbox = 0;
            g_spurs_job_mbox_intr = 0;
            g_spurs_job_mbox_valid = 0;
            g_spurs_job_cmd = 0;
            const uint64_t job_now_ns = spurs_now_ns();
            spurs_perf_record(image_id, job_t0_ns, job_t0_ns, job_now_ns, job_now_ns);
            return 0;
        }
    }

    /* ---- descriptor ---------------------------------------------------- */
    uint32_t ea_bin   = (uint32_t)(g64(job_ea + JH_EA_BINARY) & ~1ull);
    uint32_t size_bin = (uint32_t)g16(job_ea + JH_SIZE_BINARY) << 4;
    uint32_t n_dma    = (uint32_t)g16(job_ea + JH_SIZE_DMA_LIST) / 8u;
    uint32_t use_io   = g32(job_ea + JH_USE_INOUT_BUFFER);
    uint32_t size_io  = g32(job_ea + JH_SIZE_IN_OR_INOUT);
    uint32_t size_out = g32(job_ea + JH_SIZE_OUT);
    uint32_t size_stk = (uint32_t)g16(job_ea + JH_SIZE_STACK) << 4;
    uint32_t size_scr = (uint32_t)g16(job_ea + JH_SIZE_SCRATCH) << 4;
    uint32_t n_cache  = g32(job_ea + JH_SIZE_CACHE_DMA_LIST) / 8u;

    if (n_cache > 4) n_cache = 4;                    /* jm2 caps at 4 */
    if (!size_stk) size_stk = JOB_STACK_DEFAULT;
    if (!size_bin || size_bin > SPU_LS_SIZE) {
        fprintf(stderr, "[spurs-job] job 0x%08X: bad sizeBinary=%u -- not run\n",
                job_ea, size_bin);
        return -1;
    }

    spurs_tls_job_ctx* slot = s_tls_job_ctx;
    int heap_fallback = 0;
    if (!slot) {
        slot = (spurs_tls_job_ctx*)calloc(1, sizeof(spurs_tls_job_ctx));
        if (!slot) return -1;
        s_tls_job_ctx = slot;
    } else if (slot->in_use) {
        slot = (spurs_tls_job_ctx*)calloc(1, sizeof(spurs_tls_job_ctx));
        if (!slot) return -1;
        heap_fallback = 1;
    }
    slot->in_use = 1;
    spu_context* ctx = &slot->ctx;
    /* Reset registers and control/channel state without memsetting the 256 KB ls_store. */
    memset(ctx->gpr, 0, sizeof(ctx->gpr));
    memset(&ctx->ls, 0, sizeof(*ctx) - offsetof(spu_context, ls));
    ctx->ls       = ctx->ls_store;
#if defined(__ARM_NEON)
    ctx->ls_q     = (uint32x4_t*)ctx->ls_store;
#endif
    ctx->mfc.tag_completed = 0xFFFFFFFFu;
    ctx->mfc_inited = 1;
    ctx->spu_id   = 0x02000100u + g_spurs_job_spu_num;
    ctx->status   = SPU_STATUS_STOPPED;
    ctx->image_id = image_id;
    uint8_t* ls = ctx->ls;

    /* ---- binary at LS 0 (PIC, so delta 0 keeps the lifted addresses) ---- */
    memcpy(ls, vm_base + ea_bin, size_bin);

    /* ---- regions, following _cellSpursCheckJob's own arithmetic --------- */
    uint32_t p         = ALIGN1024(size_bin);
    if (p > size_bin && p <= SPU_LS_SIZE)
        memset(ls + size_bin, 0, p - size_bin);
    /* Same rule as the scratch pointer: these are REGION BASES and stay valid
     * when the region is empty. NULL invites the job to dereference 0 -- and
     * since the job binary loads at LS 0, reading through a null base returns
     * the job's OWN INSTRUCTION WORDS. That is exactly what Tokyo Jungle's
     * wedged jobs were doing: each spun DMAing to the word at offset 0x64 of
     * its own image, which is why the addresses were misaligned and looked
     * like floats -- they were opcodes. */
    uint32_t io_ls     = p;                p += ALIGN1024(size_io);
    uint32_t out_ls    = p;                p += ALIGN1024(size_out);
    if (use_io && !out_ls) out_ls = io_ls;    /* in-out: output shares ioBuffer */
    uint32_t ss_size   = ALIGN1024(size_scr + size_stk);
    /* The scratch pointer is the BASE OF THE SCRATCH+STACK BLOCK, and it is
     * valid even when sizeScratch is 0 -- a zero-length buffer still has an
     * address. Handing the job a NULL here meant it dereferenced 0 and read
     * ITS OWN CODE as data: every wedged job in Tokyo Jungle was loading a
     * word from LS 0x64 and using that SPU instruction word as a DMA address,
     * which is why the addresses looked like misaligned floats. */
    uint32_t s_ls      = p;
    uint32_t stack_top = p + ss_size;
    p += ss_size;

    /* ---- cache-hinted read-only inputs ---------------------------------- */
    uint32_t dma_base   = job_ea + JH_SIZE;          /* input list ... */
    uint32_t cache_base = dma_base + n_dma * 8u;     /* ... then cache list */
    uint32_t cache_ls[4] = { 0, 0, 0, 0 };
    for (uint32_t i = 0; i < n_cache; i++) {
        uint64_t e   = g64(cache_base + i * 8u);
        uint32_t sz  = (uint32_t)(e >> 32);
        uint32_t eal = (uint32_t)e;
        if (!sz || !eal) continue;
        if (p + sz > SPU_LS_SIZE) break;
        cache_ls[i] = p;
        memcpy(ls + p, vm_base + eal, sz);
        uint32_t pad_end = ALIGN1024(sz);
        if (p + pad_end <= SPU_LS_SIZE && pad_end > sz)
            memset(ls + p + sz, 0, pad_end - sz);
        p += pad_end;
    }

    /* ---- input DMA list -> ioBuffer, each entry 16-byte aligned ---------- */
    uint32_t io_cur = io_ls, io_used = 0;
    for (uint32_t i = 0; i < n_dma; i++) {
        uint64_t e   = g64(dma_base + i * 8u);
        uint32_t sz  = (uint32_t)((e >> 32) & 0x7FFFu);
        uint32_t eal = (uint32_t)e;
        if (!sz || !eal) continue;
        if (!io_ls || io_cur + sz > SPU_LS_SIZE) break;
        memcpy(ls + io_cur, vm_base + eal, sz);
        uint32_t asz = (sz + 15u) & ~15u;
        if (asz > sz && io_cur + asz <= SPU_LS_SIZE)
            memset(ls + io_cur + sz, 0, asz - sz);
        io_cur  += asz;
        io_used += asz;
    }

    /* Zero unused tail of ioBuffer + oBuffer; scratch & stack are uninitialized on PS3 SPURS jm2,
     * except zeroing the top 64-byte caller frame at stack_top so initial LR/backchain read 0. */
    uint32_t io_zero_end = (s_ls < SPU_LS_SIZE) ? s_ls : SPU_LS_SIZE;
    if (io_cur < io_zero_end)
        memset(ls + io_cur, 0, io_zero_end - io_cur);
    if (stack_top >= 64u && stack_top <= SPU_LS_SIZE)
        memset(ls + stack_top - 64u, 0, 64u);

    /* ---- context + descriptor, parked above the job's memory region ------
     * jm2 keeps these in its own bss (outside job memory); we load the job at
     * LS 0, so the top of LS is the equivalent free space. */
    uint32_t desc_ls = SPU_LS_SIZE - 0x400;     /* descriptors are <= 1024 B */
    uint32_t ctx_ls  = desc_ls - 0x80;          /* 128 B for SDK 1.x CellSpursJobContext / JobContext2 */
    uint32_t dsz     = job_desc_size ? job_desc_size : 256u;
    if (dsz > 0x400) dsz = 0x400;
    memset(ls + ctx_ls, 0, 0x80u);
    if (dsz < 0x400u)
        memset(ls + desc_ls + dsz, 0, 0x400u - dsz);
    if (p > ctx_ls)
        fprintf(stderr, "[spurs-job] job 0x%08X: WARNING regions reach 0x%X, "
                        "past the context at 0x%X\n", job_ea, p, ctx_ls);
    memcpy(ls + desc_ls, vm_base + job_ea, dsz);

    ls32(ls, ctx_ls + JC_IO_BUFFER, io_ls);
    for (int i = 0; i < 4; i++)
        ls32(ls, ctx_ls + JC_CACHE_BUFFER + (uint32_t)i * 4u, cache_ls[i]);
    /* sizeJobDescriptor:4 is the first bitfield of a big-endian u32, so it
     * occupies the TOP 4 bits. 0 means 64 bytes, otherwise n*128. */
    /* The low 28 bits are not padding to a "JOBCRT Ver13" crt (WWS/Edge jobs,
     * Twisted Metal's JobQueue jobs): jm2 parks an LS pointer to its kernel
     * block there, and the crt returns 0x80410A11 and STOPs before main when
     * it is 0 -- so the job never runs and never clears its completion
     * counter. Hand it the free 16 bytes after the context (zeroed); the crt
     * only stashes the pointer and clears the field again. */
    uint32_t jm_iface = memcmp(ls + 0x30, "JOBCRT Ver13", 12) == 0 ? ctx_ls + 0x30 : 0;
    /* The same crt also reads the SPURS kernel context with ABSOLUTE loads
     * (lqa): spuNum at 0x1C8 (cellSpursGetCurrentSpuId), the trace buffer at
     * 0x210, a trace-enable byte at 0x175. On hardware the kernel owns
     * 0x100-0x2FF; here the job is loaded at 0, so those reads returned the
     * job's own instruction words and it indexed per-SPU tables with an opcode
     * and halted. The lifted code never reads those bytes as data, so overlay
     * the kernel's view: SPU 0, our DMA tag, tracing off. */
    if (jm_iface) {
        memset(ls + 0x170, 0, 0x10);
        memset(ls + 0x1C0, 0, 0x10);
        ls32(ls, 0x1C8, g_spurs_job_spu_num);
        ls32(ls, 0x1CC, JOB_DMA_TAG);
        memset(ls + 0x210, 0, 0x10);
    }
    ls32(ls, ctx_ls + JC_SIZE_JOB_DESC,
         ((dsz == 64 ? 0u : (dsz / 128u) & 0xFu) << 28) | jm_iface);
    ls16(ls, ctx_ls + JC_NUM_IO_BUFFER,    (uint16_t)n_dma);
    ls16(ls, ctx_ls + JC_NUM_CACHE_BUFFER, (uint16_t)n_cache);
    ls32(ls, ctx_ls + JC_O_BUFFER, out_ls);
    ls32(ls, ctx_ls + JC_S_BUFFER, s_ls);
    ls32(ls, ctx_ls + JC_DMA_TAG,  JOB_DMA_TAG);
    ls32(ls, ctx_ls + JC_EA_JOB_DESCRIPTOR,     0);
    ls32(ls, ctx_ls + JC_EA_JOB_DESCRIPTOR + 4, job_ea);
    /* SDK 1.x CellSpursJobContext (128 B) tail fields (non-overlapping with JobContext2 0x00..0x3F):
     * Sony SGX and Job 1.0 binaries read sBuffer at +0x70 via `lqd $r2, 0x70($r3)`. */
    ls32(ls, ctx_ls + 0x6C, out_ls);
    ls32(ls, ctx_ls + 0x70, size_scr ? s_ls : 0u);
    ls32(ls, ctx_ls + 0x74, JOB_DMA_TAG);
    ls32(ls, ctx_ls + 0x78, 0);
    ls32(ls, ctx_ls + 0x7C, job_ea);

    { static int _n = 0;
      if (PS3_LOG_FIRST(_n, 4))
          fprintf(stderr,
              "[spurs-job] job 0x%08X: bin 0x%08X+%u -> LS 0 | io=0x%05X(%u, %u dma, %u used)"
              " out=0x%05X(%u) scratch=0x%05X(%u) stack_top=0x%05X(%u) cache=%u"
              " ctx=0x%05X desc=0x%05X(%u)\n",
              job_ea, ea_bin, size_bin, io_ls, size_io, n_dma, io_used,
              out_ls, size_out, s_ls, size_scr, stack_top, size_stk, n_cache,
              ctx_ls, desc_ls, dsz); }

    /* SPURS_JOB_DESCDUMP=1: hexdump the guest job descriptor. The SPU derives
     * its DMA and atomic EAs from these words, so when a job spins on a
     * lock-line address that is not backed, this is what to read first. */
    { static int _d = 0;
      if (ps3_env_once("SPURS_JOB_DESCDUMP") && PS3_LOG_FIRST(_d, 4)) {
          fprintf(stderr, "[spurs-job] desc @0x%08X (%u bytes):", job_ea, dsz);
          for (uint32_t o = 0; o < dsz && o < 128; o += 4) {
              if ((o & 31) == 0) fprintf(stderr, "\n    +%02X:", o);
              fprintf(stderr, " %08X", g32(job_ea + o));
          }
          fprintf(stderr, "\n");
          /* SPURS_JOB_DESCDUMP=2: follow plausible guest EAs in the job user
           * data (past JH_SIZE) and dump what they point at. The job reads its
           * parameters from there, so a wild DMA/atomic address usually
           * originates in one of these blocks. */
          if (atoi(ps3_env_once("SPURS_JOB_DESCDUMP")) >= 2) {
              for (uint32_t o = JH_SIZE; o < dsz && o < 128; o += 4) {
                  uint32_t v = g32(job_ea + o);
                  if (v < 0x10000u || v >= 0xD0000000u) continue;
                  fprintf(stderr, "[spurs-job]   user+0x%02X -> 0x%08X:", o, v);
                  for (uint32_t q = 0; q < 8; q++)
                      fprintf(stderr, " %08X", g32(v + q * 4));
                  fprintf(stderr, "\n");
              }
          }
      } }

    /* LBP job protocol probe (SPURS_JOB_DUMP): the game's one shared job binary
     * ("JOBCRT Ver13" crt + main @0x1570) reads a be u64 EA out of the
     * descriptor's USER DATA at +0x30, GETs a 128-byte command block from it,
     * then jump-tables on the command TYPE (word1 of the block, cases 0..5).
     * The header's input-DMA-list/io fields are legitimately zero for it. Dump
     * the user data + that command block so the bail path is attributable. */
    uint32_t dump_cmd = 0;
    if (ps3_env_once("SPURS_JOB_DUMP")) {
        uint64_t ud  = g64(job_ea + JH_SIZE);        /* desc+0x30 */
        uint32_t cmd = (uint32_t)ud;                 /* low word = EA */
        fprintf(stderr, "[spurs-job] job 0x%08X userdata: %016llX %016llX %016llX %016llX\n",
                job_ea, (unsigned long long)ud,
                (unsigned long long)g64(job_ea + JH_SIZE + 8),
                (unsigned long long)g64(job_ea + JH_SIZE + 16),
                (unsigned long long)g64(job_ea + JH_SIZE + 24));
        if (cmd && cmd < 0x50000000u) {
            dump_cmd = cmd;
            fprintf(stderr, "[spurs-job]   cmdblock @0x%08X:", cmd);
            for (int o = 0; o < 64; o += 4) {
                if ((o & 15) == 0) fprintf(stderr, "\n      +%02X:", o);
                fprintf(stderr, " %08X", g32(cmd + o));
            }
            fprintf(stderr, "\n");
            /* cmdblock+0x1C points at a 2048-byte WORK-ITEM table the type-0/1
             * handler GETs (pc=0x1A78) before entering its per-item worker with
             * count = cmdblock+0x24. Dump its head: all-zero means the game
             * never filled the items (upstream/ordering); real entries mean the
             * SPU worker mishandles them. */
            uint32_t tbl = g32(cmd + 0x1C);
            if (tbl && tbl < 0x50000000u) {
                fprintf(stderr, "[spurs-job]   worktable @0x%08X (n=%u):", tbl, g32(cmd + 0x24));
                for (int o = 0; o < 96; o += 4) {
                    if ((o & 15) == 0) fprintf(stderr, "\n      +%02X:", o);
                    fprintf(stderr, " %08X", g32(tbl + o));
                }
                fprintf(stderr, "\n");
            }
        }
        fflush(stderr);
    }

    /* ---- enter the job (staged directly in ctx.ls) -------------------- */
    /* SPU stack grows down. A function saves its link register in its
     * caller's frame, at 16($sp), so the entry's first store lands 16 bytes
     * above $sp. The cache buffers start right at stack_top: with $sp at
     * stack_top - 16 that save overwrote the first quadword of
     * cacheBuffer[0] (Twisted Metal's Edge jobs read their viewport there and
     * got width = height = 0). Leave the caller's 32-byte frame inside the
     * stack. */
    uint32_t sp = (stack_top - 32u) & ~15u;
    uint32_t stk_base = s_ls + size_scr;
    ctx->gpr[1]._u32[0] = sp;
    /* SPU ABI: word 1 of $sp holds available stack bytes for -mstack-check
     * guards (ai $sp,$sp,-N; xswd $t,$sp; heqi $t,-1). Leaving it 0 causes
     * jobs compiled with stack checks to HALT-ASSERT on their first frame. */
    ctx->gpr[1]._u32[1] = (sp > stk_base) ? (sp - stk_base) : 0u;
    /* Link register: where the job returns when it is done. The job manager
     * would pass an address inside itself; 0 makes the job re-enter its own
     * entry at LS 0 and run a bogus second lap. */
    ctx->gpr[0]._u32[0] = 0x3FF00u;                   /* SPU_JOB_RETURN_LS */
    ctx->gpr[3]._u32[0] = ctx_ls;                    /* CellSpursJobContext2* */
    ctx->gpr[4]._u32[0] = desc_ls;                   /* CellSpursJob256*      */

    { static int _n = 0;
      if (PS3_LOG_FIRST(_n, 4))
          fprintf(stderr, "[spurs-job] ENTER r3=%08X r4=%08X r1=%08X entry-fn image=%d\n",
                  ctx->gpr[3]._u32[0], ctx->gpr[4]._u32[0], ctx->gpr[1]._u32[0],
                  image_id); }
    /* NOTE: after its work the job's runtime jumps to LS 0 ("return to the
     * jm2 kernel" -- real layout has the kernel at 0, jobs above; we load the
     * job at 0). That second lap re-enters the job's crt with dead registers
     * and trips its parameter guard, which HALTS -- ending the run. So the
     * HALT-ASSERT heqi 0x1650 seen once per jm2 job is NORMAL COMPLETION
     * noise, not a failure: the job's real work finished before the jump. */
    g_spurs_job_user_event_sent = 0;
    ctx->steps = 1;
    const uint64_t job_t1_ns = spurs_now_ns();
    spu_run_with_halt(entry, ctx);
    const uint64_t job_t2_ns = spurs_now_ns();

    const int has_mbox = spu_channel_has_data(&ctx->ch_out_mbox) ||
                         spu_channel_has_data(&ctx->ch_out_intr_mbox);

    /* Capture LS only when an outbound mailbox was posted (e.g. SPU printf service). */
    if (has_mbox) {
        uint32_t low_end = (p < ctx_ls) ? p : ctx_ls;
        if (low_end > SPU_LS_SIZE) low_end = SPU_LS_SIZE;
        while (__atomic_exchange_n(&s_job_ls_lock, 1, __ATOMIC_ACQUIRE) != 0) {}
        memcpy(s_job_ls, ctx->ls, low_end);
        if (low_end < ctx_ls)
            memset(s_job_ls + low_end, 0, ctx_ls - low_end);
        if (SPU_LS_SIZE > ctx_ls)
            memcpy(s_job_ls + ctx_ls, ctx->ls + ctx_ls, SPU_LS_SIZE - ctx_ls);
        __atomic_store_n(&s_job_ls_valid, 1, __ATOMIC_RELEASE);
        __atomic_store_n(&s_job_ls_lock, 0, __ATOMIC_RELEASE);
    }
    /* TEMP SPURS_JOB_LSWORD=<img>:<lsa>: after a job of that image, print the
     * LS word at lsa and every other LS offset holding the same value. */
    { static int img = -2; static uint32_t lsa; static int n = 0;
      if (img == -2) { const char* e = ps3_env_once("SPURS_JOB_LSWORD"); img = -1;
          if (e) { img = atoi(e); const char* c = strchr(e, ':'); lsa = c ? (uint32_t)strtoul(c + 1, 0, 16) : 0; } }
      if (img == image_id && n++ < 3) {
          const uint8_t* q = ctx->ls + (lsa & 0x3FFFC);
          uint32_t v = ((uint32_t)q[0] << 24) | ((uint32_t)q[1] << 16) | ((uint32_t)q[2] << 8) | q[3];
          fprintf(stderr, "[lsword] img=%d job=0x%08X LS[0x%05X]=0x%08X io=0x%05X also at:", image_id, job_ea, lsa, v, io_ls);
          for (uint32_t o = 0; o + 4 <= SPU_LS_SIZE; o += 4) {
              const uint8_t* qp = ctx->ls + o;
              if (o != (lsa & 0x3FFFC) && ((uint32_t)qp[0] << 24 | (uint32_t)qp[1] << 16 | (uint32_t)qp[2] << 8 | qp[3]) == v)
                  fprintf(stderr, " 0x%05X", o);
          }
          fprintf(stderr, "\n");
      } }

    g_spurs_job_mbox      = spu_channel_has_data(&ctx->ch_out_mbox)
                          ? ctx->ch_out_mbox.value : 0;
    g_spurs_job_mbox_intr = spu_channel_has_data(&ctx->ch_out_intr_mbox)
                          ? ctx->ch_out_intr_mbox.value : 0;
    g_spurs_job_mbox_valid = g_spurs_job_mbox || g_spurs_job_mbox_intr;
    if (__builtin_expect(g_spurs_job_mbox_valid != 0, 0)) {
      uint32_t _cb = g32(job_ea + 0x4C);
      int _cb_ok = (_cb >= 0x10000u && _cb < 0xD0000000u && (_cb & 3u) == 0u);
    #if defined(__SWITCH__)
      if (_cb_ok) { extern int vm_switch_is_mapped(uint32_t addr); _cb_ok = vm_switch_is_mapped(_cb); }
    #endif
      g_spurs_job_cmd = _cb_ok ? (g32(_cb) >> 16) : 0;
    } else {
      g_spurs_job_cmd = 0;
    }
    { static int s_t = -1; if (s_t < 0) s_t = ps3_env_once("SPURS_JOB_MBOX") ? 1 : 0;
      static int n = 0;
      if (s_t && PS3_LOG_FIRST(n, 16) && g_spurs_job_mbox_valid)
          fprintf(stderr, "[spurs-job] job 0x%08X posted mbox=0x%08X intr=0x%08X\n",
                  job_ea, g_spurs_job_mbox, g_spurs_job_mbox_intr); }

    if (ps3_env_once("SPURS_JOB_DUMP")) {
        fprintf(stderr, "[spurs-job] job 0x%08X exit: status=0x%X stop=0x%X pc=0x%05X\n",
                job_ea, ctx->status, ctx->stop_code, ctx->pc);
        /* Post-run view of the same command block: the game polls result/status
         * fields the job writes back -- a before/after diff shows whether the
         * handler delivered its completion or the PPU waits on stale state. */
        if (dump_cmd) {
            fprintf(stderr, "[spurs-job]   cmdblock @0x%08X AFTER:", dump_cmd);
            for (int o = 0; o < 64; o += 4) {
                if ((o & 15) == 0) fprintf(stderr, "\n      +%02X:", o);
                fprintf(stderr, " %08X", g32(dump_cmd + o));
            }
            fprintf(stderr, "\n");
        }
        fflush(stderr);
    }

    spu_mfc_release(ctx);
    spu_coh_unregister(ctx);
    slot->in_use = 0;
    if (heap_fallback) free(slot);

    const uint64_t job_now_ns = spurs_now_ns();
    spurs_perf_record(image_id, job_t0_ns, job_t1_ns, job_t2_ns, job_now_ns);
    return 0;
}
