/*
 * ps3recomp - cellAdec HLE implementation
 *
 * Audio decoder. Accepts AU data and delivers AUDONE + PCMOUT callbacks.
 * AC3 decodes through FFmpeg loaded at run time (PS3RECOMP_FFMPEG_RUNTIME,
 * ffmpeg_runtime.c, the loader cellVdec uses) into interleaved big-endian
 * float PCM, one 1536-sample frame per AU in the stream's own channels.
 * Every other codec, and AC3 when FFmpeg is absent or PS3RECOMP_FFMPEG=0,
 * delivers silence of the codec's frame size.
 */

#include "cellAdec.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>   /* getenv -- an implicit decl returns int, truncating the pointer */
#include <string.h>
#include "../../runtime/ppu/ppu_memory.h"   /* vm_write*: guest EA -> host, byte-swapped */
#include "../../runtime/ppu/ppu_context.h" /* g_active_ctx -> the guest lr */
#include "../guest_struct.h"   /* GUEST_EA, guest_struct_load/store */
#include "ps3emu/guest_call.h" /* g_ps3_guest_caller -- cbFunc is a GUEST OPD */
#include "../../runtime/memory/vm.h"     /* VM_HLE_INJECT_BASE */
#include "ps3emu/log_first.h"
#include "ffmpeg_runtime.h"   /* PS3FFmpeg; empty without PS3RECOMP_FFMPEG_RUNTIME */

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static SRWLOCK s_adec_lock = SRWLOCK_INIT;
#define ADEC_LOCK()   AcquireSRWLockExclusive(&s_adec_lock)
#define ADEC_UNLOCK() ReleaseSRWLockExclusive(&s_adec_lock)
#else
#include <pthread.h>
static pthread_mutex_t s_adec_lock = PTHREAD_MUTEX_INITIALIZER;
#define ADEC_LOCK()   pthread_mutex_lock(&s_adec_lock)
#define ADEC_UNLOCK() pthread_mutex_unlock(&s_adec_lock)
#endif

/* CellAdecPcmItem as the guest reads it, from RPCS3 Modules/cellAdec.h:339.
 * ps1_netemu copies the whole thing out with six 8-byte loads from offsets
 * 0x00..0x28 (at 0x000ED964), and that copy is what confirms these offsets
 * rather than a guess about padding: auInfo lands at 0x18, not 0x14, because it
 * contains a u64. The block must be 0x30 readable GUEST bytes. */
#define PCMITEM_PCM_HANDLE   0x00u
#define PCMITEM_STATUS       0x04u
#define PCMITEM_START_ADDR   0x08u
#define PCMITEM_SIZE         0x0Cu
#define PCMITEM_BSI_INFO     0x10u
#define PCMITEM_AU_START     0x18u
#define PCMITEM_AU_SIZE      0x1Cu
#define PCMITEM_AU_PTS_HI    0x20u
#define PCMITEM_AU_PTS_LO    0x24u
#define PCMITEM_AU_USERDATA  0x28u
#define PCMITEM_BYTES        0x30u

/* PCM per AU, float (4 bytes a sample), interleaved.
 *  - AC3: one A/52 frame is 1536 samples (6 blocks of 256) in the frame's own
 *    channels (acmod + LFE from its header: 6 for a 5.1 track). A movie
 *    player that sizes its ring as channels x 4 bytes a sample and takes each
 *    AU's PCM size from bsiInfo+0x14 needs the block to be the real frame:
 *    1024 stereo samples (8 KB) fed its 5.1 mixer a third of the audio an AU
 *    stands for.
 *  - the other codecs: 1024 stereo float samples of silence, the ATRAC3 frame
 *    the first title on this stub (codecType 5) decodes. */
#define ADEC_PCM_SAMPLES  1024u
#define ADEC_PCM_BYTES    (ADEC_PCM_SAMPLES * 2u * 4u)
#define ADEC_AC3_SAMPLES  1536u
/* The largest block one AU produces here: an AC3 frame in 7.1. */
#define ADEC_PCM_MAX_BYTES (ADEC_AC3_SAMPLES * 8u * 4u)

/* Guest-visible scratch, in the HLE inject window rather than from the guest's
 * own heap. Taking 8 KB out of that heap in cellAdecOpen stalled the title
 * before it even reached cellAdecStartSeq -- ps1_netemu allocates its own
 * buffers from the same bump allocator, and perturbing it is not worth it for
 * two fixed-size blocks whose lifetime is the whole process.
 *
 * +0x40000 is clear of everything else in the window: labels +0x0000, control
 * +0x2000, callback +0x2F00, the offset tables +0x3000/+0x5000, and sys_rsx's
 * device/driver-info/reports pages at +0x30000/+0x31000/+0x38000. */
#define ADEC_SCRATCH_BASE   (VM_HLE_INJECT_BASE + 0x40000u)
#define ADEC_SCRATCH_STRIDE 0x4000u
#define ADEC_ITEM_EA(h)     (ADEC_SCRATCH_BASE + (u32)(h) * ADEC_SCRATCH_STRIDE)
/* The PCM block is up to 48 KB (ADEC_PCM_MAX_BYTES), more than the 16 KB
 * stride holds, so it lives in its own 64 KB per handle at +0x80000..+0xC0000,
 * past cellVdec's pic items at +0x50000. */
#define ADEC_PCM_EA(h)      (VM_HLE_INJECT_BASE + 0x80000u + (u32)(h) * 0x10000u)
/* The codec info block the PcmItem's bsiInfo points to, in the gap between
 * the 0x30-byte item and the PCM buffer. */
#define ADEC_BSI_EA(h)      (ADEC_ITEM_EA(h) + 0x40u)
#define ADEC_BSI_BYTES      0x40u

/* ---------------------------------------------------------------------------
 * Internal state
 * -----------------------------------------------------------------------*/
#define MAX_ADEC   4
#define ADEC_QUEUE 32

#define ADEC_HANDLE_OF(slot) ((CellAdecHandle)((u32)(slot) + 1u))
#define ADEC_SLOT_OF(h)      (((u32)(h) - 1u) < MAX_ADEC ? (u32)(h) - 1u : (u32)MAX_ADEC)

typedef struct {
    u8* pcm;            /* host copy of BE float PCM (bytes long) */
    u32 bytes;
    u32 au_addr;
    u32 au_size;
    u32 au_w[4];        /* pts_hi, pts_lo, userData_hi, userData_lo */
} AdecPcmEntry;

typedef struct {
    int in_use;
    u32 codecType;
    u32 cbFunc;         /* guest EA of the callback's OPD */
    u32 cbArg;          /* guest EA handed back to it     */
    int seqStarted;
    u32 itemEa;         /* guest EA of the 0x30-byte CellAdecPcmItem */
    u32 pcmEa;          /* guest EA of the PCM buffer it points at    */
    AdecPcmEntry queue[ADEC_QUEUE];
    u32 qHead;
    u32 qCount;
    u32 qItemHead;
    u32 qItemCount;
    u32 auCount;        /* total AUs decoded */
    void* ff;           /* AdecFf: the libavcodec decoder, or NULL */
    u8* au;             /* host copy of the AU being decoded */
    u32 auCap;
} AdecSlot;

static AdecSlot s_adec[MAX_ADEC];

static void adec_queue_clear(AdecSlot* a)
{
    for (u32 i = 0; i < a->qCount; i++) {
        u32 idx = (a->qHead + i) % ADEC_QUEUE;
        free(a->queue[idx].pcm);
        a->queue[idx].pcm = NULL;
    }
    a->qHead = 0;
    a->qCount = 0;
    a->qItemHead = 0;
    a->qItemCount = 0;
}

/* ---------------------------------------------------------------------------
 * AC3 frame header: the frame's channel count (A/52 5.4.2), for the size of
 * the silent block when there is no decoder. 0 when it is not an AC3 frame.
 * -----------------------------------------------------------------------*/
static u32 adec_ac3_channels(const u8* f, u32 n)
{
    static const u8 nfchans[8] = { 2, 1, 2, 3, 3, 4, 4, 5 };
    if (!f || n < 8 || f[0] != 0x0B || f[1] != 0x77) return 0;
    if ((f[5] >> 3) > 10) return 0;          /* bsid > 10: E-AC3, not parsed */
    u32 bits = ((u32)f[6] << 8) | f[7];      /* acmod(3) [cmixlev surmixlev dsurmod] lfeon */
    u32 acmod = bits >> 13;
    int pos = 3;
    if ((acmod & 1u) && acmod != 1u) pos += 2;   /* cmixlev */
    if (acmod & 4u) pos += 2;                    /* surmixlev */
    if (acmod == 2u) pos += 2;                   /* dsurmod */
    return nfchans[acmod] + ((bits >> (15 - pos)) & 1u);
}

/* ---------------------------------------------------------------------------
 * libavcodec back end (AC3)
 * -----------------------------------------------------------------------*/
#ifdef PS3RECOMP_FFMPEG_RUNTIME

typedef struct AdecFf {
    const PS3FFmpeg* ff;
    AVCodecContext* ctx;
    AVPacket* pkt;
    AVFrame* frame;
    u8* buf;            /* the AU plus FFmpeg's zeroed input padding */
    u32 bufCap;
    u32* pcm;           /* big-endian float words, ADEC_PCM_MAX_BYTES */
} AdecFf;

static void adec_ff_close(void* p)
{
    AdecFf* d = (AdecFf*)p;
    if (!d) return;
    if (d->ctx) d->ff->avcodec_free_context(&d->ctx);
    if (d->pkt) d->ff->av_packet_free(&d->pkt);
    if (d->frame) d->ff->av_frame_free(&d->frame);
    free(d->buf);
    free(d->pcm);
    free(d);
}

static void* adec_ff_open(u32 codec_type)
{
    if (codec_type != CELL_ADEC_TYPE_AC3) return NULL;
    const PS3FFmpeg* ff = ps3_ffmpeg_get();
    if (!ff) return NULL;
    const AVCodec* codec = ff->avcodec_find_decoder(AV_CODEC_ID_AC3);
    if (!codec) {
        printf("[cellAdec] libavcodec has no AC3 decoder; silence\n");
        return NULL;
    }
    AdecFf* d = (AdecFf*)calloc(1, sizeof(*d));
    if (!d) return NULL;
    d->ff = ff;
    d->ctx = ff->avcodec_alloc_context3(codec);
    d->pkt = ff->av_packet_alloc();
    d->frame = ff->av_frame_alloc();
    d->pcm = (u32*)malloc(ADEC_PCM_MAX_BYTES);
    AVDictionary* opts = NULL;
    if (ff->av_dict_set) ff->av_dict_set(&opts, "drc_scale", "0", 0);
    int open_rc = (d->ctx && d->pkt && d->frame && d->pcm)
        ? ff->avcodec_open2(d->ctx, codec, opts ? &opts : NULL) : -1;
    if (opts && ff->av_dict_free) ff->av_dict_free(&opts);
    if (open_rc < 0) {
        printf("[cellAdec] could not open the libavcodec AC3 decoder; silence\n");
        adec_ff_close(d);
        return NULL;
    }
    return d;
}

static void adec_ff_flush(void* p)
{
    AdecFf* d = (AdecFf*)p;
    if (d) d->ff->avcodec_flush_buffers(d->ctx);
}

static float adec_ff_sample(const AVFrame* f, int ch, int c, int s)
{
    const u8* const* x = (const u8* const*)f->extended_data;
    switch (f->format) {
    case AV_SAMPLE_FMT_FLTP: return ((const float*)x[c])[s];
    case AV_SAMPLE_FMT_FLT:  return ((const float*)x[0])[s * ch + c];
    case AV_SAMPLE_FMT_S16P: return ((const int16_t*)x[c])[s] * (1.0f / 32768.0f);
    case AV_SAMPLE_FMT_S16:  return ((const int16_t*)x[0])[s * ch + c] * (1.0f / 32768.0f);
    case AV_SAMPLE_FMT_S32P: return (float)((const int32_t*)x[c])[s] * (1.0f / 2147483648.0f);
    case AV_SAMPLE_FMT_S32:  return (float)((const int32_t*)x[0])[s * ch + c] * (1.0f / 2147483648.0f);
    default:                 return 0.0f;
    }
}

static float s_adec_gain = -1.0f;
static inline float adec_apply_gain(float v)
{
    if (s_adec_gain < 0.0f) {
        const char* e = getenv("PS3_ADEC_GAIN");
        float g = (e && *e) ? (float)atof(e) : 0.78f;
        if (!(g >= 0.1f && g <= 4.0f)) g = 0.78f;
        s_adec_gain = g;
    }
    v *= s_adec_gain;
    const float av = fabsf(v);
    if (av > 0.90f) {
        const float over = av - 0.90f;
        float lim = 0.90f + 0.06f * (over / (0.06f + over));
        if (lim > 0.96f) lim = 0.96f;
        v = (v < 0.0f) ? -lim : lim;
    }
    return v;
}

/* Decode one AU into host buffer d->pcm as interleaved big-endian float,
 * frame after frame. Returns the bytes stored (0: nothing came out);
 * *out_pcm receives the host PCM pointer, *channels gets the last frame's channel count. */
static u32 adec_ff_decode(void* p, const u8* au, u32 size, const u8** out_pcm, u32* channels)
{
    AdecFf* d = (AdecFf*)p;
    const PS3FFmpeg* ff = d->ff;
    if (size + AV_INPUT_BUFFER_PADDING_SIZE > d->bufCap) {
        u8* nb = (u8*)realloc(d->buf, size + AV_INPUT_BUFFER_PADDING_SIZE);
        if (!nb) return 0;
        d->buf = nb;
        d->bufCap = size + AV_INPUT_BUFFER_PADDING_SIZE;
    }
    memcpy(d->buf, au, size);
    memset(d->buf + size, 0, AV_INPUT_BUFFER_PADDING_SIZE);
    d->pkt->data = d->buf;
    d->pkt->size = (int)size;
    int r = ff->avcodec_send_packet(d->ctx, d->pkt);
    d->pkt->data = NULL;
    d->pkt->size = 0;
    u32 out = 0;
    if (r < 0) {
        static int _n = 0;
        if (PS3_LOG_FIRST(_n, 8))
            printf("[cellAdec] AC3 AU of %u bytes did not decode (%d)\n", size, r);
    }
    for (;;) {
        AVFrame* f = d->frame;
        if (ff->avcodec_receive_frame(d->ctx, f) < 0)
            break;                                  /* EAGAIN / EOF / error */
        int ch = f->ch_layout.nb_channels, ns = f->nb_samples;
        u32 bytes = (u32)ns * (u32)ch * 4u;
        if (ch < 1 || ch > 8 || ns <= 0 || out + bytes > ADEC_PCM_MAX_BYTES) {
            static int _n = 0;
            if (PS3_LOG_FIRST(_n, 4))
                printf("[cellAdec] dropping a decoded frame (%d samples x %d ch, %u bytes held)\n",
                       ns, ch, out);
            ff->av_frame_unref(f);
            continue;
        }
        u32* dst_w = d->pcm + (out / 4u);
        u32 i = 0;
        for (int s = 0; s < ns; s++)
            for (int c = 0; c < ch; c++) {
                float v = adec_apply_gain(adec_ff_sample(f, ch, c, s));
                u32 w;
                memcpy(&w, &v, 4);
                dst_w[i++] = (w >> 24) | ((w >> 8) & 0xFF00u) | ((w << 8) & 0xFF0000u) | (w << 24);
            }
        { static int _n = 0;
          if (PS3_LOG_FIRST(_n, 1))
              printf("[cellAdec] AC3 through libavcodec: %d samples x %d ch at %d Hz, %u bytes an AU\n",
                     ns, ch, f->sample_rate, bytes); }
        out += bytes;
        *channels = (u32)ch;
        ff->av_frame_unref(f);
    }
    if (out_pcm) *out_pcm = out ? (const u8*)d->pcm : NULL;
    return out;
}

#else /* !PS3RECOMP_FFMPEG_RUNTIME */

static void* adec_ff_open(u32 codec_type) { (void)codec_type; return NULL; }
static void  adec_ff_close(void* p) { (void)p; }
static void  adec_ff_flush(void* p) { (void)p; }
static u32   adec_ff_decode(void* p, const u8* au, u32 size, const u8** out_pcm, u32* channels)
{ (void)p; (void)au; (void)size; (void)channels; if (out_pcm) *out_pcm = NULL; return 0; }

#endif /* PS3RECOMP_FFMPEG_RUNTIME */

/* Fire one guest callback.
 *
 * The guest's cbFunc is a guest EA naming an OPD, so it goes through the
 * recompiled code's dispatcher. It used to be cast to a host function pointer
 * and called directly, which jumped to the guest address as host code:
 *
 *     [CRASH] code=0xC0000005 rip=00000000001B5F00
 *     [CRASH] last HLE NID (cellAdecDecodeAu)
 *
 * 0x1B5F00 is the guest OPD. That crash is what this function exists to stop.
 *
 * ponytail: dispatched SYNCHRONOUSLY on the caller's thread rather than from a
 * decoder thread as lv2 does. The ceiling is a guest callback that blocks
 * waiting on the thread that called DecodeAu -- give this its own thread if a
 * title ever deadlocks here. */
static void adec_notify(u32 slot, u32 msg_type, s32 msg_data)
{
    if (slot >= MAX_ADEC) return;
    ADEC_LOCK();
    if (!s_adec[slot].in_use) { ADEC_UNLOCK(); return; }
    u32 cbFunc = s_adec[slot].cbFunc;
    u32 cbArg  = s_adec[slot].cbArg;
    ADEC_UNLOCK();

    { static int _n = 0;
      if (PS3_LOG_FIRST(_n, 4))
          printf("[cellAdec] notify h=%u msg=%u data=0x%X cb=0x%08X arg=0x%08X caller=%d\n",
                 ADEC_HANDLE_OF(slot), msg_type, (unsigned)msg_data, cbFunc, cbArg,
                 g_ps3_guest_caller ? 1 : 0); }
    if (!cbFunc || !g_ps3_guest_caller) return;
    g_ps3_guest_caller(cbFunc, (u64)ADEC_HANDLE_OF(slot), (u64)msg_type,
                       (u64)(s64)msg_data, (u64)cbArg, 0, 0, 0, 0);
}

/* ---------------------------------------------------------------------------
 * API implementations
 * -----------------------------------------------------------------------*/

/* cellAdecQueryAttr: how much work memory the decoder wants, before Open.
 * CellAdecAttr (guest, big-endian): +0 u32 workMemSize, +4 u32 adecVerUpper,
 * +8 u32 adecVerLower. Decoding is host-side and never touches the buffer;
 * see cellVdecQueryAttr. */
s32 cellAdecQueryAttr(const CellAdecType* type, void* attr)
{
    u32 ea = (u32)(uintptr_t)attr;
    if (!type || !ea)
        return (s32)CELL_ADEC_ERROR_ARG;
    vm_write32(ea + 0x0, 0x40000);    /* workMemSize: 256 KB */
    vm_write32(ea + 0x4, 0x00010000); /* adecVerUpper */
    vm_write32(ea + 0x8, 0);          /* adecVerLower */
    return CELL_OK;
}

/* cellAdecOpen(type, res, cb, handle) -- FOUR arguments.
 *
 * This took five, splitting the guest's CellAdecCb struct into cbFunc + cbArg,
 * which pushed `handle` off r6 onto r7. r7 held whatever happened to be there, so
 * the null check failed and every Open returned CELL_ADEC_ERROR_ARG. ps1_netemu
 * opens a decoder for CD-DA/XA audio inside its CD-ROM constructor and gives up on
 * the error -- so the disc was never mounted and the emulator sat in its run loop
 * with nothing to run. Signature confirmed against RPCS3 (Modules/cellAdec.cpp).
 *
 * cb is a guest pointer to { u32 cbFunc; u32 cbArg; }. */
s32 cellAdecOpen(const CellAdecType* type, const CellAdecResource* res,
                 const CellAdecCb* cb, CellAdecHandle* handle)
{
    (void)res;

    u32 codec_type = type ? vm_read32(GUEST_EA(type)) : 0;   /* audioCodecType */
    u32 cb_ea      = (u32)(uintptr_t)cb;
    u32 handle_ea  = (u32)(uintptr_t)handle;
    printf("[cellAdec] Open(codecType=%u, cb=0x%08X, handle=0x%08X)\n",
           codec_type, cb_ea, handle_ea);

    if (!type || !handle_ea)
        return (s32)CELL_ADEC_ERROR_ARG;

    ADEC_LOCK();
    for (int i = 0; i < MAX_ADEC; i++) {
        if (!s_adec[i].in_use) {
            memset(&s_adec[i], 0, sizeof(AdecSlot));
            s_adec[i].in_use    = 1;
            s_adec[i].codecType = codec_type;
            if (cb_ea) {
                s_adec[i].cbFunc = vm_read32(cb_ea + 0);
                s_adec[i].cbArg  = vm_read32(cb_ea + 4);
            }
            s_adec[i].itemEa = ADEC_ITEM_EA(i);
            s_adec[i].pcmEa  = ADEC_PCM_EA(i);
            s_adec[i].ff     = adec_ff_open(codec_type);
            ADEC_UNLOCK();
            vm_write32(handle_ea, (u32)ADEC_HANDLE_OF(i));
            printf("[cellAdec] Open -> handle=%u item=0x%08X pcm=0x%08X%s\n",
                   (u32)ADEC_HANDLE_OF(i), s_adec[i].itemEa, s_adec[i].pcmEa,
                   s_adec[i].ff ? " (decoding with libavcodec)" : "");
            return CELL_OK;
        }
    }
    ADEC_UNLOCK();
    return (s32)CELL_ADEC_ERROR_BUSY;
}

s32 cellAdecClose(CellAdecHandle handle)
{
    printf("[cellAdec] Close(handle=%u)\n", handle);
    u32 slot = ADEC_SLOT_OF(handle);

    ADEC_LOCK();
    if (slot >= MAX_ADEC || !s_adec[slot].in_use) {
        ADEC_UNLOCK();
        return (s32)CELL_ADEC_ERROR_ARG;
    }

    adec_queue_clear(&s_adec[slot]);
    adec_ff_close(s_adec[slot].ff);
    free(s_adec[slot].au);
    s_adec[slot].ff = NULL;
    s_adec[slot].au = NULL;
    s_adec[slot].auCap = 0;
    s_adec[slot].in_use = 0;
    ADEC_UNLOCK();
    return CELL_OK;
}

s32 cellAdecStartSeq(CellAdecHandle handle, void* param)
{
    (void)param;
    printf("[cellAdec] StartSeq(handle=%u)\n", handle);
    u32 slot = ADEC_SLOT_OF(handle);

    ADEC_LOCK();
    if (slot >= MAX_ADEC || !s_adec[slot].in_use) {
        ADEC_UNLOCK();
        return (s32)CELL_ADEC_ERROR_ARG;
    }

    s_adec[slot].seqStarted = 1;
    adec_queue_clear(&s_adec[slot]);
    adec_ff_flush(s_adec[slot].ff);   /* a new sequence starts clean */
    ADEC_UNLOCK();
    return CELL_OK;
}

s32 cellAdecEndSeq(CellAdecHandle handle)
{
    { static int _n = -1;
      if (_n < 0) _n = getenv("ADEC_WHO") ? 0 : -2;
      if (_n >= 0 && _n < 8) { _n++;
          extern PPU_THREAD_LOCAL ppu_context* g_active_ctx;
          printf("[cellAdec] EndSeq from guest lr=0x%08X tid=%llu\n",
                 g_active_ctx ? (u32)g_active_ctx->lr : 0u,
                 g_active_ctx ? (unsigned long long)g_active_ctx->thread_id : 0ull); } }
    printf("[cellAdec] EndSeq(handle=%u)\n", handle);
    u32 slot = ADEC_SLOT_OF(handle);

    ADEC_LOCK();
    if (slot >= MAX_ADEC || !s_adec[slot].in_use) {
        ADEC_UNLOCK();
        return (s32)CELL_ADEC_ERROR_ARG;
    }

    s_adec[slot].seqStarted = 0;
    ADEC_UNLOCK();

    adec_notify(slot, CELL_ADEC_MSG_TYPE_SEQDONE, CELL_OK);

    return CELL_OK;
}

s32 cellAdecDecodeAu(CellAdecHandle handle, const CellAdecAuInfo* auInfo)
{
    u32 slot = ADEC_SLOT_OF(handle);
    if (!auInfo)
        return (s32)CELL_ADEC_ERROR_ARG;

    const u32 au = GUEST_EA(auInfo);
    const u32 au_addr = vm_read32(au + (u32)offsetof(CellAdecAuInfo, startAddr));
    const u32 au_size = vm_read32(au + (u32)offsetof(CellAdecAuInfo, size));
    const u32 au_w[4] = { vm_read32(au + 0x08), vm_read32(au + 0x0C),
                          vm_read32(au + 0x10), vm_read32(au + 0x14) };

    { static int _d = 0;
      if (PS3_LOG_FIRST(_d, 8))
          printf("[cellAdec] DecodeAu(handle=%u, addr=0x%X, size=%u)\n",
                 handle, au_addr, au_size); }

    ADEC_LOCK();
    if (slot >= MAX_ADEC || !s_adec[slot].in_use) {
        ADEC_UNLOCK();
        return (s32)CELL_ADEC_ERROR_ARG;
    }
    AdecSlot* a = &s_adec[slot];
    if (a->qCount >= ADEC_QUEUE) {
        ADEC_UNLOCK();
        return (s32)CELL_ADEC_ERROR_BUSY;
    }

    const u8* data = NULL;
    if (a->codecType == CELL_ADEC_TYPE_AC3 && au_addr && au_size && au_size <= 0x10000u) {
        if (au_size > a->auCap) {
            u8* nb = (u8*)realloc(a->au, au_size);
            if (nb) { a->au = nb; a->auCap = au_size; }
        }
        if (au_size <= a->auCap) {
            vm_memcpy_from(a->au, au_addr, au_size);
            data = a->au;
        }
    }

    /* Decode into host PCM buffer only so we never overwrite guest a->pcmEa
     * while a prior cellAdecGetPcmItem consumer is still reading from it. */
    u32 ch = 0;
    const u8* dec_pcm = NULL;
    u32 bytes = (a->ff && data) ? adec_ff_decode(a->ff, data, au_size, &dec_pcm, &ch) : 0;
    if (bytes == 0) {
        if (a->codecType == CELL_ADEC_TYPE_AC3) {
            ch = adec_ac3_channels(data, data ? au_size : 0);
            bytes = ADEC_AC3_SAMPLES * (ch ? ch : 2u) * 4u;
        } else {
            bytes = ADEC_PCM_BYTES;
        }
        dec_pcm = NULL;
    }

    AdecPcmEntry* entry = &a->queue[(a->qHead + a->qCount) % ADEC_QUEUE];
    int havePcm = 0;
    entry->pcm = (u8*)malloc(bytes);
    if (entry->pcm) {
        if (dec_pcm)
            memcpy(entry->pcm, dec_pcm, bytes);
        else
            memset(entry->pcm, 0, bytes);
        entry->bytes   = bytes;
        entry->au_addr = au_addr;
        entry->au_size = au_size;
        memcpy(entry->au_w, au_w, sizeof(au_w));
        a->qCount++;
        a->qItemCount++;
        a->auCount++;
        havePcm = 1;
    }
    ADEC_UNLOCK();

    adec_notify(slot, CELL_ADEC_MSG_TYPE_AUDONE, (s32)au);
    if (havePcm)
        adec_notify(slot, CELL_ADEC_MSG_TYPE_PCMOUT, CELL_OK);

    return CELL_OK;
}

s32 cellAdecGetPcm(CellAdecHandle handle, void* outBuffer)
{
    { static int _n = 0; if (PS3_LOG_FIRST(_n, 6))
        printf("[cellAdec] GetPcm(handle=%u out=0x%08X)\n",
               handle, GUEST_EA(outBuffer)); }
    u32 slot = ADEC_SLOT_OF(handle);

    ADEC_LOCK();
    if (slot >= MAX_ADEC || !s_adec[slot].in_use) {
        ADEC_UNLOCK();
        return (s32)CELL_ADEC_ERROR_ARG;
    }

    AdecSlot* a = &s_adec[slot];
    if (a->qCount == 0u) {
        ADEC_UNLOCK();
        return (s32)CELL_ADEC_ERROR_EMPTY;
    }

    AdecPcmEntry* e = &a->queue[a->qHead];
    const u32 out = GUEST_EA(outBuffer);
    if (out && e->pcm && e->bytes)
        vm_memcpy_to(out, e->pcm, e->bytes);
    free(e->pcm);
    e->pcm = NULL;
    if (a->qItemCount == a->qCount) {
        a->qItemHead = (a->qItemHead + 1u) % ADEC_QUEUE;
        a->qItemCount--;
    }
    a->qHead = (a->qHead + 1u) % ADEC_QUEUE;
    a->qCount--;
    ADEC_UNLOCK();
    return CELL_OK;
}

s32 cellAdecGetPcmItem(CellAdecHandle handle, const CellAdecPcmItem** pcmItem)
{
    u32 slot = ADEC_SLOT_OF(handle);

    ADEC_LOCK();
    if (slot >= MAX_ADEC || !s_adec[slot].in_use) {
        ADEC_UNLOCK();
        return (s32)CELL_ADEC_ERROR_ARG;
    }

    AdecSlot* a = &s_adec[slot];
    { static int _n = 0; if (PS3_LOG_FIRST(_n, 6))
        printf("[cellAdec] GetPcmItem(handle=%u out=0x%08X qCount=%u)\n",
               handle, GUEST_EA(pcmItem), a->qCount); }

    if (a->qItemCount == 0u) {
        ADEC_UNLOCK();
        return (s32)CELL_ADEC_ERROR_EMPTY;
    }

    const AdecPcmEntry* e = &a->queue[a->qItemHead];
    a->qItemHead = (a->qItemHead + 1u) % ADEC_QUEUE;
    a->qItemCount--;
    if (e->pcm && e->bytes)
        vm_memcpy_to(a->pcmEa, e->pcm, e->bytes);

    const u32 it  = a->itemEa;
    const u32 bsi = ADEC_BSI_EA(slot);
    for (u32 o = 0; o < ADEC_BSI_BYTES; o += 4) vm_write32(bsi + o, 0);
    vm_write32(bsi + 0x14, e->bytes);

    vm_write32(it + PCMITEM_PCM_HANDLE,       (u32)handle);
    vm_write32(it + PCMITEM_STATUS,           0);              /* CELL_OK */
    vm_write32(it + PCMITEM_START_ADDR,       a->pcmEa);
    vm_write32(it + PCMITEM_SIZE,             e->bytes);
    vm_write32(it + PCMITEM_BSI_INFO,         bsi);
    vm_write32(it + PCMITEM_AU_START,         e->au_addr);
    vm_write32(it + PCMITEM_AU_SIZE,          e->au_size);
    vm_write32(it + PCMITEM_AU_PTS_HI,        e->au_w[0]);
    vm_write32(it + PCMITEM_AU_PTS_LO,        e->au_w[1]);
    vm_write32(it + PCMITEM_AU_USERDATA,      e->au_w[2]);
    vm_write32(it + PCMITEM_AU_USERDATA + 4,  e->au_w[3]);
    ADEC_UNLOCK();

    if (pcmItem)
        vm_write32(GUEST_EA(pcmItem), it);

    return CELL_OK;
}
