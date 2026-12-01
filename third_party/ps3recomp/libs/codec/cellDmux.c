/*
 * ps3recomp - cellDmux HLE implementation
 *
 * Thread-safe MPEG-2 Program Stream demuxer for PAMF streams
 * (MPEG-2 Video / AVC + AC-3 / LPCM / ATRAC3+).
 *
 * Uses a 3-pointer circular AU queue per ES:
 *   qRelHead    -> oldest AU still in-flight (awaiting cellDmuxReleaseAu)
 *   qUnreadHead -> next AU to return from cellDmuxGetAu / cellDmuxPeekAu
 *   qTail       -> next slot for demuxer emission
 * All mutations hold s_dmux_lock; guest callbacks are ALWAYS dispatched outside
 * the lock to prevent deadlocks with concurrent video/audio threads.
 */

#include "cellDmux.h"
#include "ps3emu/guest_call.h"           /* g_ps3_guest_caller */
#include "../../runtime/ppu/ppu_memory.h" /* GUEST_PTR, vm_read*, vm_write* */
#include "../../runtime/memory/vm.h"     /* VM_HLE_INJECT_BASE */
#include "../guest_struct.h"             /* GUEST_EA */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static SRWLOCK s_dmux_lock = SRWLOCK_INIT;
#define DMUX_LOCK()   AcquireSRWLockExclusive(&s_dmux_lock)
#define DMUX_UNLOCK() ReleaseSRWLockExclusive(&s_dmux_lock)
#else
#include <pthread.h>
static pthread_mutex_t s_dmux_lock = PTHREAD_MUTEX_INITIALIZER;
#define DMUX_LOCK()   pthread_mutex_lock(&s_dmux_lock)
#define DMUX_UNLOCK() pthread_mutex_unlock(&s_dmux_lock)
#endif

/* ---------------------------------------------------------------------------
 * Constants & guest scratch addresses
 * -----------------------------------------------------------------------*/

#define DMUX_HANDLE_OF(slot)    ((CellDmuxHandle)((u32)(slot) + 1u))
#define DMUX_SLOT_OF(h)         ((u32)((h) - 1u))
#define DMUX_ES_HANDLE_OF(slot) ((CellDmuxEsHandle)((u32)(slot) + 1u))
#define DMUX_ES_SLOT_OF(h)      ((u32)((h) - 1u))

#define DMUX_MSG_EA(slot)       (VM_HLE_INJECT_BASE + 0x58000u + (u32)(slot) * 0x40u)
#define DMUX_ES_MSG_EA(esSlot)  (VM_HLE_INJECT_BASE + 0x58400u + (u32)(esSlot) * 0x40u)
#define DMUX_AU_INFO_EA(esSlot) (VM_HLE_INJECT_BASE + 0x59000u + (u32)(esSlot) * 0x40u)

#define DMUX_AU_QUEUE_CAP       512u
#define DMUX_PES_TAG_CAP        128u
#define DMUX_STAGE_INIT_CAP     (256u * 1024u)
#define DMUX_STAGE_MAX_CAP      (2048u * 1024u)

_Static_assert(sizeof(CellDmuxEsFilterId) == 16, "CellDmuxEsFilterId must be 16 bytes");
_Static_assert(sizeof(CellDmuxAuInfo) == 40, "CellDmuxAuInfo must be 40 bytes");

typedef struct {
    u32 off;
    u64 pts;
    u64 dts;
} DmuxPesTag;

typedef struct {
    int in_use;
    u32 cbFunc;       /* Guest OPD EA */
    u32 cbArg;        /* Guest arg EA */
    u32 streamType;
    u32 streamAddr;
    u32 streamSize;
    u64 userData;
    u32 auSeqNo;
} DmuxSlot;

typedef struct {
    int in_use;
    u32 dmuxSlot;
    CellDmuxEsFilterId filterId;
    u32 memAddr;      /* Guest ES ringbuffer base */
    u32 memSize;      /* Guest ES ringbuffer size */
    u32 ringHead;     /* Offset of oldest un-released AU */
    u32 ringTail;     /* Offset where next AU will be written */
    u32 esCbFunc;     /* Guest OPD EA */
    u32 esCbArg;      /* Guest arg EA */

    /* 3-pointer AU FIFO queue */
    CellDmuxAuInfo q[DMUX_AU_QUEUE_CAP];
    u32 qRelHead;
    u32 qUnreadHead;
    u32 qTail;
    u32 qUnreadCount;
    u32 qInFlightCount;

    /* Incremental AU assembly buffer */
    u8* stage;
    u32 stageLen;
    u32 stageCap;
    u32 scanPos;
    int seenPic;
    int hasRap;

    /* Video PTS/DTS propagation (current picture vs next picture) */
    u64 curPts;
    u64 curDts;
    int hasCurPts;
    u64 nextPts;
    u64 nextDts;
    int hasNextPts;
    u64 curUserData;

    /* AC-3 PTS tracking + tags */
    u64 ac3Pts;
    int hasAc3Pts;
    DmuxPesTag tags[DMUX_PES_TAG_CAP];
    u32 tagCount;

    /* Count of AUs emitted during the current SetStream / FlushEs batch */
    u32 batchEmitted;
} DmuxEsSlot;

static DmuxSlot s_dmux[CELL_DMUX_MAX_HANDLES];
static DmuxEsSlot s_es[CELL_DMUX_MAX_ES];

static u16 be16(const u8* p)
{
    return (u16)(((u16)p[0] << 8) | p[1]);
}

/* ---------------------------------------------------------------------------
 * Callback dispatch (must ALWAYS be called with s_dmux_lock UNLOCKED)
 * -----------------------------------------------------------------------*/

static void dmux_fire_cb(u32 dmuxSlot, u32 cbFunc, u32 cbArg, u32 msgType, u64 supp)
{
    if (!cbFunc || !g_ps3_guest_caller)
        return;

    u32 msgEa = DMUX_MSG_EA(dmuxSlot);
    vm_write32(msgEa + 0x00u, msgType);
    vm_write32(msgEa + 0x04u, 0u);
    vm_write64(msgEa + 0x08u, supp);
    g_ps3_guest_caller(cbFunc, (u64)DMUX_HANDLE_OF(dmuxSlot), (u64)msgEa, (u64)cbArg,
                       0, 0, 0, 0, 0);
}

static void dmux_fire_es_cb(u32 dmuxSlot, u32 esSlot, u32 esCbFunc, u32 esCbArg,
                            u32 msgType, u64 supp)
{
    if (!esCbFunc || !g_ps3_guest_caller)
        return;

    u32 msgEa = DMUX_ES_MSG_EA(esSlot);
    vm_write32(msgEa + 0x00u, msgType);
    vm_write32(msgEa + 0x04u, 0u);
    vm_write64(msgEa + 0x08u, supp);
    g_ps3_guest_caller(esCbFunc,
                       (u64)DMUX_HANDLE_OF(dmuxSlot),
                       (u64)DMUX_ES_HANDLE_OF(esSlot),
                       (u64)msgEa,
                       (u64)esCbArg,
                       0, 0, 0, 0);
}

/* ---------------------------------------------------------------------------
 * ES staging, ringbuffer & AU queue helpers (caller holds DMUX_LOCK)
 * -----------------------------------------------------------------------*/

static void dmux_es_reset_state(DmuxEsSlot* es)
{
    es->ringHead = 0;
    es->ringTail = 0;
    es->qRelHead = 0;
    es->qUnreadHead = 0;
    es->qTail = 0;
    es->qUnreadCount = 0;
    es->qInFlightCount = 0;
    es->stageLen = 0;
    es->scanPos = 0;
    es->seenPic = 0;
    es->hasRap = 0;
    es->curPts = 0;
    es->curDts = 0;
    es->hasCurPts = 0;
    es->nextPts = 0;
    es->nextDts = 0;
    es->hasNextPts = 0;
    es->curUserData = 0;
    es->ac3Pts = 0;
    es->hasAc3Pts = 0;
    es->tagCount = 0;
    es->batchEmitted = 0;
}

static int dmux_es_stage_append(DmuxEsSlot* es, const u8* data, u32 len)
{
    if (!len)
        return 1;
    if (es->stageLen + len > es->stageCap) {
        u32 newCap = es->stageCap ? es->stageCap : DMUX_STAGE_INIT_CAP;
        while (newCap < es->stageLen + len)
            newCap *= 2u;
        if (newCap > DMUX_STAGE_MAX_CAP)
            return 0;
        u8* p = (u8*)realloc(es->stage, newCap);
        if (!p)
            return 0;
        es->stage = p;
        es->stageCap = newCap;
    }
    memcpy(es->stage + es->stageLen, data, len);
    es->stageLen += len;
    return 1;
}

static void dmux_es_push_tag(DmuxEsSlot* es, u32 off, u64 pts, u64 dts)
{
    if (es->tagCount >= DMUX_PES_TAG_CAP) {
        memmove(&es->tags[0], &es->tags[1], (DMUX_PES_TAG_CAP - 1u) * sizeof(DmuxPesTag));
        es->tagCount = DMUX_PES_TAG_CAP - 1u;
    }
    es->tags[es->tagCount].off = off;
    es->tags[es->tagCount].pts = pts;
    es->tags[es->tagCount].dts = dts;
    es->tagCount++;
}

static void dmux_es_consume_stage(DmuxEsSlot* es, u32 bytes)
{
    if (bytes >= es->stageLen) {
        es->stageLen = 0;
        es->tagCount = 0;
        return;
    }
    memmove(es->stage, es->stage + bytes, es->stageLen - bytes);
    es->stageLen -= bytes;

    u32 keep = 0;
    for (u32 i = 0; i < es->tagCount; i++) {
        if (es->tags[i].off >= bytes) {
            es->tags[keep] = es->tags[i];
            es->tags[keep].off -= bytes;
            keep++;
        }
    }
    es->tagCount = keep;
}

static u32 dmux_es_ring_free(const DmuxEsSlot* es)
{
    if (!es->memSize)
        return 0;
    if (es->qUnreadCount + es->qInFlightCount == 0u)
        return es->memSize;
    if (es->ringTail >= es->ringHead) {
        u32 tailSpace = es->memSize - es->ringTail;
        u32 headSpace = es->ringHead > 0 ? es->ringHead - 1u : 0u;
        return tailSpace > headSpace ? tailSpace : headSpace;
    }
    return (es->ringHead - es->ringTail) > 0 ? (es->ringHead - es->ringTail - 1u) : 0u;
}

static int dmux_es_emit_au(DmuxEsSlot* es, const u8* data, u32 size,
                           u64 pts, u64 dts, u64 userData, u32 isRap)
{
    if (!size || !es->memAddr || !es->memSize)
        return 0;
    u32 totalQ = es->qUnreadCount + es->qInFlightCount;
    if (totalQ >= DMUX_AU_QUEUE_CAP) {
        printf("[cellDmux] ES AU queue full (cap=%u)\n", DMUX_AU_QUEUE_CAP);
        return 0;
    }
    if (size > es->memSize) {
        printf("[cellDmux] AU too large (%u > memSize %u)\n", size, es->memSize);
        return 0;
    }

    u32 writeOff = 0;
    if (totalQ == 0u) {
        es->ringHead = 0;
        es->ringTail = 0;
        writeOff = 0;
    } else if (es->ringTail >= es->ringHead) {
        if (es->ringTail + size <= es->memSize) {
            writeOff = es->ringTail;
        } else if (size < es->ringHead) {
            writeOff = 0;
        } else {
            printf("[cellDmux] ES ring full (head=%u tail=%u mem=%u need=%u)\n",
                   es->ringHead, es->ringTail, es->memSize, size);
            return 0;
        }
    } else {
        if (es->ringTail + size < es->ringHead) {
            writeOff = es->ringTail;
        } else {
            printf("[cellDmux] ES ring full (wrapped head=%u tail=%u need=%u)\n",
                   es->ringHead, es->ringTail, size);
            return 0;
        }
    }

    u32 auEa = es->memAddr + writeOff;
    u8* dst = GUEST_PTR((uintptr_t)auEa, u8*);
    if (!dst)
        return 0;
    memcpy(dst, data, size);
    es->ringTail = writeOff + size;
    if (es->ringTail >= es->memSize)
        es->ringTail = 0;

    CellDmuxAuInfo* slot = &es->q[es->qTail];
    slot->auAddr = auEa;
    slot->auSize = size;
    slot->auMaxSize = size;
    slot->isRap = isRap;
    slot->userData = userData;
    slot->pts = pts;
    slot->dts = dts;

    es->qTail = (es->qTail + 1u) % DMUX_AU_QUEUE_CAP;
    es->qUnreadCount++;
    es->batchEmitted++;
    return 1;
}

/* ---------------------------------------------------------------------------
 * MPEG-2 Video & AC-3 Audio AU assemblers (caller holds DMUX_LOCK)
 * -----------------------------------------------------------------------*/

static void dmux_es_feed_video(DmuxEsSlot* es, const u8* pay, u32 payLen,
                               int hasPts, u64 pts, u64 dts, u64 userData)
{
    if (!dmux_es_stage_append(es, pay, payLen))
        return;

    if (hasPts) {
        if (!es->seenPic && !es->hasCurPts) {
            es->curPts = pts;
            es->curDts = dts;
            es->hasCurPts = 1;
        } else if (!es->hasNextPts) {
            es->nextPts = pts;
            es->nextDts = dts;
            es->hasNextPts = 1;
        }
    }
    es->curUserData = userData;

    u32 i = es->scanPos;
    while (i + 4u <= es->stageLen) {
        if (es->stage[i] == 0x00u && es->stage[i + 1u] == 0x00u && es->stage[i + 2u] == 0x01u) {
            u8 sc = es->stage[i + 3u];
            if (sc == 0xB7u) {
                if (es->seenPic) {
                    u32 emitLen = i + 4u;
                    u64 outPts = es->hasCurPts ? es->curPts : ~0ULL;
                    u64 outDts = es->hasCurPts ? es->curDts : ~0ULL;
                    dmux_es_emit_au(es, es->stage, emitLen, outPts, outDts,
                                    es->curUserData, (u32)es->hasRap);
                    dmux_es_consume_stage(es, emitLen);
                    es->seenPic = 0;
                    es->hasRap = 0;
                    es->curPts = es->nextPts;
                    es->curDts = es->nextDts;
                    es->hasCurPts = es->hasNextPts;
                    es->hasNextPts = 0;
                    i = 0;
                    continue;
                }
                i += 4u;
                continue;
            }
            if (sc == 0xB3u || sc == 0xB8u || sc == 0x00u) {
                if (es->seenPic && i > 0) {
                    u64 outPts = es->hasCurPts ? es->curPts : ~0ULL;
                    u64 outDts = es->hasCurPts ? es->curDts : ~0ULL;
                    dmux_es_emit_au(es, es->stage, i, outPts, outDts,
                                    es->curUserData, (u32)es->hasRap);

                    dmux_es_consume_stage(es, i);
                    es->seenPic = (sc == 0x00u) ? 1 : 0;
                    es->hasRap = (sc == 0xB3u || sc == 0xB8u) ? 1 : 0;

                    es->curPts = es->nextPts;
                    es->curDts = es->nextDts;
                    es->hasCurPts = es->hasNextPts;
                    es->hasNextPts = 0;

                    i = 4u;
                    continue;
                } else {
                    if (sc == 0x00u)
                        es->seenPic = 1;
                    else if (sc == 0xB3u || sc == 0xB8u)
                        es->hasRap = 1;
                }
            }
            i += 4u;
            continue;
        }
        i++;
    }
    es->scanPos = (es->stageLen > 3u) ? (es->stageLen - 3u) : 0u;
}

/* ATSC A/52 Table 5.18: AC-3 frame size in 16-bit words [fscod][frmsizecod] */
static u32 ac3_frame_bytes(const u8* hdr)
{
    static const u16 words[3][38] = {
        /* 48 kHz */
        { 64,64,80,80,96,96,112,112,128,128,160,160,192,192,224,224,256,256,
          320,320,384,384,448,448,512,512,640,640,768,768,896,896,1024,1024,1152,1152,1280,1280 },
        /* 44.1 kHz */
        { 69,70,87,88,104,105,121,122,139,140,174,175,208,209,243,244,278,279,
          348,349,417,418,487,488,557,558,696,697,835,836,975,976,1114,1115,1253,1254,1393,1394 },
        /* 32 kHz */
        { 96,96,120,120,144,144,168,168,192,192,240,240,288,288,336,336,384,384,
          480,480,576,576,672,672,768,768,960,960,1152,1152,1344,1344,1536,1536,1728,1728,1920,1920 }
    };
    u8 fscod = (u8)(hdr[4] >> 6);
    u8 frmsizecod = (u8)(hdr[4] & 0x3Fu);
    if (fscod >= 3u || frmsizecod >= 38u)
        return 0;
    return (u32)words[fscod][frmsizecod] * 2u;
}

static void dmux_es_feed_ac3(DmuxEsSlot* es, const u8* pay, u32 payLen,
                             int hasPts, u64 pts, u64 userData)
{
    if (payLen <= 4u)
        return;
    const u8* audio = pay + 4u;
    u32 audioLen = payLen - 4u;

    u32 appendOff = es->stageLen;
    if (!dmux_es_stage_append(es, audio, audioLen))
        return;

    if (hasPts) {
        dmux_es_push_tag(es, appendOff, pts, pts);
        if (!es->hasAc3Pts) {
            es->ac3Pts = pts;
            es->hasAc3Pts = 1;
        }
    }

    while (es->stageLen >= 6u) {
        u32 sync = 0;
        while (sync + 1u < es->stageLen) {
            if (es->stage[sync] == 0x0Bu && es->stage[sync + 1u] == 0x77u)
                break;
            sync++;
        }
        if (sync > 0) {
            dmux_es_consume_stage(es, sync);
            if (es->stageLen < 6u)
                break;
        }
        if (es->stage[0] != 0x0Bu || es->stage[1] != 0x77u)
            break;

        u32 fsize = ac3_frame_bytes(es->stage);
        if (fsize < 8u || fsize > 4096u) {
            dmux_es_consume_stage(es, 2u);
            continue;
        }
        if (es->stageLen < fsize)
            break;

        for (u32 t = 0; t < es->tagCount; t++) {
            if (es->tags[t].off == 0u || (es->tags[t].off < fsize && !es->hasAc3Pts)) {
                es->ac3Pts = es->tags[t].pts;
                es->hasAc3Pts = 1;
                break;
            }
        }
        u64 outPts = es->hasAc3Pts ? es->ac3Pts : 90000ULL;
        u8 fscod = (u8)(es->stage[4] >> 6);
        u64 tickStep = (fscod == 0u) ? 2880ULL : (fscod == 1u) ? 3135ULL : 4320ULL;

        dmux_es_emit_au(es, es->stage, fsize, outPts, outPts, userData, 1u);
        es->ac3Pts = outPts + tickStep;
        es->hasAc3Pts = 1;
        dmux_es_consume_stage(es, fsize);
    }
}

static u64 parse_pes_ts(const u8* q)
{
    return (((u64)((q[0] >> 1) & 0x07u)) << 30) |
           (((u64)q[1]) << 22) |
           (((u64)((q[2] >> 1) & 0x7Fu)) << 15) |
           (((u64)q[3]) << 7) |
           ((u64)(q[4] >> 1));
}

/* ---------------------------------------------------------------------------
 * Demuxer lifecycle
 * -----------------------------------------------------------------------*/

s32 cellDmuxOpen(const CellDmuxType* type, const CellDmuxResource* res,
                  const CellDmuxCb* cb, CellDmuxHandle* handle)
{
    (void)res;
    if (!type || !handle)
        return (s32)CELL_DMUX_ERROR_ARG;

    u32 st = vm_read32(GUEST_EA(type));
    u32 cbFunc = cb ? vm_read32(GUEST_EA(cb) + 0x00u) : 0u;
    u32 cbArg  = cb ? vm_read32(GUEST_EA(cb) + 0x04u) : 0u;
    printf("[cellDmux] Open(streamType=%u, cbFunc=0x%08X, cbArg=0x%08X)\n",
           st, cbFunc, cbArg);

    DMUX_LOCK();
    for (u32 i = 0; i < CELL_DMUX_MAX_HANDLES; i++) {
        if (!s_dmux[i].in_use) {
            memset(&s_dmux[i], 0, sizeof(s_dmux[i]));
            s_dmux[i].in_use = 1;
            s_dmux[i].cbFunc = cbFunc;
            s_dmux[i].cbArg  = cbArg;
            s_dmux[i].streamType = st;
            DMUX_UNLOCK();
            vm_write32((u32)(uintptr_t)handle, DMUX_HANDLE_OF(i));
            printf("[cellDmux] Open -> handle=%u\n", DMUX_HANDLE_OF(i));
            return CELL_OK;
        }
    }
    DMUX_UNLOCK();
    return (s32)CELL_DMUX_ERROR_BUSY;
}

s32 cellDmuxClose(CellDmuxHandle handle)
{
    printf("[cellDmux] Close(handle=%u)\n", handle);
    u32 slot = DMUX_SLOT_OF(handle);

    DMUX_LOCK();
    if (handle == 0 || slot >= CELL_DMUX_MAX_HANDLES || !s_dmux[slot].in_use) {
        DMUX_UNLOCK();
        return (s32)CELL_DMUX_ERROR_ARG;
    }

    for (u32 i = 0; i < CELL_DMUX_MAX_ES; i++) {
        if (s_es[i].in_use && s_es[i].dmuxSlot == slot) {
            free(s_es[i].stage);
            memset(&s_es[i], 0, sizeof(s_es[i]));
        }
    }
    memset(&s_dmux[slot], 0, sizeof(s_dmux[slot]));
    DMUX_UNLOCK();
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * ES management
 * -----------------------------------------------------------------------*/

s32 cellDmuxEnableEs(CellDmuxHandle handle, const CellDmuxEsFilterId* esFilterId,
                      const CellDmuxEsResource* esRes,
                      const CellDmuxCb* esCb, const void* esSpecificInfo,
                      CellDmuxEsHandle* esHandle)
{
    (void)esSpecificInfo;
    u32 slot = DMUX_SLOT_OF(handle);
    if (!esFilterId || !esRes || !esHandle)
        return (s32)CELL_DMUX_ERROR_ARG;

    u32 fidEa = GUEST_EA(esFilterId);
    u32 resEa = GUEST_EA(esRes);
    u32 cbEa  = esCb ? GUEST_EA(esCb) : 0u;

    CellDmuxEsFilterId fid;
    fid.filterIdMajor     = vm_read32(fidEa + 0x00u);
    fid.filterIdMinor     = vm_read32(fidEa + 0x04u);
    fid.supplementalInfo1 = vm_read32(fidEa + 0x08u);
    fid.supplementalInfo2 = vm_read32(fidEa + 0x0Cu);

    u32 memAddr = vm_read32(resEa + 0x00u);
    u32 memSize = vm_read32(resEa + 0x04u);
    u32 cbFunc  = cbEa ? vm_read32(cbEa + 0x00u) : 0u;
    u32 cbArg   = cbEa ? vm_read32(cbEa + 0x04u) : 0u;

    printf("[cellDmux] EnableEs(dmux=%u, major=0x%X, minor=0x%X, mem=0x%08X+%u, cb=0x%08X)\n",
           handle, fid.filterIdMajor, fid.filterIdMinor, memAddr, memSize, cbFunc);

    DMUX_LOCK();
    if (handle == 0 || slot >= CELL_DMUX_MAX_HANDLES || !s_dmux[slot].in_use) {
        DMUX_UNLOCK();
        return (s32)CELL_DMUX_ERROR_ARG;
    }

    for (u32 i = 0; i < CELL_DMUX_MAX_ES; i++) {
        if (!s_es[i].in_use) {
            memset(&s_es[i], 0, sizeof(s_es[i]));
            s_es[i].in_use = 1;
            s_es[i].dmuxSlot = slot;
            s_es[i].filterId = fid;
            s_es[i].memAddr = memAddr;
            s_es[i].memSize = memSize;
            s_es[i].esCbFunc = cbFunc;
            s_es[i].esCbArg = cbArg;
            dmux_es_reset_state(&s_es[i]);
            DMUX_UNLOCK();
            vm_write32((u32)(uintptr_t)esHandle, DMUX_ES_HANDLE_OF(i));
            return CELL_OK;
        }
    }
    DMUX_UNLOCK();
    return (s32)CELL_DMUX_ERROR_BUSY;
}

s32 cellDmuxDisableEs(CellDmuxEsHandle esHandle)
{
    printf("[cellDmux] DisableEs(es=%u)\n", esHandle);
    u32 esSlot = DMUX_ES_SLOT_OF(esHandle);

    DMUX_LOCK();
    if (esHandle == 0 || esSlot >= CELL_DMUX_MAX_ES || !s_es[esSlot].in_use) {
        DMUX_UNLOCK();
        return (s32)CELL_DMUX_ERROR_ARG;
    }

    free(s_es[esSlot].stage);
    memset(&s_es[esSlot], 0, sizeof(s_es[esSlot]));
    DMUX_UNLOCK();
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Data feeding
 * -----------------------------------------------------------------------*/

s32 cellDmuxSetStream(CellDmuxHandle handle, u32 streamAddr, u32 streamSize,
                       b8 discontinuity, u64 userData)
{
    u32 slot = DMUX_SLOT_OF(handle);

    typedef struct {
        u32 esSlot;
        u32 count;
        u32 cbFunc;
        u32 cbArg;
    } EsNotifyItem;
    EsNotifyItem esNotifies[CELL_DMUX_MAX_ES];
    u32 esNotifyNum = 0;
    u32 dmuxCbFunc = 0, dmuxCbArg = 0;

    DMUX_LOCK();
    if (handle == 0 || slot >= CELL_DMUX_MAX_HANDLES || !s_dmux[slot].in_use) {
        DMUX_UNLOCK();
        return (s32)CELL_DMUX_ERROR_ARG;
    }

    DmuxSlot* dmux = &s_dmux[slot];

    /* Backpressure: keep ample queue & ringbuffer headroom before accepting a chunk */
    if (!discontinuity) {
        for (u32 i = 0; i < CELL_DMUX_MAX_ES; i++) {
            DmuxEsSlot* es = &s_es[i];
            if (!es->in_use || es->dmuxSlot != slot)
                continue;
            u32 isVideo = ((es->filterId.filterIdMajor & 0xF0u) == 0xE0u);
            u32 needRing, maxNeed;
            if (isVideo) {
                needRing = es->stageLen + streamSize + 0x20000u;
                maxNeed = (es->memSize > 0x2000u) ? (es->memSize / 2u - 0x1000u) : (es->memSize / 2u);
            } else {
                needRing = (es->memSize > 0x4000u) ? ((es->memSize * 3u) / 4u) : (es->memSize / 2u);
                maxNeed = needRing;
            }
            if (needRing > maxNeed)
                needRing = maxNeed;
            u32 totalQ = es->qUnreadCount + es->qInFlightCount;
            if (totalQ > 0u &&
                (totalQ >= (DMUX_AU_QUEUE_CAP - 64u) || dmux_es_ring_free(es) < needRing)) {
                DMUX_UNLOCK();
                return (s32)CELL_DMUX_ERROR_BUSY;
            }
        }
    }

    dmux->streamAddr = streamAddr;
    dmux->streamSize = streamSize;
    dmux->userData = userData;

    for (u32 i = 0; i < CELL_DMUX_MAX_ES; i++) {
        if (s_es[i].in_use && s_es[i].dmuxSlot == slot) {
            if (discontinuity)
                dmux_es_reset_state(&s_es[i]);
            else
                s_es[i].batchEmitted = 0;
        }
    }
    if (discontinuity)
        dmux->auSeqNo = 0;

    const u8* src = GUEST_PTR((uintptr_t)streamAddr, const u8*);
    if (src && streamSize >= 4u) {
        u32 pos = 0;
        while (pos + 4u <= streamSize) {
            if (src[pos] != 0x00u || src[pos + 1u] != 0x00u || src[pos + 2u] != 0x01u) {
                pos++;
                continue;
            }
            u8 sc = src[pos + 3u];
            if (sc == 0xBAu) {
                if (pos + 14u > streamSize)
                    break;
                u32 stuff = src[pos + 13u] & 0x07u;
                pos += 14u + stuff;
                continue;
            }
            if (sc == 0xB9u) {
                pos += 4u;
                continue;
            }
            if (pos + 6u > streamSize)
                break;
            u32 pktLen = be16(src + pos + 4u);
            if (pktLen == 0u || pos + 6u + pktLen > streamSize) {
                pos += 4u;
                continue;
            }

            if ((sc >= 0xE0u && sc <= 0xEFu) || sc == 0xBDu) {
                if (pktLen >= 3u) {
                    u8 flags2 = src[pos + 7u];
                    u8 hdrLen = src[pos + 8u];
                    u32 payOff = 9u + (u32)hdrLen;
                    if (payOff < 6u + pktLen) {
                        const u8* pay = src + pos + payOff;
                        u32 payLen = (6u + pktLen) - payOff;
                        int hasPts = (flags2 & 0x80u) != 0 && hdrLen >= 5u && (pos + 14u <= streamSize);
                        u64 pts = hasPts ? parse_pes_ts(src + pos + 9u) : 0ULL;
                        u64 dts = pts;
                        if ((flags2 & 0xC0u) == 0xC0u && hdrLen >= 10u && (pos + 19u <= streamSize))
                            dts = parse_pes_ts(src + pos + 14u);

                        for (u32 i = 0; i < CELL_DMUX_MAX_ES; i++) {
                            DmuxEsSlot* es = &s_es[i];
                            if (!es->in_use || es->dmuxSlot != slot)
                                continue;
                            if (es->filterId.filterIdMajor != (u32)sc)
                                continue;
                            if ((sc & 0xF0u) == 0xE0u) {
                                dmux_es_feed_video(es, pay, payLen, hasPts, pts, dts, userData);
                            } else if (sc == 0xBDu && payLen > 4u) {
                                if (pay[0] == (u8)es->filterId.filterIdMinor &&
                                    (pay[0] & 0xF0u) == 0x30u) {
                                    dmux_es_feed_ac3(es, pay, payLen, hasPts, pts, userData);
                                }
                            }
                        }
                    }
                }
            }

            pos += 6u + pktLen;
        }
    }

    static int s_dmux_log = 0;
    if (s_dmux_log < 8) {
        s_dmux_log++;
        printf("[cellDmux] SetStream(handle=%u, size=%u, discont=%d) ->",
               handle, streamSize, discontinuity);
        for (u32 i = 0; i < CELL_DMUX_MAX_ES; i++) {
            if (s_es[i].in_use && s_es[i].dmuxSlot == slot)
                printf(" es%u:%u_aus", DMUX_ES_HANDLE_OF(i), s_es[i].batchEmitted);
        }
        printf("\n");
    }

    for (u32 i = 0; i < CELL_DMUX_MAX_ES; i++) {
        DmuxEsSlot* es = &s_es[i];
        if (es->in_use && es->dmuxSlot == slot && es->batchEmitted > 0) {
            esNotifies[esNotifyNum].esSlot = i;
            esNotifies[esNotifyNum].count  = es->batchEmitted;
            esNotifies[esNotifyNum].cbFunc = es->esCbFunc;
            esNotifies[esNotifyNum].cbArg  = es->esCbArg;
            esNotifyNum++;
        }
    }
    dmux->auSeqNo++;
    dmuxCbFunc = dmux->cbFunc;
    dmuxCbArg  = dmux->cbArg;
    DMUX_UNLOCK();

    /* Dispatch all guest callbacks with s_dmux_lock UNLOCKED */
    for (u32 n = 0; n < esNotifyNum; n++) {
        for (u32 k = 0; k < esNotifies[n].count; k++) {
            dmux_fire_es_cb(slot, esNotifies[n].esSlot,
                            esNotifies[n].cbFunc, esNotifies[n].cbArg,
                            CELL_DMUX_ES_MSG_TYPE_AU_FOUND, 0);
        }
    }
    dmux_fire_cb(slot, dmuxCbFunc, dmuxCbArg, CELL_DMUX_MSG_TYPE_DEMUX_DONE, 0);
    return CELL_OK;
}

s32 cellDmuxResetStream(CellDmuxHandle handle)
{
    printf("[cellDmux] ResetStream(handle=%u)\n", handle);
    u32 slot = DMUX_SLOT_OF(handle);

    DMUX_LOCK();
    if (handle == 0 || slot >= CELL_DMUX_MAX_HANDLES || !s_dmux[slot].in_use) {
        DMUX_UNLOCK();
        return (s32)CELL_DMUX_ERROR_ARG;
    }

    for (u32 i = 0; i < CELL_DMUX_MAX_ES; i++) {
        if (s_es[i].in_use && s_es[i].dmuxSlot == slot)
            dmux_es_reset_state(&s_es[i]);
    }
    s_dmux[slot].streamAddr = 0;
    s_dmux[slot].streamSize = 0;
    s_dmux[slot].auSeqNo = 0;
    u32 cbFunc = s_dmux[slot].cbFunc;
    u32 cbArg  = s_dmux[slot].cbArg;
    DMUX_UNLOCK();

    dmux_fire_cb(slot, cbFunc, cbArg, CELL_DMUX_MSG_TYPE_DEMUX_DONE, 0);
    return CELL_OK;
}

s32 cellDmuxResetStreamAndWaitDone(CellDmuxHandle handle)
{
    return cellDmuxResetStream(handle);
}

/* ---------------------------------------------------------------------------
 * AU retrieval
 * -----------------------------------------------------------------------*/

static void dmux_write_au_info_guest(u32 ea, const CellDmuxAuInfo* au)
{
    vm_write32(ea + 0x00u, au->auAddr);
    vm_write32(ea + 0x04u, au->auSize);
    vm_write32(ea + 0x08u, au->auMaxSize);
    vm_write32(ea + 0x0Cu, au->isRap);
    vm_write64(ea + 0x10u, au->userData);
    vm_write64(ea + 0x18u, au->pts);
    vm_write64(ea + 0x20u, au->dts);
}

static s32 dmux_get_au_internal(CellDmuxEsHandle esHandle, CellDmuxAuInfo** auInfo,
                                u32* auInfoNum, int consume)
{
    u32 esSlot = DMUX_ES_SLOT_OF(esHandle);

    DMUX_LOCK();
    if (esHandle == 0 || esSlot >= CELL_DMUX_MAX_ES || !s_es[esSlot].in_use) {
        DMUX_UNLOCK();
        return (s32)CELL_DMUX_ERROR_ARG;
    }

    DmuxEsSlot* es = &s_es[esSlot];
    if (es->qUnreadCount == 0u) {
        DMUX_UNLOCK();
        return (s32)CELL_DMUX_ERROR_EMPTY;
    }

    CellDmuxAuInfo au = es->q[es->qUnreadHead];
    if (consume) {
        es->qUnreadHead = (es->qUnreadHead + 1u) % DMUX_AU_QUEUE_CAP;
        es->qUnreadCount--;
        es->qInFlightCount++;
    }
    DMUX_UNLOCK();

    u32 infoEa = DMUX_AU_INFO_EA(esSlot);
    dmux_write_au_info_guest(infoEa, &au);

    if (auInfo)
        vm_write32((u32)(uintptr_t)auInfo, infoEa);
    if (auInfoNum)
        vm_write32((u32)(uintptr_t)auInfoNum, 1u);

    return CELL_OK;
}

s32 cellDmuxGetAu(CellDmuxEsHandle esHandle, CellDmuxAuInfo** auInfo, u32* auInfoNum)
{
    return dmux_get_au_internal(esHandle, auInfo, auInfoNum, 1);
}

s32 cellDmuxPeekAu(CellDmuxEsHandle esHandle, CellDmuxAuInfo** auInfo, u32* auInfoNum)
{
    return dmux_get_au_internal(esHandle, auInfo, auInfoNum, 0);
}

s32 cellDmuxReleaseAu(CellDmuxEsHandle esHandle)
{
    u32 esSlot = DMUX_ES_SLOT_OF(esHandle);

    DMUX_LOCK();
    if (esHandle == 0 || esSlot >= CELL_DMUX_MAX_ES || !s_es[esSlot].in_use) {
        DMUX_UNLOCK();
        return (s32)CELL_DMUX_ERROR_ARG;
    }

    DmuxEsSlot* es = &s_es[esSlot];
    if (es->qInFlightCount > 0u) {
        es->qRelHead = (es->qRelHead + 1u) % DMUX_AU_QUEUE_CAP;
        es->qInFlightCount--;
    } else if (es->qUnreadCount > 0u) {
        es->qRelHead = (es->qRelHead + 1u) % DMUX_AU_QUEUE_CAP;
        es->qUnreadHead = es->qRelHead;
        es->qUnreadCount--;
    } else {
        DMUX_UNLOCK();
        return (s32)CELL_DMUX_ERROR_EMPTY;
    }

    if (es->qUnreadCount + es->qInFlightCount == 0u) {
        es->ringHead = 0;
        es->ringTail = 0;
    } else {
        es->ringHead = es->q[es->qRelHead].auAddr - es->memAddr;
    }
    DMUX_UNLOCK();
    return CELL_OK;
}

s32 cellDmuxFlushEs(CellDmuxEsHandle esHandle)
{
    printf("[cellDmux] FlushEs(es=%u)\n", esHandle);
    u32 esSlot = DMUX_ES_SLOT_OF(esHandle);

    DMUX_LOCK();
    if (esHandle == 0 || esSlot >= CELL_DMUX_MAX_ES || !s_es[esSlot].in_use) {
        DMUX_UNLOCK();
        return (s32)CELL_DMUX_ERROR_ARG;
    }

    DmuxEsSlot* es = &s_es[esSlot];
    es->batchEmitted = 0;
    int emittedLast = 0;
    if ((es->filterId.filterIdMajor & 0xF0u) == 0xE0u && es->seenPic && es->stageLen > 0) {
        u64 outPts = es->hasCurPts ? es->curPts : ~0ULL;
        u64 outDts = es->hasCurPts ? es->curDts : ~0ULL;
        if (dmux_es_emit_au(es, es->stage, es->stageLen, outPts, outDts,
                            es->curUserData, (u32)es->hasRap)) {
            es->stageLen = 0;
            es->seenPic = 0;
            es->hasCurPts = 0;
            es->hasNextPts = 0;
            emittedLast = 1;
        }
    }
    u32 dmuxSlot = es->dmuxSlot;
    u32 cbFunc = es->esCbFunc;
    u32 cbArg  = es->esCbArg;
    DMUX_UNLOCK();

    if (emittedLast)
        dmux_fire_es_cb(dmuxSlot, esSlot, cbFunc, cbArg, CELL_DMUX_ES_MSG_TYPE_AU_FOUND, 0);
    dmux_fire_es_cb(dmuxSlot, esSlot, cbFunc, cbArg, CELL_DMUX_ES_MSG_TYPE_FLUSH_DONE, 0);
    return CELL_OK;
}
