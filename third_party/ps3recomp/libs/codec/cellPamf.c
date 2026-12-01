/*
 * ps3recomp - cellPamf HLE implementation
 *
 * Parses PAMF container headers to extract stream information.
 * The actual PAMF header format is parsed to provide correct stream
 * counts and codec parameters to cellDmux/cellVdec/cellAdec.
 */

#include "cellPamf.h"
#include "../../runtime/ppu/ppu_memory.h"   /* GUEST_PTR, vm_write*: guest EA -> host pointer */
#include <stdio.h>
#include <string.h>

_Static_assert(sizeof(CellPamfAvcInfo) == 0x18, "CellPamfAvcInfo must be 24 bytes");
_Static_assert(sizeof(CellPamfM2vInfo) == 0x18, "CellPamfM2vInfo must be 24 bytes");

/* ---------------------------------------------------------------------------
 * PAMF file header layout (big-endian on disc)
 *
 * Offset  Size  Description
 * 0x00    4     Magic "PAMF"
 * 0x04    4     Version (typically 0x00040100)
 * 0x08    4     Data offset (header size / start of mux data)
 * 0x0C    4     Data size
 * 0x10    4     Stream descriptor table offset
 * 0x14    2     Number of streams
 * 0x18    4     Presentation start time (90kHz ticks)
 * 0x1C    4     Presentation end time (90kHz ticks)
 * 0x20    4     Mux rate (bytes/sec)
 * 0x24    4     EP table offset
 * 0x28    4     EP count
 *
 * We access these via raw byte offsets rather than a packed struct to
 * avoid alignment/padding issues across compilers.
 * -----------------------------------------------------------------------*/

#define PAMF_OFF_MAGIC            0x00
#define PAMF_OFF_VERSION          0x04
#define PAMF_OFF_DATA_OFFSET      0x08
#define PAMF_OFF_DATA_SIZE        0x0C
#define PAMF_OFF_STREAM_TABLE     0x10
#define PAMF_OFF_NUM_STREAMS      0x14
#define PAMF_OFF_PRESENT_START    0x18
#define PAMF_OFF_PRESENT_END      0x1C
#define PAMF_OFF_MUX_RATE         0x20
#define PAMF_OFF_EP_OFFSET        0x24
#define PAMF_OFF_EP_COUNT         0x28

/* Minimum valid header size (enough to read all fields above) */
#define PAMF_MIN_HEADER_SIZE      0x2C

/* Stream descriptor size (fixed 24 bytes per descriptor) */
#define PAMF_STREAM_DESC_SIZE     24

/* Raw stream type values in the PAMF file (different from SDK constants!) */
#define PAMF_RAW_TYPE_AVC         1
#define PAMF_RAW_TYPE_M2V         2
#define PAMF_RAW_TYPE_ATRAC3PLUS  3
#define PAMF_RAW_TYPE_AC3         4
#define PAMF_RAW_TYPE_LPCM        5
#define PAMF_RAW_TYPE_USERDATA    6

/* ---------------------------------------------------------------------------
 * Endian helpers (PAMF is big-endian)
 * -----------------------------------------------------------------------*/
static u32 be32(const void* p)
{
    const u8* b = (const u8*)p;
    return ((u32)b[0] << 24) | ((u32)b[1] << 16) | ((u32)b[2] << 8) | b[3];
}

static u64 be64(const void* p)
{
    const u8* b = (const u8*)p;
    return ((u64)be32(b) << 32) | be32(b + 4);
}

static u16 be16(const void* p)
{
    const u8* b = (const u8*)p;
    return ((u16)b[0] << 8) | b[1];
}

/* ---------------------------------------------------------------------------
 * Raw-type to SDK-type conversion
 * -----------------------------------------------------------------------*/
static s32 raw_type_to_sdk(u8 rawType)
{
    switch (rawType) {
    case PAMF_RAW_TYPE_AVC:        return CELL_PAMF_STREAM_TYPE_AVC;
    case PAMF_RAW_TYPE_M2V:        return CELL_PAMF_STREAM_TYPE_M2V;
    case PAMF_RAW_TYPE_ATRAC3PLUS: return CELL_PAMF_STREAM_TYPE_ATRAC3PLUS;
    case PAMF_RAW_TYPE_AC3:        return CELL_PAMF_STREAM_TYPE_AC3;
    case PAMF_RAW_TYPE_LPCM:       return CELL_PAMF_STREAM_TYPE_PAMF_LPCM;
    case PAMF_RAW_TYPE_USERDATA:   return CELL_PAMF_STREAM_TYPE_USER_DATA;
    default:                       return -1;
    }
}

/* ---------------------------------------------------------------------------
 * Reader state lives HOST-side, keyed by the guest EA.
 *
 * The title allocates a CellPamfReader and passes its address in. Our
 * CellPamfReader is a HOST-layout struct -- an 8-byte void* first member, 32
 * bytes total -- while the guest's is 28 bytes with a 4-byte pointer. So we
 * cannot simply translate the pointer and write through it: that stores four
 * bytes past the end of the caller's struct, and the pamfAddr field would hold
 * a 64-bit host pointer the guest could never use. Key off the EA instead and
 * never write the guest's copy; the title treats the reader as opaque.
 *
 * ponytail: linear scan over 8 slots. A title juggling more PAMF readers than
 * that wants a hash; nothing has needed even two.
 * -----------------------------------------------------------------------*/
#define PAMF_MAX_READERS 8
static struct { u32 ea; int in_use; CellPamfReader r; } s_readers[PAMF_MAX_READERS];

static CellPamfReader* pamf_host(CellPamfReader* guest_ea)
{
    u32 ea = (u32)(uintptr_t)guest_ea;
    if (!ea)
        return NULL;
    for (int i = 0; i < PAMF_MAX_READERS; i++)
        if (s_readers[i].in_use && s_readers[i].ea == ea)
            return &s_readers[i].r;
    for (int i = 0; i < PAMF_MAX_READERS; i++)
        if (!s_readers[i].in_use) {
            s_readers[i].in_use = 1;
            s_readers[i].ea = ea;
            memset(&s_readers[i].r, 0, sizeof(s_readers[i].r));
            return &s_readers[i].r;
        }
    return NULL;
}

/* The reader a successful cellPamfReaderInitialize set up at this EA, or NULL.
 * Every call except Initialize goes through this. pamf_host hands out a fresh,
 * zeroed slot for an EA it hasn't seen, which only Initialize should do: a
 * getter called on a reader the title never initialised (its movie never
 * opened, say) got a slot with pamfAddr NULL and read the header through it.
 * An Initialize that failed leaves its slot with pamfAddr NULL, so that reader
 * stays invalid too. */
static CellPamfReader* pamf_get(CellPamfReader* guest_ea)
{
    u32 ea = (u32)(uintptr_t)guest_ea;
    if (!ea)
        return NULL;
    for (int i = 0; i < PAMF_MAX_READERS; i++)
        if (s_readers[i].in_use && s_readers[i].ea == ea)
            return s_readers[i].r.pamfAddr ? &s_readers[i].r : NULL;
    return NULL;
}

/* --------------------------------------------------------------------------- 
 * Reader lifecycle
 * -----------------------------------------------------------------------*/

s32 cellPamfReaderInitialize(CellPamfReader* reader, void* pamfAddr,
                              u32 pamfSize, u32 attribute)
{
    reader = pamf_host(reader);
    (void)attribute;

    printf("[cellPamf] ReaderInitialize(addr=%p, size=%u)\n", pamfAddr, pamfSize);

    if (!reader || !pamfAddr || (pamfSize != 0 && pamfSize < PAMF_MIN_HEADER_SIZE))
        return (s32)CELL_PAMF_ERROR_INVALID_ARG;

    pamfAddr = GUEST_PTR(pamfAddr, void*);
    const u8* base = (const u8*)pamfAddr;

    /* Verify magic */
    u32 magic = be32(base + PAMF_OFF_MAGIC);
    if (magic != CELL_PAMF_MAGIC) {
        printf("[cellPamf] Invalid PAMF magic: 0x%08X\n", magic);
        return (s32)CELL_PAMF_ERROR_INVALID_HEADER;
    }

    u32 hdrOff = be32(base + PAMF_OFF_DATA_OFFSET);
    u32 effectiveSize = pamfSize;
    if (effectiveSize == 0) {
        u32 secBytes = (hdrOff > 0 && hdrOff < 0x100u) ? (hdrOff << 11) : hdrOff;
        effectiveSize = (secBytes >= PAMF_MIN_HEADER_SIZE && secBytes <= 0x10000u) ? secBytes : 0x800u;
    }

    reader->pamfAddr = pamfAddr;
    reader->pamfSize = effectiveSize;
    reader->dataOffset = hdrOff;
    reader->dataSize = be32(base + PAMF_OFF_DATA_SIZE);
    reader->streamTableOffset = be32(base + PAMF_OFF_STREAM_TABLE);
    reader->numStreams = (u8)be16(base + PAMF_OFF_NUM_STREAMS);
    reader->currentStream = 0;
    reader->currentEP = 0;

    int pamf41 = (reader->streamTableOffset == 0 && reader->numStreams == 0 &&
                  effectiveSize >= 0x88 && be32(base + 0x50) != 0);
    if (pamf41) {
        reader->streamTableOffset = 0x88;
        reader->numStreams = (u8)be16(base + 0x86);
    }

    u32 muxRate = pamf41 ? be32(base + 0x62) : be32(base + PAMF_OFF_MUX_RATE);

    printf("[cellPamf] PAMF v%08X (%s): %u streams, dataOffset=0x%X, dataSize=%u, "
           "streamTableOff=0x%X, muxRate=%u\n",
           be32(base + PAMF_OFF_VERSION),
           pamf41 ? "PAMF0041" : "legacy",
           reader->numStreams, reader->dataOffset, reader->dataSize,
           reader->streamTableOffset, muxRate);

    /* Log each stream descriptor */
    u32 descSize = pamf41 ? 48u : PAMF_STREAM_DESC_SIZE;
    for (u32 i = 0; i < reader->numStreams; i++) {
        if (reader->streamTableOffset + (i + 1u) * descSize > reader->pamfSize)
            break;
        const u8* desc = base + reader->streamTableOffset + i * descSize;
        if (pamf41) {
            printf("[cellPamf]   stream[%u]: coding=0x%02X id=0x%02X sub=0x%02X\n",
                   i, desc[0], desc[4], desc[5]);
        } else {
            u8 rawType = desc[0];
            u8 channel = desc[1];
            s32 sdkType = raw_type_to_sdk(rawType);
            printf("[cellPamf]   stream[%u]: rawType=%u (sdk=%d) channel=%u\n",
                   i, rawType, sdkType, channel);
        }
    }

    return CELL_OK;
}

s32 cellPamfReaderGetPresentationStartTime(CellPamfReader* reader, u64* startTime)
{
    reader = pamf_get(reader);
    if (!reader || !startTime)
        return (s32)CELL_PAMF_ERROR_INVALID_ARG;

    const u8* base = (const u8*)reader->pamfAddr;
    vm_write64((u32)(uintptr_t)startTime, (u64)be32(base + PAMF_OFF_PRESENT_START));
    return CELL_OK;
}

s32 cellPamfReaderGetPresentationEndTime(CellPamfReader* reader, u64* endTime)
{
    reader = pamf_get(reader);
    if (!reader || !endTime)
        return (s32)CELL_PAMF_ERROR_INVALID_ARG;

    const u8* base = (const u8*)reader->pamfAddr;
    vm_write64((u32)(uintptr_t)endTime, (u64)be32(base + PAMF_OFF_PRESENT_END));
    return CELL_OK;
}

u32 cellPamfReaderGetMuxRateBound(CellPamfReader* reader)
{
    reader = pamf_get(reader);
    if (!reader)
        return 0;

    const u8* base = (const u8*)reader->pamfAddr;
    return be32(base + PAMF_OFF_MUX_RATE);
}

/* ---------------------------------------------------------------------------
 * Stream queries
 * -----------------------------------------------------------------------*/

s32 cellPamfReaderGetNumberOfStreams(CellPamfReader* reader)
{
    reader = pamf_get(reader);
    if (!reader)
        return (s32)CELL_PAMF_ERROR_INVALID_ARG;

    return reader->numStreams;
}

static int pamf41_reader(const CellPamfReader* reader)
{
    const u8* base = reader ? (const u8*)reader->pamfAddr : NULL;
    return base && reader->pamfSize >= 0x88 &&
           be32(base + PAMF_OFF_STREAM_TABLE) == 0 && be32(base + 0x50) != 0;
}

static void pamf41_decode_type_ch(const u8* desc, s32* outSdkType, u8* outCh)
{
    u8 sid = desc[4], sub = desc[5], cod = desc[0];
    if ((sid & 0xF0u) == 0xE0u) {
        if (cod == 0x1Bu)
            *outSdkType = CELL_PAMF_STREAM_TYPE_AVC;
        else if (cod == 0x02u || cod == 0x01u)
            *outSdkType = CELL_PAMF_STREAM_TYPE_M2V;
        else
            *outSdkType = CELL_PAMF_STREAM_TYPE_AVC;
        *outCh = (u8)(sid & 0x0Fu);
    } else if (sid == 0xBDu) {
        if (cod == 0xDCu)
            *outSdkType = CELL_PAMF_STREAM_TYPE_ATRAC3PLUS;
        else if (cod == 0x80u || (sub & 0xF0u) == 0x40u)
            *outSdkType = CELL_PAMF_STREAM_TYPE_PAMF_LPCM;
        else if (cod == 0x81u || (sub & 0xF0u) == 0x30u)
            *outSdkType = CELL_PAMF_STREAM_TYPE_AC3;
        else if ((sub & 0xF0u) == 0x00u)
            *outSdkType = CELL_PAMF_STREAM_TYPE_ATRAC3PLUS;
        else
            *outSdkType = CELL_PAMF_STREAM_TYPE_AC3;
        *outCh = (u8)(sub & 0x0Fu);
    } else {
        *outSdkType = CELL_PAMF_STREAM_TYPE_USER_DATA;
        *outCh = 0;
    }
}

static int pamf_type_matches(s32 actual, u8 query)
{
    if (actual < 0)
        return 0;
    if (query == CELL_PAMF_STREAM_TYPE_VIDEO)
        return actual == CELL_PAMF_STREAM_TYPE_AVC || actual == CELL_PAMF_STREAM_TYPE_M2V;
    if (query == CELL_PAMF_STREAM_TYPE_AUDIO)
        return actual == CELL_PAMF_STREAM_TYPE_ATRAC3PLUS ||
               actual == CELL_PAMF_STREAM_TYPE_PAMF_LPCM ||
               actual == CELL_PAMF_STREAM_TYPE_AC3;
    return actual == (s32)query;
}

/* Get pointer to raw stream descriptor bytes by absolute index */
static const u8* get_stream_desc_raw(CellPamfReader* reader, u32 index)
{
    if (!reader || index >= reader->numStreams)
        return NULL;

    const u8* base = (const u8*)reader->pamfAddr;
    u32 stride = pamf41_reader(reader) ? 48u : PAMF_STREAM_DESC_SIZE;
    u32 off = reader->streamTableOffset + index * stride;
    if (off + stride > reader->pamfSize)
        return NULL;
    return base + off;
}

/* Get SDK stream type for a given absolute stream index */
static s32 get_stream_sdk_type(CellPamfReader* reader, u32 index)
{
    const u8* desc = get_stream_desc_raw(reader, index);
    if (!desc) return -1;
    if (pamf41_reader(reader)) {
        s32 sdkType = -1; u8 ch = 0;
        pamf41_decode_type_ch(desc, &sdkType, &ch);
        return sdkType;
    }
    return raw_type_to_sdk(desc[0]);
}

s32 cellPamfReaderGetNumberOfSpecificStreams(CellPamfReader* reader, u8 streamType)
{
    reader = pamf_get(reader);
    if (!reader)
        return (s32)CELL_PAMF_ERROR_INVALID_ARG;

    s32 count = 0;
    for (u32 i = 0; i < reader->numStreams; i++) {
        if (pamf_type_matches(get_stream_sdk_type(reader, i), streamType))
            count++;
    }
    return count;
}

s32 cellPamfReaderSetStreamWithType(CellPamfReader* reader, u8 streamType, u32 streamIndex)
{
    reader = pamf_get(reader);
    if (!reader)
        return (s32)CELL_PAMF_ERROR_INVALID_ARG;

    u32 found = 0;
    for (u32 i = 0; i < reader->numStreams; i++) {
        if (pamf_type_matches(get_stream_sdk_type(reader, i), streamType)) {
            if (found == streamIndex) {
                reader->currentStream = (u8)i;
                return CELL_OK;
            }
            found++;
        }
    }
    return (s32)CELL_PAMF_ERROR_STREAM_NOT_FOUND;
}

s32 cellPamfReaderSetStreamWithTypeAndChannel(CellPamfReader* reader, u8 streamType, u32 channel)
{
    /* Forward the GUEST pointer untouched: cellPamfReaderSetStreamWithType
     * resolves it itself, and pamf_get keys on the guest EA -- handing it an
     * already-resolved host pointer would key a second, empty slot. */
    return cellPamfReaderSetStreamWithType(reader, streamType, channel);
}

s32 cellPamfReaderSetStreamWithTypeAndIndex(CellPamfReader* reader, u8 streamType, u32 streamIndex);
s32 cellPamfReaderSetStreamWithTypeAndIndex(CellPamfReader* reader, u8 streamType, u32 streamIndex)
{
    return cellPamfReaderSetStreamWithType(reader, streamType, streamIndex);
}

s32 cellPamfReaderGetStreamTypeAndChannel(CellPamfReader* reader, u8* streamType, u8* ch);
s32 cellPamfReaderGetStreamTypeAndChannel(CellPamfReader* reader, u8* streamType, u8* ch)
{
    reader = pamf_get(reader);
    if (!reader)
        return (s32)CELL_PAMF_ERROR_INVALID_ARG;

    const u8* desc = get_stream_desc_raw(reader, reader->currentStream);
    if (!desc)
        return (s32)CELL_PAMF_ERROR_STREAM_NOT_FOUND;

    s32 sdkType = -1;
    u8 channel = 0;
    if (pamf41_reader(reader)) {
        pamf41_decode_type_ch(desc, &sdkType, &channel);
    } else {
        sdkType = raw_type_to_sdk(desc[0]);
        channel = desc[1];
    }
    if (sdkType < 0)
        return (s32)CELL_PAMF_ERROR_NOT_AVAILABLE;

    if (streamType) vm_write8((u32)(uintptr_t)streamType, (u8)sdkType);
    if (ch)         vm_write8((u32)(uintptr_t)ch, channel);
    return CELL_OK;
}

s32 cellPamfReaderSetStreamWithIndex(CellPamfReader* reader, u32 streamIndex)
{
    reader = pamf_get(reader);
    if (!reader)
        return (s32)CELL_PAMF_ERROR_INVALID_ARG;

    if (streamIndex >= reader->numStreams)
        return (s32)CELL_PAMF_ERROR_STREAM_NOT_FOUND;

    reader->currentStream = (u8)streamIndex;
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Sample rate / channel lookup helpers for audio descriptors
 * -----------------------------------------------------------------------*/
static u32 audio_sample_rate(u8 code)
{
    switch (code) {
    case 1: return 48000;
    case 2: return 48000;
    default: return 48000;
    }
}

static u8 audio_channels(u8 code)
{
    switch (code) {
    case 1: return 1;
    case 2: return 2;
    case 6: return 6;
    case 8: return 8;
    default: return 2;
    }
}

static u8 lpcm_bits(u8 code)
{
    switch (code) {
    case 1: return 16;
    case 2: return 24;
    default: return 16;
    }
}

/* ---------------------------------------------------------------------------
 * Stream info extraction — reads real codec parameters from descriptors
 *
 * Stream descriptor layout (24 bytes, big-endian):
 *   Byte  0:    stream type (raw: 1=AVC, 2=M2V, 3=ATRAC3+, 4=AC3, 5=LPCM)
 *   Byte  1:    channel index
 *   For AVC (type 1):
 *     Byte  2:  profileIdc (66=baseline, 77=main, 100=high)
 *     Byte  3:  levelIdc
 *     Byte  4:  frameMbsOnlyFlag (bit 7), videoSignalInfoFlag (bit 6)
 *     Byte  5:  frameRateCode (upper nibble), aspectRatioIdc (lower nibble)
 *     Bytes 6-7:   sarWidth  (be16)
 *     Bytes 8-9:   sarHeight (be16)
 *     Bytes 14-15:  horizontalSize (be16)
 *     Bytes 16-17:  verticalSize   (be16)
 *     Bytes 18-19:  frameCropLeft/Right
 *     Bytes 20-21:  frameCropTop/Bottom
 *   For ATRAC3+ (type 3) / AC3 (type 4):
 *     Byte 10:  channel configuration
 *     Byte 12:  sample rate code
 *   For LPCM (type 5):
 *     Byte 10:  channel configuration
 *     Byte 11:  bits-per-sample code
 *     Byte 12:  sample rate code
 * -----------------------------------------------------------------------*/

#define PAMF_BSWAP16(v) ((u16)__builtin_bswap16((u16)(v)))
#define PAMF_BSWAP32(v) ((u32)__builtin_bswap32((u32)(v)))
#define PAMF_SET_BE(dst, val) do { \
    u32 _v = (u32)(val); \
    if (sizeof(dst) == 4) { u32 _be = PAMF_BSWAP32(_v); memcpy(&(dst), &_be, 4); } \
    else if (sizeof(dst) == 2) { u16 _be = PAMF_BSWAP16(_v); memcpy(&(dst), &_be, 2); } \
    else { u8 _be = (u8)_v; memcpy(&(dst), &_be, 1); } \
} while (0)

s32 cellPamfReaderGetStreamInfo(CellPamfReader* reader, void* info, u32 infoSize)
{
    reader = pamf_get(reader);
    if (!reader || !info)
        return (s32)CELL_PAMF_ERROR_INVALID_ARG;

    info = GUEST_PTR(info, void*);
    const u8* desc = get_stream_desc_raw(reader, reader->currentStream);
    if (!desc)
        return (s32)CELL_PAMF_ERROR_STREAM_NOT_FOUND;

    int pamf41 = pamf41_reader(reader);
    s32 sdkType = get_stream_sdk_type(reader, reader->currentStream);

    switch (sdkType) {
    case CELL_PAMF_STREAM_TYPE_AVC:
        if (infoSize >= sizeof(CellPamfAvcInfo)) {
            CellPamfAvcInfo* avc = (CellPamfAvcInfo*)info;
            memset(avc, 0, sizeof(*avc));
            u16 w, h, sarW = 1, sarH = 1;
            u16 cropL = 0, cropR = 0, cropT = 0, cropB = 0;
            if (pamf41) {
                avc->profileIdc            = desc[0x10] ? desc[0x10] : 0x4D;
                avc->levelIdc              = desc[0x11] ? desc[0x11] : 0x28;
                avc->frameMbsOnlyFlag      = 1;
                avc->videoSignalInfoFlag   = 0;
                avc->frameRateCode         = 3; /* CELL_PAMF_AVC_FRC_30000_1001 (29.97Hz) */
                avc->aspectRatioIdc        = desc[0x13] ? desc[0x13] : 1;
                w = be16(desc + 0x1C);
                h = be16(desc + 0x1E);
                if (!w) w = 1280;
                if (!h) h = 720;
            } else {
                avc->profileIdc            = desc[2];
                avc->levelIdc              = desc[3];
                avc->frameMbsOnlyFlag      = (desc[4] >> 7) & 1;
                avc->videoSignalInfoFlag   = (desc[4] >> 6) & 1;
                avc->frameRateCode         = (desc[5] >> 4) & 0x0F;
                avc->aspectRatioIdc        = desc[5] & 0x0F;
                sarW                       = be16(desc + 6);
                sarH                       = be16(desc + 8);
                w                          = be16(desc + 14);
                h                          = be16(desc + 16);
                cropL                      = desc[18];
                cropR                      = desc[19];
                cropT                      = desc[20];
                cropB                      = desc[21];
            }
            PAMF_SET_BE(avc->sarWidth, sarW);
            PAMF_SET_BE(avc->sarHeight, sarH);
            PAMF_SET_BE(avc->horizontalSize, w);
            PAMF_SET_BE(avc->verticalSize, h);
            PAMF_SET_BE(avc->frameCropLeftOffset, cropL);
            PAMF_SET_BE(avc->frameCropRightOffset, cropR);
            PAMF_SET_BE(avc->frameCropTopOffset, cropT);
            PAMF_SET_BE(avc->frameCropBottomOffset, cropB);

            printf("[cellPamf] AVC info: profile=%u level=%u %ux%u "
                   "frameRate=%u aspect=%u\n",
                   avc->profileIdc, avc->levelIdc,
                   w, h,
                   avc->frameRateCode, avc->aspectRatioIdc);
        }
        break;

    case CELL_PAMF_STREAM_TYPE_M2V:
        if (infoSize >= sizeof(CellPamfM2vInfo)) {
            CellPamfM2vInfo* m2v = (CellPamfM2vInfo*)info;
            memset(m2v, 0, sizeof(*m2v));
            u16 w, h, sarW = 1, sarH = 1;
            if (pamf41) {
                w = be16(desc + 0x1C);
                h = be16(desc + 0x1E);
                if (!w) w = 1280;
                if (!h) h = 720;
                u8 frc = (u8)(desc[0x12] & 0x0Fu);
                m2v->profileAndLevelIndication = (w > 720 || h > 576) ? 3u : 1u;
                m2v->progressiveSequence       = (desc[0x12] & 0x80u) ? 1u : 0u;
                m2v->videoSignalInfoFlag       = 0;
                m2v->frameRateCode             = (frc == 1 || frc == 4 || frc == 7) ? frc : 4u;
                m2v->aspectRatioInfo           = desc[0x13] ? desc[0x13] : 3u;
            } else {
                w = be16(desc + 14);
                h = be16(desc + 16);
                if (!w) w = 1280;
                if (!h) h = 720;
                u8 frc = (u8)((desc[5] >> 4) & 0x0Fu);
                m2v->profileAndLevelIndication = (desc[2] == 1 || desc[2] == 3) ? desc[2] : ((w > 720 || h > 576) ? 3u : 1u);
                m2v->progressiveSequence       = (desc[4] >> 7) & 1u;
                m2v->videoSignalInfoFlag       = (desc[4] >> 6) & 1u;
                m2v->frameRateCode             = (frc == 1 || frc == 4 || frc == 7) ? frc : 4u;
                m2v->aspectRatioInfo           = (u8)(desc[5] & 0x0Fu);
                sarW                           = be16(desc + 6);
                sarH                           = be16(desc + 8);
            }
            PAMF_SET_BE(m2v->sarWidth, sarW ? sarW : 1u);
            PAMF_SET_BE(m2v->sarHeight, sarH ? sarH : 1u);
            PAMF_SET_BE(m2v->horizontalSize, w);
            PAMF_SET_BE(m2v->verticalSize, h);

            printf("[cellPamf] M2V info: profile=%u %ux%u frameRate=%u aspect=%u\n",
                   m2v->profileAndLevelIndication, w, h,
                   m2v->frameRateCode, m2v->aspectRatioInfo);
        }
        break;

    case CELL_PAMF_STREAM_TYPE_ATRAC3PLUS:
        if (infoSize >= sizeof(CellPamfAtrac3plusInfo)) {
            CellPamfAtrac3plusInfo* at3 = (CellPamfAtrac3plusInfo*)info;
            memset(at3, 0, sizeof(*at3));
            u8  ch        = pamf41 ? 2 : audio_channels(desc[10]);
            u32 freq_code = pamf41 ? 1u : (desc[12] ? (u32)desc[12] : 1u);
            at3->numberOfChannels = ch;
            PAMF_SET_BE(at3->samplingFrequency, freq_code);

            printf("[cellPamf] ATRAC3+ info: %u ch, fs_code=%u (%u Hz)\n",
                   ch, freq_code, audio_sample_rate((u8)freq_code));
        }
        break;

    case CELL_PAMF_STREAM_TYPE_PAMF_LPCM:
        if (infoSize >= sizeof(CellPamfLpcmInfo)) {
            CellPamfLpcmInfo* lpcm = (CellPamfLpcmInfo*)info;
            memset(lpcm, 0, sizeof(*lpcm));
            u8  ch        = pamf41 ? 2 : audio_channels(desc[10]);
            u16 bits_code = pamf41 ? 1u : (desc[11] ? (u16)desc[11] : 1u);
            u32 freq_code = pamf41 ? 1u : (desc[12] ? (u32)desc[12] : 1u);
            lpcm->numberOfChannels = ch;
            PAMF_SET_BE(lpcm->bitsPerSample, bits_code);
            PAMF_SET_BE(lpcm->samplingFrequency, freq_code);

            printf("[cellPamf] LPCM info: %u ch, fs_code=%u (%u Hz), bits_code=%u (%u bits)\n",
                   ch, freq_code, audio_sample_rate((u8)freq_code),
                   bits_code, lpcm_bits((u8)bits_code));
        }
        break;

    case CELL_PAMF_STREAM_TYPE_AC3:
        if (infoSize >= sizeof(CellPamfAc3Info)) {
            CellPamfAc3Info* ac3 = (CellPamfAc3Info*)info;
            memset(ac3, 0, sizeof(*ac3));
            u8  ch        = pamf41 ? (desc[0x12] ? desc[0x12] : 2u) : audio_channels(desc[10]);
            u32 freq_code = pamf41 ? (desc[0x13] ? (u32)desc[0x13] : 1u) : (desc[12] ? (u32)desc[12] : 1u);
            ac3->numberOfChannels = ch;
            PAMF_SET_BE(ac3->samplingFrequency, freq_code);

            printf("[cellPamf] AC3 info: %u ch, fs_code=%u (%u Hz)\n",
                   ch, freq_code, audio_sample_rate((u8)freq_code));
        }
        break;

    default:
        return (s32)CELL_PAMF_ERROR_NOT_AVAILABLE;
    }

    return CELL_OK;
}

s32 cellPamfReaderGetStreamIndex(CellPamfReader* reader)
{
    reader = pamf_get(reader);
    if (!reader)
        return (s32)CELL_PAMF_ERROR_INVALID_ARG;

    return reader->currentStream;
}

s32 cellPamfStreamTypeToEsFilterId(u8 streamType, u8 streamIndex,
                                     void* esFilterId)
{
    u32 ea = (u32)(uintptr_t)esFilterId;
    if (!ea)
        return (s32)CELL_PAMF_ERROR_INVALID_ARG;

    u32 major = 0, minor = 0, supp1 = 1u, supp2 = 0u;
    switch (streamType) {
    case CELL_PAMF_STREAM_TYPE_AVC:
    case CELL_PAMF_STREAM_TYPE_M2V:
        major = 0xE0u | (streamIndex & 0x0Fu);
        minor = 0x00u;
        break;
    case CELL_PAMF_STREAM_TYPE_AC3:
        major = 0xBDu;
        minor = 0x30u | (streamIndex & 0x0Fu);
        break;
    case CELL_PAMF_STREAM_TYPE_PAMF_LPCM:
        major = 0xBDu;
        minor = 0x40u | (streamIndex & 0x0Fu);
        break;
    case CELL_PAMF_STREAM_TYPE_ATRAC3PLUS:
        major = 0xBDu;
        minor = 0x00u | (streamIndex & 0x0Fu);
        break;
    case CELL_PAMF_STREAM_TYPE_USER_DATA:
        major = 0xBDu;
        minor = 0x20u | (streamIndex & 0x0Fu);
        break;
    default:
        return (s32)CELL_PAMF_ERROR_INVALID_ARG;
    }

    vm_write32(ea + 0x00u, major);
    vm_write32(ea + 0x04u, minor);
    vm_write32(ea + 0x08u, supp1);
    vm_write32(ea + 0x0Cu, supp2);
    return CELL_OK;
}

/* ---------------------------------------------------------------------------
 * Entry point navigation
 * -----------------------------------------------------------------------*/

s32 cellPamfReaderGetNumberOfEp(CellPamfReader* reader, s32* numEp)
{
    reader = pamf_get(reader);
    if (!reader || !numEp)
        return (s32)CELL_PAMF_ERROR_INVALID_ARG;

    const u8* base = (const u8*)reader->pamfAddr;
    vm_write32((u32)(uintptr_t)numEp, be32(base + PAMF_OFF_EP_COUNT));
    return CELL_OK;
}

s32 cellPamfReaderGetEp(CellPamfReader* reader, u32 epIndex, CellPamfEp* ep)
{
    reader = pamf_get(reader);
    if (!reader || !ep)
        return (s32)CELL_PAMF_ERROR_INVALID_ARG;

    const u8* base = (const u8*)reader->pamfAddr;
    u32 epCount = be32(base + PAMF_OFF_EP_COUNT);
    if (epIndex >= epCount)
        return (s32)CELL_PAMF_ERROR_EP_NOT_FOUND;

    /* EP table entries are at epOffset, each 8 bytes (pts + offset) */
    u32 epTableOff = be32(base + PAMF_OFF_EP_OFFSET);
    const u8* epData = base + epTableOff + epIndex * 8;
    vm_write32((u32)(uintptr_t)ep + 0, be32(epData));
    vm_write32((u32)(uintptr_t)ep + 4, be32(epData + 4));
    return CELL_OK;
}
