#include <stdint.h>
#include <stdio.h>

#include "ppu_recomp.h"
#include "ps3emu/error_codes.h"
#include "ps3emu/log_first.h"
#include "ps3emu/nid.h"

extern "C" {

typedef void (*ps3_hle_ctx_fn)(ppu_context* ctx);
void ps3_hle_register_ctx(uint32_t nid, const char* name, ps3_hle_ctx_fn fn);

int32_t cellPamfReaderSetStreamWithTypeAndIndex(void* reader, uint8_t streamType, uint32_t streamIndex);
int32_t cellPamfReaderGetStreamTypeAndChannel(void* reader, uint8_t* streamType, uint8_t* ch);

void ps3_load_prx_modules(void)
{
    /* BCJS30010 is self-contained in EBOOT.BIN; no external PRXs needed. */
}

static inline void set_ret(ppu_context* ctx, int32_t rc)
{
    if (ctx) {
        ctx->gpr[3] = (uint64_t)(int64_t)rc;
    }
}

static void stub_ok_once(ppu_context* ctx, uint32_t nid, const char* lib, const char* note)
{
    static int logged[16] = {0};
    unsigned idx = (nid * 2654435761u) & 15u;
    if (PS3_LOG_FIRST(logged[idx], 1)) {
        fprintf(stderr, "[stubs] %s NID 0x%08X (%s) -> CELL_OK\n", lib, nid, note);
    }
    set_ret(ctx, CELL_OK);
}

static void stub_3F09E20A(ppu_context* ctx) { stub_ok_once(ctx, 0x3F09E20Au, "sys_net", "unnamed"); }
static void stub_1324948A(ppu_context* ctx) { stub_ok_once(ctx, 0x1324948Au, "cellRtc", "unnamed"); }
static void stub_A07C3D2F(ppu_context* ctx) { stub_ok_once(ctx, 0xA07C3D2Fu, "cellRtc", "unnamed"); }

/* cellDmuxQueryEsAttr(type, esFilterId, esSpecificInfo, esAttr) */
static void stub_02170D1A(ppu_context* ctx)
{
    static int logged = 0;
    uint32_t fid_ea = ctx ? (uint32_t)ctx->gpr[4] : 0u;
    uint32_t major  = fid_ea ? vm_read32(fid_ea) : 0u;
    uint32_t es_attr_ea = ctx ? (uint32_t)ctx->gpr[6] : 0u;
    uint32_t sz = ((major & 0xF0u) == 0xE0u) ? 0x200000u : 0x40000u;
    if (es_attr_ea) {
        vm_write32(es_attr_ea, sz); /* CellDmuxEsAttr.memSize: 2 MiB video, 256 KiB audio */
    }
    if (PS3_LOG_FIRST(logged, 8)) {
        fprintf(stderr, "[cellDmux] QueryEsAttr(major=0x%02X, esAttr=0x%08X) -> memSize=0x%X\n",
                major, es_attr_ea, sz);
    }
    set_ret(ctx, CELL_OK);
}

/* cellDmuxQueryAttr(type, attr) */
static void stub_A2D4189B(ppu_context* ctx)
{
    static int logged = 0;
    uint32_t attr_ea = ctx ? (uint32_t)ctx->gpr[4] : 0u;
    if (attr_ea) {
        vm_write32(attr_ea, 0x100000u); /* CellDmuxAttr.memSize = 1 MiB */
    }
    if (PS3_LOG_FIRST(logged, 4)) {
        fprintf(stderr, "[cellDmux] QueryAttr(attr=0x%08X) -> memSize=0x100000\n", attr_ea);
    }
    set_ret(ctx, CELL_OK);
}

/* cellPamfReaderSetStreamWithTypeAndIndex(reader, streamType, streamIndex) */
static void stub_28B4E2C1(ppu_context* ctx)
{
    static int logged = 0;
    if (!ctx) return;
    void* reader = (void*)(uintptr_t)(uint32_t)ctx->gpr[3];
    uint8_t st   = (uint8_t)ctx->gpr[4];
    uint32_t idx = (uint32_t)ctx->gpr[5];
    int32_t rc = cellPamfReaderSetStreamWithTypeAndIndex(reader, st, idx);
    if (PS3_LOG_FIRST(logged, 8)) {
        fprintf(stderr, "[cellPamf] SetStreamWithTypeAndIndex(type=%u, idx=%u) -> 0x%08X\n",
                st, idx, (uint32_t)rc);
    }
    set_ret(ctx, rc);
}

/* cellPamfGetStreamOffsetAndSize(pAddr, fileSize, u64* pOffset, u64* pSize) */
static void stub_44F5C9E3(ppu_context* ctx)
{
    static int logged = 0;
    if (!ctx) return;
    uint32_t pAddr   = (uint32_t)ctx->gpr[3];
    uint32_t pOff_ea = (uint32_t)ctx->gpr[5];
    uint32_t pSz_ea  = (uint32_t)ctx->gpr[6];
    if (!pAddr || vm_read32(pAddr) != 0x50414D46u) {
        fprintf(stderr, "[cellPamf] GetStreamOffsetAndSize invalid header at 0x%08X\n", pAddr);
        set_ret(ctx, (int32_t)0x80610302u);
        return;
    }
    uint64_t off = ((uint64_t)vm_read32(pAddr + 8u)) << 11;
    uint64_t sz  = ((uint64_t)vm_read32(pAddr + 12u)) << 11;
    if (pOff_ea) vm_write64(pOff_ea, off);
    if (pSz_ea)  vm_write64(pSz_ea, sz);
    if (PS3_LOG_FIRST(logged, 8)) {
        fprintf(stderr, "[cellPamf] GetStreamOffsetAndSize(0x%08X) -> off=0x%llX size=0x%llX\n",
                pAddr, (unsigned long long)off, (unsigned long long)sz);
    }
    set_ret(ctx, CELL_OK);
}

/* cellPamfReaderGetStreamTypeAndChannel(reader, u8* streamType, u8* ch) */
static void stub_9AB20793(ppu_context* ctx)
{
    static int logged = 0;
    if (!ctx) return;
    void* reader     = (void*)(uintptr_t)(uint32_t)ctx->gpr[3];
    uint32_t st_ea   = (uint32_t)ctx->gpr[4];
    uint32_t ch_ea   = (uint32_t)ctx->gpr[5];
    int32_t rc = cellPamfReaderGetStreamTypeAndChannel(
        reader, (uint8_t*)(uintptr_t)st_ea, (uint8_t*)(uintptr_t)ch_ea);
    if (PS3_LOG_FIRST(logged, 8)) {
        fprintf(stderr, "[cellPamf] GetStreamTypeAndChannel -> rc=0x%08X type=%u ch=%u\n",
                (uint32_t)rc,
                st_ea ? (unsigned)vm_read8(st_ea) : 0u,
                ch_ea ? (unsigned)vm_read8(ch_ea) : 0u);
    }
    set_ret(ctx, rc);
}

/* cellPamfGetHeaderSize(pAddr, fileSize, u64* pSize) */
static void stub_CA8181C1(ppu_context* ctx)
{
    static int logged = 0;
    if (!ctx) return;
    uint32_t pAddr  = (uint32_t)ctx->gpr[3];
    uint32_t pSz_ea = (uint32_t)ctx->gpr[5];
    if (!pAddr || vm_read32(pAddr) != 0x50414D46u) {
        fprintf(stderr, "[cellPamf] GetHeaderSize invalid header at 0x%08X\n", pAddr);
        set_ret(ctx, (int32_t)0x80610302u);
        return;
    }
    uint64_t hdrSize = ((uint64_t)vm_read32(pAddr + 8u)) << 11;
    if (hdrSize == 0) hdrSize = 0x800ULL;
    if (pSz_ea) vm_write64(pSz_ea, hdrSize);
    if (PS3_LOG_FIRST(logged, 8)) {
        fprintf(stderr, "[cellPamf] GetHeaderSize(0x%08X) -> 0x%llX\n",
                pAddr, (unsigned long long)hdrSize);
    }
    set_ret(ctx, CELL_OK);
}

void ps3_register_game_stubs(void)
{
    ps3_hle_register_ctx(0x3F09E20Au, "sys_net_0x3F09E20A",   stub_3F09E20A);
    ps3_hle_register_ctx(0x1324948Au, "cellRtc_0x1324948A",   stub_1324948A);
    ps3_hle_register_ctx(0xA07C3D2Fu, "cellRtc_0xA07C3D2F",   stub_A07C3D2F);
    ps3_hle_register_ctx(0x02170D1Au, "cellDmux_0x02170D1A",  stub_02170D1A);
    ps3_hle_register_ctx(0xA2D4189Bu, "cellDmux_0xA2D4189B",  stub_A2D4189B);
    ps3_hle_register_ctx(0x28B4E2C1u, "cellPamf_0x28B4E2C1",  stub_28B4E2C1);
    ps3_hle_register_ctx(0x44F5C9E3u, "cellPamf_0x44F5C9E3",  stub_44F5C9E3);
    ps3_hle_register_ctx(0x9AB20793u, "cellPamf_0x9AB20793",  stub_9AB20793);
    ps3_hle_register_ctx(0xCA8181C1u, "cellPamf_0xCA8181C1",  stub_CA8181C1);
}

} /* extern "C" */
