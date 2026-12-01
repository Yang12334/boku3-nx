#pragma once
#include "ppu_recomp.h"
#include <stdint.h>
#include <string.h>

static inline uint32_t boku3_fgcm_rd32(const uint8_t* vb, uint32_t ea)
{
    uint32_t v;
    memcpy(&v, vb + ea, 4u);
    return __builtin_bswap32(v);
}

static inline void boku3_fgcm_wr32(uint8_t* vb, uint32_t ea, uint32_t v)
{
    uint32_t be = __builtin_bswap32(v);
    memcpy(vb + ea, &be, 4u);
}

/* Fast native implementation of func_00579700 (fragment shader constant push).
 * Returns 1 if completely handled (including valid no-op returns), 0 to fall back
 * to the lifted PPU body. */
static inline int boku3_fast_579700(
    uint8_t* __restrict vb, uint32_t hi,
    uint32_t gcm_ea, uint32_t prog_ea, uint32_t param_ea,
    uint32_t val_ea, uint32_t ucode_off)
{
    if (gcm_ea < 0x10000u || (uint64_t)gcm_ea + 0x10u > hi ||
        prog_ea < 0x10000u || (uint64_t)prog_ea + 0x20u > hi ||
        param_ea < 0x10000u || (uint64_t)param_ea + 0x20u > hi ||
        val_ea < 0x10000u || (uint64_t)val_ea + 0x40u > hi) {
        return 0;
    }

    const uint32_t type = boku3_fgcm_rd32(vb, param_ea);
    uint32_t nrows = 0u, ncomps = 0u, ec_base_off = 0u, val_stride = 0u;
    switch (type) {
    case 1045u: case 1091u: case 1114u: case 1115u:
        nrows = 1u; ncomps = 1u; ec_base_off = 0x18u; val_stride = 0u; break;
    case 1046u: case 1116u:
        nrows = 1u; ncomps = 2u; ec_base_off = 0x18u; val_stride = 0u; break;
    case 1047u: case 1117u:
        nrows = 1u; ncomps = 3u; ec_base_off = 0x18u; val_stride = 0u; break;
    case 1048u: case 1118u:
        nrows = 1u; ncomps = 4u; ec_base_off = 0x18u; val_stride = 0u; break;
    case 1059u: case 1129u:
        nrows = 3u; ncomps = 3u; ec_base_off = 0x48u; val_stride = 0xCu; break;
    case 1063u: case 1133u:
        nrows = 4u; ncomps = 3u; ec_base_off = 0x48u; val_stride = 0xCu; break;
    case 1060u: case 1130u:
        nrows = 3u; ncomps = 4u; ec_base_off = 0x48u; val_stride = 0x10u; break;
    case 1064u: case 1134u:
        nrows = 4u; ncomps = 4u; ec_base_off = 0x48u; val_stride = 0x10u; break;
    default:
        return 1;
    }

    if ((uint64_t)param_ea + ec_base_off + (uint64_t)(nrows - 1u) * 0x30u + 4u > hi)
        return 0;

    const uint32_t pkt_bytes = (ncomps <= 2u) ? 0x30u : 0x38u;
    uint32_t row_ec[4] = {0, 0, 0, 0};
    uint32_t row_cnt[4] = {0, 0, 0, 0};
    uint64_t total_bytes = 0u;

    for (uint32_t r = 0u; r < nrows; r++) {
        const int32_t ec_rel = (int32_t)boku3_fgcm_rd32(vb, param_ea + ec_base_off + r * 0x30u);
        if (ec_rel == 0) continue;
        const uint64_t ec_ea64 = (uint64_t)prog_ea + (int64_t)ec_rel;
        if (ec_ea64 < 0x10000ull || ec_ea64 + 4ull > hi) return 0;
        const uint32_t ec_ea = (uint32_t)ec_ea64;
        const uint32_t cnt = boku3_fgcm_rd32(vb, ec_ea);
        if ((int32_t)cnt <= 0) continue;
        if (cnt >= 0x10000u || (uint64_t)ec_ea + 4ull + (uint64_t)cnt * 4ull > hi) return 0;
        row_ec[r] = ec_ea;
        row_cnt[r] = cnt;
        total_bytes += (uint64_t)cnt * pkt_bytes;
    }

    if (total_bytes == 0u) return 1;

    const uint32_t end = boku3_fgcm_rd32(vb, gcm_ea + 4u);
    uint32_t cur = boku3_fgcm_rd32(vb, gcm_ea + 8u);
    if (cur < 0x10000u || (uint64_t)cur + total_bytes >= (uint64_t)end ||
        (uint64_t)cur + total_bytes > hi) {
        return 0;
    }

    const uint32_t w_hdr1 = 0x00010000u | ncomps;
    const uint32_t w_hdr2 = (ncomps <= 2u) ? 0x0008A400u : 0x0010A400u;
    _Alignas(8) uint32_t pkt[14];
    pkt[0] = __builtin_bswap32(0x0004630Cu);
    pkt[2] = __builtin_bswap32(0x00086300u);
    pkt[3] = __builtin_bswap32(0x0000000Bu);
    pkt[4] = __builtin_bswap32(0x10001000u);
    pkt[5] = __builtin_bswap32(0x000CA304u);
    pkt[7] = __builtin_bswap32(w_hdr1);
    pkt[8] = pkt[7];
    pkt[9] = __builtin_bswap32(w_hdr2);

    for (uint32_t r = 0u; r < nrows; r++) {
        const uint32_t cnt = row_cnt[r];
        if (!cnt) continue;
        const uint32_t rval_ea = val_ea + r * val_stride;
        uint32_t rot[4] = {0, 0, 0, 0};
        for (uint32_t c = 0u; c < ncomps; c++) {
            const uint32_t w = boku3_fgcm_rd32(vb, rval_ea + c * 4u);
            rot[c] = (w << 16) | (w >> 16);
        }
        pkt[10] = __builtin_bswap32(rot[0]);
        pkt[11] = __builtin_bswap32(rot[1]);
        pkt[12] = __builtin_bswap32(rot[2]);
        pkt[13] = __builtin_bswap32(rot[3]);
        const uint32_t ec_ea = row_ec[r];
        for (uint32_t i = 0u; i < cnt; i++) {
            const uint32_t addr = ucode_off + boku3_fgcm_rd32(vb, ec_ea + 4u + i * 4u);
            pkt[1] = __builtin_bswap32(addr & ~0x3Fu);
            pkt[6] = __builtin_bswap32((addr >> 2) & 0xFu);
            memcpy(vb + cur, pkt, pkt_bytes);
            cur += pkt_bytes;
        }
    }

    boku3_fgcm_wr32(vb, gcm_ea + 8u, cur);
    return 1;
}

/* Fast native implementation of func_0057DFE0 (vertex shader constant push).
 * Handles types 1048 (float4), 1059 (3x3), 1060 (3x4), 1063 (4x3), 1064 (4x4);
 * returns 0 for scalar/2/3-vec or out-of-bounds so the lifted body runs cleanly. */
static inline int boku3_fast_57DFE0(
    uint8_t* __restrict vb, uint32_t hi,
    uint32_t gcm_ea, uint32_t param_ea, uint32_t val_ea)
{
    if (__builtin_expect(gcm_ea < 0x10000u || (uint64_t)gcm_ea + 0x10u > hi ||
                         param_ea < 0x10000u || (uint64_t)param_ea + 0x10u > hi ||
                         val_ea < 0x10000u || (uint64_t)val_ea + 0x40u > hi, 0))
        return 0;

    const uint32_t type = boku3_fgcm_rd32(vb, param_ea);
    if (boku3_fgcm_rd32(vb, param_ea + 4u) == 0xCB8u) return 1;
    uint32_t cur = boku3_fgcm_rd32(vb, gcm_ea + 8u);

    if (type == 1045u || type == 1046u || type == 1047u || type == 1048u || type == 1091u) {
        if (__builtin_expect(cur < 0x10000u || (uint64_t)cur + 0x18u > hi, 0))
            return 0;
        const int32_t slot = (int32_t)boku3_fgcm_rd32(vb, param_ea + 0xCu);
        if (slot == -1) return 1;
        boku3_fgcm_wr32(vb, cur + 0x0u, 0x00141EFCu);
        boku3_fgcm_wr32(vb, cur + 0x4u, (uint32_t)slot);
        memcpy(vb + cur + 0x8u, vb + val_ea, 16u);
        boku3_fgcm_wr32(vb, gcm_ea + 8u, cur + 0x18u);
        return 1;
    }

    if (type == 1064u) {
        if (__builtin_expect((uint64_t)param_ea + 0xD0u > hi ||
                             cur < 0x10000u || (uint64_t)cur + 0x48u > hi, 0))
            return 0;
        for (uint32_t r = 0u; r < 4u; r++) {
            const uint32_t row_ea = param_ea + 0x30u + r * 0x30u;
            if ((int32_t)boku3_fgcm_rd32(vb, row_ea + 0x4u) == 0xCB8) goto rows_1064;
        }
        for (uint32_t r = 0u; r < 4u; r++) {
            if ((int32_t)boku3_fgcm_rd32(vb, param_ea + 0x30u + r * 0x30u + 0xCu) == -1) return 1;
        }
        boku3_fgcm_wr32(vb, cur + 0x0u, 0x00441EFCu);
        boku3_fgcm_wr32(vb, cur + 0x4u, boku3_fgcm_rd32(vb, param_ea + 0x3Cu));
        memcpy(vb + cur + 0x8u, vb + val_ea, 64u);
        boku3_fgcm_wr32(vb, gcm_ea + 8u, cur + 0x48u);
        return 1;
    rows_1064:;
    }

    if (type == 1064u || type == 1060u || type == 1063u || type == 1059u) {
        const uint32_t nrows = (type == 1064u || type == 1063u) ? 4u : 3u;
        const uint32_t ncomps = (type == 1064u || type == 1060u) ? 4u : 3u;
        const uint32_t vstride = ncomps * 4u;
        if (__builtin_expect((uint64_t)param_ea + 0x3Cu + (nrows - 1u) * 0x30u + 4u > hi ||
                             cur < 0x10000u || (uint64_t)cur + (uint64_t)nrows * 0x18u > hi, 0))
            return 0;
        uint32_t pcur = param_ea + 0x3Cu;
        uint32_t vcur = val_ea;
        for (uint32_t r = 0u; r < nrows; r++, pcur += 0x30u, vcur += vstride) {
            if ((int32_t)boku3_fgcm_rd32(vb, pcur - 8u) == 0xCB8) continue;
            const int32_t slot = (int32_t)boku3_fgcm_rd32(vb, pcur);
            if (slot == -1) continue;
            boku3_fgcm_wr32(vb, cur + 0x0u, 0x00141EFCu);
            boku3_fgcm_wr32(vb, cur + 0x4u, (uint32_t)slot);
            memcpy(vb + cur + 0x8u, vb + vcur, vstride);
            if (ncomps == 3u) memset(vb + cur + 0x14u, 0, 4u);
            cur += 0x18u;
        }
        boku3_fgcm_wr32(vb, gcm_ea + 8u, cur);
        return 1;
    }

    return 0;
}

/* Fast inline implementation of func_00061260 (reads 2 BE u32 fields when flag set). */
static inline int boku3_fast_00061260(ppu_context* ctx, uint32_t ea3, uint32_t ea4)
{
    uint8_t* const vb = vm_base;
    if (__builtin_expect(vm_inline_ok == 0 || !vb, 0)) return 0;
    const uint32_t hi = (ppu_vm_size != 0u && ppu_vm_size < 0xE0000000u) ? ppu_vm_size : 0xE0000000u;
    const uint32_t r2off = (uint32_t)ctx->gpr[2] - 0x7E98u;
    if (__builtin_expect(r2off < 0x10000u || (uint64_t)r2off + 4u > hi ||
                         ea3 < 0x10000u || (uint64_t)ea3 + 4u > hi ||
                         ea4 < 0x10000u || (uint64_t)ea4 + 4u > hi, 0))
        return 0;
    const uint32_t ptr_ea = boku3_fgcm_rd32(vb, r2off);
    const uint32_t chk_ptr = ptr_ea - 0x7FD8u;
    const uint32_t obj_ptr = ptr_ea - 0x7FD4u;
    if (__builtin_expect(chk_ptr < 0x10000u || (uint64_t)obj_ptr + 4u > hi, 0)) return 0;
    const uint32_t chk_ea = boku3_fgcm_rd32(vb, chk_ptr);
    if (__builtin_expect(chk_ea < 0x10000u || (uint64_t)chk_ea + 1u > hi || vb[chk_ea] == 0u, 0))
        return 0;
    const uint32_t p2 = boku3_fgcm_rd32(vb, obj_ptr);
    if (__builtin_expect(p2 < 0x10000u || (uint64_t)p2 + 4u > hi, 0)) return 0;
    const uint32_t obj = boku3_fgcm_rd32(vb, p2);
    if (__builtin_expect(obj < 0x10000u || (uint64_t)obj + 0x2Cu > hi, 0)) return 0;
    memcpy(vb + ea3, vb + obj + 0x24u, 4u);
    memcpy(vb + ea4, vb + obj + 0x28u, 4u);
    ctx->gpr[3] = 1;
    return 1;
}

/* Fast inline implementation of func_0016A818 (bone/vec4 vertex constant block push). */
static inline int boku3_fast_16A818(
    ppu_context* ctx, uint32_t obj, uint32_t idx, uint32_t src_ea, uint32_t vec4_cnt)
{
    uint8_t* const vb = vm_base;
    if (__builtin_expect(vm_inline_ok == 0 || !vb, 0)) return 0;
    if (__builtin_expect(src_ea == 0u, 0)) {
        ctx->gpr[3] = 0;
        return 1;
    }
    const uint32_t hi = (ppu_vm_size != 0u && ppu_vm_size < 0xE0000000u) ? ppu_vm_size : 0xE0000000u;
    if (__builtin_expect(obj < 0x10000u || (uint64_t)obj + 0x60u > hi ||
                         src_ea < 0x10000u || (uint64_t)src_ea + (uint64_t)vec4_cnt * 16u > hi, 0))
        return 0;
    const uint32_t entry = boku3_fgcm_rd32(vb, obj + 0x48u) + (idx << 4);
    if (__builtin_expect(entry < 0x10000u || (uint64_t)entry + 0x10u > hi, 0)) return 0;
    if (vb[entry] == 0u) {
        ctx->gpr[3] = 0;
        return 1;
    }
    const uint32_t slot0 = boku3_fgcm_rd32(vb, entry + 0xCu);
    if (slot0 == 0u) {
        ctx->gpr[3] = 0;
        return 1;
    }
    if (__builtin_expect(vec4_cnt == 0u, 0)) {
        vb[obj + 0x5Cu] = 1u;
        ctx->gpr[3] = 1;
        return 1;
    }

    const uint32_t n_chunks = vec4_cnt >> 3;
    const uint32_t rem = vec4_cnt & 7u;
    const uint32_t need_bytes = n_chunks * 136u + (rem ? (rem * 16u + 8u) : 0u);

    const uint32_t r2off = (uint32_t)ctx->gpr[2] - 0x7BB8u;
    if (__builtin_expect(r2off < 0x10000u || (uint64_t)r2off + 4u > hi, 0)) return 0;
    const uint32_t ptr_ea = boku3_fgcm_rd32(vb, r2off);
    if (__builtin_expect(ptr_ea < 0x18000u || (uint64_t)ptr_ea > hi, 0)) return 0;
    const uint32_t gcm_ptr = boku3_fgcm_rd32(vb, ptr_ea - 0x7FD4u);
    if (__builtin_expect(gcm_ptr < 0x10000u || (uint64_t)gcm_ptr + 4u > hi, 0)) return 0;
    const uint32_t gcm_ea = boku3_fgcm_rd32(vb, gcm_ptr);
    if (__builtin_expect(gcm_ea < 0x10000u || (uint64_t)gcm_ea + 0x10u > hi, 0)) return 0;
    uint32_t cur = boku3_fgcm_rd32(vb, gcm_ea + 8u);
    if (__builtin_expect(cur < 0x10000u || (uint64_t)cur + need_bytes > hi, 0))
        return 0;

    uint32_t slot = slot0;
    uint32_t src = src_ea;
    for (uint32_t k = 0u; k < n_chunks; k++, slot += 8u, src += 128u, cur += 136u) {
        boku3_fgcm_wr32(vb, cur + 0u, 0x00841EFCu);
        boku3_fgcm_wr32(vb, cur + 4u, slot);
        memcpy(vb + cur + 8u, vb + src, 128u);
    }
    if (rem) {
        const uint32_t hdr = 0x1EFCu | (((rem * 4u) + 1u) << 18);
        const uint32_t bytes = rem * 16u;
        boku3_fgcm_wr32(vb, cur + 0u, hdr);
        boku3_fgcm_wr32(vb, cur + 4u, slot);
        memcpy(vb + cur + 8u, vb + src, bytes);
        cur += bytes + 8u;
    }
    boku3_fgcm_wr32(vb, gcm_ea + 8u, cur);
    vb[obj + 0x5Cu] = 1u;
    ctx->gpr[3] = 1;
    return 1;
}

/* Fast inline implementation of func_0016B324 (cellGcmSetVertexDataArray wrapper). */
static inline int boku3_fast_16B324(ppu_context* ctx)
{
    uint8_t* const vb = vm_base;
    if (__builtin_expect(vm_inline_ok == 0 || !vb, 0)) return 0;
    const uint32_t hi = (ppu_vm_size != 0u && ppu_vm_size < 0xE0000000u) ? ppu_vm_size : 0xE0000000u;
    const uint32_t obj = (uint32_t)ctx->gpr[3];
    const uint32_t idx = (uint32_t)ctx->gpr[4];
    if (__builtin_expect(obj < 0x10000u || (uint64_t)obj + 0x50u > hi, 0)) return 0;
    const uint32_t entry = boku3_fgcm_rd32(vb, obj + 0x48u) + (idx << 4);
    if (__builtin_expect(entry < 0x10000u || (uint64_t)entry + 0x10u > hi, 0)) return 0;
    if (vb[entry] == 0u) {
        ctx->gpr[3] = 0;
        return 1;
    }
    uint32_t slot_raw;
    memcpy(&slot_raw, vb + entry + 8u, 4u);
    if (slot_raw == 0xB80C0000u) {
        ctx->gpr[3] = 0;
        return 1;
    }
    const uint32_t slot = __builtin_bswap32(slot_raw);

    const uint32_t r2off = (uint32_t)ctx->gpr[2] - 0x7BB8u;
    if (__builtin_expect(r2off < 0x10000u || (uint64_t)r2off + 4u > hi, 0)) return 0;
    const uint32_t ptr_ea = boku3_fgcm_rd32(vb, r2off);
    if (__builtin_expect(ptr_ea < 0x18000u || (uint64_t)ptr_ea > hi, 0)) return 0;
    const uint32_t gcm_ptr = boku3_fgcm_rd32(vb, ptr_ea - 0x7FD4u);
    if (__builtin_expect(gcm_ptr < 0x10000u || (uint64_t)gcm_ptr + 4u > hi, 0)) return 0;
    const uint32_t gcm_ea = boku3_fgcm_rd32(vb, gcm_ptr);
    if (__builtin_expect(gcm_ea < 0x10000u || (uint64_t)gcm_ea + 0x10u > hi, 0)) return 0;
    const uint32_t cur = boku3_fgcm_rd32(vb, gcm_ea + 8u);
    if (__builtin_expect(cur < 0x10000u || (uint64_t)cur + 0x10u > hi, 0))
        return 0;

    const uint32_t s_off = (slot & 0xFFu) << 2;
    const uint32_t hdr0 = 0x00040000u | (0x1740u + s_off);
    const uint32_t hdr1 = 0x00040000u | (0x1680u + s_off);
    const uint32_t val0 = ((uint32_t)ctx->gpr[10] << 16) |
                          (((uint32_t)ctx->gpr[7]) << 8) |
                          (((uint32_t)ctx->gpr[8]) << 4) |
                          ((uint32_t)ctx->gpr[9]);
    const uint32_t val1 = (uint32_t)ctx->gpr[5] | (((uint32_t)ctx->gpr[6] & 1u) << 31);
    boku3_fgcm_wr32(vb, cur + 0x0u, hdr0);
    boku3_fgcm_wr32(vb, cur + 0x4u, val0);
    boku3_fgcm_wr32(vb, cur + 0x8u, hdr1);
    boku3_fgcm_wr32(vb, cur + 0xCu, val1);
    boku3_fgcm_wr32(vb, gcm_ea + 8u, cur + 0x10u);
    ctx->gpr[3] = 1;
    return 1;
}

/* Fast inline implementation of func_0016A610 (vertex shader Cg constant push). */
static inline int boku3_fast_16A610(ppu_context* ctx)
{
    uint8_t* const vb = vm_base;
    if (__builtin_expect(vm_inline_ok == 0 || !vb, 0)) return 0;
    const uint32_t val_ea = (uint32_t)ctx->gpr[5];
    if (__builtin_expect(val_ea == 0u, 0)) {
        ctx->gpr[3] = 0;
        return 1;
    }
    const uint32_t hi  = (ppu_vm_size != 0u && ppu_vm_size < 0xE0000000u) ? ppu_vm_size : 0xE0000000u;
    const uint32_t obj = (uint32_t)ctx->gpr[3];
    const uint32_t idx = (uint32_t)ctx->gpr[4];
    if (__builtin_expect(obj < 0x10000u || (uint64_t)obj + 0x60u > hi, 0)) return 0;
    const uint32_t tbl   = boku3_fgcm_rd32(vb, obj + 0x48u);
    const uint32_t entry = tbl + (idx << 4);
    if (__builtin_expect(entry < 0x10000u || (uint64_t)entry + 0x10u > hi, 0)) return 0;
    if (vb[entry] == 0u || boku3_fgcm_rd32(vb, entry + 8u) != 0xCB8u) {
        ctx->gpr[3] = 0;
        return 1;
    }
    const uint32_t r30     = boku3_fgcm_rd32(vb, (uint32_t)ctx->gpr[2] - 0x7BB8u);
    if (__builtin_expect(r30 < 0x18000u || (uint64_t)r30 > hi, 0)) return 0;
    const uint32_t gcm_ptr = boku3_fgcm_rd32(vb, r30 - 0x7FD4u);
    if (__builtin_expect(gcm_ptr < 0x10000u || (uint64_t)gcm_ptr + 4u > hi, 0)) return 0;
    const uint32_t gcm_ea  = boku3_fgcm_rd32(vb, gcm_ptr);
    const uint32_t param   = boku3_fgcm_rd32(vb, entry + 4u);
    if (!__builtin_expect(boku3_fast_57DFE0(vb, hi, gcm_ea, param, val_ea), 1)) {
        return 0;
    }
    vb[obj + 0x5Cu] = 1u;
    ctx->gpr[3] = 1;
    return 1;
}

/* Fast O(1) hint-cached implementation of func_0016B70C (96-slot handle table lookup). */
static inline int boku3_fast_16B70C(ppu_context* ctx)
{
    uint8_t* const vb = vm_base;
    if (__builtin_expect(vm_inline_ok == 0 || !vb, 0)) return 0;
    const uint32_t hi       = (ppu_vm_size != 0u && ppu_vm_size < 0xE0000000u) ? ppu_vm_size : 0xE0000000u;
    const uint32_t r2off    = (uint32_t)ctx->gpr[2] - 0x7BB4u;
    if (__builtin_expect(r2off < 0x10000u || (uint64_t)r2off + 4u > hi, 0)) return 0;
    const uint32_t toc_slot = boku3_fgcm_rd32(vb, r2off);
    if (__builtin_expect(toc_slot < 0x18000u || (uint64_t)toc_slot > hi, 0)) return 0;
    const uint32_t p0  = boku3_fgcm_rd32(vb, toc_slot - 0x7FF4u);
    const uint32_t key = (uint32_t)ctx->gpr[3];
    if (__builtin_expect(p0 < 0x10010u || (uint64_t)p0 + 0x60u * 0x18u > hi, 0)) return 0;

    static uint8_t s_hint[64];
    const uint32_t hidx = ((key >> 2) ^ (key >> 9)) & 63u;
    const uint8_t cached = __atomic_load_n(&s_hint[hidx], __ATOMIC_RELAXED);
    if (__builtin_expect(cached < 0x60u, 1)) {
        const uint32_t hp = p0 + (uint32_t)cached * 0x18u;
        if (__builtin_expect(boku3_fgcm_rd32(vb, hp) != 0u &&
                             boku3_fgcm_rd32(vb, hp + 4u) == key, 1)) {
            ctx->gpr[3] = hp - 16u;
            return 1;
        }
    }
    for (uint32_t i = 0; i < 0x60u; i++) {
        const uint32_t p = p0 + i * 0x18u;
        if (boku3_fgcm_rd32(vb, p) != 0u && boku3_fgcm_rd32(vb, p + 4u) == key) {
            __atomic_store_n(&s_hint[hidx], (uint8_t)i, __ATOMIC_RELAXED);
            ctx->gpr[3] = p - 16u;
            return 1;
        }
    }
    ctx->gpr[3] = 0;
    return 1;
}

/* Fast inline lookup for func_000FFA14 (slot->elem->active check). */
static inline int boku3_fast_000FFA14(ppu_context* ctx)
{
    const uint8_t* const vb = vm_base;
    if (__builtin_expect(vm_inline_ok == 0 || !vb, 0)) return 0;
    const uint32_t hi  = (ppu_vm_size != 0u && ppu_vm_size < 0xE0000000u) ? ppu_vm_size : 0xE0000000u;
    const uint32_t obj = (uint32_t)ctx->gpr[3];
    const int32_t  idx = (int32_t)ctx->gpr[4];
    if (__builtin_expect(obj < 0x10000u || (uint64_t)obj + 12u > hi, 0)) return 0;

    const uint32_t arr = boku3_fgcm_rd32(vb, obj + 8u);
    if (!arr) {
        ctx->gpr[3] = 0;
        return 1;
    }
    const uint32_t hdr = boku3_fgcm_rd32(vb, obj);
    if (!hdr) {
        ctx->gpr[3] = 0;
        return 1;
    }
    const uint32_t slot = arr + ((uint32_t)idx << 2);
    if (__builtin_expect(hdr < 0x10000u || (uint64_t)hdr + 0x24u > hi ||
                         slot < 0x10000u || (uint64_t)slot + 4u > hi, 0)) {
        return 0;
    }
    const uint32_t elem = boku3_fgcm_rd32(vb, slot);
    if (!elem) {
        ctx->gpr[3] = 0;
        return 1;
    }
    const int32_t count = (int32_t)boku3_fgcm_rd32(vb, hdr + 0x20u);
    if (count <= idx) {
        ctx->gpr[3] = 0;
        return 1;
    }
    if (__builtin_expect(elem < 0x10000u || (uint64_t)elem + 0x90u > hi, 0)) return 0;
    ctx->gpr[3] = (boku3_fgcm_rd32(vb, elem + 0x8Cu) != 0u) ? (uint64_t)elem : 0ull;
    return 1;
}

static inline int boku3_fast_16B10C_raw(uint8_t* __restrict vb, uint32_t hi, uint32_t g2, uint32_t obj)
{
    if (__builtin_expect(obj < 0x10000u || (uint64_t)obj + 0x58u > hi, 0)) return 0;
    if (vb[obj + 4u] != 0u) return 1;
    const int32_t limit = (int32_t)boku3_fgcm_rd32(vb, obj + 0x50u);
    if (limit <= 0) return 1;

    const uint32_t tbl     = boku3_fgcm_rd32(vb, obj + 0x48u);
    const uint32_t r30     = boku3_fgcm_rd32(vb, g2 - 0x7BB8u);
    if (__builtin_expect(tbl < 0x10000u || (uint64_t)tbl + 0x20u * 16u > hi ||
                         r30 < 0x18000u || (uint64_t)r30 > hi, 0)) return 0;
    const uint32_t gcm_ptr = boku3_fgcm_rd32(vb, r30 - 0x7FD4u);
    if (__builtin_expect(gcm_ptr < 0x10000u || (uint64_t)gcm_ptr + 4u > hi, 0)) return 0;
    const uint32_t gcm_ea  = boku3_fgcm_rd32(vb, gcm_ptr);
    if (__builtin_expect(gcm_ea < 0x10000u || (uint64_t)gcm_ea + 0x10u > hi, 0)) return 0;
    const uint32_t end = boku3_fgcm_rd32(vb, gcm_ea + 4u);
    uint32_t cur = boku3_fgcm_rd32(vb, gcm_ea + 8u);
    if (__builtin_expect(cur < 0x10000u || (uint64_t)cur + 0x200u >= end || (uint64_t)cur + 0x200u > hi, 0)) return 0;

    int32_t matched = 0;
    for (uint32_t i = 0; i < 0x20u; i++) {
        const uint32_t entry = tbl + (i << 4);
        if (vb[entry] == 0u) continue;
        matched++;
        if (i < 0x1Au) {
            const uint32_t reg = 0x0004090Cu + ((uint32_t)vb[entry + 0xBu] << 5);
            boku3_fgcm_wr32(vb, cur + 0u, reg);
            boku3_fgcm_wr32(vb, cur + 4u, 0x00060000u);
            cur += 8u;
        }
        if (matched >= limit) break;
    }

    for (uint32_t k = 0; k < 16u; k++, cur += 16u) {
        const uint32_t r_fmt = 0x1740u + (k << 2);
        const uint32_t r_off = 0x1680u + (k << 2);
        boku3_fgcm_wr32(vb, cur + 0u,  0x00040000u | r_fmt);
        boku3_fgcm_wr32(vb, cur + 4u,  2u);
        boku3_fgcm_wr32(vb, cur + 8u,  0x00040000u | r_off);
        boku3_fgcm_wr32(vb, cur + 12u, 0u);
    }
    boku3_fgcm_wr32(vb, gcm_ea + 8u, cur);
    return 1;
}

/* Fast inline implementation of func_0016B10C (per-draw vertex attribute setup & clear). */
static inline int boku3_fast_16B10C(ppu_context* ctx)
{
    uint8_t* const vb = vm_base;
    if (__builtin_expect(vm_inline_ok == 0 || !vb, 0)) return 0;
    const uint32_t hi = (ppu_vm_size != 0u && ppu_vm_size < 0xE0000000u) ? ppu_vm_size : 0xE0000000u;
    return boku3_fast_16B10C_raw(vb, hi, (uint32_t)ctx->gpr[2], (uint32_t)ctx->gpr[3]);
}

/* Fast inline implementation of func_0016C24C -> func_0016AF6C -> func_0016CFAC. */
static inline int boku3_fast_16C24C(ppu_context* ctx)
{
    const uint8_t* const vb = vm_base;
    if (__builtin_expect(vm_inline_ok == 0 || !vb, 0)) return 0;
    const uint32_t hi  = (ppu_vm_size != 0u && ppu_vm_size < 0xE0000000u) ? ppu_vm_size : 0xE0000000u;
    const uint32_t r30 = boku3_fgcm_rd32(vb, (uint32_t)ctx->gpr[2] - 0x7BB4u);
    if (__builtin_expect(r30 < 0x18000u || (uint64_t)r30 > hi, 0)) return 0;
    const uint32_t obj_ptr = boku3_fgcm_rd32(vb, r30 - 0x7FE0u);
    if (__builtin_expect(obj_ptr < 0x10000u || (uint64_t)obj_ptr + 4u > hi, 0)) return 0;
    const uint32_t obj = boku3_fgcm_rd32(vb, obj_ptr);
    const uint32_t idx = (uint32_t)ctx->gpr[3];
    if (__builtin_expect(obj < 0x10000u || (uint64_t)obj + 0x50u > hi, 0)) return 0;
    const uint32_t tbl   = boku3_fgcm_rd32(vb, obj + 0x4Cu);
    const uint32_t entry = tbl + (idx << 4);
    if (__builtin_expect(entry < 0x10000u || (uint64_t)entry + 0x10u > hi, 0)) return 0;
    if (vb[entry] == 0u || idx > 0x24u) {
        ctx->gpr[3] = 0xFF;
        return 1;
    }
    /* Let func_0016CFAC bitmask handle uncommon indices >= 9. */
    if (idx > 8u && (uint32_t)(idx - 33u) > 3u) {
        ctx->gpr[3] = 0xFF;
        return 1;
    }
    ctx->gpr[3] = vb[entry + 0xBu];
    return 1;
}

/* Fast inline implementation of func_005707B4 / func_00574490 / func_0057E8C4 /
 * func_0016A420 / func_0016A794 / func_0016B9C8 / func_0016AFDC / func_0016C474 /
 * func_0016C28C / func_0016BA4C. */

static inline int boku3_fast_5707B4_raw(
    uint8_t* __restrict vb, uint32_t hi, uint32_t gcm_ea, uint32_t val)
{
    if (__builtin_expect(gcm_ea < 0x10000u || (uint64_t)gcm_ea + 0x10u > hi, 0)) return 0;
    const uint32_t end = boku3_fgcm_rd32(vb, gcm_ea + 4u);
    const uint32_t cur = boku3_fgcm_rd32(vb, gcm_ea + 8u);
    if (__builtin_expect(cur < 0x10000u || (uint64_t)cur + 4u >= end || (uint64_t)cur + 4u > hi, 0))
        return 0;
    boku3_fgcm_wr32(vb, cur, val | 2u);
    boku3_fgcm_wr32(vb, gcm_ea + 8u, cur + 4u);
    return 1;
}

static inline int boku3_fast_574490_raw(
    uint8_t* __restrict vb, uint32_t hi, uint32_t gcm_ea, uint32_t val)
{
    if (__builtin_expect(gcm_ea < 0x10000u || (uint64_t)gcm_ea + 0x10u > hi, 0)) return 0;
    const uint32_t end = boku3_fgcm_rd32(vb, gcm_ea + 4u);
    const uint32_t cur = boku3_fgcm_rd32(vb, gcm_ea + 8u);
    if (__builtin_expect(cur < 0x10000u || (uint64_t)cur + 8u >= end || (uint64_t)cur + 8u > hi, 0))
        return 0;
    boku3_fgcm_wr32(vb, cur + 0u, 0x000408E4u);
    boku3_fgcm_wr32(vb, cur + 4u, val | 1u);
    boku3_fgcm_wr32(vb, gcm_ea + 8u, cur + 8u);
    return 1;
}

static inline int boku3_fast_57E8C4_raw(
    uint8_t* __restrict vb, uint32_t hi, uint32_t gcm_ea, uint32_t prog_ea, uint32_t ucode_off)
{
    if (__builtin_expect(gcm_ea < 0x10000u || (uint64_t)gcm_ea + 0x10u > hi ||
                         prog_ea < 0x10000u || (uint64_t)prog_ea + 0x18u > hi, 0))
        return 0;
    const uint32_t hdr_ea = prog_ea + boku3_fgcm_rd32(vb, prog_ea + 0x14u);
    if (__builtin_expect(hdr_ea < 0x10000u || (uint64_t)hdr_ea + 0x18u > hi, 0)) return 0;
    const uint32_t end = boku3_fgcm_rd32(vb, gcm_ea + 4u);
    uint32_t cur = boku3_fgcm_rd32(vb, gcm_ea + 8u);
    if (__builtin_expect(cur < 0x10000u || (uint64_t)cur + 0xA0u >= end || (uint64_t)cur + 0xA0u > hi, 0)) return 0;

    uint16_t m0 = (uint16_t)((vb[hdr_ea + 0xCu] << 8) | vb[hdr_ea + 0xDu]);
    uint16_t m1 = (uint16_t)((vb[hdr_ea + 0xEu] << 8) | vb[hdr_ea + 0xFu]);
    uint16_t m2 = (uint16_t)((vb[hdr_ea + 0x10u] << 8) | vb[hdr_ea + 0x11u]);
    const uint32_t hdr_w4 = boku3_fgcm_rd32(vb, hdr_ea + 0x4u);

    boku3_fgcm_wr32(vb, cur + 0x0u, 0x000408E4u);
    boku3_fgcm_wr32(vb, cur + 0x4u, ucode_off | 1u);
    boku3_fgcm_wr32(vb, cur + 0x8u, 0x00041FF4u);
    boku3_fgcm_wr32(vb, cur + 0xCu, hdr_w4 | 0x20u);
    cur += 0x10u;

    uint32_t reg = 0xB40u;
    while (m0 != 0u) {
        if (m0 & 1u) {
            boku3_fgcm_wr32(vb, cur + 0u, 0x00040000u | reg);
            boku3_fgcm_wr32(vb, cur + 4u, (uint32_t)(m1 & 1u) | ((uint32_t)(m2 & 1u) << 4));
            cur += 8u;
        }
        m0 >>= 1;
        m1 >>= 1;
        m2 >>= 1;
        reg += 4u;
    }

    const uint32_t b12 = vb[hdr_ea + 0x12u];
    const uint32_t b13 = vb[hdr_ea + 0x13u];
    const uint32_t b14 = vb[hdr_ea + 0x14u];
    const uint32_t b15 = vb[hdr_ea + 0x15u];
    const uint32_t ctrl = (((b12 > 1u) ? b12 : 2u) << 24) | 0x8400u |
                          (b14 ? 0xEu : 0u) | ((b13 == 0u) ? 0x40u : 0u) | (b15 ? 0x80u : 0u);
    boku3_fgcm_wr32(vb, cur + 0u, 0x00041D60u);
    boku3_fgcm_wr32(vb, cur + 4u, ctrl);
    boku3_fgcm_wr32(vb, gcm_ea + 8u, cur + 8u);
    return 1;
}

static inline int boku3_fast_16A420_raw(ppu_context* ctx, uint8_t* __restrict vb, uint32_t hi, uint32_t obj)
{
    if (__builtin_expect(obj < 0x10000u || (uint64_t)obj + 0x60u > hi, 0)) return 0;
    if (vb[obj + 0x1Au] == 0u) {
        ctx->gpr[3] = 0;
        return 1;
    }
    const uint8_t mode = vb[obj + 0x4u];
    const uint32_t r30 = boku3_fgcm_rd32(vb, (uint32_t)ctx->gpr[2] - 0x7BB8u);
    if (__builtin_expect(r30 < 0x18000u || (uint64_t)r30 > hi, 0)) return 0;
    const uint32_t gcm_ptr = boku3_fgcm_rd32(vb, r30 - 0x7FD4u);
    if (__builtin_expect(gcm_ptr < 0x10000u || (uint64_t)gcm_ptr + 4u > hi, 0)) return 0;
    const uint32_t gcm_ea = boku3_fgcm_rd32(vb, gcm_ptr);
    if (mode == 0u) {
        if (!boku3_fast_5707B4_raw(vb, hi, gcm_ea, boku3_fgcm_rd32(vb, obj + 0x58u))) return 0;
        vb[obj + 0x5Cu] = 0u;
        ctx->gpr[3] = 1;
        return 1;
    }
    if (mode == 1u) {
        const uint32_t prog = boku3_fgcm_rd32(vb, obj);
        if (__builtin_expect(prog < 0x10000u || (uint64_t)prog + 0x20u > hi, 0)) return 0;
        const uint32_t prof = boku3_fgcm_rd32(vb, prog);
        const uint32_t hdr_ea = prog + boku3_fgcm_rd32(vb, prog + 0x14u);
        if (__builtin_expect(hdr_ea < 0x10000u || (uint64_t)hdr_ea + 0x18u > hi, 0)) return 0;
        if (prof == 0x1B5Cu || prof == 0x1B5Eu) {
            const uint32_t v = boku3_fgcm_rd32(vb, hdr_ea + 0x4u);
            boku3_fgcm_wr32(vb, hdr_ea + 0x4u, v & ~0xCu);
        } else if (prof == 0x1B5Bu || prof == 0x1B5Du) {
            const uint32_t v = boku3_fgcm_rd32(vb, hdr_ea + 0x10u);
            boku3_fgcm_wr32(vb, hdr_ea + 0x10u, v & ~0xCu);
        }
        if (!boku3_fast_57E8C4_raw(vb, hi, gcm_ea, prog, boku3_fgcm_rd32(vb, obj + 0x14u))) return 0;
        vb[obj + 0x5Cu] = 0u;
        ctx->gpr[3] = 1;
        return 1;
    }
    ctx->gpr[3] = 0;
    return 1;
}

static inline int boku3_fast_16A794_raw(ppu_context* ctx, uint8_t* __restrict vb, uint32_t hi, uint32_t obj)
{
    if (__builtin_expect(obj < 0x10000u || (uint64_t)obj + 0x60u > hi, 0)) return 0;
    const uint8_t mode = vb[obj + 0x4u];
    if (mode == 0u) {
        vb[obj + 0x5Cu] = 0u;
        ctx->gpr[3] = 1;
        return 1;
    }
    if (mode == 1u) {
        const uint32_t r30 = boku3_fgcm_rd32(vb, (uint32_t)ctx->gpr[2] - 0x7BB8u);
        if (__builtin_expect(r30 < 0x18000u || (uint64_t)r30 > hi, 0)) return 0;
        const uint32_t gcm_ptr = boku3_fgcm_rd32(vb, r30 - 0x7FD4u);
        if (__builtin_expect(gcm_ptr < 0x10000u || (uint64_t)gcm_ptr + 4u > hi, 0)) return 0;
        const uint32_t gcm_ea = boku3_fgcm_rd32(vb, gcm_ptr);
        if (!boku3_fast_574490_raw(vb, hi, gcm_ea, boku3_fgcm_rd32(vb, obj + 0x14u))) return 0;
        vb[obj + 0x5Cu] = 0u;
        ctx->gpr[3] = 1;
        return 1;
    }
    ctx->gpr[3] = 1;
    return 1;
}

static inline int boku3_fast_16B9C8(ppu_context* ctx)
{
    uint8_t* const vb = vm_base;
    if (__builtin_expect(vm_inline_ok == 0 || !vb, 0)) return 0;
    const uint32_t hi  = (ppu_vm_size != 0u && ppu_vm_size < 0xE0000000u) ? ppu_vm_size : 0xE0000000u;
    const uint32_t r30 = boku3_fgcm_rd32(vb, (uint32_t)ctx->gpr[2] - 0x7BB4u);
    if (__builtin_expect(r30 < 0x18000u || (uint64_t)r30 > hi, 0)) return 0;
    const uint32_t flag_ea = boku3_fgcm_rd32(vb, r30 - 0x7FD8u);
    const uint32_t obj_ea  = boku3_fgcm_rd32(vb, r30 - 0x7FE0u);
    if (__builtin_expect(flag_ea < 0x10000u || flag_ea >= hi ||
                         obj_ea < 0x10000u || (uint64_t)obj_ea + 4u > hi, 0)) return 0;
    const uint32_t obj = boku3_fgcm_rd32(vb, obj_ea);
    const uint64_t saved_r3 = ctx->gpr[3];
    int ok;
    if (vb[flag_ea] == 0u) {
        ok = boku3_fast_16A794_raw(ctx, vb, hi, obj);
    } else {
        ok = boku3_fast_16A420_raw(ctx, vb, hi, obj);
    }
    if (!ok) {
        ctx->gpr[3] = saved_r3;
        return 0;
    }
    vb[flag_ea] = 0u;
    return 1;
}

static inline int boku3_fast_16AFDC_raw(uint8_t* __restrict vb, uint32_t hi, uint32_t g2, uint32_t obj)
{
    if (__builtin_expect(obj < 0x10000u || (uint64_t)obj + 0x58u > hi, 0)) return 0;
    if (vb[obj + 4u] == 0u) return 1;
    const int32_t limit = (int32_t)boku3_fgcm_rd32(vb, obj + 0x50u);
    if (limit <= 0) return 1;

    const uint32_t tbl = boku3_fgcm_rd32(vb, obj + 0x4Cu);
    const uint32_t r30 = boku3_fgcm_rd32(vb, g2 - 0x7BB8u);
    if (__builtin_expect(tbl < 0x10000u || (uint64_t)tbl + 0x30u * 16u > hi ||
                         r30 < 0x18000u || (uint64_t)r30 > hi, 0)) return 0;
    const uint32_t gcm_ptr = boku3_fgcm_rd32(vb, r30 - 0x7FD4u);
    if (__builtin_expect(gcm_ptr < 0x10000u || (uint64_t)gcm_ptr + 4u > hi, 0)) return 0;
    const uint32_t gcm_ea = boku3_fgcm_rd32(vb, gcm_ptr);
    if (__builtin_expect(gcm_ea < 0x10000u || (uint64_t)gcm_ea + 0x10u > hi, 0)) return 0;
    const uint32_t end = boku3_fgcm_rd32(vb, gcm_ea + 4u);
    uint32_t cur = boku3_fgcm_rd32(vb, gcm_ea + 8u);
    if (__builtin_expect(cur < 0x10000u || (uint64_t)cur + 0x200u >= end || (uint64_t)cur + 0x200u > hi, 0)) return 0;

    int32_t matched = 0;
    for (uint32_t i = 0u; i < 0x30u; i++) {
        const uint32_t entry = tbl + (i << 4);
        if (vb[entry] == 0u) continue;
        matched++;
        if (i <= 8u || (uint32_t)(i - 33u) <= 3u) {
            const uint32_t reg = 0x00041A0Cu | ((uint32_t)vb[entry + 0xBu] << 5);
            boku3_fgcm_wr32(vb, cur + 0u, reg);
            boku3_fgcm_wr32(vb, cur + 4u, 0x00060000u);
            cur += 8u;
        }
        if (matched >= limit) break;
    }
    boku3_fgcm_wr32(vb, gcm_ea + 8u, cur);
    return 1;
}

static inline int boku3_fast_16C474(ppu_context* ctx)
{
    uint8_t* const vb = vm_base;
    if (__builtin_expect(vm_inline_ok == 0 || !vb, 0)) return 0;
    const uint32_t hi = (ppu_vm_size != 0u && ppu_vm_size < 0xE0000000u) ? ppu_vm_size : 0xE0000000u;

    const uint32_t mode   = (uint32_t)ctx->gpr[3];
    const uint32_t count  = (uint32_t)ctx->gpr[4];
    const uint32_t first  = (uint32_t)ctx->gpr[5];
    const uint32_t idx_lo = (uint32_t)ctx->gpr[6];
    const uint32_t idx_hi = (uint32_t)ctx->gpr[7];

    if (__builtin_expect(count > 0x200000u, 0)) return 0;

    const uint32_t r30 = boku3_fgcm_rd32(vb, (uint32_t)ctx->gpr[2] - 0x7BB4u);
    if (__builtin_expect(r30 < 0x18000u || (uint64_t)r30 > hi, 0)) return 0;
    const uint32_t gcm_ptr = boku3_fgcm_rd32(vb, r30 - 0x7FC4u);
    if (__builtin_expect(gcm_ptr < 0x10000u || (uint64_t)gcm_ptr + 4u > hi, 0)) return 0;
    const uint32_t gcm_ea = boku3_fgcm_rd32(vb, gcm_ptr);
    if (__builtin_expect(gcm_ea < 0x10000u || (uint64_t)gcm_ea + 0x10u > hi, 0)) return 0;

    const uint32_t aligned = ((first + 0x7Fu) & ~0x7Fu) - first;
    const uint32_t r4_val = (idx_hi != 0u) ? (aligned >> 2) : (aligned >> 1);
    const uint32_t need_bytes = 64u + ((count >> 8) + 8u) * 4u;
    const uint32_t end = boku3_fgcm_rd32(vb, gcm_ea + 4u);
    const uint32_t pre_cur = boku3_fgcm_rd32(vb, gcm_ea + 8u);
    if (__builtin_expect(pre_cur < 0x10000u ||
                         (uint64_t)pre_cur + 0xC0u + need_bytes >= end ||
                         (uint64_t)pre_cur + 0xC0u + need_bytes > hi, 0)) return 0;

    if (!boku3_fast_16B9C8(ctx)) return 0;

    uint32_t cur = boku3_fgcm_rd32(vb, gcm_ea + 8u);
    if (__builtin_expect(cur < 0x10000u || (uint64_t)cur + need_bytes >= end || (uint64_t)cur + need_bytes > hi, 0)) return 0;

    boku3_fgcm_wr32(vb, cur + 0x00u, 0x0008181Cu);
    boku3_fgcm_wr32(vb, cur + 0x04u, first);
    boku3_fgcm_wr32(vb, cur + 0x08u, (idx_hi << 4) | idx_lo);
    boku3_fgcm_wr32(vb, cur + 0x0Cu, 0x00041808u);
    boku3_fgcm_wr32(vb, cur + 0x10u, mode);
    cur += 0x14u;

    uint32_t rem = count;
    uint32_t run_first = 0u;
    if (r4_val != 0u && r4_val < count) {
        boku3_fgcm_wr32(vb, cur + 0u, 0x00041824u);
        boku3_fgcm_wr32(vb, cur + 4u, (r4_val - 1u) << 24);
        cur += 8u;
        rem = count - r4_val;
        run_first = r4_val;
    }

    while (rem >= 0x7FF00u) {
        boku3_fgcm_wr32(vb, cur, 0x5FFC1824u);
        cur += 4u;
        for (uint32_t k = 0u; k < 0x7FFu; k++) {
            boku3_fgcm_wr32(vb, cur, 0xFF000000u | run_first);
            cur += 4u;
            run_first += 0x100u;
        }
        rem -= 0x7FF00u;
    }

    if (rem > 0u) {
        const uint32_t n_chunks = (rem + 0xFFu) >> 8;
        boku3_fgcm_wr32(vb, cur, 0x40001824u | (n_chunks << 18));
        cur += 4u;
        while (rem >= 0x100u) {
            boku3_fgcm_wr32(vb, cur, 0xFF000000u | run_first);
            cur += 4u;
            run_first += 0x100u;
            rem -= 0x100u;
        }
        if (rem > 0u) {
            boku3_fgcm_wr32(vb, cur, ((rem - 1u) << 24) | run_first);
            cur += 4u;
        }
    }

    boku3_fgcm_wr32(vb, cur + 0u, 0x00041808u);
    boku3_fgcm_wr32(vb, cur + 4u, 0u);
    boku3_fgcm_wr32(vb, gcm_ea + 8u, cur + 8u);
    return 1;
}

static inline int boku3_fast_16C28C(ppu_context* ctx)
{
    uint8_t* const vb = vm_base;
    if (__builtin_expect(vm_inline_ok == 0 || !vb, 0)) return 0;
    const uint32_t hi = (ppu_vm_size != 0u && ppu_vm_size < 0xE0000000u) ? ppu_vm_size : 0xE0000000u;

    const uint32_t mode  = (uint32_t)ctx->gpr[3];
    const uint32_t count = (uint32_t)ctx->gpr[4];
    const uint32_t first = (uint32_t)ctx->gpr[5];
    if (__builtin_expect(count == 0u || count > 0x200000u, 0)) return 0;

    const uint32_t r30 = boku3_fgcm_rd32(vb, (uint32_t)ctx->gpr[2] - 0x7BB4u);
    if (__builtin_expect(r30 < 0x18000u || (uint64_t)r30 > hi, 0)) return 0;
    const uint32_t gcm_ptr = boku3_fgcm_rd32(vb, r30 - 0x7FC4u);
    if (__builtin_expect(gcm_ptr < 0x10000u || (uint64_t)gcm_ptr + 4u > hi, 0)) return 0;
    const uint32_t gcm_ea = boku3_fgcm_rd32(vb, gcm_ptr);
    if (__builtin_expect(gcm_ea < 0x10000u || (uint64_t)gcm_ea + 0x10u > hi, 0)) return 0;

    const uint32_t cnt_m1  = count - 1u;
    const uint32_t q       = cnt_m1 >> 8;
    const uint32_t rem_m1  = cnt_m1 & 0xFFu;
    const uint32_t n_full  = q / 0x7FFu;
    const uint32_t n_tail  = q - n_full * 0x7FFu;
    const uint32_t cur_end = first + rem_m1;
    const uint32_t need_bytes = 64u + ((q >> 11) + 4u) * 4u + (q + 4u) * 4u;
    const uint32_t end = boku3_fgcm_rd32(vb, gcm_ea + 4u);
    const uint32_t pre_cur = boku3_fgcm_rd32(vb, gcm_ea + 8u);
    /* Let lifted fallback handle rare n_full > 0, inline common q < 0x7FFu (~524k verts!). */
    if (__builtin_expect(n_full != 0u || pre_cur < 0x10000u ||
                         (uint64_t)pre_cur + 0xC0u + need_bytes >= end ||
                         (uint64_t)pre_cur + 0xC0u + need_bytes > hi, 0)) return 0;

    if (!boku3_fast_16B9C8(ctx)) return 0;

    uint32_t cur = boku3_fgcm_rd32(vb, gcm_ea + 8u);
    if (__builtin_expect(cur < 0x10000u || (uint64_t)cur + need_bytes >= end || (uint64_t)cur + need_bytes > hi, 0)) return 0;

    /* Note: func_0016C28C emits 0x400C1714, 0x00041808 (mode), 0x00041814 (rem_m1<<24 | first) */
    const uint32_t r0 = (((q - (((q >> 11) << 10) + (q >> 21) + 1u)) >> 1) + ((q >> 11) * 0x400u + (q >> 21))) >> 10;
    (void)r0;

    const uint32_t hdr_rem = (rem_m1 << 24) | first;
    boku3_fgcm_wr32(vb, cur + 0x00u, 0x400C1714u);
    boku3_fgcm_wr32(vb, cur + 0x04u, 0u);
    boku3_fgcm_wr32(vb, cur + 0x08u, 0u);
    boku3_fgcm_wr32(vb, cur + 0x0Cu, 0u);
    boku3_fgcm_wr32(vb, cur + 0x10u, 0x00041808u);
    boku3_fgcm_wr32(vb, cur + 0x14u, mode);
    boku3_fgcm_wr32(vb, cur + 0x18u, 0x00041814u);
    boku3_fgcm_wr32(vb, cur + 0x1Cu, hdr_rem);
    cur += 0x20u;

    uint32_t run_first = cur_end + 1u;
    if (n_tail != 0u) {
        boku3_fgcm_wr32(vb, cur, 0x40001814u | (n_tail << 18));
        cur += 4u;
        for (uint32_t k = 0u; k < n_tail; k++) {
            boku3_fgcm_wr32(vb, cur, 0xFF000000u | run_first);
            cur += 4u;
            run_first += 0x100u;
        }
    }

    boku3_fgcm_wr32(vb, cur + 0u, 0x00041808u);
    boku3_fgcm_wr32(vb, cur + 4u, 0u);
    boku3_fgcm_wr32(vb, gcm_ea + 8u, cur + 8u);
    return 1;
}

extern void func_00060B04(ppu_context* ctx);

static inline int boku3_fast_16BA4C(ppu_context* ctx)
{
    uint8_t* const vb = vm_base;
    if (__builtin_expect(vm_inline_ok == 0 || !vb, 0)) return 0;
    const uint32_t hi  = (ppu_vm_size != 0u && ppu_vm_size < 0xE0000000u) ? ppu_vm_size : 0xE0000000u;
    const uint32_t g2  = (uint32_t)ctx->gpr[2];
    const uint32_t key = (uint32_t)ctx->gpr[3];
    const uint32_t r30 = boku3_fgcm_rd32(vb, g2 - 0x7BB4u);
    if (__builtin_expect(r30 < 0x18000u || (uint64_t)r30 > hi, 0)) return 0;

    if (!boku3_fast_16B70C(ctx)) { ctx->gpr[3] = key; return 0; }
    const uint32_t h = (uint32_t)ctx->gpr[3];
    if (h == 0u) {
        ctx->gpr[3] = 0;
        return 1;
    }
    const uint32_t en_ptr = boku3_fgcm_rd32(vb, r30 - 0x7FCCu);
    if (__builtin_expect(en_ptr < 0x10000u || (uint64_t)en_ptr + 4u > hi, 0)) { ctx->gpr[3] = key; return 0; }
    if (boku3_fgcm_rd32(vb, en_ptr) != 0u) {
        ctx->gpr[3] = 0;
        return 1;
    }

    if (__builtin_expect(h < 0x10000u || (uint64_t)h + 0x10u > hi, 0)) { ctx->gpr[3] = key; return 0; }
    const uint32_t r25 = boku3_fgcm_rd32(vb, h + 8u);
    const uint32_t r26 = boku3_fgcm_rd32(vb, h + 12u);

    uint32_t d0 = 0xFFFFFFFFu, d1 = 0xFFFFFFFFu;
    const uint32_t r30_002 = boku3_fgcm_rd32(vb, g2 - 0x7E98u);
    if (__builtin_expect(r30_002 < 0x18000u || (uint64_t)r30_002 > hi, 0)) { ctx->gpr[3] = key; return 0; }
    const uint32_t chk_ea = boku3_fgcm_rd32(vb, r30_002 - 0x7FD8u);
    int dbg_rc = 0;
    if (chk_ea >= 0x10000u && chk_ea < hi && vb[chk_ea] != 0u) {
        const uint32_t p2 = boku3_fgcm_rd32(vb, r30_002 - 0x7FD4u);
        if (p2 >= 0x10000u && (uint64_t)p2 + 4u <= hi) {
            const uint32_t obj2 = boku3_fgcm_rd32(vb, p2);
            if (obj2 >= 0x10000u && (uint64_t)obj2 + 0x2Cu <= hi) {
                d0 = boku3_fgcm_rd32(vb, obj2 + 0x24u);
                d1 = boku3_fgcm_rd32(vb, obj2 + 0x28u);
                dbg_rc = 1;
            }
        }
    }

    const uint32_t dirty_vs_ea = boku3_fgcm_rd32(vb, r30 - 0x7FDCu);
    const uint32_t dirty_fp_ea = boku3_fgcm_rd32(vb, r30 - 0x7FD8u);
    const uint32_t fp_obj_ea   = boku3_fgcm_rd32(vb, r30 - 0x7FE0u);
    const uint32_t vs_obj_ea   = boku3_fgcm_rd32(vb, r30 - 0x7FE4u);
    const uint32_t last_vs_ea  = boku3_fgcm_rd32(vb, r30 - 0x7FD4u);
    const uint32_t last_fp_ea  = boku3_fgcm_rd32(vb, r30 - 0x7FD0u);
    const uint32_t cur_key_ea  = boku3_fgcm_rd32(vb, r30 - 0x7FC8u);
    const uint32_t vs_rec      = boku3_fgcm_rd32(vb, h + 0u);
    const uint32_t fp_rec      = boku3_fgcm_rd32(vb, h + 4u);
    if (__builtin_expect(dirty_vs_ea < 0x10000u || dirty_fp_ea < 0x10000u ||
                         fp_obj_ea < 0x10000u || vs_obj_ea < 0x10000u ||
                         last_vs_ea < 0x10000u || last_fp_ea < 0x10000u ||
                         cur_key_ea < 0x10000u || (uint64_t)cur_key_ea + 4u > hi ||
                         vs_rec < 0x10000u || fp_rec < 0x10000u ||
                         (uint64_t)vs_rec + 8u > hi || (uint64_t)fp_rec + 8u > hi, 0)) {
        ctx->gpr[3] = key;
        return 0;
    }

    const uint32_t r30_11 = boku3_fgcm_rd32(vb, g2 - 0x7BB8u);
    if (__builtin_expect(r30_11 < 0x18000u || (uint64_t)r30_11 > hi, 0)) { ctx->gpr[3] = key; return 0; }
    const uint32_t gcm_ptr = boku3_fgcm_rd32(vb, r30_11 - 0x7FD4u);
    if (__builtin_expect(gcm_ptr < 0x10000u || (uint64_t)gcm_ptr + 4u > hi, 0)) { ctx->gpr[3] = key; return 0; }
    const uint32_t gcm_ea = boku3_fgcm_rd32(vb, gcm_ptr);
    if (__builtin_expect(gcm_ea < 0x10000u || (uint64_t)gcm_ea + 0x10u > hi, 0)) { ctx->gpr[3] = key; return 0; }
    const uint32_t end = boku3_fgcm_rd32(vb, gcm_ea + 4u);
    const uint32_t pre_cur = boku3_fgcm_rd32(vb, gcm_ea + 8u);
    if (__builtin_expect(pre_cur < 0x10000u || (uint64_t)pre_cur + 0x500u >= end || (uint64_t)pre_cur + 0x500u > hi, 0)) {
        ctx->gpr[3] = key;
        return 0;
    }

    if (!dbg_rc || d0 == 0xFFFFFFFFu || d1 == 0xFFFFFFFFu) {
        vb[dirty_vs_ea] = 1u;
        vb[dirty_fp_ea] = 1u;
    } else {
        if ((int32_t)r25 != (int32_t)d0) vb[dirty_vs_ea] = 1u;
        if (r26 != d1) vb[dirty_fp_ea] = 1u;
    }

    if (vb[dirty_vs_ea] != 0u) {
        const uint32_t old_vs = boku3_fgcm_rd32(vb, vs_obj_ea);
        if (old_vs != 0u) boku3_fast_16B10C_raw(vb, hi, g2, old_vs);
    }
    if (vb[dirty_fp_ea] != 0u) {
        const uint32_t old_fp = boku3_fgcm_rd32(vb, fp_obj_ea);
        if (old_fp != 0u) boku3_fast_16AFDC_raw(vb, hi, g2, old_fp);
    }

    const uint32_t new_vs = boku3_fgcm_rd32(vb, vs_rec + 4u);
    const uint32_t new_fp = boku3_fgcm_rd32(vb, fp_rec + 4u);
    boku3_fgcm_wr32(vb, fp_obj_ea, new_fp);
    boku3_fgcm_wr32(vb, vs_obj_ea, new_vs);
    boku3_fgcm_wr32(vb, last_vs_ea, r25);
    boku3_fgcm_wr32(vb, last_fp_ea, r26);

    if (vb[dirty_vs_ea] != 0u) {
        boku3_fast_16A420_raw(ctx, vb, hi, new_vs);
    }
    vb[dirty_vs_ea] = 0u;
    if (vb[chk_ea] != 0u) {
        const uint64_t saved_lr = ctx->lr;
        ctx->gpr[3] = (int64_t)(int32_t)r25;
        ctx->gpr[4] = (int64_t)(int32_t)r26;
        ctx->lr = 0x0016BC08u;
        func_00060B04(ctx);
        while (__builtin_expect(ctx->trampoline_fn != nullptr, 0)) {
            void (*tf)(void*) = ctx->trampoline_fn;
            ctx->trampoline_fn = nullptr;
            tf((void*)ctx);
        }
        ctx->lr = saved_lr;
    }
    boku3_fgcm_wr32(vb, cur_key_ea, key);
    ctx->gpr[3] = 1;
    return 1;
}
