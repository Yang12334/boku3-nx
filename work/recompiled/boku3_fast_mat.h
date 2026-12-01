#pragma once
#include "ppu_recomp.h"
#include "ppu_vmx.h"
#include <string.h>

static inline uint32_t boku3_fmat_rd32(const uint8_t* vb, uint32_t ea)
{
    uint32_t v;
    memcpy(&v, vb + ea, 4u);
    return __builtin_bswap32(v);
}

static inline int boku3_fast_00108F18(ppu_context* ctx)
{
    if (__builtin_expect(vm_inline_ok != 0 && vm_base != NULL, 1)) {
        const uint32_t hi  = (ppu_vm_size != 0 && ppu_vm_size < 0xE0000000u) ? ppu_vm_size : 0xE0000000u;
        const uint32_t dst = (uint32_t)ctx->gpr[3] & ~0xFu;
        const uint32_t obj = (uint32_t)ctx->gpr[4];
        const int32_t  idx = (int32_t)ctx->gpr[5];
        if (__builtin_expect(dst >= 0x10000u && (uint64_t)dst + 0x40u <= hi &&
                             obj >= 0x10000u && (uint64_t)obj + 0x24u <= hi, 1)) {
            uint8_t* const vb = vm_base;
            if (idx >= 0 && boku3_fmat_rd32(vb, obj) != 0u &&
                (int32_t)boku3_fmat_rd32(vb, obj + 0x20u) > idx) {
                const uint32_t src = (boku3_fmat_rd32(vb, obj + 0x14u) + ((uint32_t)idx << 6)) & ~0xFu;
                if (__builtin_expect(src >= 0x10000u && (uint64_t)src + 0x40u <= hi, 1)) {
                    memmove(vb + dst, vb + src, 64u);
                    return 1;
                }
            } else {
                const uint32_t r2off = (uint32_t)ctx->gpr[2] - 0x7D2Cu;
                if (__builtin_expect(r2off >= 0x10000u && (uint64_t)r2off + 4u <= hi, 1)) {
                    const uint32_t r30 = boku3_fmat_rd32(vb, r2off);
                    if (__builtin_expect(r30 >= 0x18000u && (uint64_t)r30 <= hi, 1)) {
                        const uint32_t s0 = boku3_fmat_rd32(vb, r30 - 0x7FD4u) & ~0xFu;
                        const uint32_t s1 = boku3_fmat_rd32(vb, r30 - 0x7FD0u) & ~0xFu;
                        const uint32_t s2 = boku3_fmat_rd32(vb, r30 - 0x7FCCu) & ~0xFu;
                        const uint32_t s3 = boku3_fmat_rd32(vb, r30 - 0x7FC8u) & ~0xFu;
                        if (__builtin_expect(s0 >= 0x10000u && s1 >= 0x10000u && s2 >= 0x10000u && s3 >= 0x10000u &&
                                             (uint64_t)s0 + 16u <= hi && (uint64_t)s1 + 16u <= hi &&
                                             (uint64_t)s2 + 16u <= hi && (uint64_t)s3 + 16u <= hi, 1)) {
                            memcpy(vb + dst + 0x00u, vb + s0, 16u);
                            memcpy(vb + dst + 0x10u, vb + s1, 16u);
                            memcpy(vb + dst + 0x20u, vb + s2, 16u);
                            memcpy(vb + dst + 0x30u, vb + s3, 16u);
                            return 1;
                        }
                    }
                }
            }
        }
    }
    return 0;
}

static inline int boku3_fast_0010956C(ppu_context* ctx)
{
    if (__builtin_expect(vm_inline_ok != 0 && vm_base != NULL, 1)) {
        const uint32_t hi  = (ppu_vm_size != 0 && ppu_vm_size < 0xE0000000u) ? ppu_vm_size : 0xE0000000u;
        const uint32_t dst = (uint32_t)ctx->gpr[3] & ~0xFu;
        const uint32_t obj = (uint32_t)ctx->gpr[4];
        const int32_t  idx = (int32_t)ctx->gpr[5];
        if (__builtin_expect(dst >= 0x10000u && (uint64_t)dst + 0x40u <= hi &&
                             obj >= 0x10000u && (uint64_t)obj + 0x24u <= hi, 1)) {
            uint8_t* const vb = vm_base;
            if (idx >= 0 && boku3_fmat_rd32(vb, obj) != 0u &&
                (int32_t)boku3_fmat_rd32(vb, obj + 0x20u) > idx) {
                const uint32_t src = (boku3_fmat_rd32(vb, obj + 0x08u) + ((uint32_t)idx << 6)) & ~0xFu;
                if (__builtin_expect(src >= 0x10000u && (uint64_t)src + 0x40u <= hi, 1)) {
                    memmove(vb + dst, vb + src, 64u);
                    return 1;
                }
            } else {
                const uint32_t r2off = (uint32_t)ctx->gpr[2] - 0x7D2Cu;
                if (__builtin_expect(r2off >= 0x10000u && (uint64_t)r2off + 4u <= hi, 1)) {
                    const uint32_t r30 = boku3_fmat_rd32(vb, r2off);
                    if (__builtin_expect(r30 >= 0x18000u && (uint64_t)r30 <= hi, 1)) {
                        const uint32_t s0 = boku3_fmat_rd32(vb, r30 - 0x7F74u) & ~0xFu;
                        const uint32_t s1 = boku3_fmat_rd32(vb, r30 - 0x7F70u) & ~0xFu;
                        const uint32_t s2 = boku3_fmat_rd32(vb, r30 - 0x7F6Cu) & ~0xFu;
                        const uint32_t s3 = boku3_fmat_rd32(vb, r30 - 0x7F68u) & ~0xFu;
                        if (__builtin_expect(s0 >= 0x10000u && s1 >= 0x10000u && s2 >= 0x10000u && s3 >= 0x10000u &&
                                             (uint64_t)s0 + 16u <= hi && (uint64_t)s1 + 16u <= hi &&
                                             (uint64_t)s2 + 16u <= hi && (uint64_t)s3 + 16u <= hi, 1)) {
                            memcpy(vb + dst + 0x00u, vb + s0, 16u);
                            memcpy(vb + dst + 0x10u, vb + s1, 16u);
                            memcpy(vb + dst + 0x20u, vb + s2, 16u);
                            memcpy(vb + dst + 0x30u, vb + s3, 16u);
                            return 1;
                        }
                    }
                }
            }
        }
    }
    return 0;
}

extern void func_000268E0(ppu_context* ctx);

static inline int boku3_fast_00027968(ppu_context* ctx)
{
    uint8_t* const vb = vm_base;
    if (__builtin_expect(vm_inline_ok == 0 || !vb, 0)) return 0;
    const uint64_t hi = (ppu_vm_size != 0u && ppu_vm_size < 0xE0000000u)
        ? (uint64_t)ppu_vm_size : 0xE0000000ULL;
    const uint32_t src_ea = (uint32_t)ctx->gpr[3];
    const uint32_t r2off = (uint32_t)ctx->gpr[2] - 0x7F60u;
    if (__builtin_expect(src_ea < 0x10000u || (uint64_t)src_ea + 64u > hi ||
                         r2off < 0x10000u || (uint64_t)r2off + 4u > hi, 0))
        return 0;
    const uint32_t r30 = boku3_fmat_rd32(vb, r2off);
    const uint32_t r30_off = r30 - 0x7FE8u;
    if (__builtin_expect(r30 < 0x18000u || (uint64_t)r30_off + 4u > hi, 0))
        return 0;

    const uint64_t saved_lr = ctx->lr;
    ctx->lr = 0x00027988;
    func_000268E0(ctx);
    const uint32_t idx = (uint32_t)ctx->gpr[3];
    const uint32_t dst_base = boku3_fmat_rd32(vb, r30_off);
    const uint32_t dst_ea = dst_base + (idx << 6);
    if (__builtin_expect(dst_ea < 0x10000u || (uint64_t)dst_ea + 64u > hi, 0)) {
        ctx->lr = saved_lr;
        return 0;
    }

#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint8_t* __restrict s = vb + src_ea;
    uint8_t* __restrict d = vb + dst_ea;
    float32x4_t a0 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(s + 0x00)));
    float32x4_t a1 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(s + 0x10)));
    float32x4_t a2 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(s + 0x20)));
    float32x4_t a3 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(s + 0x30)));

    float32x4_t b0 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(d + 0x00)));
    float32x4_t b1 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(d + 0x10)));
    float32x4_t b2 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(d + 0x20)));
    float32x4_t b3 = vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(d + 0x30)));

    float32x4_t c0 = vfmaq_laneq_f32(vfmaq_laneq_f32(vfmaq_laneq_f32(vmulq_laneq_f32(b0, a0, 0), b1, a0, 1), b2, a0, 2), b3, a0, 3);
    float32x4_t c1 = vfmaq_laneq_f32(vfmaq_laneq_f32(vfmaq_laneq_f32(vmulq_laneq_f32(b0, a1, 0), b1, a1, 1), b2, a1, 2), b3, a1, 3);
    float32x4_t c2 = vfmaq_laneq_f32(vfmaq_laneq_f32(vfmaq_laneq_f32(vmulq_laneq_f32(b0, a2, 0), b1, a2, 1), b2, a2, 2), b3, a2, 3);
    float32x4_t c3 = vfmaq_laneq_f32(vfmaq_laneq_f32(vfmaq_laneq_f32(vmulq_laneq_f32(b0, a3, 0), b1, a3, 1), b2, a3, 2), b3, a3, 3);

    vst1q_u8(d + 0x00, vrev32q_u8(vreinterpretq_u8_f32(c0)));
    vst1q_u8(d + 0x10, vrev32q_u8(vreinterpretq_u8_f32(c1)));
    vst1q_u8(d + 0x20, vrev32q_u8(vreinterpretq_u8_f32(c2)));
    vst1q_u8(d + 0x30, vrev32q_u8(vreinterpretq_u8_f32(c3)));
    ctx->lr = saved_lr;
    return 1;
#else
    ctx->lr = saved_lr;
    return 0;
#endif
}

static inline void boku3_fmat_splat(uint8_t* dst, const uint8_t* src, int lane)
{
    uint32_t v;
    memcpy(&v, src + lane * 4, 4u);
    uint32_t d[4] = { v, v, v, v };
    memcpy(dst, d, 16u);
}

static inline void boku3_fmat_mrghw(uint8_t* dst, const uint8_t* a, const uint8_t* b)
{
    uint32_t ua[4], ub[4], t[4];
    memcpy(ua, a, 16u);
    memcpy(ub, b, 16u);
    t[0] = ua[0]; t[1] = ub[0]; t[2] = ua[1]; t[3] = ub[1];
    memcpy(dst, t, 16u);
}

static inline void boku3_fmat_mrglw(uint8_t* dst, const uint8_t* a, const uint8_t* b)
{
    uint32_t ua[4], ub[4], t[4];
    memcpy(ua, a, 16u);
    memcpy(ub, b, 16u);
    t[0] = ua[2]; t[1] = ub[2]; t[2] = ua[3]; t[3] = ub[3];
    memcpy(dst, t, 16u);
}

/* Fast replacement for func_001511FC's loc_0015151C..loc_001518A4 skin/bone matrix loop:
 * eliminates guest-stack 64B copies, ctx->vr pointer aliasing, and the 12-iteration scalar output loop. */
static inline int boku3_fast_15151C_loop(ppu_context* ctx)
{
    if (__builtin_expect(vm_inline_ok == 0 || vm_base == NULL, 0)) return 0;
    const uint64_t hi = (ppu_vm_size != 0u && ppu_vm_size < 0xE0000000u)
        ? (uint64_t)ppu_vm_size : 0xE0000000ULL;
    const int32_t count = (int32_t)ctx->gpr[20];
    if (__builtin_expect(count <= 0 || count >= 4096, 0)) return 0;

    uint8_t* const vb = vm_base;
    const uint32_t r30 = (uint32_t)ctx->gpr[30];
    const uint32_t r31 = (uint32_t)ctx->gpr[31];
    if (__builtin_expect(r30 < 0x18000u || (uint64_t)r30 > hi ||
                         r31 < 0x10000u || (uint64_t)r31 + 4u > hi, 0))
        return 0;

    const uint32_t base_m12_ptr = boku3_fmat_rd32(vb, r31) - 12u;
    if (__builtin_expect(base_m12_ptr < 0x10000u || (uint64_t)base_m12_ptr + 4u > hi, 0))
        return 0;
    const uint32_t base_m12 = boku3_fmat_rd32(vb, base_m12_ptr);
    const uint32_t obj = base_m12 + r31 + 8u;
    if (__builtin_expect(obj < 0x10000u || (uint64_t)obj + 0x24u > hi, 0))
        return 0;

    if (__builtin_expect(boku3_fmat_rd32(vb, obj) == 0u ||
                         (int32_t)boku3_fmat_rd32(vb, obj + 0x20u) < count, 0))
        return 0;

    const uint32_t mA_base  = boku3_fmat_rd32(vb, obj + 0x08u);
    const uint32_t mB_base  = boku3_fmat_rd32(vb, obj + 0x14u);
    const uint32_t out_ptr  = base_m12 + r31 + 0x350u;
    if (__builtin_expect(out_ptr < 0x10000u || (uint64_t)out_ptr + 4u > hi, 0))
        return 0;
    const uint32_t out_base = boku3_fmat_rd32(vb, out_ptr);

    const uint64_t span64 = (uint64_t)(uint32_t)count * 64u;
    const uint64_t span48 = (uint64_t)(uint32_t)count * 0x30u;
    if (__builtin_expect(mA_base < 0x10000u || (uint64_t)mA_base + span64 > hi ||
                         mB_base < 0x10000u || (uint64_t)mB_base + span64 > hi ||
                         out_base < 0x10000u || (uint64_t)out_base + span48 > hi, 0))
        return 0;

    /* Out array must not alias input matrices */
    if (__builtin_expect(((uint64_t)out_base < (uint64_t)mA_base + span64 && (uint64_t)mA_base < (uint64_t)out_base + span48) ||
                         ((uint64_t)out_base < (uint64_t)mB_base + span64 && (uint64_t)mB_base < (uint64_t)out_base + span48), 0))
        return 0;

    const uint32_t c22 = boku3_fmat_rd32(vb, r30 - 0x7F48u) & ~0xFu;
    const uint32_t c23 = boku3_fmat_rd32(vb, r30 - 0x7F5Cu) & ~0xFu;
    const uint32_t c24 = boku3_fmat_rd32(vb, r30 - 0x7F58u) & ~0xFu;
    const uint32_t c25 = boku3_fmat_rd32(vb, r30 - 0x7F54u) & ~0xFu;
    const uint32_t c26 = boku3_fmat_rd32(vb, r30 - 0x7F50u) & ~0xFu;
    const uint32_t c27 = boku3_fmat_rd32(vb, r30 - 0x7F4Cu) & ~0xFu;
    if (__builtin_expect(c22 < 0x10000u || (uint64_t)c22 + 16u > hi ||
                         c23 < 0x10000u || (uint64_t)c23 + 16u > hi ||
                         c24 < 0x10000u || (uint64_t)c24 + 16u > hi ||
                         c25 < 0x10000u || (uint64_t)c25 + 16u > hi ||
                         c26 < 0x10000u || (uint64_t)c26 + 16u > hi ||
                         c27 < 0x10000u || (uint64_t)c27 + 16u > hi, 0))
        return 0;

    uint8_t vr[32][16] __attribute__((aligned(16)));
    memcpy(vr[22], vb + c22, 16u);
    memcpy(vr[23], vb + c23, 16u);
    memcpy(vr[24], vb + c24, 16u);
    memcpy(vr[25], vb + c25, 16u);
    memcpy(vr[26], vb + c26, 16u);
    memcpy(vr[27], vb + c27, 16u);
    memset(vr[28], 0, 16u);

    const uint32_t vscr = ctx->vscr;
    for (int32_t idx = 0; idx < count; ++idx) {
        const uint8_t* mA = vb + ((mA_base + ((uint32_t)idx << 6)) & ~0xFu);
        const uint8_t* mB = vb + ((mB_base + ((uint32_t)idx << 6)) & ~0xFu);
        uint8_t* out = vb + out_base + (uint32_t)idx * 0x30u;

        memcpy(vr[13], mA + 0x00u, 16u);
        memcpy(vr[12], mA + 0x10u, 16u);
        memcpy(vr[0],  mA + 0x20u, 16u);
        memcpy(vr[1],  mA + 0x30u, 16u);

        vmx_vperm(vr[11], vr[13], vr[12], vr[24]);
        vmx_vperm(vr[9],  vr[0],  vr[1],  vr[24]);
        vmx_vperm(vr[13], vr[13], vr[12], vr[23]);
        vmx_vperm(vr[0],  vr[0],  vr[1],  vr[23]);

        memcpy(vr[31], mB + 0x00u, 16u);
        vmx_vperm(vr[8],  vr[9],  vr[11], vr[26]);
        vmx_vperm(vr[9],  vr[9],  vr[11], vr[25]);
        vmx_vperm(vr[12], vr[13], vr[0],  vr[26]);
        vmx_vperm(vr[13], vr[13], vr[0],  vr[25]);
        memcpy(vr[14], mB + 0x10u, 16u);

        vmx_vsldoi(vr[5],  vr[9],  vr[9],  8);
        vmx_vmaddfp(vr[11], vr[12], vr[28], vr[8],  vscr);
        memcpy(vr[16], mB + 0x20u, 16u);
        vmx_vmaddfp(vr[6],  vr[9],  vr[28], vr[12], vscr);
        vmx_vsldoi(vr[12], vr[12], vr[12], 8);
        vmx_vmaddfp(vr[4],  vr[13], vr[28], vr[9],  vscr);
        vmx_vmaddfp(vr[5],  vr[8],  vr[28], vr[5],  vscr);
        vmx_vmaddfp(vr[2],  vr[13], vr[28], vr[8],  vscr);
        memcpy(vr[15], mB + 0x30u, 16u);
        vmx_vmaddfp(vr[3],  vr[13], vr[28], vr[12], vscr);
        vmx_vperm(vr[11], vr[11], vr[11], vr[27]);
        vmx_vperm(vr[6],  vr[6],  vr[6],  vr[27]);
        vmx_vperm(vr[4],  vr[4],  vr[4],  vr[27]);
        vmx_vperm(vr[5],  vr[5],  vr[5],  vr[27]);
        vmx_vnmsubfp(vr[18], vr[9], vr[28], vr[11], vscr);
        vmx_vsldoi(vr[0],  vr[11], vr[11], 8);
        vmx_vmaddfp(vr[1],  vr[13], vr[28], vr[6],  vscr);
        vmx_vsldoi(vr[17], vr[6],  vr[6],  8);
        vmx_vnmsubfp(vr[11], vr[13], vr[28], vr[11], vscr);
        vmx_vperm(vr[2],  vr[2],  vr[2],  vr[27]);
        vmx_vmaddfp(vr[7],  vr[13], vr[28], vr[5],  vscr);
        vmx_vsldoi(vr[29], vr[5],  vr[5],  8);
        vmx_vsldoi(vr[19], vr[4],  vr[4],  8);
        vmx_vperm(vr[3],  vr[3],  vr[3],  vr[27]);
        vmx_vsldoi(vr[30], vr[2],  vr[2],  8);
        vmx_vsldoi(vr[10], vr[3],  vr[3],  8);
        vmx_vmaddfp(vr[18], vr[9],  vr[18], vr[0],  vscr);
        vmx_vnmsubfp(vr[1], vr[13], vr[1],  vr[17], vscr);
        vmx_vmaddfp(vr[0],  vr[13], vr[11], vr[0],  vscr);
        vmx_vnmsubfp(vr[7], vr[13], vr[7],  vr[29], vscr);
        vmx_vmaddfp(vr[6],  vr[8],  vr[18], vr[6],  vscr);
        vmx_vsldoi(vr[1],  vr[1],  vr[1],  8);
        vmx_vsldoi(vr[0],  vr[0],  vr[0],  8);
        vmx_vsldoi(vr[7],  vr[7],  vr[7],  8);
        vmx_vmaddfp(vr[1],  vr[12], vr[1],  vr[4],  vscr);
        vmx_vnmsubfp(vr[0], vr[12], vr[0],  vr[2],  vscr);
        vmx_vnmsubfp(vr[4], vr[8],  vr[7],  vr[4],  vscr);
        vmx_vnmsubfp(vr[17], vr[8], vr[6],  vr[17], vscr);
        vmx_vnmsubfp(vr[1], vr[12], vr[1],  vr[19], vscr);
        vmx_vmaddfp(vr[0],  vr[12], vr[0],  vr[30], vscr);
        vmx_vmaddfp(vr[19], vr[8],  vr[4],  vr[19], vscr);
        vmx_vmaddfp(vr[5],  vr[12], vr[17], vr[5],  vscr);
        vmx_vmaddfp(vr[0],  vr[8],  vr[0],  vr[3],  vscr);
        vmx_vnmsubfp(vr[3], vr[9],  vr[1],  vr[3],  vscr);
        vmx_vmaddfp(vr[2],  vr[9],  vr[19], vr[2],  vscr);
        vmx_vnmsubfp(vr[12], vr[12], vr[5], vr[29], vscr);
        vmx_vnmsubfp(vr[8], vr[8],  vr[0],  vr[10], vscr);
        vmx_vmaddfp(vr[10], vr[9],  vr[3],  vr[10], vscr);
        vmx_vnmsubfp(vr[9], vr[9],  vr[2],  vr[30], vscr);
        vmx_vmaddfp(vr[13], vr[13], vr[28], vr[12], vscr);

        boku3_fmat_splat(vr[11], vr[13], 3);
        boku3_fmat_splat(vr[0],  vr[13], 1);
        boku3_fmat_splat(vr[1],  vr[13], 0);
        boku3_fmat_splat(vr[13], vr[13], 2);
        vmx_vaddfp(vr[1],  vr[1],  vr[0],  vscr);
        vmx_vaddfp(vr[13], vr[13], vr[11], vscr);
        vmx_vaddfp(vr[1],  vr[1],  vr[13], vscr);
        vmx_vrefp(vr[0],   vr[1],  vscr);
        vmx_vnmsubfp(vr[1], vr[1],  vr[22], vr[0], vscr);
        vmx_vmaddfp(vr[1],  vr[1],  vr[0],  vr[0], vscr);

        vmx_vmaddfp(vr[10], vr[10], vr[28], vr[1], vscr);
        vmx_vmaddfp(vr[8],  vr[8],  vr[28], vr[1], vscr);
        vmx_vmaddfp(vr[9],  vr[9],  vr[28], vr[1], vscr);
        vmx_vmaddfp(vr[12], vr[12], vr[28], vr[1], vscr);

        boku3_fmat_splat(vr[3],  vr[10], 0);
        boku3_fmat_splat(vr[5],  vr[8],  0);
        boku3_fmat_splat(vr[0],  vr[9],  0);
        boku3_fmat_splat(vr[11], vr[9],  1);
        boku3_fmat_splat(vr[7],  vr[12], 0);
        vmx_vmaddfp(vr[3], vr[31], vr[28], vr[3], vscr);
        boku3_fmat_splat(vr[6],  vr[12], 1);
        vmx_vmaddfp(vr[5], vr[31], vr[28], vr[5], vscr);
        boku3_fmat_splat(vr[4],  vr[8],  1);
        boku3_fmat_splat(vr[13], vr[10], 1);
        vmx_vmaddfp(vr[7], vr[31], vr[28], vr[7], vscr);
        boku3_fmat_splat(vr[1],  vr[12], 3);
        vmx_vmaddfp(vr[6], vr[14], vr[28], vr[6], vscr);
        boku3_fmat_splat(vr[2],  vr[9],  3);
        vmx_vmaddfp(vr[4], vr[14], vr[28], vr[4], vscr);
        boku3_fmat_splat(vr[12], vr[12], 2);
        vmx_vmaddfp(vr[13], vr[14], vr[28], vr[13], vscr);
        boku3_fmat_splat(vr[9],  vr[9],  2);
        vmx_vmaddfp(vr[31], vr[31], vr[28], vr[0], vscr);
        boku3_fmat_splat(vr[0],  vr[10], 3);
        vmx_vmaddfp(vr[14], vr[14], vr[28], vr[11], vscr);
        boku3_fmat_splat(vr[10], vr[10], 2);
        boku3_fmat_splat(vr[11], vr[8],  3);
        boku3_fmat_splat(vr[8],  vr[8],  2);

        vmx_vmaddfp(vr[10], vr[16], vr[3],  vr[10], vscr);
        vmx_vmaddfp(vr[12], vr[16], vr[7],  vr[12], vscr);
        vmx_vmaddfp(vr[1],  vr[15], vr[6],  vr[1],  vscr);
        vmx_vmaddfp(vr[11], vr[15], vr[4],  vr[11], vscr);
        vmx_vmaddfp(vr[0],  vr[15], vr[13], vr[0],  vscr);
        vmx_vmaddfp(vr[8],  vr[16], vr[5],  vr[8],  vscr);
        vmx_vmaddfp(vr[15], vr[15], vr[14], vr[2],  vscr);
        vmx_vmaddfp(vr[16], vr[16], vr[31], vr[9],  vscr);

        vmx_vaddfp(vr[12], vr[12], vr[1],  vscr);
        vmx_vaddfp(vr[10], vr[10], vr[0],  vscr);
        vmx_vaddfp(vr[8],  vr[8],  vr[11], vscr);
        vmx_vaddfp(vr[16], vr[16], vr[15], vscr);

        /* Transpose rows (vr[12], vr[8], vr[16], vr[10]) -> first 3 columns out */
        boku3_fmat_mrghw(vr[0],  vr[12], vr[16]);
        boku3_fmat_mrghw(vr[13], vr[8],  vr[10]);
        boku3_fmat_mrglw(vr[1],  vr[12], vr[16]);
        boku3_fmat_mrglw(vr[10], vr[8],  vr[10]);
        boku3_fmat_mrghw(vr[1],  vr[1],  vr[10]);
        boku3_fmat_mrglw(vr[11], vr[0],  vr[13]);
        boku3_fmat_mrghw(vr[0],  vr[0],  vr[13]);

        memcpy(out + 0x00u, vr[0],  16u);
        memcpy(out + 0x10u, vr[11], 16u);
        memcpy(out + 0x20u, vr[1],  16u);
    }
    return 1;
}
