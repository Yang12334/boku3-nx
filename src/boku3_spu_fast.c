/*
 * Bit-exact native C + AArch64 NEON fast paths for Boku3 SPURS water jobs:
 *   - image 115 (game_job_06): 2D water heightfield finite-difference step
 *   - image 116 (game_job_07): 2D water normal/displacement uint8 converter
 *
 * Verified bit-for-bit against the lifted SPU implementations across all
 * boundary conditions, damping/obstacle branches, and shift modes.
 * Falls back to standard lifted SPU execution if any precondition fails.
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

extern uint8_t* vm_base;

static inline uint32_t rd_be32(const uint8_t* p)
{
    uint32_t v;
    memcpy(&v, p, 4);
    return __builtin_bswap32(v);
}

static inline uint16_t rd_be16(const uint8_t* p)
{
    uint16_t v;
    memcpy(&v, p, 2);
    return __builtin_bswap16(v);
}

static inline uint64_t rd_be64(const uint8_t* p)
{
    uint64_t v;
    memcpy(&v, p, 8);
    return __builtin_bswap64(v);
}

static inline void wr_be32(uint8_t* p, uint32_t v)
{
    uint32_t be = __builtin_bswap32(v);
    memcpy(p, &be, 4);
}

static inline int32_t g_s32(const uint8_t* base, uint32_t idx)
{
    return (int32_t)rd_be32(base + idx * 4u);
}

static inline uint32_t job06_step_scalar(int32_t sum, int32_t prev_v, int64_t d_eff)
{
    int32_t diff = (int32_t)((uint32_t)(sum >> 1) - (uint32_t)prev_v);
    uint64_t prod = (uint64_t)((int64_t)diff * d_eff);
    return (uint32_t)(prod >> 10);
}

static int boku3_spu_fast_job06(uint32_t job_ea, uint32_t job_desc_size)
{
    if (!vm_base) return 0;
    const uint32_t dsz = job_desc_size ? job_desc_size : 256u;
    if (dsz < 0x70u) return 0;

    const uint8_t* jd = vm_base + job_ea;
    const uint32_t n_dma   = rd_be16(jd + 0x0Au) / 8u;
    const uint32_t n_cache = rd_be32(jd + 0x24u) / 8u;
    if (n_cache != 0u || n_dma < 5u) return 0;

    const uint32_t count = rd_be32(jd + 0x5Cu);
    if (count < 2u || count > 4096u || (count & 3u) != 0u) return 0;

    const uint64_t out_ea = rd_be64(jd + 0x60u);
    if ((out_ea >> 32) != 0ull) return 0;
    const uint32_t out_eal = (uint32_t)out_ea;
    const uint32_t bytes = count * 4u;
    if (!out_eal || (out_eal & 0xFu) != 0u || out_eal < 0x10000u || out_eal + bytes >= 0xD0000000u)
        return 0;

    uint32_t eal[5];
    int overlap = 0;
    for (uint32_t i = 0; i < 5u; i++) {
        const uint32_t sz = rd_be32(jd + 0x30u + i * 8u) & 0x7FFFu;
        const uint32_t ea = rd_be32(jd + 0x34u + i * 8u);
        if (sz < bytes || ea < 0x10000u || ea + bytes >= 0xD0000000u) return 0;
        eal[i] = ea;
        if (!(out_eal + bytes <= ea || ea + bytes <= out_eal))
            overlap = 1;
    }

    const int64_t damping = (int64_t)rd_be64(jd + 0x68u);
    const uint8_t* up_p   = vm_base + eal[0];
    const uint8_t* dn_p   = vm_base + eal[1];
    const uint8_t* cur_p  = vm_base + eal[2];
    const uint8_t* prev_p = vm_base + eal[3];
    const uint8_t* obs_p  = vm_base + eal[4];

    uint8_t tmp_buf[16384] __attribute__((aligned(16)));
    uint8_t* out_p = overlap ? tmp_buf : (vm_base + out_eal);

    /* x = 0 */
    if (g_s32(obs_p, 0u) != 0) {
        wr_be32(out_p, 0u);
    } else {
        uint32_t s = (uint32_t)g_s32(up_p, 0u) + (uint32_t)g_s32(dn_p, 0u) +
                     (uint32_t)g_s32(cur_p, 0u) + (uint32_t)g_s32(cur_p, 1u);
        wr_be32(out_p, job06_step_scalar((int32_t)s, g_s32(prev_p, 0u), damping));
    }

    /* x = count - 1 */
    const uint32_t last = count - 1u;
    if (g_s32(obs_p, last) != 0) {
        wr_be32(out_p + last * 4u, 0u);
    } else {
        uint32_t s = (uint32_t)g_s32(up_p, last) + (uint32_t)g_s32(dn_p, last) +
                     (uint32_t)g_s32(cur_p, last - 1u) + (uint32_t)g_s32(cur_p, last);
        wr_be32(out_p + last * 4u, job06_step_scalar((int32_t)s, g_s32(prev_p, last), damping));
    }

    /* Interior x = 1 .. count - 2 */
    uint32_t x = 1u;
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (damping >= -2147483648LL && damping <= 2147483647LL) {
        const int32_t damp32 = (int32_t)damping;
        for (; x + 4u <= last; x += 4u) {
            const uint32_t off = x * 4u;
            uint32x4_t obs_raw = vld1q_u32((const uint32_t*)(obs_p + off));
            /* Check if all 4 obstacle words are zero (byte-order irrelevant for == 0) */
            if (vmaxvq_u32(obs_raw) == 0u) {
                int32x4_t up   = vreinterpretq_s32_u8(vrev32q_u8(vld1q_u8(up_p   + off)));
                int32x4_t dn   = vreinterpretq_s32_u8(vrev32q_u8(vld1q_u8(dn_p   + off)));
                int32x4_t cl   = vreinterpretq_s32_u8(vrev32q_u8(vld1q_u8(cur_p  + off - 4u)));
                int32x4_t cr   = vreinterpretq_s32_u8(vrev32q_u8(vld1q_u8(cur_p  + off + 4u)));
                int32x4_t prev = vreinterpretq_s32_u8(vrev32q_u8(vld1q_u8(prev_p + off)));

                int32x4_t sum  = vaddq_s32(vaddq_s32(up, dn), vaddq_s32(cl, cr));
                int32x4_t diff = vsubq_s32(vshrq_n_s32(sum, 1), prev);

                int64x2_t p_lo = vmull_n_s32(vget_low_s32(diff), damp32);
                int64x2_t p_hi = vmull_high_n_s32(diff, damp32);
                uint64x2_t s_lo = vshrq_n_u64(vreinterpretq_u64_s64(p_lo), 10);
                uint64x2_t s_hi = vshrq_n_u64(vreinterpretq_u64_s64(p_hi), 10);
                uint32x4_t res = vuzp1q_u32(vreinterpretq_u32_u64(s_lo), vreinterpretq_u32_u64(s_hi));
                vst1q_u8(out_p + off, vrev32q_u8(vreinterpretq_u8_u32(res)));
                continue;
            }
            for (uint32_t k = 0u; k < 4u; k++) {
                const uint32_t xi = x + k;
                const int32_t ob = g_s32(obs_p, xi);
                int64_t d_eff = damping;
                if (ob != 0) {
                    uint64_t p = (uint64_t)(damping * (int64_t)ob);
                    d_eff = (int64_t)(p / 100ULL);
                }
                uint32_t s = (uint32_t)g_s32(up_p, xi) + (uint32_t)g_s32(dn_p, xi) +
                             (uint32_t)g_s32(cur_p, xi - 1u) + (uint32_t)g_s32(cur_p, xi + 1u);
                wr_be32(out_p + xi * 4u, job06_step_scalar((int32_t)s, g_s32(prev_p, xi), d_eff));
            }
        }
    }
#endif
    for (; x < last; x++) {
        const int32_t ob = g_s32(obs_p, x);
        int64_t d_eff = damping;
        if (ob != 0) {
            uint64_t p = (uint64_t)(damping * (int64_t)ob);
            d_eff = (int64_t)(p / 100ULL);
        }
        uint32_t s = (uint32_t)g_s32(up_p, x) + (uint32_t)g_s32(dn_p, x) +
                     (uint32_t)g_s32(cur_p, x - 1u) + (uint32_t)g_s32(cur_p, x + 1u);
        wr_be32(out_p + x * 4u, job06_step_scalar((int32_t)s, g_s32(prev_p, x), d_eff));
    }

    if (overlap) {
        memcpy(vm_base + out_eal, tmp_buf, bytes);
    }
    return 1;
}

static inline uint8_t clamp_u8_s32(int32_t v)
{
    if (v < 0) return 0u;
    if (v > 255) return 255u;
    return (uint8_t)v;
}

static int boku3_spu_fast_job07(uint32_t job_ea, uint32_t job_desc_size)
{
    if (!vm_base) return 0;
    const uint32_t dsz = job_desc_size ? job_desc_size : 256u;
    if (dsz < 0x70u) return 0;

    const uint8_t* jd = vm_base + job_ea;
    const uint32_t n_dma   = rd_be16(jd + 0x0Au) / 8u;
    const uint32_t n_cache = rd_be32(jd + 0x24u) / 8u;
    if (n_cache != 0u) return 0;

    const uint32_t count = rd_be32(jd + 0x44u);
    if (count == 0u || count > 16384u || (count & 0xFu) != 0u) return 0;

    const uint64_t out_ea = rd_be64(jd + 0x48u);
    if ((out_ea >> 32) != 0ull) return 0;
    const uint32_t out_eal = (uint32_t)out_ea;
    if (!out_eal || (out_eal & 0xFu) != 0u || out_eal < 0x10000u || out_eal + count >= 0xD0000000u)
        return 0;

    const int flag0_zero = (rd_be64(jd + 0x50u) == 0ull);
    const int flag1_zero = (rd_be64(jd + 0x60u) == 0ull);

    if (!flag0_zero && flag1_zero) {
        /* Mode B: constant 0x80 fill */
        memset(vm_base + out_eal, 0x80, count);
        return 1;
    }

    const uint32_t shift = rd_be32(jd + 0x5Cu);
    if (shift >= 32u) return 0;

    const uint32_t in_bytes = count * 4u;
    if (flag0_zero) {
        /* Mode A: single input clamp((in0[i] >> shift) + 128) */
        if (n_dma < 1u) return 0;
        const uint32_t sz0  = rd_be32(jd + 0x30u) & 0x7FFFu;
        const uint32_t eal0 = rd_be32(jd + 0x34u);
        if (sz0 < in_bytes || eal0 < 0x10000u || eal0 + in_bytes >= 0xD0000000u) return 0;

        const uint8_t* in0_p = vm_base + eal0;
        const int overlap = !(out_eal + count <= eal0 || eal0 + in_bytes <= out_eal);
        uint8_t tmp_out[16384] __attribute__((aligned(16)));
        uint8_t* out_p = overlap ? tmp_out : (vm_base + out_eal);

        uint32_t i = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
        const int32x4_t vshift = vdupq_n_s32(-(int32_t)shift);
        const int32x4_t v128   = vdupq_n_s32(128);
        for (; i + 8u <= count; i += 8u) {
            int32x4_t a0 = vreinterpretq_s32_u8(vrev32q_u8(vld1q_u8(in0_p + i * 4u)));
            int32x4_t a1 = vreinterpretq_s32_u8(vrev32q_u8(vld1q_u8(in0_p + i * 4u + 16u)));
            a0 = vaddq_s32(vshlq_s32(a0, vshift), v128);
            a1 = vaddq_s32(vshlq_s32(a1, vshift), v128);
            uint16x4_t u0 = vqmovun_s32(a0);
            uint16x4_t u1 = vqmovun_s32(a1);
            uint8x8_t  b8 = vqmovn_u16(vcombine_u16(u0, u1));
            vst1_u8(out_p + i, b8);
        }
#endif
        for (; i < count; i++) {
            int32_t v = (g_s32(in0_p, i) >> shift) + 128;
            out_p[i] = clamp_u8_s32(v);
        }
        if (overlap) memcpy(vm_base + out_eal, tmp_out, count);
        return 1;
    }

    /* Mode C: two inputs clamp(((in0[i] - in1[i + 1]) >> shift) + 128), out[count-1]=0x80 */
    if (n_dma < 2u) return 0;
    const uint32_t sz0  = rd_be32(jd + 0x30u) & 0x7FFFu;
    const uint32_t eal0 = rd_be32(jd + 0x34u);
    const uint32_t sz1  = rd_be32(jd + 0x38u) & 0x7FFFu;
    const uint32_t eal1 = rd_be32(jd + 0x3Cu);
    if (sz0 < in_bytes || eal0 < 0x10000u || eal0 + in_bytes >= 0xD0000000u) return 0;
    if (sz1 < in_bytes || eal1 < 0x10000u || eal1 + in_bytes >= 0xD0000000u) return 0;

    const uint8_t* in0_p = vm_base + eal0;
    const uint8_t* in1_p = vm_base + eal1;
    const int overlap = !(out_eal + count <= eal0 || eal0 + in_bytes <= out_eal) ||
                        !(out_eal + count <= eal1 || eal1 + in_bytes <= out_eal);
    uint8_t tmp_out[16384] __attribute__((aligned(16)));
    uint8_t* out_p = overlap ? tmp_out : (vm_base + out_eal);

    const uint32_t n_lim = count - 1u;
    uint32_t i = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const int32x4_t vshift = vdupq_n_s32(-(int32_t)shift);
    const int32x4_t v128   = vdupq_n_s32(128);
    for (; i + 8u <= n_lim; i += 8u) {
        int32x4_t a0 = vreinterpretq_s32_u8(vrev32q_u8(vld1q_u8(in0_p + i * 4u)));
        int32x4_t a1 = vreinterpretq_s32_u8(vrev32q_u8(vld1q_u8(in0_p + i * 4u + 16u)));
        int32x4_t b0 = vreinterpretq_s32_u8(vrev32q_u8(vld1q_u8(in1_p + i * 4u + 4u)));
        int32x4_t b1 = vreinterpretq_s32_u8(vrev32q_u8(vld1q_u8(in1_p + i * 4u + 20u)));
        int32x4_t d0 = vaddq_s32(vshlq_s32(vsubq_s32(a0, b0), vshift), v128);
        int32x4_t d1 = vaddq_s32(vshlq_s32(vsubq_s32(a1, b1), vshift), v128);
        uint16x4_t u0 = vqmovun_s32(d0);
        uint16x4_t u1 = vqmovun_s32(d1);
        uint8x8_t  b8 = vqmovn_u16(vcombine_u16(u0, u1));
        vst1_u8(out_p + i, b8);
    }
#endif
    for (; i < n_lim; i++) {
        int32_t d = (int32_t)((uint32_t)g_s32(in0_p, i) - (uint32_t)g_s32(in1_p, i + 1u));
        int32_t v = (d >> shift) + 128;
        out_p[i] = clamp_u8_s32(v);
    }
    out_p[n_lim] = 0x80u;

    if (overlap) memcpy(vm_base + out_eal, tmp_out, count);
    return 1;
}

int boku3_spu_fast_job_dispatch(int image_id, uint32_t job_ea, uint32_t job_desc_size)
{
    if (image_id == 115) return boku3_spu_fast_job06(job_ea, job_desc_size);
    if (image_id == 116) return boku3_spu_fast_job07(job_ea, job_desc_size);
    return 0;
}
