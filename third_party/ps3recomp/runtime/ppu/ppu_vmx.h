/* ppu_vmx.h -- exact VMX (AltiVec) semantics for lifted PPU code.
 *
 * Vector registers are held big-endian (byte 0 = the most significant byte,
 * element 0 = the leftmost element), exactly as lvx loads them. Every helper
 * computes into a temporary first, so the destination may alias any source.
 *
 * Semantics follow PowerISA 2.02 VMX as RPCS3's PPU interpreter implements it
 * with its accuracy options on (the oracle of tests/conformance/ppu):
 *   - saturating ops OR the SAT bit (VSCR 0x00000001) into *vscr;
 *   - VSCR[NJ] (0x00010000) flushes denormal float inputs and results to zero;
 *   - a NaN operand propagates (A, then B, then C) with its quiet bit set; a NaN
 *     produced from non-NaN operands is the default QNaN 0x7FC00000.
 * Each helper is the whole instruction, so the lifter emits one call per op.
 */
#ifndef PPU_VMX_H
#define PPU_VMX_H

#include <stdint.h>
#include <string.h>
#include <math.h>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define VMX_SAT 0x00000001u
#define VMX_NJ  0x00010000u
#define VMX_INL static inline

/* ---- element access (big-endian) ---- */
VMX_INL uint16_t vmx_h(const uint8_t* v, int i) { return (uint16_t)(v[2 * i] << 8 | v[2 * i + 1]); }
VMX_INL uint32_t vmx_w(const uint8_t* v, int i) {
    return (uint32_t)v[4 * i] << 24 | (uint32_t)v[4 * i + 1] << 16 | (uint32_t)v[4 * i + 2] << 8 | v[4 * i + 3];
}
VMX_INL void vmx_sh(uint8_t* v, int i, uint16_t x) { v[2 * i] = (uint8_t)(x >> 8); v[2 * i + 1] = (uint8_t)x; }
VMX_INL void vmx_sw(uint8_t* v, int i, uint32_t x) {
    v[4 * i] = (uint8_t)(x >> 24); v[4 * i + 1] = (uint8_t)(x >> 16); v[4 * i + 2] = (uint8_t)(x >> 8); v[4 * i + 3] = (uint8_t)x;
}
VMX_INL float    vmx_f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
VMX_INL uint32_t vmx_u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

#define VMX_D  void* d_
#define VMX_A  const void* a_
#define VMX_B  const void* b_
#define VMX_C  const void* c_
#define VMX_ARGS_PREP const uint8_t* a = (const uint8_t*)a_; (void)a; \
    const uint8_t* b = (const uint8_t*)b_; (void)b; uint8_t r[16]
#define VMX_OUT memcpy(d_, r, 16)

/* ---- saturation ---- */
VMX_INL int32_t vmx_sat_s(int64_t x, int64_t lo, int64_t hi, uint32_t* vscr) {
    if (x < lo) { *vscr |= VMX_SAT; return (int32_t)lo; }
    if (x > hi) { *vscr |= VMX_SAT; return (int32_t)hi; }
    return (int32_t)x;
}
VMX_INL uint32_t vmx_sat_u(int64_t x, int64_t hi, uint32_t* vscr) {
    if (x < 0) { *vscr |= VMX_SAT; return 0; }
    if (x > hi) { *vscr |= VMX_SAT; return (uint32_t)hi; }
    return (uint32_t)x;
}

/* ---- float helpers ---- */
VMX_INL uint32_t vmx_flush(uint32_t x, uint32_t vscr) {
    return ((vscr & VMX_NJ) && (x & 0x7F800000u) == 0) ? (x & 0x80000000u) : x;
}
VMX_INL int vmx_isnan(uint32_t x) { return (x & 0x7FFFFFFFu) > 0x7F800000u; }
VMX_INL uint32_t vmx_fix(uint32_t r) { return vmx_isnan(r) ? 0x7FC00000u : r; }
/* NaN precedence: A, B (quieted), else the fixed result */
VMX_INL uint32_t vmx_vnan2(uint32_t r, uint32_t a, uint32_t b) {
    if (vmx_isnan(a)) return a | 0x7FC00000u;
    if (vmx_isnan(b)) return b | 0x7FC00000u;
    return vmx_fix(r);
}
VMX_INL uint32_t vmx_vnan1(uint32_t r, uint32_t b) {
    if (vmx_isnan(b)) return b | 0x7FC00000u;
    return vmx_fix(r);
}

/* ======================================================================
 * integer element-wise
 * ==================================================================== */

#define VMX_BIN(name, cnt, get, set, expr) \
VMX_INL void name(VMX_D, VMX_A, VMX_B) { VMX_ARGS_PREP; \
    for (int i = 0; i < cnt; i++) { uint64_t x = get(a, i), y = get(b, i); (void)x; (void)y; set(r, i, expr); } VMX_OUT; }
VMX_INL uint8_t vmx_b(const uint8_t* v, int i) { return v[i]; }
VMX_INL void vmx_sb(uint8_t* v, int i, uint8_t x) { v[i] = x; }

/* rotates / shifts: count from the low bits of the matching element of B */
VMX_BIN(vmx_vrlb, 16, vmx_b, vmx_sb, (uint8_t)((x << (y & 7)) | (x >> ((8 - (y & 7)) & 7))))
VMX_BIN(vmx_vrlh, 8, vmx_h, vmx_sh, (uint16_t)((x << (y & 15)) | (x >> ((16 - (y & 15)) & 15))))
VMX_BIN(vmx_vrlw, 4, vmx_w, vmx_sw, (uint32_t)((x << (y & 31)) | (x >> ((32 - (y & 31)) & 31))))
VMX_BIN(vmx_vslb, 16, vmx_b, vmx_sb, (uint8_t)(x << (y & 7)))
VMX_BIN(vmx_vslh, 8, vmx_h, vmx_sh, (uint16_t)(x << (y & 15)))
VMX_BIN(vmx_vslw, 4, vmx_w, vmx_sw, (uint32_t)(x << (y & 31)))
VMX_BIN(vmx_vsrb, 16, vmx_b, vmx_sb, (uint8_t)(x >> (y & 7)))
VMX_BIN(vmx_vsrh, 8, vmx_h, vmx_sh, (uint16_t)(x >> (y & 15)))
VMX_BIN(vmx_vsrw, 4, vmx_w, vmx_sw, (uint32_t)(x >> (y & 31)))
VMX_BIN(vmx_vsrab, 16, vmx_b, vmx_sb, (uint8_t)((int8_t)x >> (y & 7)))
VMX_BIN(vmx_vsrah, 8, vmx_h, vmx_sh, (uint16_t)((int16_t)x >> (y & 15)))
VMX_BIN(vmx_vsraw, 4, vmx_w, vmx_sw, (uint32_t)((int32_t)x >> (y & 31)))

/* averages: (a + b + 1) >> 1 without overflow */
VMX_BIN(vmx_vavgub, 16, vmx_b, vmx_sb, (uint8_t)((x + y + 1) >> 1))
VMX_BIN(vmx_vavguh, 8, vmx_h, vmx_sh, (uint16_t)((x + y + 1) >> 1))
VMX_BIN(vmx_vavguw, 4, vmx_w, vmx_sw, (uint32_t)((x + y + 1) >> 1))
VMX_BIN(vmx_vavgsb, 16, vmx_b, vmx_sb, (uint8_t)(((int64_t)(int8_t)x + (int8_t)y + 1) >> 1))
VMX_BIN(vmx_vavgsh, 8, vmx_h, vmx_sh, (uint16_t)(((int64_t)(int16_t)x + (int16_t)y + 1) >> 1))
VMX_BIN(vmx_vavgsw, 4, vmx_w, vmx_sw, (uint32_t)(((int64_t)(int32_t)x + (int32_t)y + 1) >> 1))

/* carry / borrow out */
VMX_BIN(vmx_vaddcuw, 4, vmx_w, vmx_sw, (uint32_t)((x + y) >> 32))
VMX_BIN(vmx_vsubcuw, 4, vmx_w, vmx_sw, (uint32_t)(x >= y))

/* saturating add / sub */
#define VMX_SATOP(name, cnt, get, set, expr) \
VMX_INL void name(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { VMX_ARGS_PREP; \
    for (int i = 0; i < cnt; i++) { uint64_t x = get(a, i), y = get(b, i); set(r, i, expr); } VMX_OUT; }
VMX_SATOP(vmx_vaddubs, 16, vmx_b, vmx_sb, (uint8_t)vmx_sat_u((int64_t)x + (int64_t)y, 0xFF, vscr))
VMX_SATOP(vmx_vadduhs, 8, vmx_h, vmx_sh, (uint16_t)vmx_sat_u((int64_t)x + (int64_t)y, 0xFFFF, vscr))
VMX_SATOP(vmx_vadduws, 4, vmx_w, vmx_sw, (uint32_t)vmx_sat_u((int64_t)x + (int64_t)y, 0xFFFFFFFFll, vscr))
VMX_SATOP(vmx_vaddsbs, 16, vmx_b, vmx_sb, (uint8_t)vmx_sat_s((int64_t)(int8_t)x + (int8_t)y, -128, 127, vscr))
VMX_SATOP(vmx_vaddshs, 8, vmx_h, vmx_sh, (uint16_t)vmx_sat_s((int64_t)(int16_t)x + (int16_t)y, -32768, 32767, vscr))
VMX_SATOP(vmx_vaddsws, 4, vmx_w, vmx_sw, (uint32_t)vmx_sat_s((int64_t)(int32_t)x + (int32_t)y, INT32_MIN, INT32_MAX, vscr))
VMX_SATOP(vmx_vsububs, 16, vmx_b, vmx_sb, (uint8_t)vmx_sat_u((int64_t)x - (int64_t)y, 0xFF, vscr))
VMX_SATOP(vmx_vsubuhs, 8, vmx_h, vmx_sh, (uint16_t)vmx_sat_u((int64_t)x - (int64_t)y, 0xFFFF, vscr))
VMX_SATOP(vmx_vsubuws, 4, vmx_w, vmx_sw, (uint32_t)vmx_sat_u((int64_t)x - (int64_t)y, 0xFFFFFFFFll, vscr))
VMX_SATOP(vmx_vsubsbs, 16, vmx_b, vmx_sb, (uint8_t)vmx_sat_s((int64_t)(int8_t)x - (int8_t)y, -128, 127, vscr))
VMX_SATOP(vmx_vsubshs, 8, vmx_h, vmx_sh, (uint16_t)vmx_sat_s((int64_t)(int16_t)x - (int16_t)y, -32768, 32767, vscr))
VMX_SATOP(vmx_vsubsws, 4, vmx_w, vmx_sw, (uint32_t)vmx_sat_s((int64_t)(int32_t)x - (int32_t)y, INT32_MIN, INT32_MAX, vscr))

/* even / odd multiplies: element i of the result is the product of source
 * element 2i (even) or 2i+1 (odd), big-endian numbering */
#define VMX_MUL(name, n, get, set, cast, par) \
VMX_INL void name(VMX_D, VMX_A, VMX_B) { VMX_ARGS_PREP; \
    for (int i = 0; i < n; i++) { int64_t x = (cast)get(a, 2 * i + par), y = (cast)get(b, 2 * i + par); set(r, i, x * y); } VMX_OUT; }
VMX_MUL(vmx_vmuleub, 8, vmx_b, vmx_sh, uint8_t, 0)
VMX_MUL(vmx_vmuloub, 8, vmx_b, vmx_sh, uint8_t, 1)
VMX_MUL(vmx_vmulesb, 8, vmx_b, vmx_sh, int8_t, 0)
VMX_MUL(vmx_vmulosb, 8, vmx_b, vmx_sh, int8_t, 1)
VMX_MUL(vmx_vmuleuh, 4, vmx_h, vmx_sw, uint16_t, 0)
VMX_MUL(vmx_vmulouh, 4, vmx_h, vmx_sw, uint16_t, 1)
VMX_MUL(vmx_vmulesh, 4, vmx_h, vmx_sw, int16_t, 0)
VMX_MUL(vmx_vmulosh, 4, vmx_h, vmx_sw, int16_t, 1)

/* ---- multiply-add / multiply-sum (VA-form) ---- */
VMX_INL void vmx_vmhaddshs(VMX_D, VMX_A, VMX_B, VMX_C, uint32_t* vscr) { VMX_ARGS_PREP; const uint8_t* c = (const uint8_t*)c_;
    for (int i = 0; i < 8; i++) {
        int64_t p = ((int64_t)(int16_t)vmx_h(a, i) * (int16_t)vmx_h(b, i)) >> 15;
        vmx_sh(r, i, (uint16_t)vmx_sat_s(p + (int16_t)vmx_h(c, i), -32768, 32767, vscr));
    } VMX_OUT; }
VMX_INL void vmx_vmhraddshs(VMX_D, VMX_A, VMX_B, VMX_C, uint32_t* vscr) { VMX_ARGS_PREP; const uint8_t* c = (const uint8_t*)c_;
    for (int i = 0; i < 8; i++) {
        int64_t p = ((int64_t)(int16_t)vmx_h(a, i) * (int16_t)vmx_h(b, i) + 0x4000) >> 15;
        vmx_sh(r, i, (uint16_t)vmx_sat_s(p + (int16_t)vmx_h(c, i), -32768, 32767, vscr));
    } VMX_OUT; }
VMX_INL void vmx_vmladduhm(VMX_D, VMX_A, VMX_B, VMX_C) { VMX_ARGS_PREP; const uint8_t* c = (const uint8_t*)c_;
    for (int i = 0; i < 8; i++) vmx_sh(r, i, (uint16_t)(vmx_h(a, i) * vmx_h(b, i) + vmx_h(c, i))); VMX_OUT; }
VMX_INL void vmx_vmsumubm(VMX_D, VMX_A, VMX_B, VMX_C) { VMX_ARGS_PREP; const uint8_t* c = (const uint8_t*)c_;
    for (int i = 0; i < 4; i++) { uint32_t s = vmx_w(c, i);
        for (int j = 0; j < 4; j++) s += (uint32_t)a[4 * i + j] * b[4 * i + j];
        vmx_sw(r, i, s); } VMX_OUT; }
VMX_INL void vmx_vmsummbm(VMX_D, VMX_A, VMX_B, VMX_C) { VMX_ARGS_PREP; const uint8_t* c = (const uint8_t*)c_;
    for (int i = 0; i < 4; i++) { uint32_t s = vmx_w(c, i);
        for (int j = 0; j < 4; j++) s += (uint32_t)((int32_t)(int8_t)a[4 * i + j] * (int32_t)b[4 * i + j]);
        vmx_sw(r, i, s); } VMX_OUT; }
VMX_INL void vmx_vmsumuhm(VMX_D, VMX_A, VMX_B, VMX_C) { VMX_ARGS_PREP; const uint8_t* c = (const uint8_t*)c_;
    for (int i = 0; i < 4; i++) vmx_sw(r, i, vmx_w(c, i) + (uint32_t)vmx_h(a, 2 * i) * vmx_h(b, 2 * i)
                                                        + (uint32_t)vmx_h(a, 2 * i + 1) * vmx_h(b, 2 * i + 1));
    VMX_OUT; }
VMX_INL void vmx_vmsumuhs(VMX_D, VMX_A, VMX_B, VMX_C, uint32_t* vscr) { VMX_ARGS_PREP; const uint8_t* c = (const uint8_t*)c_;
    for (int i = 0; i < 4; i++) {
        int64_t s = (int64_t)vmx_w(c, i) + (int64_t)vmx_h(a, 2 * i) * vmx_h(b, 2 * i)
                  + (int64_t)vmx_h(a, 2 * i + 1) * vmx_h(b, 2 * i + 1);
        vmx_sw(r, i, vmx_sat_u(s, 0xFFFFFFFFll, vscr)); } VMX_OUT; }
VMX_INL void vmx_vmsumshm(VMX_D, VMX_A, VMX_B, VMX_C) { VMX_ARGS_PREP; const uint8_t* c = (const uint8_t*)c_;
    for (int i = 0; i < 4; i++) vmx_sw(r, i, (uint32_t)((int32_t)vmx_w(c, i)
        + (int32_t)(int16_t)vmx_h(a, 2 * i) * (int16_t)vmx_h(b, 2 * i)
        + (int32_t)(int16_t)vmx_h(a, 2 * i + 1) * (int16_t)vmx_h(b, 2 * i + 1)));
    VMX_OUT; }
VMX_INL void vmx_vmsumshs(VMX_D, VMX_A, VMX_B, VMX_C, uint32_t* vscr) { VMX_ARGS_PREP; const uint8_t* c = (const uint8_t*)c_;
    for (int i = 0; i < 4; i++) {
        int64_t s = (int64_t)(int32_t)vmx_w(c, i) + (int64_t)(int16_t)vmx_h(a, 2 * i) * (int16_t)vmx_h(b, 2 * i)
                  + (int64_t)(int16_t)vmx_h(a, 2 * i + 1) * (int16_t)vmx_h(b, 2 * i + 1);
        vmx_sw(r, i, (uint32_t)vmx_sat_s(s, INT32_MIN, INT32_MAX, vscr)); } VMX_OUT; }

/* ---- sums across ---- */
VMX_INL void vmx_vsum4ubs(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { VMX_ARGS_PREP;
    for (int i = 0; i < 4; i++) { int64_t s = vmx_w(b, i);
        for (int j = 0; j < 4; j++) s += a[4 * i + j];
        vmx_sw(r, i, vmx_sat_u(s, 0xFFFFFFFFll, vscr)); } VMX_OUT; }
VMX_INL void vmx_vsum4sbs(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { VMX_ARGS_PREP;
    for (int i = 0; i < 4; i++) { int64_t s = (int32_t)vmx_w(b, i);
        for (int j = 0; j < 4; j++) s += (int8_t)a[4 * i + j];
        vmx_sw(r, i, (uint32_t)vmx_sat_s(s, INT32_MIN, INT32_MAX, vscr)); } VMX_OUT; }
VMX_INL void vmx_vsum4shs(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { VMX_ARGS_PREP;
    for (int i = 0; i < 4; i++) {
        int64_t s = (int64_t)(int32_t)vmx_w(b, i) + (int16_t)vmx_h(a, 2 * i) + (int16_t)vmx_h(a, 2 * i + 1);
        vmx_sw(r, i, (uint32_t)vmx_sat_s(s, INT32_MIN, INT32_MAX, vscr)); } VMX_OUT; }
VMX_INL void vmx_vsum2sws(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { VMX_ARGS_PREP;
    memset(r, 0, 16);
    for (int i = 0; i < 2; i++) {
        int64_t s = (int64_t)(int32_t)vmx_w(a, 2 * i) + (int32_t)vmx_w(a, 2 * i + 1) + (int32_t)vmx_w(b, 2 * i + 1);
        vmx_sw(r, 2 * i + 1, (uint32_t)vmx_sat_s(s, INT32_MIN, INT32_MAX, vscr)); } VMX_OUT; }
VMX_INL void vmx_vsumsws(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { VMX_ARGS_PREP;
    memset(r, 0, 16);
    int64_t s = (int32_t)vmx_w(b, 3);
    for (int i = 0; i < 4; i++) s += (int32_t)vmx_w(a, i);
    vmx_sw(r, 3, (uint32_t)vmx_sat_s(s, INT32_MIN, INT32_MAX, vscr)); VMX_OUT; }

/* ---- packs: A's elements fill the high half, B's the low half ---- */
#define VMX_PACK(name, n, get, set, conv) \
VMX_INL void name(VMX_D, VMX_A, VMX_B, uint32_t* vscr) { VMX_ARGS_PREP; (void)vscr; \
    for (int i = 0; i < n; i++) { int64_t x = get(a, i); set(r, i, conv); } \
    for (int i = 0; i < n; i++) { int64_t x = get(b, i); set(r, n + i, conv); } VMX_OUT; }
VMX_PACK(vmx_vpkuhum, 8, vmx_h, vmx_sb, (uint8_t)x)
VMX_PACK(vmx_vpkuwum, 4, vmx_w, vmx_sh, (uint16_t)x)
VMX_PACK(vmx_vpkuhus, 8, vmx_h, vmx_sb, (uint8_t)vmx_sat_u(x, 0xFF, vscr))
VMX_PACK(vmx_vpkuwus, 4, vmx_w, vmx_sh, (uint16_t)vmx_sat_u(x, 0xFFFF, vscr))
VMX_PACK(vmx_vpkshus, 8, vmx_h, vmx_sb, (uint8_t)vmx_sat_u((int16_t)x, 0xFF, vscr))
VMX_PACK(vmx_vpkswus, 4, vmx_w, vmx_sh, (uint16_t)vmx_sat_u((int32_t)x, 0xFFFF, vscr))
VMX_PACK(vmx_vpkshss, 8, vmx_h, vmx_sb, (uint8_t)vmx_sat_s((int16_t)x, -128, 127, vscr))
VMX_PACK(vmx_vpkswss, 4, vmx_w, vmx_sh, (uint16_t)vmx_sat_s((int32_t)x, -32768, 32767, vscr))
VMX_PACK(vmx_vpkpx, 4, vmx_w, vmx_sh, (uint16_t)(((x >> 24) & 1) << 15 | ((x >> 19) & 0x1F) << 10 |
                                                 ((x >> 11) & 0x1F) << 5 | ((x >> 3) & 0x1F)))

/* ---- unpacks (sign-extend; pixel 1:5:5:5 -> 8:8:8:8) ---- */
VMX_INL void vmx_vupkpx(VMX_D, VMX_B, int lo) { const uint8_t* b = (const uint8_t*)b_; uint8_t r[16];
    for (int i = 0; i < 4; i++) { uint16_t h = vmx_h(b, i + 4 * lo);
        r[4 * i] = (h & 0x8000) ? 0xFF : 0; r[4 * i + 1] = (h >> 10) & 0x1F;
        r[4 * i + 2] = (h >> 5) & 0x1F; r[4 * i + 3] = h & 0x1F; } VMX_OUT; }
VMX_INL void vmx_vupksb(VMX_D, VMX_B, int lo) { const uint8_t* b = (const uint8_t*)b_; uint8_t r[16];
    for (int i = 0; i < 8; i++) vmx_sh(r, i, (uint16_t)(int16_t)(int8_t)b[i + 8 * lo]); VMX_OUT; }
VMX_INL void vmx_vupksh(VMX_D, VMX_B, int lo) { const uint8_t* b = (const uint8_t*)b_; uint8_t r[16];
    for (int i = 0; i < 4; i++) vmx_sw(r, i, (uint32_t)(int32_t)(int16_t)vmx_h(b, i + 4 * lo)); VMX_OUT; }

/* ---- whole-vector shifts ---- */
/* vsl / vsr: RPCS3 shifts each byte by that byte's own count (B byte & 7),
 * funnelling bits in from the neighbour; with all counts equal (the ISA's
 * defined case) this is the 128-bit shift. */
VMX_INL void vmx_vsl(VMX_D, VMX_A, VMX_B) { VMX_ARGS_PREP;
    for (int i = 0; i < 16; i++) { int s = b[i] & 7; uint8_t nx = i < 15 ? a[i + 1] : 0;
        r[i] = (uint8_t)((a[i] << s) | (s ? nx >> (8 - s) : 0)); } VMX_OUT; }
VMX_INL void vmx_vsr(VMX_D, VMX_A, VMX_B) { VMX_ARGS_PREP;
    for (int i = 0; i < 16; i++) { int s = b[i] & 7; uint8_t pv = i > 0 ? a[i - 1] : 0;
        r[i] = (uint8_t)((a[i] >> s) | (s ? pv << (8 - s) : 0)); } VMX_OUT; }
/* vslo / vsro: by octets, count from bits 1:4 of B's last byte */
VMX_INL void vmx_vslo(VMX_D, VMX_A, VMX_B) { VMX_ARGS_PREP; int n = (b[15] >> 3) & 15;
    for (int i = 0; i < 16; i++) r[i] = i + n < 16 ? a[i + n] : 0; VMX_OUT; }
VMX_INL void vmx_vsro(VMX_D, VMX_A, VMX_B) { VMX_ARGS_PREP; int n = (b[15] >> 3) & 15;
    for (int i = 0; i < 16; i++) r[i] = i - n >= 0 ? a[i - n] : 0; VMX_OUT; }

/* ======================================================================
 * floating point
 * ==================================================================== */

#if defined(__aarch64__) && defined(__ARM_NEON)
#  define VMX_HOT_INL static inline __attribute__((always_inline))
#else
#  define VMX_HOT_INL static inline
#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
VMX_HOT_INL uint32x4_t vmx_neon_ld(const void* p) {
    return vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8((const uint8_t*)p)));
}
VMX_HOT_INL void vmx_neon_st(void* d, uint32x4_t v) {
    vst1q_u8((uint8_t*)d, vrev32q_u8(vreinterpretq_u8_u32(v)));
}
VMX_HOT_INL uint32x4_t vmx_neon_flush(uint32x4_t x, uint32_t vscr) {
    if (vscr & VMX_NJ) {
        uint32x4_t exp = vandq_u32(x, vdupq_n_u32(0x7F800000u));
        uint32x4_t den = vceqzq_u32(exp);
        uint32x4_t sgn = vandq_u32(x, vdupq_n_u32(0x80000000u));
        return vbslq_u32(den, sgn, x);
    }
    return x;
}
VMX_HOT_INL uint32x4_t vmx_neon_nan_mask(uint32x4_t x) {
    return vcgtq_u32(vandq_u32(x, vdupq_n_u32(0x7FFFFFFFu)), vdupq_n_u32(0x7F800000u));
}
VMX_HOT_INL uint32x4_t vmx_neon_fix_u32(uint32x4_t x) {
    return vbslq_u32(vmx_neon_nan_mask(x), vdupq_n_u32(0x7FC00000u), x);
}
#endif

#define VMX_FBIN(name, op, flush_in) \
VMX_INL void name##_scalar(VMX_D, VMX_A, VMX_B, uint32_t vscr) { VMX_ARGS_PREP; \
    for (int i = 0; i < 4; i++) { uint32_t x = vmx_w(a, i), y = vmx_w(b, i); \
        if (flush_in) { x = vmx_flush(x, vscr); y = vmx_flush(y, vscr); } \
        uint32_t z = vmx_u(op); vmx_sw(r, i, vmx_flush(vmx_vnan2(z, x, y), vscr)); } VMX_OUT; }

VMX_INL float vmx_maxf(float x, float y) {
    if (x != x || y != y) return x + y;
    if (x == 0 && y == 0) return signbit(x) ? y : x;      /* max(-0,+0) = +0 */
    return x > y ? x : y;
}
VMX_INL float vmx_minf(float x, float y) {
    if (x != x || y != y) return x + y;
    if (x == 0 && y == 0) return signbit(x) ? x : y;      /* min(-0,+0) = -0 */
    return x < y ? x : y;
}
VMX_FBIN(vmx_vaddfp, vmx_f(x) + vmx_f(y), 1)
VMX_FBIN(vmx_vsubfp, vmx_f(x) - vmx_f(y), 1)
VMX_FBIN(vmx_vmaxfp, vmx_maxf(vmx_f(x), vmx_f(y)), 0)
VMX_FBIN(vmx_vminfp, vmx_minf(vmx_f(x), vmx_f(y)), 0)

#if defined(__aarch64__) && defined(__ARM_NEON)
#  ifdef PPU_FAST_FP
#    define VMX_FBIN_NEON(name, neon_op, flush_in) \
VMX_HOT_INL void name(VMX_D, VMX_A, VMX_B, uint32_t vscr) { \
    (void)vscr; \
    float32x4_t fa = vreinterpretq_f32_u32(vmx_neon_ld(a_)); \
    float32x4_t fb = vreinterpretq_f32_u32(vmx_neon_ld(b_)); \
    vmx_neon_st(d_, vreinterpretq_u32_f32(neon_op(fa, fb))); \
}
#  else
#    define VMX_FBIN_NEON(name, neon_op, flush_in) \
VMX_HOT_INL void name(VMX_D, VMX_A, VMX_B, uint32_t vscr) { \
    uint32x4_t xa = vmx_neon_ld(a_), xb = vmx_neon_ld(b_); \
    if (flush_in) { xa = vmx_neon_flush(xa, vscr); xb = vmx_neon_flush(xb, vscr); } \
    uint32x4_t rz = vreinterpretq_u32_f32(neon_op(vreinterpretq_f32_u32(xa), vreinterpretq_f32_u32(xb))); \
    if (__builtin_expect(vmaxvq_u32(vmx_neon_nan_mask(rz)) == 0u, 1)) { \
        vmx_neon_st(d_, vmx_neon_flush(rz, vscr)); \
        return; \
    } \
    name##_scalar(d_, a_, b_, vscr); \
}
#  endif
VMX_FBIN_NEON(vmx_vaddfp, vaddq_f32, 1)
VMX_FBIN_NEON(vmx_vsubfp, vsubq_f32, 1)
VMX_FBIN_NEON(vmx_vmaxfp, vmaxq_f32, 0)
VMX_FBIN_NEON(vmx_vminfp, vminq_f32, 0)
#undef VMX_FBIN_NEON
#else
VMX_INL void vmx_vaddfp(VMX_D, VMX_A, VMX_B, uint32_t vscr) { vmx_vaddfp_scalar(d_, a_, b_, vscr); }
VMX_INL void vmx_vsubfp(VMX_D, VMX_A, VMX_B, uint32_t vscr) { vmx_vsubfp_scalar(d_, a_, b_, vscr); }
VMX_INL void vmx_vmaxfp(VMX_D, VMX_A, VMX_B, uint32_t vscr) { vmx_vmaxfp_scalar(d_, a_, b_, vscr); }
VMX_INL void vmx_vminfp(VMX_D, VMX_A, VMX_B, uint32_t vscr) { vmx_vminfp_scalar(d_, a_, b_, vscr); }
#endif

/* Fused multiply-add without a libm call per lane. Without -mfma, fmaf is a
 * software routine on MinGW, and vmaddfp/vnmsubfp called it once per lane. The
 * product of two floats is exact in double, so s = x*z + y has one double
 * rounding; rounding s to float then equals the correctly rounded fused result
 * unless s sits exactly on a float rounding midpoint (low 29 bits 0x10000000)
 * or outside the normal float range (zero, subnormal, overflow, inf, NaN).
 * Those rare cases still call fmaf, so every lane is bit-identical to fmaf.
 * ASSUMPTION: the host rounding mode is round-to-nearest (nothing in the
 * runtime changes MXCSR). */
VMX_INL float vmx_fmaf(float x, float z, float y) {
#if defined(__FMA__) || defined(__ARM_FEATURE_FMA)
    return fmaf(x, z, y);   /* one instruction with -mfma / arm64 fmadd */
#else
    const double s = (double)x * (double)z + (double)y;
    uint64_t u; memcpy(&u, &s, sizeof u);
    const uint32_t e = (uint32_t)(u >> 52) & 0x7FFu;
    if ((u & 0x1FFFFFFFull) != 0x10000000ull && e - (1023u - 126u) < 254u)
        return (float)s;
    return fmaf(x, z, y);
#endif
}
VMX_HOT_INL void vmx_vmaddfp(VMX_D, VMX_A, VMX_B, VMX_C, uint32_t vscr) {
#if defined(__aarch64__) && defined(__ARM_NEON)
#  ifdef PPU_FAST_FP
    (void)vscr;
    float32x4_t fa = vreinterpretq_f32_u32(vmx_neon_ld(a_));
    float32x4_t fb = vreinterpretq_f32_u32(vmx_neon_ld(b_));
    float32x4_t fc = vreinterpretq_f32_u32(vmx_neon_ld(c_));
    vmx_neon_st(d_, vreinterpretq_u32_f32(vfmaq_f32(fb, fa, fc)));
#  else
    uint32x4_t xa = vmx_neon_flush(vmx_neon_ld(a_), vscr);
    uint32x4_t yb = vmx_neon_flush(vmx_neon_ld(b_), vscr);
    uint32x4_t zc = vmx_neon_flush(vmx_neon_ld(c_), vscr);
    float32x4_t fr = vfmaq_f32(vreinterpretq_f32_u32(yb), vreinterpretq_f32_u32(xa), vreinterpretq_f32_u32(zc));
    vmx_neon_st(d_, vmx_neon_flush(vmx_neon_fix_u32(vreinterpretq_u32_f32(fr)), vscr));
#  endif
#else
    VMX_ARGS_PREP; const uint8_t* c = (const uint8_t*)c_;
    for (int i = 0; i < 4; i++) {
        float x = vmx_f(vmx_flush(vmx_w(a, i), vscr)), y = vmx_f(vmx_flush(vmx_w(b, i), vscr)),
              z = vmx_f(vmx_flush(vmx_w(c, i), vscr));
        vmx_sw(r, i, vmx_flush(vmx_fix(vmx_u(vmx_fmaf(x, z, y))), vscr)); } VMX_OUT;
#endif
}
VMX_HOT_INL void vmx_vnmsubfp(VMX_D, VMX_A, VMX_B, VMX_C, uint32_t vscr) {
#if defined(__aarch64__) && defined(__ARM_NEON)
#  ifdef PPU_FAST_FP
    (void)vscr;
    float32x4_t fa = vreinterpretq_f32_u32(vmx_neon_ld(a_));
    float32x4_t fb = vreinterpretq_f32_u32(vmx_neon_ld(b_));
    float32x4_t fc = vreinterpretq_f32_u32(vmx_neon_ld(c_));
    vmx_neon_st(d_, vreinterpretq_u32_f32(vfmsq_f32(fb, fa, fc)));
#  else
    uint32x4_t xa = vmx_neon_flush(vmx_neon_ld(a_), vscr);
    uint32x4_t yb = vmx_neon_flush(vmx_neon_ld(b_), vscr);
    uint32x4_t zc = vmx_neon_flush(vmx_neon_ld(c_), vscr);
    float32x4_t fr = vnegq_f32(vfmaq_f32(vnegq_f32(vreinterpretq_f32_u32(yb)),
                                         vreinterpretq_f32_u32(xa), vreinterpretq_f32_u32(zc)));
    vmx_neon_st(d_, vmx_neon_flush(vmx_neon_fix_u32(vreinterpretq_u32_f32(fr)), vscr));
#  endif
#else
    VMX_ARGS_PREP; const uint8_t* c = (const uint8_t*)c_;
    for (int i = 0; i < 4; i++) {
        float x = vmx_f(vmx_flush(vmx_w(a, i), vscr)), y = vmx_f(vmx_flush(vmx_w(b, i), vscr)),
              z = vmx_f(vmx_flush(vmx_w(c, i), vscr));
        vmx_sw(r, i, vmx_flush(vmx_fix(vmx_u(-vmx_fmaf(x, z, -y))), vscr)); } VMX_OUT;
#endif
}

#define VMX_FUN(name, expr, flush_in, nanmode) \
VMX_INL void name##_scalar(VMX_D, VMX_B, uint32_t vscr) { const uint8_t* b = (const uint8_t*)b_; uint8_t r[16]; \
    for (int i = 0; i < 4; i++) { uint32_t y = vmx_w(b, i); if (flush_in) y = vmx_flush(y, vscr); \
        float f = vmx_f(y); uint32_t z = vmx_u(expr); \
        vmx_sw(r, i, nanmode == 2 ? vmx_flush(vmx_vnan1(z, y), vscr) : vmx_fix(z)); } VMX_OUT; }
VMX_FUN(vmx_vrefp, 1.0f / f, 1, 2)
VMX_FUN(vmx_vrsqrtefp, 1.0f / sqrtf(f), 1, 2)
VMX_FUN(vmx_vexptefp, exp2f(f), 0, 1)
VMX_FUN(vmx_vlogefp, log2f(f), 0, 1)
VMX_FUN(vmx_vrfin, nearbyintf(f), 0, 2)      /* host default rounding: to nearest even */
VMX_FUN(vmx_vrfiz, truncf(f), 0, 2)
VMX_FUN(vmx_vrfip, ceilf(f), 1, 2)
VMX_FUN(vmx_vrfim, floorf(f), 1, 2)

#if defined(__aarch64__) && defined(__ARM_NEON)
#  ifdef PPU_FAST_FP
#    define VMX_FUN_NEON(name, neon_expr, flush_in) \
VMX_HOT_INL void name(VMX_D, VMX_B, uint32_t vscr) { \
    (void)vscr; \
    float32x4_t f = vreinterpretq_f32_u32(vmx_neon_ld(b_)); \
    vmx_neon_st(d_, vreinterpretq_u32_f32(neon_expr)); \
}
#  else
#    define VMX_FUN_NEON(name, neon_expr, flush_in) \
VMX_HOT_INL void name(VMX_D, VMX_B, uint32_t vscr) { \
    uint32x4_t y = vmx_neon_ld(b_); \
    if (flush_in) y = vmx_neon_flush(y, vscr); \
    if (__builtin_expect(vmaxvq_u32(vmx_neon_nan_mask(y)) == 0u, 1)) { \
        float32x4_t f = vreinterpretq_f32_u32(y); \
        uint32x4_t rz = vmx_neon_fix_u32(vreinterpretq_u32_f32(neon_expr)); \
        vmx_neon_st(d_, vmx_neon_flush(rz, vscr)); \
        return; \
    } \
    name##_scalar(d_, b_, vscr); \
}
#  endif
VMX_FUN_NEON(vmx_vrefp,     vdivq_f32(vdupq_n_f32(1.0f), f), 1)
VMX_FUN_NEON(vmx_vrsqrtefp, vdivq_f32(vdupq_n_f32(1.0f), vsqrtq_f32(f)), 1)
VMX_FUN_NEON(vmx_vrfin,     vrndnq_f32(f), 0)
VMX_FUN_NEON(vmx_vrfiz,     vrndq_f32(f),  0)
VMX_FUN_NEON(vmx_vrfip,     vrndpq_f32(f), 1)
VMX_FUN_NEON(vmx_vrfim,     vrndmq_f32(f), 1)
#undef VMX_FUN_NEON
#else
VMX_INL void vmx_vrefp(VMX_D, VMX_B, uint32_t vscr)     { vmx_vrefp_scalar(d_, b_, vscr); }
VMX_INL void vmx_vrsqrtefp(VMX_D, VMX_B, uint32_t vscr) { vmx_vrsqrtefp_scalar(d_, b_, vscr); }
VMX_INL void vmx_vrfin(VMX_D, VMX_B, uint32_t vscr)     { vmx_vrfin_scalar(d_, b_, vscr); }
VMX_INL void vmx_vrfiz(VMX_D, VMX_B, uint32_t vscr)     { vmx_vrfiz_scalar(d_, b_, vscr); }
VMX_INL void vmx_vrfip(VMX_D, VMX_B, uint32_t vscr)     { vmx_vrfip_scalar(d_, b_, vscr); }
VMX_INL void vmx_vrfim(VMX_D, VMX_B, uint32_t vscr)     { vmx_vrfim_scalar(d_, b_, vscr); }
#endif
VMX_INL void vmx_vexptefp(VMX_D, VMX_B, uint32_t vscr)  { vmx_vexptefp_scalar(d_, b_, vscr); }
VMX_INL void vmx_vlogefp(VMX_D, VMX_B, uint32_t vscr)   { vmx_vlogefp_scalar(d_, b_, vscr); }

/* int <-> float with a 2^uimm scale. uimm is 5 bits, so 2^-uimm and 2^uimm are
 * normal floats and the scaling is exact: the same results as ldexpf, without
 * a libm call per lane (which also kept these helpers out of line). */
VMX_INL float vmx_pow2(int e) { return vmx_f((uint32_t)(127 + e) << 23); }
VMX_HOT_INL void vmx_vcfux(VMX_D, VMX_B, unsigned uimm) {
    const float s = vmx_pow2(-(int)(uimm & 31u));
#if defined(__aarch64__) && defined(__ARM_NEON)
    vmx_neon_st(d_, vreinterpretq_u32_f32(vmulq_n_f32(vcvtq_f32_u32(vmx_neon_ld(b_)), s)));
#else
    const uint8_t* b = (const uint8_t*)b_; uint8_t r[16];
    for (int i = 0; i < 4; i++) vmx_sw(r, i, vmx_u((float)vmx_w(b, i) * s)); VMX_OUT;
#endif
}
VMX_HOT_INL void vmx_vcfsx(VMX_D, VMX_B, unsigned uimm) {
    const float s = vmx_pow2(-(int)(uimm & 31u));
#if defined(__aarch64__) && defined(__ARM_NEON)
    vmx_neon_st(d_, vreinterpretq_u32_f32(vmulq_n_f32(vcvtq_f32_s32(vreinterpretq_s32_u32(vmx_neon_ld(b_))), s)));
#else
    const uint8_t* b = (const uint8_t*)b_; uint8_t r[16];
    for (int i = 0; i < 4; i++) vmx_sw(r, i, vmx_u((float)(int32_t)vmx_w(b, i) * s)); VMX_OUT;
#endif
}
VMX_HOT_INL void vmx_vctsxs(VMX_D, VMX_B, unsigned uimm, uint32_t* vscr) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t f = vmulq_n_f32(vreinterpretq_f32_u32(vmx_neon_ld(b_)), vmx_pow2((int)(uimm & 31u)));
    uint32x4_t sat = vorrq_u32(vcltq_f32(f, vdupq_n_f32(-2147483648.0f)),
                               vcgeq_f32(f, vdupq_n_f32(2147483648.0f)));
    if (__builtin_expect(vmaxvq_u32(sat) != 0u, 0)) *vscr |= VMX_SAT;
    vmx_neon_st(d_, vreinterpretq_u32_s32(vcvtq_s32_f32(f)));
#else
    const uint8_t* b = (const uint8_t*)b_; uint8_t r[16];
    for (int i = 0; i < 4; i++) { float f = vmx_f(vmx_w(b, i)) * vmx_pow2((int)(uimm & 31u)); int32_t v;
        if (f != f) v = 0;
        else if (f < -2147483648.0f) { v = INT32_MIN; *vscr |= VMX_SAT; }
        else if (f >= 2147483648.0f) { v = INT32_MAX; *vscr |= VMX_SAT; }
        else v = (int32_t)f;
        vmx_sw(r, i, (uint32_t)v); } VMX_OUT;
#endif
}
VMX_HOT_INL void vmx_vctuxs(VMX_D, VMX_B, unsigned uimm, uint32_t* vscr) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t f = vmulq_n_f32(vreinterpretq_f32_u32(vmx_neon_ld(b_)), vmx_pow2((int)(uimm & 31u)));
    uint32x4_t sat = vorrq_u32(vcltq_f32(f, vdupq_n_f32(0.0f)),
                               vcgeq_f32(f, vdupq_n_f32(4294967296.0f)));
    if (__builtin_expect(vmaxvq_u32(sat) != 0u, 0)) *vscr |= VMX_SAT;
    vmx_neon_st(d_, vcvtq_u32_f32(f));
#else
    const uint8_t* b = (const uint8_t*)b_; uint8_t r[16];
    for (int i = 0; i < 4; i++) { float f = vmx_f(vmx_w(b, i)) * vmx_pow2((int)(uimm & 31u)); uint32_t v;
        if (f != f) v = 0;
        else if (f < 0.0f) { v = 0; *vscr |= VMX_SAT; }
        else if (f >= 4294967296.0f) { v = 0xFFFFFFFFu; *vscr |= VMX_SAT; }
        else v = (uint32_t)f;
        vmx_sw(r, i, v); } VMX_OUT;
#endif
}

/* ---- compares; record forms return the CR6 nibble [all, 0, none, 0] ---- */
#if defined(__aarch64__) && defined(__ARM_NEON)
VMX_HOT_INL uint32_t vmx_vcmpequb(VMX_D, VMX_A, VMX_B) {
    uint8x16_t m = vceqq_u8(vld1q_u8((const uint8_t*)a_), vld1q_u8((const uint8_t*)b_));
    vst1q_u8((uint8_t*)d_, m);
    return (uint32_t)(((vminvq_u8(m) != 0) << 3) | ((vmaxvq_u8(m) == 0) << 1));
}
VMX_HOT_INL uint32_t vmx_vcmpgtub(VMX_D, VMX_A, VMX_B) {
    uint8x16_t m = vcgtq_u8(vld1q_u8((const uint8_t*)a_), vld1q_u8((const uint8_t*)b_));
    vst1q_u8((uint8_t*)d_, m);
    return (uint32_t)(((vminvq_u8(m) != 0) << 3) | ((vmaxvq_u8(m) == 0) << 1));
}
VMX_HOT_INL uint32_t vmx_vcmpgtsb(VMX_D, VMX_A, VMX_B) {
    uint8x16_t m = vcgtq_s8(vld1q_s8((const int8_t*)a_), vld1q_s8((const int8_t*)b_));
    vst1q_u8((uint8_t*)d_, m);
    return (uint32_t)(((vminvq_u8(m) != 0) << 3) | ((vmaxvq_u8(m) == 0) << 1));
}
VMX_HOT_INL uint32_t vmx_vcmpequh(VMX_D, VMX_A, VMX_B) {
    uint16x8_t m = vceqq_u16(vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)a_))),
                             vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)b_))));
    vst1q_u8((uint8_t*)d_, vreinterpretq_u8_u16(m));
    return (uint32_t)(((vminvq_u16(m) != 0) << 3) | ((vmaxvq_u16(m) == 0) << 1));
}
VMX_HOT_INL uint32_t vmx_vcmpgtuh(VMX_D, VMX_A, VMX_B) {
    uint16x8_t m = vcgtq_u16(vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)a_))),
                             vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)b_))));
    vst1q_u8((uint8_t*)d_, vreinterpretq_u8_u16(m));
    return (uint32_t)(((vminvq_u16(m) != 0) << 3) | ((vmaxvq_u16(m) == 0) << 1));
}
VMX_HOT_INL uint32_t vmx_vcmpgtsh(VMX_D, VMX_A, VMX_B) {
    uint16x8_t m = vcgtq_s16(vreinterpretq_s16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)a_))),
                             vreinterpretq_s16_u8(vrev16q_u8(vld1q_u8((const uint8_t*)b_))));
    vst1q_u8((uint8_t*)d_, vreinterpretq_u8_u16(m));
    return (uint32_t)(((vminvq_u16(m) != 0) << 3) | ((vmaxvq_u16(m) == 0) << 1));
}
VMX_HOT_INL uint32_t vmx_vcmpequw(VMX_D, VMX_A, VMX_B) {
    uint32x4_t m = vceqq_u32(vmx_neon_ld(a_), vmx_neon_ld(b_));
    vst1q_u8((uint8_t*)d_, vreinterpretq_u8_u32(m));
    return (uint32_t)(((vminvq_u32(m) != 0) << 3) | ((vmaxvq_u32(m) == 0) << 1));
}
VMX_HOT_INL uint32_t vmx_vcmpgtuw(VMX_D, VMX_A, VMX_B) {
    uint32x4_t m = vcgtq_u32(vmx_neon_ld(a_), vmx_neon_ld(b_));
    vst1q_u8((uint8_t*)d_, vreinterpretq_u8_u32(m));
    return (uint32_t)(((vminvq_u32(m) != 0) << 3) | ((vmaxvq_u32(m) == 0) << 1));
}
VMX_HOT_INL uint32_t vmx_vcmpgtsw(VMX_D, VMX_A, VMX_B) {
    uint32x4_t m = vcgtq_s32(vreinterpretq_s32_u32(vmx_neon_ld(a_)), vreinterpretq_s32_u32(vmx_neon_ld(b_)));
    vst1q_u8((uint8_t*)d_, vreinterpretq_u8_u32(m));
    return (uint32_t)(((vminvq_u32(m) != 0) << 3) | ((vmaxvq_u32(m) == 0) << 1));
}
VMX_HOT_INL uint32_t vmx_vcmpeqfp(VMX_D, VMX_A, VMX_B) {
    uint32x4_t m = vceqq_f32(vreinterpretq_f32_u32(vmx_neon_ld(a_)), vreinterpretq_f32_u32(vmx_neon_ld(b_)));
    vst1q_u8((uint8_t*)d_, vreinterpretq_u8_u32(m));
    return (uint32_t)(((vminvq_u32(m) != 0) << 3) | ((vmaxvq_u32(m) == 0) << 1));
}
VMX_HOT_INL uint32_t vmx_vcmpgefp(VMX_D, VMX_A, VMX_B) {
    uint32x4_t m = vcgeq_f32(vreinterpretq_f32_u32(vmx_neon_ld(a_)), vreinterpretq_f32_u32(vmx_neon_ld(b_)));
    vst1q_u8((uint8_t*)d_, vreinterpretq_u8_u32(m));
    return (uint32_t)(((vminvq_u32(m) != 0) << 3) | ((vmaxvq_u32(m) == 0) << 1));
}
VMX_HOT_INL uint32_t vmx_vcmpgtfp(VMX_D, VMX_A, VMX_B) {
    uint32x4_t m = vcgtq_f32(vreinterpretq_f32_u32(vmx_neon_ld(a_)), vreinterpretq_f32_u32(vmx_neon_ld(b_)));
    vst1q_u8((uint8_t*)d_, vreinterpretq_u8_u32(m));
    return (uint32_t)(((vminvq_u32(m) != 0) << 3) | ((vmaxvq_u32(m) == 0) << 1));
}
/* vcmpbfp: bit 31 = !(a <= b), bit 30 = !(a >= -b); CR6 EQ = every lane in bounds */
VMX_HOT_INL uint32_t vmx_vcmpbfp(VMX_D, VMX_A, VMX_B) {
    float32x4_t fa = vreinterpretq_f32_u32(vmx_neon_ld(a_));
    float32x4_t fb = vreinterpretq_f32_u32(vmx_neon_ld(b_));
    uint32x4_t hi = vbicq_u32(vdupq_n_u32(0x80000000u), vcleq_f32(fa, fb));
    uint32x4_t lo = vbicq_u32(vdupq_n_u32(0x40000000u), vcgeq_f32(fa, vnegq_f32(fb)));
    uint32x4_t rv = vorrq_u32(hi, lo);
    vmx_neon_st(d_, rv);
    return (uint32_t)((vmaxvq_u32(rv) == 0u) << 1);
}
#else
#define VMX_CMP(name, cnt, get, set, test) \
VMX_INL uint32_t name(VMX_D, VMX_A, VMX_B) { VMX_ARGS_PREP; int all = 1, none = 1; \
    for (int i = 0; i < cnt; i++) { uint64_t x = get(a, i), y = get(b, i); (void)x; (void)y; int t = (test); \
        all &= t; none &= !t; set(r, i, t ? ~0ull : 0); } VMX_OUT; return (uint32_t)(all << 3 | none << 1); }
VMX_INL void vmx_sb64(uint8_t* v, int i, uint64_t x) { v[i] = (uint8_t)x; }
VMX_INL void vmx_sh64(uint8_t* v, int i, uint64_t x) { vmx_sh(v, i, (uint16_t)x); }
VMX_INL void vmx_sw64(uint8_t* v, int i, uint64_t x) { vmx_sw(v, i, (uint32_t)x); }
VMX_CMP(vmx_vcmpequb, 16, vmx_b, vmx_sb64, x == y)
VMX_CMP(vmx_vcmpequh, 8, vmx_h, vmx_sh64, x == y)
VMX_CMP(vmx_vcmpequw, 4, vmx_w, vmx_sw64, x == y)
VMX_CMP(vmx_vcmpgtub, 16, vmx_b, vmx_sb64, x > y)
VMX_CMP(vmx_vcmpgtuh, 8, vmx_h, vmx_sh64, x > y)
VMX_CMP(vmx_vcmpgtuw, 4, vmx_w, vmx_sw64, x > y)
VMX_CMP(vmx_vcmpgtsb, 16, vmx_b, vmx_sb64, (int8_t)x > (int8_t)y)
VMX_CMP(vmx_vcmpgtsh, 8, vmx_h, vmx_sh64, (int16_t)x > (int16_t)y)
VMX_CMP(vmx_vcmpgtsw, 4, vmx_w, vmx_sw64, (int32_t)x > (int32_t)y)
VMX_CMP(vmx_vcmpeqfp, 4, vmx_w, vmx_sw64, vmx_f((uint32_t)x) == vmx_f((uint32_t)y))
VMX_CMP(vmx_vcmpgefp, 4, vmx_w, vmx_sw64, vmx_f((uint32_t)x) >= vmx_f((uint32_t)y))
VMX_CMP(vmx_vcmpgtfp, 4, vmx_w, vmx_sw64, vmx_f((uint32_t)x) > vmx_f((uint32_t)y))
/* vcmpbfp: bit 31 = !(a <= b), bit 30 = !(a >= -b); CR6 EQ = every lane in bounds */
VMX_INL uint32_t vmx_vcmpbfp(VMX_D, VMX_A, VMX_B) { VMX_ARGS_PREP; int inb = 1;
    for (int i = 0; i < 4; i++) { float x = vmx_f(vmx_w(a, i)), y = vmx_f(vmx_w(b, i));
        uint32_t v = (!(x <= y) ? 0x80000000u : 0) | (!(x >= -y) ? 0x40000000u : 0);
        inb &= v == 0; vmx_sw(r, i, v); } VMX_OUT; return (uint32_t)(inb << 1); }
#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
VMX_HOT_INL void vmx_vperm(void* d_, const void* a_, const void* b_, const void* c_) {
    const uint8x16_t vc = vld1q_u8((const uint8_t*)c_);
    const uint8x16_t va = vld1q_u8((const uint8_t*)a_);
    if (a_ == b_) {
        vst1q_u8((uint8_t*)d_, vqtbl1q_u8(va, vandq_u8(vc, vdupq_n_u8(0x0Fu))));
        return;
    }
    const uint8x16_t vb  = vld1q_u8((const uint8_t*)b_);
    const uint8x16_t idx = vandq_u8(vc, vdupq_n_u8(0x1Fu));
    const uint8x16_t hi  = vqtbl1q_u8(vb, veorq_u8(idx, vdupq_n_u8(0x10u)));
    const uint8x16_t lo  = vqtbl1q_u8(va, idx);
    vst1q_u8((uint8_t*)d_, vorrq_u8(lo, hi));
}
#define vmx_vsldoi(d_, a_, b_, sh_) do { \
    vst1q_u8((uint8_t*)(d_), vextq_u8(vld1q_u8((const uint8_t*)(a_)), vld1q_u8((const uint8_t*)(b_)), (sh_))); \
} while (0)
#else
VMX_HOT_INL void vmx_vperm(void* d_, const void* a_, const void* b_, const void* c_) {
    const uint8_t* a = (const uint8_t*)a_;
    const uint8_t* b = (const uint8_t*)b_;
    const uint8_t* c = (const uint8_t*)c_;
    uint8_t tmp[16];
    for (int i = 0; i < 16; i++) {
        uint8_t sel = c[i] & 0x1F;
        tmp[i] = (sel < 16) ? a[sel] : b[sel - 16];
    }
    memcpy(d_, tmp, 16);
}
#define vmx_vsldoi(d_, a_, b_, sh_) do { \
    uint8_t _tmp[32]; \
    memcpy(_tmp, (a_), 16); \
    memcpy(_tmp + 16, (b_), 16); \
    memcpy((d_), _tmp + (sh_), 16); \
} while (0)
#endif

#ifdef __cplusplus
}
#endif
#endif /* PPU_VMX_H */
