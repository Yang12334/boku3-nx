#pragma once
#include "ppu_recomp.h"
#include <string.h>

static inline uint16_t boku3_fheap_rd16(const uint8_t* vb, uint32_t ea)
{
    uint16_t v;
    memcpy(&v, vb + ea, 2u);
    return (uint16_t)((v >> 8) | (v << 8));
}

static inline uint32_t boku3_fheap_rd32(const uint8_t* vb, uint32_t ea)
{
    uint32_t v;
    memcpy(&v, vb + ea, 4u);
    return __builtin_bswap32(v);
}

static inline void boku3_fheap_wr16(uint8_t* vb, uint32_t ea, uint16_t val)
{
    const uint16_t v = (uint16_t)((val >> 8) | (val << 8));
    memcpy(vb + ea, &v, 2u);
}

static inline void boku3_fheap_wr32(uint8_t* vb, uint32_t ea, uint32_t val)
{
    const uint32_t v = __builtin_bswap32(val);
    memcpy(vb + ea, &v, 4u);
}

struct boku3_heap_hint_slot {
    uint32_t head;
    uint32_t hint;
    uint32_t max_blk;
    uint8_t  non_mono;
};

static boku3_heap_hint_slot g_boku3_heap_hints[16]{};

static inline void boku3_heap_note_free(uint32_t free_blk)
{
    if (free_blk < 0x10000u) return;
    for (int i = 0; i < 16; i++) {
        boku3_heap_hint_slot& s = g_boku3_heap_hints[i];
        const uint32_t h = __atomic_load_n(&s.head, __ATOMIC_RELAXED);
        if (!h) break;
        const uint32_t mx = __atomic_load_n(&s.max_blk, __ATOMIC_RELAXED);
        if (free_blk >= h && free_blk <= mx) {
            if (__atomic_load_n(&s.non_mono, __ATOMIC_RELAXED)) {
                __atomic_store_n(&s.hint, h, __ATOMIC_RELAXED);
            } else {
                const uint32_t cur_h = __atomic_load_n(&s.hint, __ATOMIC_RELAXED);
                if (free_blk < cur_h || cur_h < h) {
                    __atomic_store_n(&s.hint, free_blk, __ATOMIC_RELAXED);
                }
            }
        }
    }
}

static inline int boku3_fast_000520F4(ppu_context* ctx)
{
    if (__builtin_expect(vm_inline_ok == 0 || vm_base == NULL, 0)) return 0;
    const int64_t r5s = (int64_t)ctx->gpr[5];
    const int64_t r4s = (int64_t)ctx->gpr[4];
    if (__builtin_expect(r5s <= 0 || r4s <= 0, 0)) return 0;

    const uint32_t hi   = (ppu_vm_size != 0 && ppu_vm_size < 0xE0000000u) ? ppu_vm_size : 0xE0000000u;
    const uint32_t req  = (uint32_t)r5s;
    const uint32_t head = (uint32_t)r4s;
    if (__builtin_expect(req > 0xFFFFFE00u || head < 0x10000u || (uint64_t)head + 0x20u > hi, 0)) return 0;

    const uint32_t r2 = (uint32_t)ctx->gpr[2];
    if (__builtin_expect(r2 < 0x18000u || r2 > hi, 0)) return 0;
    uint8_t* const vb = vm_base;
    const uint32_t r30 = boku3_fheap_rd32(vb, r2 - 0x7ED0u);
    if (__builtin_expect(r30 < 0x18000u || (uint64_t)r30 > hi, 0)) return 0;
    const uint32_t tag_ptr = boku3_fheap_rd32(vb, r30 - 0x7FECu);
    if (__builtin_expect(tag_ptr < 0x10000u || (uint64_t)tag_ptr + 4u > hi, 0)) return 0;
    const uint32_t tag = boku3_fheap_rd32(vb, tag_ptr);

    boku3_heap_hint_slot* slot = nullptr;
    for (int i = 0; i < 16; i++) {
        const uint32_t sh = __atomic_load_n(&g_boku3_heap_hints[i].head, __ATOMIC_RELAXED);
        if (sh == head) { slot = &g_boku3_heap_hints[i]; break; }
        if (sh == 0u) {
            g_boku3_heap_hints[i].head = head;
            g_boku3_heap_hints[i].hint = head;
            g_boku3_heap_hints[i].max_blk = head;
            g_boku3_heap_hints[i].non_mono = 0;
            slot = &g_boku3_heap_hints[i];
            break;
        }
    }

    uint32_t cur = head;
    if (slot && !slot->non_mono && boku3_fheap_rd16(vb, head) != 0xFFEEu) {
        const uint32_t h = __atomic_load_n(&slot->hint, __ATOMIC_RELAXED);
        if (h >= head && (uint64_t)h + 0x20u <= hi &&
            boku3_fheap_rd32(vb, h + 0x1Cu) == 0x987123FAu) {
            cur = h;
        } else {
            __atomic_store_n(&slot->hint, head, __ATOMIC_RELAXED);
        }
    }

    uint32_t first_free = 0u;
    uint32_t max_blk = slot ? slot->max_blk : head;
    const uint32_t need_split = req + 0x20u;

    while (cur != 0u) {
        if (__builtin_expect(cur < 0x10000u || (uint64_t)cur + 0x20u > hi, 0)) return 0;
        if (cur > max_blk) max_blk = cur;
        const uint16_t magic = boku3_fheap_rd16(vb, cur + 0x0u);
        if (magic == 0xFFEEu) {
            if (!first_free) first_free = cur;
            const uint32_t bsz = boku3_fheap_rd32(vb, cur + 0x4u);
            if (bsz >= req) {
                if (bsz <= need_split) {
                    /* Exact/near-exact fit: allocate entire block (loc_00052254). */
                    boku3_fheap_wr16(vb, cur + 0x0u, 0x1122u);
                    boku3_fheap_wr32(vb, cur + 0x10u, tag);
                    boku3_fheap_wr32(vb, cur + 0x1Cu, 0x987123FAu);
                    if (slot) {
                        __atomic_store_n(&slot->max_blk, max_blk, __ATOMIC_RELAXED);
                        if (first_free == cur) {
                            const uint32_t nxt = boku3_fheap_rd32(vb, cur + 0x8u);
                            __atomic_store_n(&slot->hint, (nxt >= head) ? nxt : head, __ATOMIC_RELAXED);
                        } else {
                            __atomic_store_n(&slot->hint, first_free, __ATOMIC_RELAXED);
                        }
                    }
                    ctx->gpr[3] = (uint64_t)(cur + 0x20u);
                    return 1;
                }
                /* Split block: allocate head portion and insert free remainder. */
                const uint32_t split = cur + need_split;
                const uint32_t rem   = bsz - need_split;
                const uint32_t next  = boku3_fheap_rd32(vb, cur + 0x8u);
                if (__builtin_expect((uint64_t)split + 0x20u > hi, 0)) return 0;
                if (next != 0u) {
                    if (__builtin_expect(next < 0x10000u || (uint64_t)next + 0x10u > hi, 0)) return 0;
                    if (next <= split && slot) slot->non_mono = 1;
                    boku3_fheap_wr32(vb, next + 0xCu, split);
                }
                if (split > max_blk) max_blk = split;
                boku3_fheap_wr16(vb, split + 0x0u, 0xFFEEu);
                boku3_fheap_wr32(vb, split + 0x4u, rem);
                boku3_fheap_wr32(vb, split + 0x8u, next);
                boku3_fheap_wr32(vb, split + 0xCu, cur);
                boku3_fheap_wr32(vb, split + 0x1Cu, 0x987123FAu);

                boku3_fheap_wr16(vb, cur + 0x0u, 0x1122u);
                boku3_fheap_wr32(vb, cur + 0x4u, req);
                boku3_fheap_wr32(vb, cur + 0x8u, split);
                boku3_fheap_wr32(vb, cur + 0x10u, tag);
                boku3_fheap_wr32(vb, cur + 0x1Cu, 0x987123FAu);
                if (slot) {
                    __atomic_store_n(&slot->max_blk, max_blk, __ATOMIC_RELAXED);
                    __atomic_store_n(&slot->hint, (first_free == cur) ? split : first_free, __ATOMIC_RELAXED);
                }
                ctx->gpr[3] = (uint64_t)(cur + 0x20u);
                return 1;
            }
        }
        const uint32_t next = boku3_fheap_rd32(vb, cur + 0x8u);
        if (next != 0u && next <= cur && slot) {
            slot->non_mono = 1;
        }
        cur = next;
    }

    if (slot) {
        __atomic_store_n(&slot->max_blk, max_blk, __ATOMIC_RELAXED);
        if (first_free >= head) {
            __atomic_store_n(&slot->hint, first_free, __ATOMIC_RELAXED);
        }
    }
    return 0;
}
