#include "rsx_vertex_compact.h"
#include "rsx_commands.h"
#include "rsx_vertex_formats.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

static float rsx_compact_be_f32(const u8* p)
{
    const u32 w = ((u32)p[0] << 24) | ((u32)p[1] << 16) |
                  ((u32)p[2] << 8) | (u32)p[3];
    float f;
    memcpy(&f, &w, sizeof(f));
    return f;
}

static float rsx_compact_be_f16(const u8* p)
{
    const u16 h = (u16)((p[0] << 8) | p[1]);
    const u32 sign = (u32)(h >> 15) << 31;
    const u32 exp = (h >> 10) & 0x1F;
    const u32 man = h & 0x3FF;
    u32 out;
    if (exp == 0)
        out = sign;
    else if (exp == 31)
        out = sign | 0x7F800000u | (man << 13);
    else
        out = sign | ((exp + 112) << 23) | (man << 13);
    float f;
    memcpy(&f, &out, sizeof(f));
    return f;
}

int rsx_vertex_decode_element(
    u32 type, u32 size, const u8* source, float out[4])
{
    if (!source || !out)
        return 0;
    out[0] = out[1] = out[2] = 0.0f;
    out[3] = 1.0f;
    for (u32 component = 0; component < size && component < 4;
         component++) {
        switch (type) {
        case RSX_VTX_TYPE_FLOAT:
            out[component] = rsx_compact_be_f32(source + component * 4);
            break;
        case RSX_VTX_TYPE_HALF:
            out[component] = rsx_compact_be_f16(source + component * 2);
            break;
        case RSX_VTX_TYPE_UNORM8:
            out[component] = source[component] / 255.0f;
            break;
        case RSX_VTX_TYPE_UINT8:
            out[component] = (float)source[component];
            break;
        case RSX_VTX_TYPE_SNORM16: {
            const s16 value = (s16)(
                (source[component * 2] << 8) | source[component * 2 + 1]);
            out[component] = value / 32767.0f;
            break;
        }
        case RSX_VTX_TYPE_SINT16: {
            const s16 value = (s16)(
                (source[component * 2] << 8) | source[component * 2 + 1]);
            out[component] = (float)value;
            break;
        }
        case RSX_VTX_TYPE_CMP32: {
            const u32 word =
                ((u32)source[0] << 24) | ((u32)source[1] << 16) |
                ((u32)source[2] << 8) | (u32)source[3];
            s32 x = (s32)(word & 0x7FF);
            s32 y = (s32)((word >> 11) & 0x7FF);
            s32 z = (s32)((word >> 22) & 0x3FF);
            if (x & 0x400) x -= 0x800;
            if (y & 0x400) y -= 0x800;
            if (z & 0x200) z -= 0x400;
            out[0] = (float)x / 1023.0f;
            out[1] = (float)y / 1023.0f;
            out[2] = (float)z / 511.0f;
            out[3] = 1.0f;
            return 1;
        }
        default:
            return 0;
        }
    }
    return 1;
}

void rsx_vertex_layout_plan_init(
    rsx_vertex_layout_plan* plan, u32 input_mask)
{
    if (!plan)
        return;
    memset(plan, 0, sizeof(*plan));
    plan->mask = input_mask & 0xFFFFu;
    for (u32 attr = 0; attr < RSX_DSP_NUM_VERTEX_ATTR; attr++)
        plan->slot_by_attr[attr] = -1;
    for (u32 attr = 0; attr < RSX_DSP_NUM_VERTEX_ATTR; attr++) {
        if (!(plan->mask & (1u << attr)))
            continue;
        const u32 slot = plan->count++;
        plan->attrs[slot] = (u8)attr;
        plan->slot_by_attr[attr] = (s8)slot;
    }
    plan->stride = (u32)plan->count * 16u;
}

void rsx_vertex_fetch_default(const rsx_dispatch* rsx, u32 attr, float out[4])
{
    rsx_dsp_vertex_default(rsx, attr, out);
    if (attr != 3)
        return;
    const u32 base = (0x1C00u + attr * 0x10u) >> 2;
    const u32 written = rsx->seen[base] | rsx->seen[base + 1] |
        rsx->seen[base + 2] | rsx->seen[base + 3];
    /* Preserve the legacy white color fallback only for an unwritten
     * attribute. An explicit (0,0,0,1) is shader input, even when it equals
     * the hardware default; a shader may swizzle x into output alpha. */
    if (!written && out[0] == 0.0f && out[1] == 0.0f &&
        out[2] == 0.0f && out[3] == 1.0f)
        out[0] = out[1] = out[2] = 1.0f;
}

void rsx_vertex_fetch_plan_init(
    rsx_vertex_fetch_plan* plan, const rsx_dispatch* rsx,
    const rsx_vertex_layout_plan* layout,
    rsx_vertex_guest_ptr_fn guest_ptr, void* guest_user)
{
    if (!plan || !rsx || !layout)
        return;
    memset(plan, 0, sizeof(*plan));
    plan->layout = *layout;
    plan->base_offset = rsx_dsp_vertex_data_base_offset(rsx);
    plan->divider_mask = rsx_dsp_reg(rsx, 0x1FC0);
    plan->guest_ptr = guest_ptr;
    plan->guest_user = guest_user;
    for (u32 attr = 0; attr < RSX_DSP_NUM_VERTEX_ATTR; attr++) {
        rsx_vertex_fetch_attr* fetch = &plan->attr[attr];
        rsx_dsp_get_vertex_attr(rsx, attr, &fetch->desc);
        fetch->elem_size =
            rsx_vertex_attrib_size(fetch->desc.type, fetch->desc.size);
        fetch->stride =
            fetch->desc.stride ? fetch->desc.stride : fetch->elem_size;
        rsx_vertex_fetch_default(rsx, attr, fetch->default_value);
    }
}

u32 rsx_vertex_inline_layout(
    const rsx_dispatch* rsx, u32 offsets[RSX_DSP_NUM_VERTEX_ATTR])
{
    u32 packed = 0, declared = 0;
    for (u32 attr = 0; attr < RSX_DSP_NUM_VERTEX_ATTR; attr++) {
        rsx_dsp_vertex_attr desc;
        rsx_dsp_get_vertex_attr(rsx, attr, &desc);
        if (offsets)
            offsets[attr] = packed;
        if (!desc.type || !desc.size)
            continue;
        packed += rsx_vertex_attrib_size(desc.type, desc.size);
        if (desc.stride > declared)
            declared = desc.stride;
    }
    return declared ? declared : packed;
}

void rsx_vertex_fetch_plan_set_inline(
    rsx_vertex_fetch_plan* plan, const rsx_dispatch* rsx,
    const u8* data, u32 bytes)
{
    if (!plan)
        return;
    plan->inline_data = NULL;
    plan->inline_bytes = 0;
    if (!data || !bytes || !rsx)
        return;
    plan->inline_stride = rsx_vertex_inline_layout(rsx, plan->inline_off);
    plan->inline_data = data;
    plan->inline_bytes = bytes;
}

void rsx_vertex_fetch_plan_prepare(
    rsx_vertex_fetch_plan* plan, const rsx_vertex_ref* refs, u32 count)
{
    if (!plan)
        return;
    /* Ordinary per-vertex attributes (rsx_vertex_freq_plain) all span the same
     * elements: find them once for the draw instead of once per attribute.
     * The per-attribute walk was 2.2 ms of the RSX thread a frame in
     * inFAMOUS 2's New Marais. */
    int plain_known = 0;
    u32 plain_first = UINT_MAX, plain_last = 0;
    for (u32 slot = 0; slot < plan->layout.count; slot++) {
        const u32 attr = plan->layout.attrs[slot];
        rsx_vertex_fetch_attr* fetch = &plan->attr[attr];
        fetch->stable_base = NULL;
        fetch->stable_first = 0;
        fetch->stable_last = 0;
        if (!refs || !count ||
            !fetch->desc.type || !fetch->desc.size || !fetch->elem_size)
            continue;

        /* INLINE_ARRAY: the stream is already one contiguous, correctly
         * strided array per attribute, which is exactly what stable_base
         * describes -- so it needs no resolver and no bounds fallback, only
         * the right base. */
        if (plan->inline_data) {
            const u32 stride =
                plan->inline_stride ? plan->inline_stride : fetch->stride;
            const u32 off = plan->inline_off[attr];
            if (!stride || off + fetch->elem_size > stride)
                continue;
            const u32 verts = plan->inline_bytes / stride;
            if (!verts)
                continue;
            fetch->stride = stride;
            fetch->stable_base = plan->inline_data + off;
            fetch->stable_first = 0;
            fetch->stable_last = verts - 1;
            continue;
        }

        if (!plan->guest_ptr)
            continue;

        u32 first = UINT_MAX;
        u32 last = 0;
        if (rsx_vertex_freq_plain(fetch->desc.frequency,
                                  (plan->divider_mask >> attr) & 1u)) {
            if (!plain_known) {
                plain_known = 1;
                for (u32 i = 0; i < count; i++) {
                    const u32 element = rsx_vertex_element_index(
                        refs[i].vertex_id, refs[i].base_index, 0, 0);
                    if (element < plain_first) plain_first = element;
                    if (element > plain_last) plain_last = element;
                }
            }
            first = plain_first;
            last = plain_last;
        } else for (u32 i = 0; i < count; i++) {
            const u32 element = rsx_vertex_element_index(
                refs[i].vertex_id, refs[i].base_index,
                fetch->desc.frequency,
                (plan->divider_mask >> attr) & 1u);
            if (element < first) first = element;
            if (element > last) last = element;
        }

        const u64 prefix = rsx_dsp_resolve_vertex_offset(
            plan->base_offset, fetch->desc.offset);
        const u64 start = prefix + (u64)first * fetch->stride;
        const u64 end =
            prefix + (u64)last * fetch->stride + fetch->elem_size;
        if (start > UINT_MAX || end > 0x100000000ull || end <= start ||
            end - start > UINT_MAX)
            continue;

        const u8* base = plan->guest_ptr(
            plan->guest_user, fetch->desc.location, (u32)start,
            (u32)(end - start));
        if (!base)
            continue;
        fetch->stable_base = base;
        fetch->stable_first = first;
        fetch->stable_last = last;
    }
}

void rsx_vertex_fetch_plan_prepare_range(
    rsx_vertex_fetch_plan* plan, u32 first_elem, u32 count)
{
    if (!plan) return;
    const int plain_nowrap = count && ((first_elem & 0x000FFFFFu) + count <= 0x00100000u);
    const u32 plain_first = first_elem & 0x000FFFFFu;
    const u32 plain_last  = plain_nowrap ? (plain_first + count - 1u) : 0x000FFFFFu;

    for (u32 slot = 0; slot < plan->layout.count; slot++) {
        const u32 attr = plan->layout.attrs[slot];
        rsx_vertex_fetch_attr* fetch = &plan->attr[attr];
        fetch->stable_base = NULL;
        fetch->stable_first = 0;
        fetch->stable_last = 0;
        if (!count || !fetch->desc.type || !fetch->desc.size || !fetch->elem_size)
            continue;

        if (plan->inline_data) {
            const u32 stride =
                plan->inline_stride ? plan->inline_stride : fetch->stride;
            const u32 off = plan->inline_off[attr];
            if (!stride || off + fetch->elem_size > stride)
                continue;
            const u32 verts = plan->inline_bytes / stride;
            if (!verts)
                continue;
            fetch->stride = stride;
            fetch->stable_base = plan->inline_data + off;
            fetch->stable_first = 0;
            fetch->stable_last = verts - 1;
            continue;
        }

        if (!plan->guest_ptr)
            continue;

        u32 first = UINT_MAX;
        u32 last = 0;
        const u32 freq = fetch->desc.frequency;
        const u32 modulo = (plan->divider_mask >> attr) & 1u;
        if (rsx_vertex_freq_plain(freq, modulo) && plain_nowrap) {
            first = plain_first;
            last = plain_last;
        } else if (modulo && freq > 0u && (u64)first_elem + (u64)(count - 1u) <= 0xFFFFFFFFull) {
            if (count >= freq) {
                first = 0u;
                last = freq - 1u;
            } else {
                const u32 r0 = first_elem % freq;
                const u32 r1 = (first_elem + count - 1u) % freq;
                if (r0 <= r1) {
                    first = r0;
                    last = r1;
                } else {
                    first = 0u;
                    last = freq - 1u;
                }
            }
        } else if (!modulo && freq > 1u && (u64)first_elem + (u64)(count - 1u) <= 0xFFFFFFFFull) {
            first = first_elem / freq;
            last = (first_elem + count - 1u) / freq;
        } else {
            for (u32 i = 0; i < count; i++) {
                const u32 element = rsx_vertex_element_index(
                    first_elem + i, 0u, freq, modulo);
                if (element < first) first = element;
                if (element > last) last = element;
            }
        }

        const u64 prefix = rsx_dsp_resolve_vertex_offset(
            plan->base_offset, fetch->desc.offset);
        const u64 start = prefix + (u64)first * fetch->stride;
        const u64 end =
            prefix + (u64)last * fetch->stride + fetch->elem_size;
        if (start > UINT_MAX || end > 0x100000000ull || end <= start ||
            end - start > UINT_MAX)
            continue;

        const u8* base = plan->guest_ptr(
            plan->guest_user, fetch->desc.location, (u32)start,
            (u32)(end - start));
        if (!base)
            continue;
        fetch->stable_base = base;
        fetch->stable_first = first;
        fetch->stable_last = last;
    }
}

/* One attribute of one vertex, exactly as rsx_vertex_fetch_one does it. */
static inline int rsx_vertex_fetch_attr_value(
    const rsx_vertex_fetch_plan* plan, u32 attr,
    const rsx_vertex_ref* ref, float* value)
{
    const rsx_vertex_fetch_attr* fetch = &plan->attr[attr];
    if (!fetch->desc.type || !fetch->desc.size) {
        memcpy(value, fetch->default_value, 16);
        return 1;
    }

    const u32 element = rsx_vertex_element_index(
        ref->vertex_id, ref->base_index, fetch->desc.frequency,
        (plan->divider_mask >> attr) & 1u);
    const u8* source = NULL;
    if (fetch->stable_base &&
        element >= fetch->stable_first && element <= fetch->stable_last) {
        source = fetch->stable_base +
            (u64)(element - fetch->stable_first) * fetch->stride;
    } else if (plan->inline_data) {
        /* An inline draw has no vertex array to fall back to: the array
         * offsets still hold whatever the last ordinary draw bound, and
         * reading them would feed this draw another mesh's vertices.
         * An attribute the stream does not supply gets its default,
         * which is what the hardware feeds. */
        source = NULL;
    } else if (plan->guest_ptr) {
        const u32 offset =
            rsx_dsp_resolve_vertex_offset(plan->base_offset,
                                          fetch->desc.offset) +
            element * fetch->stride;
        source = plan->guest_ptr(
            plan->guest_user, fetch->desc.location, offset,
            fetch->elem_size);
    }

    if (source && rsx_vertex_decode_element(
            fetch->desc.type, fetch->desc.size, source, value))
        return 1;
    if (attr == 0)
        return 0;
    memcpy(value, fetch->default_value, 16);
    return 1;
}

int rsx_vertex_fetch_one(
    const rsx_vertex_fetch_plan* plan, const rsx_vertex_ref* ref, u8* out)
{
    if (!plan || !ref || (!out && plan->layout.stride))
        return 0;
    for (u32 slot = 0; slot < plan->layout.count; slot++)
        if (!rsx_vertex_fetch_attr_value(plan, plan->layout.attrs[slot], ref,
                                   (float*)(out + slot * 16u)))
            return 0;
    return 1;
}

/* The stable-range loop for one attribute and one vertex type: `decode`
 * reads `src` into `v` (pre-set to 0,0,0,1) for components c < n. Elements
 * outside the stable range take the one-vertex path. */
#define RSX_FETCH_LOOP(decode)                                                  \
    for (u32 i = 0; i < count; i++) {                                           \
        float* v = (float*)(out + (size_t)i * stride + slot * 16u);             \
        const u32 element = plain                                               \
            ? ((refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu)          \
            : rsx_vertex_element_index(refs[i].vertex_id, refs[i].base_index,   \
                                       fetch->desc.frequency, modulo);          \
        if (element - first > span) {                                          \
            if (!rsx_vertex_fetch_attr_value(plan, attr, &refs[i], v)) return 0;      \
            continue;                                                           \
        }                                                                       \
        const u8* src = base + (u64)(element - first) * fstride;                \
        v[0] = v[1] = v[2] = 0.0f; v[3] = 1.0f;                                 \
        for (u32 c = 0; c < n; c++) { decode; }                                 \
    }

typedef struct {
    const u8* base;
    u32       attr;
    u32       first;
    u32       span;
    u32       fstride;
    u32       type;
    u32       n;
    u32       frequency;
    u32       modulo;
    int       plain;
    int       use_stable;
    float     defv[4];
} rsx_slot_prep;

static inline void rsx_decode_slot_fast(const rsx_slot_prep* sp, const u8* src, float* v)
{
    const u32 n = sp->n;
    switch (sp->type) {
    case RSX_VTX_TYPE_FLOAT:
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (n == 4u) {
            uint8x16_t raw = vld1q_u8(src);
            vst1q_f32(v, vreinterpretq_f32_u8(vrev32q_u8(raw)));
            return;
        }
        if (n == 2u) {
            static const float kTail01[2] = { 0.0f, 1.0f };
            uint8x8_t raw = vld1_u8(src);
            float32x2_t lo = vreinterpret_f32_u8(vrev32_u8(raw));
            vst1q_f32(v, vcombine_f32(lo, vld1_f32(kTail01)));
            return;
        }
        if (n == 3u) {
            uint8x8_t raw01 = vld1_u8(src);
            u32 w2;
            memcpy(&w2, src + 8u, 4u);
            w2 = __builtin_bswap32(w2);
            float f2;
            memcpy(&f2, &w2, 4u);
            float32x2_t lo = vreinterpret_f32_u8(vrev32_u8(raw01));
            float32x2_t hi = vset_lane_f32(1.0f, vdup_n_f32(f2), 1);
            vst1q_f32(v, vcombine_f32(lo, hi));
            return;
        }
#endif
        v[0] = v[1] = v[2] = 0.0f; v[3] = 1.0f;
        for (u32 c = 0; c < n; c++) {
            u32 w;
            memcpy(&w, src + c * 4u, 4u);
            w = __builtin_bswap32(w);
            memcpy(&v[c], &w, 4u);
        }
        return;
    case RSX_VTX_TYPE_HALF: {
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (n == 4u) {
            float16x4_t f16 = vreinterpret_f16_u8(vrev16_u8(vld1_u8(src)));
            vst1q_f32(v, vcvt_f32_f16(f16));
            return;
        }
        if (n == 3u) {
            u32 h01; u16 h2;
            memcpy(&h01, src, 4u);
            memcpy(&h2, src + 4u, 2u);
            uint16x4_t raw = vreinterpret_u16_u32(vcreate_u32((u64)h01 | ((u64)h2 << 32)));
            uint16x4_t h16 = vreinterpret_u16_u8(vrev16_u8(vreinterpret_u8_u16(raw)));
            h16 = vset_lane_u16(0x3C00u, h16, 3);
            vst1q_f32(v, vcvt_f32_f16(vreinterpret_f16_u16(h16)));
            return;
        }
        if (n == 2u) {
            u32 w;
            memcpy(&w, src, 4u);
            uint16x4_t h16 = vreinterpret_u16_u8(vrev16_u8(vreinterpret_u8_u32(vdup_n_u32(w))));
            h16 = vset_lane_u16(0u, h16, 2);
            h16 = vset_lane_u16(0x3C00u, h16, 3);
            vst1q_f32(v, vcvt_f32_f16(vreinterpret_f16_u16(h16)));
            return;
        }
        uint16_t h[4] = { 0, 0, 0, 0x3C00u };
        for (u32 c = 0; c < n; c++) {
            uint16_t hv;
            memcpy(&hv, src + c * 2u, 2u);
            h[c] = __builtin_bswap16(hv);
        }
        float16x4_t f16;
        memcpy(&f16, h, 8u);
        vst1q_f32(v, vcvt_f32_f16(f16));
        return;
#else
        v[0] = v[1] = v[2] = 0.0f; v[3] = 1.0f;
        for (u32 c = 0; c < n; c++)
            v[c] = rsx_compact_be_f16(src + c * 2u);
        return;
#endif
    }
    case RSX_VTX_TYPE_UNORM8: {
        static const float kInv255 = 1.0f / 255.0f;
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (n == 4u) {
            u32 w;
            memcpy(&w, src, 4u);
            uint16x8_t u16 = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(w)));
            uint32x4_t u32 = vmovl_u16(vget_low_u16(u16));
            vst1q_f32(v, vmulq_n_f32(vcvtq_f32_u32(u32), kInv255));
            return;
        }
        if (n == 3u) {
            u32 w = (u32)src[0] | ((u32)src[1] << 8) | ((u32)src[2] << 16);
            uint16x8_t u16 = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(w)));
            uint32x4_t u32 = vmovl_u16(vget_low_u16(u16));
            float32x4_t fv = vmulq_n_f32(vcvtq_f32_u32(u32), kInv255);
            vst1q_f32(v, vsetq_lane_f32(1.0f, fv, 3));
            return;
        }
#endif
        v[0] = v[1] = v[2] = 0.0f; v[3] = 1.0f;
        for (u32 c = 0; c < n; c++) v[c] = (float)src[c] * kInv255;
        return;
    }
    case RSX_VTX_TYPE_UINT8:
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (n == 4u) {
            u32 w;
            memcpy(&w, src, 4u);
            uint16x8_t u16 = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(w)));
            vst1q_f32(v, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16))));
            return;
        }
        if (n == 3u) {
            u32 w = (u32)src[0] | ((u32)src[1] << 8) | ((u32)src[2] << 16);
            uint16x8_t u16 = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(w)));
            float32x4_t fv = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16)));
            vst1q_f32(v, vsetq_lane_f32(1.0f, fv, 3));
            return;
        }
        if (n == 2u) {
            static const float kTail01[2] = { 0.0f, 1.0f };
            u32 w = (u32)src[0] | ((u32)src[1] << 8);
            uint16x8_t u16 = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(w)));
            float32x4_t fv = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16)));
            vst1q_f32(v, vcombine_f32(vget_low_f32(fv), vld1_f32(kTail01)));
            return;
        }
#endif
        v[0] = v[1] = v[2] = 0.0f; v[3] = 1.0f;
        for (u32 c = 0; c < n; c++) v[c] = (float)src[c];
        return;
    case RSX_VTX_TYPE_CMP32: {
        u32 word;
        memcpy(&word, src, 4u);
        word = __builtin_bswap32(word);
        const s32 ix = ((s32)(word << 21)) >> 21;
        const s32 iy = ((s32)(word << 10)) >> 21;
        const s32 iz = ((s32)word) >> 22;
#if defined(__aarch64__) && defined(__ARM_NEON)
        static const float kCmpScale[4] = { 1.0f / 1023.0f, 1.0f / 1023.0f, 1.0f / 511.0f, 1.0f };
        int32x4_t sv = { ix, iy, iz, 0 };
        float32x4_t fv = vmulq_f32(vcvtq_f32_s32(sv), vld1q_f32(kCmpScale));
        vst1q_f32(v, vsetq_lane_f32(1.0f, fv, 3));
#else
        v[0] = (float)ix * (1.0f / 1023.0f);
        v[1] = (float)iy * (1.0f / 1023.0f);
        v[2] = (float)iz * (1.0f / 511.0f);
        v[3] = 1.0f;
#endif
        return;
    }
    case RSX_VTX_TYPE_SNORM16: {
        static const float kInv32767 = 1.0f / 32767.0f;
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (n == 4u) {
            int16x4_t s16 = vreinterpret_s16_u8(vrev16_u8(vld1_u8(src)));
            vst1q_f32(v, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(s16)), kInv32767));
            return;
        }
        if (n == 3u) {
            u32 h01; u16 h2;
            memcpy(&h01, src, 4u);
            memcpy(&h2, src + 4u, 2u);
            int16x4_t s16 = vreinterpret_s16_u8(vrev16_u8(
                vreinterpret_u8_u32(vcreate_u32((u64)h01 | ((u64)h2 << 32)))));
            float32x4_t fv = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(s16)), kInv32767);
            vst1q_f32(v, vsetq_lane_f32(1.0f, fv, 3));
            return;
        }
        if (n == 2u) {
            static const float kTail01[2] = { 0.0f, 1.0f };
            u32 w;
            memcpy(&w, src, 4u);
            int16x4_t s16 = vreinterpret_s16_u8(vrev16_u8(vreinterpret_u8_u32(vdup_n_u32(w))));
            float32x4_t fv = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(s16)), kInv32767);
            vst1q_f32(v, vcombine_f32(vget_low_f32(fv), vld1_f32(kTail01)));
            return;
        }
#endif
        v[0] = v[1] = v[2] = 0.0f; v[3] = 1.0f;
        for (u32 c = 0; c < n; c++) {
            uint16_t w;
            memcpy(&w, src + c * 2u, 2u);
            v[c] = (float)(s16)__builtin_bswap16(w) * kInv32767;
        }
        return;
    }
    case RSX_VTX_TYPE_SINT16:
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (n == 4u) {
            int16x4_t s16 = vreinterpret_s16_u8(vrev16_u8(vld1_u8(src)));
            vst1q_f32(v, vcvtq_f32_s32(vmovl_s16(s16)));
            return;
        }
        if (n == 3u) {
            u32 h01; u16 h2;
            memcpy(&h01, src, 4u);
            memcpy(&h2, src + 4u, 2u);
            int16x4_t s16 = vreinterpret_s16_u8(vrev16_u8(
                vreinterpret_u8_u32(vcreate_u32((u64)h01 | ((u64)h2 << 32)))));
            vst1q_f32(v, vsetq_lane_f32(1.0f, vcvtq_f32_s32(vmovl_s16(s16)), 3));
            return;
        }
#endif
        v[0] = v[1] = v[2] = 0.0f; v[3] = 1.0f;
        for (u32 c = 0; c < n; c++) {
            uint16_t w;
            memcpy(&w, src + c * 2u, 2u);
            v[c] = (float)(s16)__builtin_bswap16(w);
        }
        return;
    default:
        v[0] = v[1] = v[2] = 0.0f; v[3] = 1.0f;
        return;
    }
}

/* L1-resident slot-outer tile decoder for contiguous runs (0..vcount-1).
 * Caller guarantees src_base..src_base + (vcount-1)*fstride + elem_size is valid. */
static void rsx_decode_slot_contig(
    const rsx_slot_prep* sp, const u8* src_base, u32 vcount,
    u8* dst_base, u32 dst_stride)
{
    const u32 fstride = sp->fstride;
    const u32 n = sp->n;
    const u8* s = src_base;
    u8* d = dst_base;

    switch (sp->type) {
    case RSX_VTX_TYPE_FLOAT:
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (n == 4u) {
            u32 i = 0;
            for (; i + 2u <= vcount; i += 2u, s += (size_t)fstride * 2u, d += (size_t)dst_stride * 2u) {
                if ((i & 7u) == 0u && i + 8u < vcount)
                    __builtin_prefetch(s + (size_t)fstride * 8u, 0, 0);
                uint8x16_t raw0 = vld1q_u8(s);
                uint8x16_t raw1 = vld1q_u8(s + fstride);
                vst1q_f32((float*)d, vreinterpretq_f32_u8(vrev32q_u8(raw0)));
                vst1q_f32((float*)(d + dst_stride), vreinterpretq_f32_u8(vrev32q_u8(raw1)));
            }
            if (i < vcount) {
                uint8x16_t raw = vld1q_u8(s);
                vst1q_f32((float*)d, vreinterpretq_f32_u8(vrev32q_u8(raw)));
            }
            return;
        }
        if (n == 3u) {
            u32 i = 0;
            for (; i + 2u <= vcount; i += 2u, s += (size_t)fstride * 2u, d += (size_t)dst_stride * 2u) {
                if ((i & 7u) == 0u && i + 8u < vcount)
                    __builtin_prefetch(s + (size_t)fstride * 8u, 0, 0);
                const u8* s1 = s + fstride;
                uint8x8_t raw0 = vld1_u8(s);
                uint8x8_t raw1 = vld1_u8(s1);
                u32 w20, w21;
                memcpy(&w20, s + 8u, 4u);
                memcpy(&w21, s1 + 8u, 4u);
                w20 = __builtin_bswap32(w20);
                w21 = __builtin_bswap32(w21);
                float f20, f21;
                memcpy(&f20, &w20, 4u);
                memcpy(&f21, &w21, 4u);
                vst1q_f32((float*)d, vcombine_f32(
                    vreinterpret_f32_u8(vrev32_u8(raw0)),
                    vset_lane_f32(1.0f, vdup_n_f32(f20), 1)));
                vst1q_f32((float*)(d + dst_stride), vcombine_f32(
                    vreinterpret_f32_u8(vrev32_u8(raw1)),
                    vset_lane_f32(1.0f, vdup_n_f32(f21), 1)));
            }
            if (i < vcount) {
                uint8x8_t raw01 = vld1_u8(s);
                u32 w2;
                memcpy(&w2, s + 8u, 4u);
                w2 = __builtin_bswap32(w2);
                float f2;
                memcpy(&f2, &w2, 4u);
                vst1q_f32((float*)d, vcombine_f32(
                    vreinterpret_f32_u8(vrev32_u8(raw01)),
                    vset_lane_f32(1.0f, vdup_n_f32(f2), 1)));
            }
            return;
        }
        if (n == 2u) {
            static const float kTail01[2] = { 0.0f, 1.0f };
            const float32x2_t tail = vld1_f32(kTail01);
            u32 i = 0;
            for (; i + 2u <= vcount; i += 2u, s += (size_t)fstride * 2u, d += (size_t)dst_stride * 2u) {
                if ((i & 7u) == 0u && i + 8u < vcount)
                    __builtin_prefetch(s + (size_t)fstride * 8u, 0, 0);
                uint8x8_t raw0 = vld1_u8(s);
                uint8x8_t raw1 = vld1_u8(s + fstride);
                vst1q_f32((float*)d, vcombine_f32(vreinterpret_f32_u8(vrev32_u8(raw0)), tail));
                vst1q_f32((float*)(d + dst_stride), vcombine_f32(vreinterpret_f32_u8(vrev32_u8(raw1)), tail));
            }
            if (i < vcount) {
                uint8x8_t raw = vld1_u8(s);
                float32x2_t lo = vreinterpret_f32_u8(vrev32_u8(raw));
                vst1q_f32((float*)d, vcombine_f32(lo, tail));
            }
            return;
        }
#endif
        for (u32 i = 0; i < vcount; i++, s += fstride, d += dst_stride) {
            float* v = (float*)d;
            v[0] = v[1] = v[2] = 0.0f; v[3] = 1.0f;
            for (u32 c = 0; c < n; c++) {
                u32 w;
                memcpy(&w, s + c * 4u, 4u);
                w = __builtin_bswap32(w);
                memcpy(&v[c], &w, 4u);
            }
        }
        return;

    case RSX_VTX_TYPE_HALF:
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (n == 4u) {
            u32 i = 0;
            for (; i + 2u <= vcount; i += 2u, s += (size_t)fstride * 2u, d += (size_t)dst_stride * 2u) {
                if ((i & 7u) == 0u && i + 8u < vcount)
                    __builtin_prefetch(s + (size_t)fstride * 8u, 0, 0);
                float16x4_t f0 = vreinterpret_f16_u8(vrev16_u8(vld1_u8(s)));
                float16x4_t f1 = vreinterpret_f16_u8(vrev16_u8(vld1_u8(s + fstride)));
                vst1q_f32((float*)d, vcvt_f32_f16(f0));
                vst1q_f32((float*)(d + dst_stride), vcvt_f32_f16(f1));
            }
            if (i < vcount) {
                float16x4_t f16 = vreinterpret_f16_u8(vrev16_u8(vld1_u8(s)));
                vst1q_f32((float*)d, vcvt_f32_f16(f16));
            }
            return;
        }
        if (n == 3u) {
            u32 i = 0;
            for (; i + 2u <= vcount; i += 2u, s += (size_t)fstride * 2u, d += (size_t)dst_stride * 2u) {
                if ((i & 7u) == 0u && i + 8u < vcount)
                    __builtin_prefetch(s + (size_t)fstride * 8u, 0, 0);
                const u8* s1 = s + fstride;
                u32 h01a, h01b; u16 h2a, h2b;
                memcpy(&h01a, s, 4u); memcpy(&h2a, s + 4u, 2u);
                memcpy(&h01b, s1, 4u); memcpy(&h2b, s1 + 4u, 2u);
                uint16x4_t ha = vreinterpret_u16_u8(vrev16_u8(
                    vreinterpret_u8_u32(vcreate_u32((u64)h01a | ((u64)h2a << 32)))));
                uint16x4_t hb = vreinterpret_u16_u8(vrev16_u8(
                    vreinterpret_u8_u32(vcreate_u32((u64)h01b | ((u64)h2b << 32)))));
                ha = vset_lane_u16(0x3C00u, ha, 3);
                hb = vset_lane_u16(0x3C00u, hb, 3);
                vst1q_f32((float*)d, vcvt_f32_f16(vreinterpret_f16_u16(ha)));
                vst1q_f32((float*)(d + dst_stride), vcvt_f32_f16(vreinterpret_f16_u16(hb)));
            }
            if (i < vcount) {
                u32 h01; u16 h2;
                memcpy(&h01, s, 4u);
                memcpy(&h2, s + 4u, 2u);
                uint16x4_t raw = vreinterpret_u16_u32(vcreate_u32((u64)h01 | ((u64)h2 << 32)));
                uint16x4_t h16 = vreinterpret_u16_u8(vrev16_u8(vreinterpret_u8_u16(raw)));
                h16 = vset_lane_u16(0x3C00u, h16, 3);
                vst1q_f32((float*)d, vcvt_f32_f16(vreinterpret_f16_u16(h16)));
            }
            return;
        }
        if (n == 2u) {
            u32 i = 0;
            for (; i + 2u <= vcount; i += 2u, s += (size_t)fstride * 2u, d += (size_t)dst_stride * 2u) {
                if ((i & 7u) == 0u && i + 8u < vcount)
                    __builtin_prefetch(s + (size_t)fstride * 8u, 0, 0);
                u32 wa, wb;
                memcpy(&wa, s, 4u);
                memcpy(&wb, s + fstride, 4u);
                uint16x4_t ha = vreinterpret_u16_u8(vrev16_u8(vreinterpret_u8_u32(vdup_n_u32(wa))));
                uint16x4_t hb = vreinterpret_u16_u8(vrev16_u8(vreinterpret_u8_u32(vdup_n_u32(wb))));
                ha = vset_lane_u16(0u, ha, 2); ha = vset_lane_u16(0x3C00u, ha, 3);
                hb = vset_lane_u16(0u, hb, 2); hb = vset_lane_u16(0x3C00u, hb, 3);
                vst1q_f32((float*)d, vcvt_f32_f16(vreinterpret_f16_u16(ha)));
                vst1q_f32((float*)(d + dst_stride), vcvt_f32_f16(vreinterpret_f16_u16(hb)));
            }
            if (i < vcount) {
                u32 w;
                memcpy(&w, s, 4u);
                uint16x4_t h16 = vreinterpret_u16_u8(vrev16_u8(vreinterpret_u8_u32(vdup_n_u32(w))));
                h16 = vset_lane_u16(0u, h16, 2);
                h16 = vset_lane_u16(0x3C00u, h16, 3);
                vst1q_f32((float*)d, vcvt_f32_f16(vreinterpret_f16_u16(h16)));
            }
            return;
        }
#endif
        for (u32 i = 0; i < vcount; i++, s += fstride, d += dst_stride)
            rsx_decode_slot_fast(sp, s, (float*)d);
        return;

    case RSX_VTX_TYPE_UNORM8: {
        static const float kInv255 = 1.0f / 255.0f;
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (n == 4u) {
            u32 i = 0;
            for (; i + 2u <= vcount; i += 2u, s += (size_t)fstride * 2u, d += (size_t)dst_stride * 2u) {
                if ((i & 7u) == 0u && i + 8u < vcount)
                    __builtin_prefetch(s + (size_t)fstride * 8u, 0, 0);
                u32 w0, w1;
                memcpy(&w0, s, 4u);
                memcpy(&w1, s + fstride, 4u);
                uint16x8_t u16a = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(w0)));
                uint16x8_t u16b = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(w1)));
                vst1q_f32((float*)d, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16a))), kInv255));
                vst1q_f32((float*)(d + dst_stride), vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16b))), kInv255));
            }
            if (i < vcount) {
                u32 w;
                memcpy(&w, s, 4u);
                uint16x8_t u16 = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(w)));
                uint32x4_t u32 = vmovl_u16(vget_low_u16(u16));
                vst1q_f32((float*)d, vmulq_n_f32(vcvtq_f32_u32(u32), kInv255));
            }
            return;
        }
        if (n == 3u) {
            for (u32 i = 0; i < vcount; i++, s += fstride, d += dst_stride) {
                u32 w = (u32)s[0] | ((u32)s[1] << 8) | ((u32)s[2] << 16);
                uint16x8_t u16 = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(w)));
                uint32x4_t u32 = vmovl_u16(vget_low_u16(u16));
                float32x4_t fv = vmulq_n_f32(vcvtq_f32_u32(u32), kInv255);
                vst1q_f32((float*)d, vsetq_lane_f32(1.0f, fv, 3));
            }
            return;
        }
#endif
        for (u32 i = 0; i < vcount; i++, s += fstride, d += dst_stride) {
            float* v = (float*)d;
            v[0] = v[1] = v[2] = 0.0f; v[3] = 1.0f;
            for (u32 c = 0; c < n; c++) v[c] = (float)s[c] * kInv255;
        }
        return;
    }

    case RSX_VTX_TYPE_UINT8:
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (n == 4u) {
            u32 i = 0;
            for (; i + 2u <= vcount; i += 2u, s += (size_t)fstride * 2u, d += (size_t)dst_stride * 2u) {
                u32 w0, w1;
                memcpy(&w0, s, 4u);
                memcpy(&w1, s + fstride, 4u);
                uint16x8_t u16a = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(w0)));
                uint16x8_t u16b = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(w1)));
                vst1q_f32((float*)d, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16a))));
                vst1q_f32((float*)(d + dst_stride), vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16b))));
            }
            if (i < vcount) {
                u32 w; memcpy(&w, s, 4u);
                uint16x8_t u16 = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(w)));
                vst1q_f32((float*)d, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16))));
            }
            return;
        }
        if (n == 3u) {
            for (u32 i = 0; i < vcount; i++, s += fstride, d += dst_stride) {
                u32 w = (u32)s[0] | ((u32)s[1] << 8) | ((u32)s[2] << 16);
                uint16x8_t u16 = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(w)));
                float32x4_t fv = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16)));
                vst1q_f32((float*)d, vsetq_lane_f32(1.0f, fv, 3));
            }
            return;
        }
#endif
        for (u32 i = 0; i < vcount; i++, s += fstride, d += dst_stride)
            rsx_decode_slot_fast(sp, s, (float*)d);
        return;

    case RSX_VTX_TYPE_CMP32:
        for (u32 i = 0; i < vcount; i++, s += fstride, d += dst_stride)
            rsx_decode_slot_fast(sp, s, (float*)d);
        return;

    case RSX_VTX_TYPE_SNORM16: {
        static const float kInv32767 = 1.0f / 32767.0f;
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (n == 4u) {
            u32 i = 0;
            for (; i + 2u <= vcount; i += 2u, s += (size_t)fstride * 2u, d += (size_t)dst_stride * 2u) {
                if ((i & 7u) == 0u && i + 8u < vcount)
                    __builtin_prefetch(s + (size_t)fstride * 8u, 0, 0);
                int16x4_t s16a = vreinterpret_s16_u8(vrev16_u8(vld1_u8(s)));
                int16x4_t s16b = vreinterpret_s16_u8(vrev16_u8(vld1_u8(s + fstride)));
                vst1q_f32((float*)d, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(s16a)), kInv32767));
                vst1q_f32((float*)(d + dst_stride), vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(s16b)), kInv32767));
            }
            if (i < vcount) {
                int16x4_t s16 = vreinterpret_s16_u8(vrev16_u8(vld1_u8(s)));
                vst1q_f32((float*)d, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(s16)), kInv32767));
            }
            return;
        }
        if (n == 3u) {
            u32 i = 0;
            for (; i + 2u <= vcount; i += 2u, s += (size_t)fstride * 2u, d += (size_t)dst_stride * 2u) {
                if ((i & 7u) == 0u && i + 8u < vcount)
                    __builtin_prefetch(s + (size_t)fstride * 8u, 0, 0);
                const u8* s1 = s + fstride;
                u32 h01a, h01b; u16 h2a, h2b;
                memcpy(&h01a, s, 4u); memcpy(&h2a, s + 4u, 2u);
                memcpy(&h01b, s1, 4u); memcpy(&h2b, s1 + 4u, 2u);
                int16x4_t s16a = vreinterpret_s16_u8(vrev16_u8(
                    vreinterpret_u8_u32(vcreate_u32((u64)h01a | ((u64)h2a << 32)))));
                int16x4_t s16b = vreinterpret_s16_u8(vrev16_u8(
                    vreinterpret_u8_u32(vcreate_u32((u64)h01b | ((u64)h2b << 32)))));
                float32x4_t fva = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(s16a)), kInv32767);
                float32x4_t fvb = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(s16b)), kInv32767);
                vst1q_f32((float*)d, vsetq_lane_f32(1.0f, fva, 3));
                vst1q_f32((float*)(d + dst_stride), vsetq_lane_f32(1.0f, fvb, 3));
            }
            if (i < vcount) {
                u32 h01; u16 h2;
                memcpy(&h01, s, 4u);
                memcpy(&h2, s + 4u, 2u);
                int16x4_t s16 = vreinterpret_s16_u8(vrev16_u8(
                    vreinterpret_u8_u32(vcreate_u32((u64)h01 | ((u64)h2 << 32)))));
                float32x4_t fv = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(s16)), kInv32767);
                vst1q_f32((float*)d, vsetq_lane_f32(1.0f, fv, 3));
            }
            return;
        }
        if (n == 2u) {
            static const float kTail01[2] = { 0.0f, 1.0f };
            const float32x2_t tail = vld1_f32(kTail01);
            for (u32 i = 0; i < vcount; i++, s += fstride, d += dst_stride) {
                u32 w;
                memcpy(&w, s, 4u);
                int16x4_t s16 = vreinterpret_s16_u8(vrev16_u8(vreinterpret_u8_u32(vdup_n_u32(w))));
                float32x4_t fv = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(s16)), kInv32767);
                vst1q_f32((float*)d, vcombine_f32(vget_low_f32(fv), tail));
            }
            return;
        }
#endif
        for (u32 i = 0; i < vcount; i++, s += fstride, d += dst_stride)
            rsx_decode_slot_fast(sp, s, (float*)d);
        return;
    }

    case RSX_VTX_TYPE_SINT16:
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (n == 4u) {
            for (u32 i = 0; i < vcount; i++, s += fstride, d += dst_stride) {
                int16x4_t s16 = vreinterpret_s16_u8(vrev16_u8(vld1_u8(s)));
                vst1q_f32((float*)d, vcvtq_f32_s32(vmovl_s16(s16)));
            }
            return;
        }
        if (n == 3u) {
            for (u32 i = 0; i < vcount; i++, s += fstride, d += dst_stride) {
                u32 h01; u16 h2;
                memcpy(&h01, s, 4u);
                memcpy(&h2, s + 4u, 2u);
                int16x4_t s16 = vreinterpret_s16_u8(vrev16_u8(
                    vreinterpret_u8_u32(vcreate_u32((u64)h01 | ((u64)h2 << 32)))));
                vst1q_f32((float*)d, vsetq_lane_f32(1.0f, vcvtq_f32_s32(vmovl_s16(s16)), 3));
            }
            return;
        }
#endif
        for (u32 i = 0; i < vcount; i++, s += fstride, d += dst_stride)
            rsx_decode_slot_fast(sp, s, (float*)d);
        return;

    default:
        for (u32 i = 0; i < vcount; i++, s += fstride, d += dst_stride)
            rsx_decode_slot_fast(sp, s, (float*)d);
        return;
    }
}

/* L1-resident slot-outer tile decoder for indexed plain runs where every
 * element index in `elems[0..vcount-1]` is verified in [sp->first, sp->first + sp->span]. */
static void rsx_decode_slot_indexed(
    const rsx_slot_prep* sp, const u32* elems, u32 vcount,
    u8* dst_base, u32 dst_stride)
{
    const u8* base = sp->base;
    const u32 first = sp->first;
    const u32 fstride = sp->fstride;
    const u32 n = sp->n;
    u8* d = dst_base;

    switch (sp->type) {
    case RSX_VTX_TYPE_FLOAT:
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (n == 4u) {
            for (u32 i = 0; i < vcount; i++, d += dst_stride) {
                if (i + 4u < vcount)
                    __builtin_prefetch(base + (u64)(elems[i + 4u] - first) * fstride, 0, 0);
                const u8* s = base + (u64)(elems[i] - first) * fstride;
                vst1q_f32((float*)d, vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(s))));
            }
            return;
        }
        if (n == 3u) {
            for (u32 i = 0; i < vcount; i++, d += dst_stride) {
                if (i + 4u < vcount)
                    __builtin_prefetch(base + (u64)(elems[i + 4u] - first) * fstride, 0, 0);
                const u8* s = base + (u64)(elems[i] - first) * fstride;
                uint8x8_t raw01 = vld1_u8(s);
                u32 w2;
                memcpy(&w2, s + 8u, 4u);
                w2 = __builtin_bswap32(w2);
                float f2;
                memcpy(&f2, &w2, 4u);
                float32x2_t lo = vreinterpret_f32_u8(vrev32_u8(raw01));
                float32x2_t hi = vset_lane_f32(1.0f, vdup_n_f32(f2), 1);
                vst1q_f32((float*)d, vcombine_f32(lo, hi));
            }
            return;
        }
        if (n == 2u) {
            static const float kTail01[2] = { 0.0f, 1.0f };
            const float32x2_t tail = vld1_f32(kTail01);
            for (u32 i = 0; i < vcount; i++, d += dst_stride) {
                if (i + 4u < vcount)
                    __builtin_prefetch(base + (u64)(elems[i + 4u] - first) * fstride, 0, 0);
                const u8* s = base + (u64)(elems[i] - first) * fstride;
                float32x2_t lo = vreinterpret_f32_u8(vrev32_u8(vld1_u8(s)));
                vst1q_f32((float*)d, vcombine_f32(lo, tail));
            }
            return;
        }
#endif
        for (u32 i = 0; i < vcount; i++, d += dst_stride) {
            const u8* s = base + (u64)(elems[i] - first) * fstride;
            float* v = (float*)d;
            v[0] = v[1] = v[2] = 0.0f; v[3] = 1.0f;
            for (u32 c = 0; c < n; c++) {
                u32 w;
                memcpy(&w, s + c * 4u, 4u);
                w = __builtin_bswap32(w);
                memcpy(&v[c], &w, 4u);
            }
        }
        return;

    case RSX_VTX_TYPE_HALF:
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (n == 4u) {
            for (u32 i = 0; i < vcount; i++, d += dst_stride) {
                const u8* s = base + (u64)(elems[i] - first) * fstride;
                float16x4_t f16 = vreinterpret_f16_u8(vrev16_u8(vld1_u8(s)));
                vst1q_f32((float*)d, vcvt_f32_f16(f16));
            }
            return;
        }
        if (n == 3u) {
            for (u32 i = 0; i < vcount; i++, d += dst_stride) {
                const u8* s = base + (u64)(elems[i] - first) * fstride;
                u32 h01; u16 h2;
                memcpy(&h01, s, 4u);
                memcpy(&h2, s + 4u, 2u);
                uint16x4_t raw = vreinterpret_u16_u32(vcreate_u32((u64)h01 | ((u64)h2 << 32)));
                uint16x4_t h16 = vreinterpret_u16_u8(vrev16_u8(vreinterpret_u8_u16(raw)));
                h16 = vset_lane_u16(0x3C00u, h16, 3);
                vst1q_f32((float*)d, vcvt_f32_f16(vreinterpret_f16_u16(h16)));
            }
            return;
        }
        if (n == 2u) {
            for (u32 i = 0; i < vcount; i++, d += dst_stride) {
                const u8* s = base + (u64)(elems[i] - first) * fstride;
                u32 w;
                memcpy(&w, s, 4u);
                uint16x4_t h16 = vreinterpret_u16_u8(vrev16_u8(vreinterpret_u8_u32(vdup_n_u32(w))));
                h16 = vset_lane_u16(0u, h16, 2);
                h16 = vset_lane_u16(0x3C00u, h16, 3);
                vst1q_f32((float*)d, vcvt_f32_f16(vreinterpret_f16_u16(h16)));
            }
            return;
        }
#endif
        for (u32 i = 0; i < vcount; i++, d += dst_stride)
            rsx_decode_slot_fast(sp, base + (u64)(elems[i] - first) * fstride, (float*)d);
        return;

    case RSX_VTX_TYPE_UNORM8: {
        static const float kInv255 = 1.0f / 255.0f;
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (n == 4u) {
            for (u32 i = 0; i < vcount; i++, d += dst_stride) {
                if (i + 4u < vcount)
                    __builtin_prefetch(base + (u64)(elems[i + 4u] - first) * fstride, 0, 0);
                const u8* s = base + (u64)(elems[i] - first) * fstride;
                u32 w;
                memcpy(&w, s, 4u);
                uint16x8_t u16 = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(w)));
                uint32x4_t u32 = vmovl_u16(vget_low_u16(u16));
                vst1q_f32((float*)d, vmulq_n_f32(vcvtq_f32_u32(u32), kInv255));
            }
            return;
        }
        if (n == 3u) {
            for (u32 i = 0; i < vcount; i++, d += dst_stride) {
                const u8* s = base + (u64)(elems[i] - first) * fstride;
                u32 w = (u32)s[0] | ((u32)s[1] << 8) | ((u32)s[2] << 16);
                uint16x8_t u16 = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(w)));
                uint32x4_t u32 = vmovl_u16(vget_low_u16(u16));
                float32x4_t fv = vmulq_n_f32(vcvtq_f32_u32(u32), kInv255);
                vst1q_f32((float*)d, vsetq_lane_f32(1.0f, fv, 3));
            }
            return;
        }
#endif
        for (u32 i = 0; i < vcount; i++, d += dst_stride) {
            const u8* s = base + (u64)(elems[i] - first) * fstride;
            float* v = (float*)d;
            v[0] = v[1] = v[2] = 0.0f; v[3] = 1.0f;
            for (u32 c = 0; c < n; c++) v[c] = (float)s[c] * kInv255;
        }
        return;
    }

    case RSX_VTX_TYPE_SNORM16: {
        static const float kInv32767 = 1.0f / 32767.0f;
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (n == 4u) {
            for (u32 i = 0; i < vcount; i++, d += dst_stride) {
                if (i + 4u < vcount)
                    __builtin_prefetch(base + (u64)(elems[i + 4u] - first) * fstride, 0, 0);
                const u8* s = base + (u64)(elems[i] - first) * fstride;
                int16x4_t s16 = vreinterpret_s16_u8(vrev16_u8(vld1_u8(s)));
                vst1q_f32((float*)d, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(s16)), kInv32767));
            }
            return;
        }
        if (n == 3u) {
            for (u32 i = 0; i < vcount; i++, d += dst_stride) {
                if (i + 4u < vcount)
                    __builtin_prefetch(base + (u64)(elems[i + 4u] - first) * fstride, 0, 0);
                const u8* s = base + (u64)(elems[i] - first) * fstride;
                u32 h01; u16 h2;
                memcpy(&h01, s, 4u);
                memcpy(&h2, s + 4u, 2u);
                int16x4_t s16 = vreinterpret_s16_u8(vrev16_u8(
                    vreinterpret_u8_u32(vcreate_u32((u64)h01 | ((u64)h2 << 32)))));
                float32x4_t fv = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(s16)), kInv32767);
                vst1q_f32((float*)d, vsetq_lane_f32(1.0f, fv, 3));
            }
            return;
        }
        if (n == 2u) {
            static const float kTail01[2] = { 0.0f, 1.0f };
            const float32x2_t tail = vld1_f32(kTail01);
            for (u32 i = 0; i < vcount; i++, d += dst_stride) {
                const u8* s = base + (u64)(elems[i] - first) * fstride;
                u32 w;
                memcpy(&w, s, 4u);
                int16x4_t s16 = vreinterpret_s16_u8(vrev16_u8(vreinterpret_u8_u32(vdup_n_u32(w))));
                float32x4_t fv = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(s16)), kInv32767);
                vst1q_f32((float*)d, vcombine_f32(vget_low_f32(fv), tail));
            }
            return;
        }
#endif
        for (u32 i = 0; i < vcount; i++, d += dst_stride)
            rsx_decode_slot_fast(sp, base + (u64)(elems[i] - first) * fstride, (float*)d);
        return;
    }

    case RSX_VTX_TYPE_SINT16:
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (n == 4u) {
            for (u32 i = 0; i < vcount; i++, d += dst_stride) {
                const u8* s = base + (u64)(elems[i] - first) * fstride;
                int16x4_t s16 = vreinterpret_s16_u8(vrev16_u8(vld1_u8(s)));
                vst1q_f32((float*)d, vcvtq_f32_s32(vmovl_s16(s16)));
            }
            return;
        }
        if (n == 3u) {
            for (u32 i = 0; i < vcount; i++, d += dst_stride) {
                const u8* s = base + (u64)(elems[i] - first) * fstride;
                u32 h01; u16 h2;
                memcpy(&h01, s, 4u);
                memcpy(&h2, s + 4u, 2u);
                int16x4_t s16 = vreinterpret_s16_u8(vrev16_u8(
                    vreinterpret_u8_u32(vcreate_u32((u64)h01 | ((u64)h2 << 32)))));
                vst1q_f32((float*)d, vsetq_lane_f32(1.0f, vcvtq_f32_s32(vmovl_s16(s16)), 3));
            }
            return;
        }
#endif
        for (u32 i = 0; i < vcount; i++, d += dst_stride)
            rsx_decode_slot_fast(sp, base + (u64)(elems[i] - first) * fstride, (float*)d);
        return;

    default:
        if (sp->type == RSX_VTX_TYPE_UINT8) {
#if defined(__aarch64__) && defined(__ARM_NEON)
            if (n == 4u) {
                for (u32 i = 0; i < vcount; i++, d += dst_stride) {
                    if (i + 4u < vcount)
                        __builtin_prefetch(base + (u64)(elems[i + 4u] - first) * fstride, 0, 0);
                    const u8* s = base + (u64)(elems[i] - first) * fstride;
                    u32 w; memcpy(&w, s, 4u);
                    uint16x8_t u16 = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(w)));
                    vst1q_f32((float*)d, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16))));
                }
                return;
            }
#endif
        }
        for (u32 i = 0; i < vcount; i++, d += dst_stride)
            rsx_decode_slot_fast(sp, base + (u64)(elems[i] - first) * fstride, (float*)d);
        return;
    }
}

#define RSX_VTX_TILE 512u

#if defined(__aarch64__) && defined(__ARM_NEON)
static inline float32x4_t rsx_neon_f4(const u8* s)
{
    return vreinterpretq_f32_u8(vrev32q_u8(vld1q_u8(s)));
}
static inline float32x4_t rsx_neon_f3(const u8* s)
{
    uint8x8_t raw01 = vld1_u8(s);
    u32 w2;
    memcpy(&w2, s + 8u, 4u);
    w2 = __builtin_bswap32(w2);
    float f2;
    memcpy(&f2, &w2, 4u);
    return vcombine_f32(vreinterpret_f32_u8(vrev32_u8(raw01)),
                        vset_lane_f32(1.0f, vdup_n_f32(f2), 1));
}
static inline float32x4_t rsx_neon_f2(const u8* s)
{
    static const float kTail01[2] = { 0.0f, 1.0f };
    return vcombine_f32(vreinterpret_f32_u8(vrev32_u8(vld1_u8(s))), vld1_f32(kTail01));
}
static inline float32x4_t rsx_neon_h4(const u8* s)
{
    return vcvt_f32_f16(vreinterpret_f16_u8(vrev16_u8(vld1_u8(s))));
}
static inline float32x4_t rsx_neon_h3(const u8* s)
{
    u32 h01; u16 h2;
    memcpy(&h01, s, 4u);
    memcpy(&h2, s + 4u, 2u);
    uint16x4_t h16 = vreinterpret_u16_u8(vrev16_u8(
        vreinterpret_u8_u32(vcreate_u32((u64)h01 | ((u64)h2 << 32)))));
    return vcvt_f32_f16(vreinterpret_f16_u16(vset_lane_u16(0x3C00u, h16, 3)));
}
static inline float32x4_t rsx_neon_h2(const u8* s)
{
    u32 w;
    memcpy(&w, s, 4u);
    uint16x4_t h16 = vreinterpret_u16_u8(vrev16_u8(vreinterpret_u8_u32(vdup_n_u32(w))));
    h16 = vset_lane_u16(0u, h16, 2);
    h16 = vset_lane_u16(0x3C00u, h16, 3);
    return vcvt_f32_f16(vreinterpret_f16_u16(h16));
}
static inline float32x4_t rsx_neon_u8n4(const u8* s)
{
    u32 w;
    memcpy(&w, s, 4u);
    uint16x8_t u16 = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(w)));
    return vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16))), 1.0f / 255.0f);
}
static inline float32x4_t rsx_neon_cmp32(const u8* s)
{
    static const float kCmpScale[4] = { 1.0f / 1023.0f, 1.0f / 1023.0f, 1.0f / 511.0f, 1.0f };
    u32 word;
    memcpy(&word, s, 4u);
    word = __builtin_bswap32(word);
    int32x4_t sv = { ((s32)(word << 21)) >> 21, ((s32)(word << 10)) >> 21, ((s32)word) >> 22, 0 };
    return vsetq_lane_f32(1.0f, vmulq_f32(vcvtq_f32_s32(sv), vld1q_f32(kCmpScale)), 3);
}
static inline float32x4_t rsx_neon_u8_4(const u8* s)
{
    u32 w;
    memcpy(&w, s, 4u);
    uint16x8_t u16 = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(w)));
    return vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16)));
}
static inline float32x4_t rsx_neon_s16n3(const u8* s)
{
    u32 h01; u16 h2;
    memcpy(&h01, s, 4u);
    memcpy(&h2, s + 4u, 2u);
    int16x4_t s16 = vreinterpret_s16_u8(vrev16_u8(
        vreinterpret_u8_u32(vcreate_u32((u64)h01 | ((u64)h2 << 32)))));
    float32x4_t fv = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(s16)), 1.0f / 32767.0f);
    return vsetq_lane_f32(1.0f, fv, 3);
}
static inline float32x4_t rsx_neon_s16n4(const u8* s)
{
    int16x4_t s16 = vreinterpret_s16_u8(vrev16_u8(vld1_u8(s)));
    return vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(s16)), 1.0f / 32767.0f);
}
static inline float32x4_t rsx_neon_s16n2(const u8* s)
{
    static const float kTail01[2] = { 0.0f, 1.0f };
    u32 w;
    memcpy(&w, s, 4u);
    int16x4_t s16 = vreinterpret_s16_u8(vrev16_u8(vreinterpret_u8_u32(vdup_n_u32(w))));
    float32x4_t fv = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(s16)), 1.0f / 32767.0f);
    return vcombine_f32(vget_low_f32(fv), vld1_f32(kTail01));
}
static inline float32x4_t rsx_neon_s16_3(const u8* s)
{
    u32 h01; u16 h2;
    memcpy(&h01, s, 4u);
    memcpy(&h2, s + 4u, 2u);
    int16x4_t s16 = vreinterpret_s16_u8(vrev16_u8(
        vreinterpret_u8_u32(vcreate_u32((u64)h01 | ((u64)h2 << 32)))));
    return vsetq_lane_f32(1.0f, vcvtq_f32_s32(vmovl_s16(s16)), 3);
}
static inline float32x4_t rsx_neon_s16_4(const u8* s)
{
    int16x4_t s16 = vreinterpret_s16_u8(vrev16_u8(vld1_u8(s)));
    return vcvtq_f32_s32(vmovl_s16(s16));
}
static inline float32x4_t rsx_neon_f1(const u8* s)
{
    u32 w;
    memcpy(&w, s, 4u);
    w = __builtin_bswap32(w);
    float f;
    memcpy(&f, &w, 4u);
    float32x4_t r = { f, 0.0f, 0.0f, 1.0f };
    return r;
}
#endif

static inline void rsx_wc_stream_copy(u8* dst, const u8* src, size_t bytes)
{
#if defined(__aarch64__) && defined(__ARM_NEON)
    size_t i = 0;
    for (; i + 64u <= bytes; i += 64u) {
        const uint8x16_t v0 = vld1q_u8(src + i);
        const uint8x16_t v1 = vld1q_u8(src + i + 16u);
        const uint8x16_t v2 = vld1q_u8(src + i + 32u);
        const uint8x16_t v3 = vld1q_u8(src + i + 48u);
        vst1q_u8(dst + i, v0);
        vst1q_u8(dst + i + 16u, v1);
        vst1q_u8(dst + i + 32u, v2);
        vst1q_u8(dst + i + 48u, v3);
    }
    for (; i + 16u <= bytes; i += 16u) {
        vst1q_u8(dst + i, vld1q_u8(src + i));
    }
    if (i < bytes)
        memcpy(dst + i, src + i, bytes - i);
#else
    memcpy(dst, src, bytes);
#endif
}

static int rsx_vertex_fetch_range_impl(
    const rsx_vertex_fetch_plan* plan, u32 first_elem, u32 count,
    u8* out, u8* tile_buf, u32 tile_cap)
{
    if (!plan || (!out && plan->layout.stride && count))
        return 0;
    const u32 stride = plan->layout.stride;
    const u32 nslots = plan->layout.count;
    if (!count || !nslots) return 1;

    rsx_slot_prep prep[RSX_DSP_NUM_VERTEX_ATTR];
    for (u32 slot = 0; slot < nslots; slot++) {
        const u32 attr = plan->layout.attrs[slot];
        const rsx_vertex_fetch_attr* fetch = &plan->attr[attr];
        rsx_slot_prep* sp = &prep[slot];
        sp->attr = attr;
        sp->base = fetch->stable_base;
        sp->first = fetch->stable_first;
        sp->span = fetch->stable_last - fetch->stable_first;
        sp->fstride = fetch->stride;
        sp->type = fetch->desc.type;
        sp->n = fetch->desc.size < 4u ? fetch->desc.size : 4u;
        sp->frequency = fetch->desc.frequency;
        sp->modulo = (plan->divider_mask >> attr) & 1u;
        sp->plain = rsx_vertex_freq_plain(sp->frequency, sp->modulo);
        sp->use_stable = (sp->base != NULL && sp->type && fetch->desc.size &&
                          sp->type >= RSX_VTX_TYPE_SNORM16 &&
                          sp->type <= RSX_VTX_TYPE_UINT8);
        memcpy(sp->defv, fetch->default_value, 16u);
    }

    for (u32 t0 = 0; t0 < count; t0 += tile_cap) {
        const u32 tile_n = (count - t0 < tile_cap) ? (count - t0) : tile_cap;
        u8* tile_out = tile_buf ? tile_buf : (out + (size_t)t0 * stride);
        const u32 el0_raw = first_elem + t0;
        const u32 el0 = el0_raw & 0x000FFFFFu;
        const int tile_nowrap = (el0 + tile_n <= 0x00100000u);

        for (u32 slot = 0; slot < nslots; slot++) {
            const rsx_slot_prep* sp = &prep[slot];
            u8* slot_out = tile_out + slot * 16u;
            if (!sp->type || !sp->n) {
                for (u32 i = 0; i < tile_n; i++, slot_out += stride)
                    memcpy(slot_out, sp->defv, 16u);
                continue;
            }
            if (sp->use_stable && sp->plain && tile_nowrap &&
                el0 >= sp->first && (el0 - sp->first) + tile_n - 1u <= sp->span) {
                rsx_decode_slot_contig(
                    sp, sp->base + (u64)(el0 - sp->first) * sp->fstride,
                    tile_n, slot_out, stride);
                continue;
            }
            for (u32 i = 0; i < tile_n; i++, slot_out += stride) {
                rsx_vertex_ref ref = { el0_raw + i, 0u };
                if (!sp->use_stable) {
                    if (!rsx_vertex_fetch_attr_value(plan, sp->attr, &ref, (float*)slot_out))
                        return 0;
                    continue;
                }
                const u32 element = sp->plain
                    ? ((el0_raw + i) & 0x000FFFFFu)
                    : rsx_vertex_element_index(ref.vertex_id, 0u, sp->frequency, sp->modulo);
                if (element - sp->first > sp->span) {
                    if (!rsx_vertex_fetch_attr_value(plan, sp->attr, &ref, (float*)slot_out))
                        return 0;
                    continue;
                }
                rsx_decode_slot_fast(
                    sp, sp->base + (u64)(element - sp->first) * sp->fstride,
                    (float*)slot_out);
            }
        }
        if (tile_buf && stride)
            rsx_wc_stream_copy(out + (size_t)t0 * stride, tile_buf, (size_t)tile_n * stride);
    }
    return 1;
}

int rsx_vertex_fetch_range(
    const rsx_vertex_fetch_plan* plan, u32 first_elem, u32 count,
    u8* out)
{
    return rsx_vertex_fetch_range_impl(plan, first_elem, count, out, NULL, RSX_VTX_TILE);
}

int rsx_vertex_fetch_range_wc(
    const rsx_vertex_fetch_plan* plan, u32 first_elem, u32 count,
    u8* out)
{
    if (!plan)
        return 0;
    const u32 stride = plan->layout.stride;
    const u32 nslots = plan->layout.count;
    if (!count || !nslots)
        return rsx_vertex_fetch_range_impl(plan, first_elem, count, out, NULL, RSX_VTX_TILE);
    if (!out && stride)
        return 0;
    const u32 el0 = first_elem & 0x000FFFFFu;
    if (stride && nslots <= RSX_DSP_NUM_VERTEX_ATTR && el0 + count <= 0x00100000u) {
        rsx_slot_prep prep[RSX_DSP_NUM_VERTEX_ATTR];
        const u8* src_ptr[RSX_DSP_NUM_VERTEX_ATTR];
        int all_plain_stable = 1;
        int all_f4_packed = (stride == nslots * 16u);
        for (u32 slot = 0; slot < nslots; slot++) {
            const u32 attr = plan->layout.attrs[slot];
            const rsx_vertex_fetch_attr* fetch = &plan->attr[attr];
            rsx_slot_prep* sp = &prep[slot];
            sp->attr = attr;
            sp->base = fetch->stable_base;
            sp->first = fetch->stable_first;
            sp->span = fetch->stable_last - fetch->stable_first;
            sp->fstride = fetch->stride;
            sp->type = fetch->desc.type;
            sp->n = fetch->desc.size < 4u ? fetch->desc.size : 4u;
            sp->frequency = fetch->desc.frequency;
            sp->modulo = (plan->divider_mask >> attr) & 1u;
            sp->plain = rsx_vertex_freq_plain(sp->frequency, sp->modulo);
            sp->use_stable = (sp->base != NULL && sp->type && fetch->desc.size &&
                              sp->type >= RSX_VTX_TYPE_SNORM16 &&
                              sp->type <= RSX_VTX_TYPE_UINT8);
            memcpy(sp->defv, fetch->default_value, 16u);
            if (!sp->type || !sp->n) {
                all_f4_packed = 0;
                src_ptr[slot] = NULL;
                continue;
            }
            if (!(sp->use_stable && sp->plain &&
                  el0 >= sp->first && (el0 - sp->first) + count - 1u <= sp->span)) {
                all_plain_stable = 0;
                all_f4_packed = 0;
                break;
            }
            src_ptr[slot] = sp->base + (u64)(el0 - sp->first) * sp->fstride;
            if (sp->type != RSX_VTX_TYPE_FLOAT || sp->n != 4u ||
                sp->fstride != stride || src_ptr[slot] != src_ptr[0] + (size_t)slot * 16u) {
                all_f4_packed = 0;
            }
        }
        if (all_plain_stable && all_f4_packed) {
#if defined(__aarch64__) && defined(__ARM_NEON)
            const u8* s = src_ptr[0];
            const size_t total_bytes = (size_t)count * stride;
            size_t b = 0;
            for (; b + 64u <= total_bytes; b += 64u) {
                if ((b & 255u) == 0u && b + 512u <= total_bytes)
                    __builtin_prefetch(s + b + 512u, 0, 0);
                const uint8x16_t v0 = vrev32q_u8(vld1q_u8(s + b));
                const uint8x16_t v1 = vrev32q_u8(vld1q_u8(s + b + 16u));
                const uint8x16_t v2 = vrev32q_u8(vld1q_u8(s + b + 32u));
                const uint8x16_t v3 = vrev32q_u8(vld1q_u8(s + b + 48u));
                vst1q_u8(out + b, v0);
                vst1q_u8(out + b + 16u, v1);
                vst1q_u8(out + b + 32u, v2);
                vst1q_u8(out + b + 48u, v3);
            }
            for (; b + 16u <= total_bytes; b += 16u) {
                vst1q_u8(out + b, vrev32q_u8(vld1q_u8(s + b)));
            }
            return 1;
#else
            rsx_decode_slot_contig(&prep[0], src_ptr[0], count * nslots, out, 16u);
            return 1;
#endif
        }
        if (all_plain_stable && nslots == 1u && src_ptr[0]) {
            rsx_decode_slot_contig(&prep[0], src_ptr[0], count, out, stride);
            return 1;
        }
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (all_plain_stable && stride == nslots * 16u) {
            const u32 k0 = (!prep[0].type || !prep[0].n) ? 0u : ((prep[0].type << 4) | prep[0].n);
            const u32 k1 = (nslots > 1u && prep[1].type && prep[1].n) ? ((prep[1].type << 4) | prep[1].n) : 0u;
            const u32 k2 = (nslots > 2u && prep[2].type && prep[2].n) ? ((prep[2].type << 4) | prep[2].n) : 0u;
            const u32 k3 = (nslots > 3u && prep[3].type && prep[3].n) ? ((prep[3].type << 4) | prep[3].n) : 0u;
            const u8* s0 = src_ptr[0];
            const u8* s1 = (nslots > 1u) ? src_ptr[1] : NULL;
            const u8* s2 = (nslots > 2u) ? src_ptr[2] : NULL;
            const u8* s3 = (nslots > 3u) ? src_ptr[3] : NULL;
            const u32 fs0 = prep[0].fstride;
            const u32 fs1 = (nslots > 1u) ? prep[1].fstride : 0u;
            const u32 fs2 = (nslots > 2u) ? prep[2].fstride : 0u;
            const u32 fs3 = (nslots > 3u) ? prep[3].fstride : 0u;
            float* __restrict d = (float* __restrict)__builtin_assume_aligned(out, 16);
            #define K_CONST 0u
            #define K_F1 ((RSX_VTX_TYPE_FLOAT << 4) | 1u)
            #define K_F2 ((RSX_VTX_TYPE_FLOAT << 4) | 2u)
            #define K_F3 ((RSX_VTX_TYPE_FLOAT << 4) | 3u)
            #define K_F4 ((RSX_VTX_TYPE_FLOAT << 4) | 4u)
            #define K_H2 ((RSX_VTX_TYPE_HALF << 4) | 2u)
            #define K_H3 ((RSX_VTX_TYPE_HALF << 4) | 3u)
            #define K_H4 ((RSX_VTX_TYPE_HALF << 4) | 4u)
            #define K_U8N4 ((RSX_VTX_TYPE_UNORM8 << 4) | 4u)
            #define K_U8_4 ((RSX_VTX_TYPE_UINT8 << 4) | 4u)
            #define K_S16N2 ((RSX_VTX_TYPE_SNORM16 << 4) | 2u)
            #define K_S16N3 ((RSX_VTX_TYPE_SNORM16 << 4) | 3u)
            #define K_S16N4 ((RSX_VTX_TYPE_SNORM16 << 4) | 4u)
            #define K_S16_3 ((RSX_VTX_TYPE_SINT16 << 4) | 3u)
            #define K_S16_4 ((RSX_VTX_TYPE_SINT16 << 4) | 4u)
            #define K_CMP32 ((RSX_VTX_TYPE_CMP32 << 4) | 1u)
            #define K_CMP32_4 ((RSX_VTX_TYPE_CMP32 << 4) | 4u)
            #define RSX_WC_LOOP2(FN0, FN1) do { \
                u32 i = 0; \
                for (; i + 4u <= count; i += 4u, s0 += (size_t)fs0 * 4u, s1 += (size_t)fs1 * 4u, d += 32u) { \
                    if (i + 16u < count) { \
                        __builtin_prefetch(s0 + (size_t)fs0 * 16u, 0, 0); \
                        if (fs1 != fs0 || (size_t)(s1 > s0 ? s1 - s0 : s0 - s1) >= 64u) \
                            __builtin_prefetch(s1 + (size_t)fs1 * 16u, 0, 0); \
                    } \
                    const float32x4_t a0 = FN0(s0),                  a1 = FN1(s1); \
                    const float32x4_t b0 = FN0(s0 + fs0),            b1 = FN1(s1 + fs1); \
                    const float32x4_t c0 = FN0(s0 + (size_t)fs0*2u), c1 = FN1(s1 + (size_t)fs1*2u); \
                    const float32x4_t d0 = FN0(s0 + (size_t)fs0*3u), d1 = FN1(s1 + (size_t)fs1*3u); \
                    vst1q_f32(d,       a0); vst1q_f32(d + 4u,  a1); \
                    vst1q_f32(d + 8u,  b0); vst1q_f32(d + 12u, b1); \
                    vst1q_f32(d + 16u, c0); vst1q_f32(d + 20u, c1); \
                    vst1q_f32(d + 24u, d0); vst1q_f32(d + 28u, d1); \
                } \
                for (; i < count; i++, s0 += fs0, s1 += fs1, d += 8u) { \
                    vst1q_f32(d,      FN0(s0)); \
                    vst1q_f32(d + 4u, FN1(s1)); \
                } \
                return 1; \
            } while (0)
            #define RSX_WC_LOOP3(FN0, FN1, FN2) do { \
                u32 i = 0; \
                for (; i + 4u <= count; i += 4u, s0 += (size_t)fs0 * 4u, s1 += (size_t)fs1 * 4u, s2 += (size_t)fs2 * 4u, d += 48u) { \
                    if (i + 16u < count) { \
                        __builtin_prefetch(s0 + (size_t)fs0 * 16u, 0, 0); \
                        if (fs1 != fs0 || (size_t)(s1 > s0 ? s1 - s0 : s0 - s1) >= 64u) \
                            __builtin_prefetch(s1 + (size_t)fs1 * 16u, 0, 0); \
                        if (fs2 != fs0 || (size_t)(s2 > s0 ? s2 - s0 : s0 - s2) >= 64u) \
                            __builtin_prefetch(s2 + (size_t)fs2 * 16u, 0, 0); \
                    } \
                    const float32x4_t a0 = FN0(s0),                  a1 = FN1(s1),                  a2 = FN2(s2); \
                    const float32x4_t b0 = FN0(s0 + fs0),            b1 = FN1(s1 + fs1),            b2 = FN2(s2 + fs2); \
                    const float32x4_t c0 = FN0(s0 + (size_t)fs0*2u), c1 = FN1(s1 + (size_t)fs1*2u), c2 = FN2(s2 + (size_t)fs2*2u); \
                    const float32x4_t d0 = FN0(s0 + (size_t)fs0*3u), d1 = FN1(s1 + (size_t)fs1*3u), d2 = FN2(s2 + (size_t)fs2*3u); \
                    vst1q_f32(d,       a0); vst1q_f32(d + 4u,  a1); vst1q_f32(d + 8u,  a2); \
                    vst1q_f32(d + 12u, b0); vst1q_f32(d + 16u, b1); vst1q_f32(d + 20u, b2); \
                    vst1q_f32(d + 24u, c0); vst1q_f32(d + 28u, c1); vst1q_f32(d + 32u, c2); \
                    vst1q_f32(d + 36u, d0); vst1q_f32(d + 40u, d1); vst1q_f32(d + 44u, d2); \
                } \
                for (; i < count; i++, s0 += fs0, s1 += fs1, s2 += fs2, d += 12u) { \
                    vst1q_f32(d,      FN0(s0)); \
                    vst1q_f32(d + 4u, FN1(s1)); \
                    vst1q_f32(d + 8u, FN2(s2)); \
                } \
                return 1; \
            } while (0)
            #define RSX_WC_LOOP4(FN0, FN1, FN2, FN3) do { \
                u32 i = 0; \
                for (; i + 2u <= count; i += 2u, s0 += (size_t)fs0 * 2u, s1 += (size_t)fs1 * 2u, s2 += (size_t)fs2 * 2u, s3 += (size_t)fs3 * 2u, d += 32u) { \
                    if ((i & 7u) == 0u && i + 8u < count) { \
                        __builtin_prefetch(s0 + (size_t)fs0 * 8u, 0, 0); \
                        if (fs1 != fs0 || (size_t)(s1 > s0 ? s1 - s0 : s0 - s1) >= 64u) __builtin_prefetch(s1 + (size_t)fs1 * 8u, 0, 0); \
                        if (fs2 != fs0 || (size_t)(s2 > s0 ? s2 - s0 : s0 - s2) >= 64u) __builtin_prefetch(s2 + (size_t)fs2 * 8u, 0, 0); \
                        if (fs3 != fs0 || (size_t)(s3 > s0 ? s3 - s0 : s0 - s3) >= 64u) __builtin_prefetch(s3 + (size_t)fs3 * 8u, 0, 0); \
                    } \
                    const float32x4_t a0 = FN0(s0),       a1 = FN1(s1),       a2 = FN2(s2),       a3 = FN3(s3); \
                    const float32x4_t b0 = FN0(s0 + fs0), b1 = FN1(s1 + fs1), b2 = FN2(s2 + fs2), b3 = FN3(s3 + fs3); \
                    vst1q_f32(d,       a0); vst1q_f32(d + 4u,  a1); vst1q_f32(d + 8u,  a2); vst1q_f32(d + 12u, a3); \
                    vst1q_f32(d + 16u, b0); vst1q_f32(d + 20u, b1); vst1q_f32(d + 24u, b2); vst1q_f32(d + 28u, b3); \
                } \
                if (i < count) { \
                    vst1q_f32(d,       FN0(s0)); \
                    vst1q_f32(d + 4u,  FN1(s1)); \
                    vst1q_f32(d + 8u,  FN2(s2)); \
                    vst1q_f32(d + 12u, FN3(s3)); \
                } \
                return 1; \
            } while (0)
            if (nslots == 2u) {
                if      (k0 == K_F3 && k1 == K_F2)   RSX_WC_LOOP2(rsx_neon_f3, rsx_neon_f2);
                else if (k0 == K_F3 && k1 == K_U8N4) RSX_WC_LOOP2(rsx_neon_f3, rsx_neon_u8n4);
                else if (k0 == K_F3 && k1 == K_H2)   RSX_WC_LOOP2(rsx_neon_f3, rsx_neon_h2);
                else if (k0 == K_F4 && k1 == K_F2)   RSX_WC_LOOP2(rsx_neon_f4, rsx_neon_f2);
                else if (k0 == K_F4 && k1 == K_U8N4) RSX_WC_LOOP2(rsx_neon_f4, rsx_neon_u8n4);
                else if (k0 == K_F3 && k1 == K_F3)   RSX_WC_LOOP2(rsx_neon_f3, rsx_neon_f3);
                else if (k0 == K_F3 && k1 == K_F4)   RSX_WC_LOOP2(rsx_neon_f3, rsx_neon_f4);
                else if ((k0 == K_F4 || k0 == K_F3) && k1 == K_CONST) {
                    const float32x4_t c1 = vld1q_f32(prep[1].defv);
                    if (k0 == K_F4) {
                        for (u32 i = 0; i < count; i++, s0 += fs0, d += 8u) {
                            vst1q_f32(d, rsx_neon_f4(s0)); vst1q_f32(d + 4u, c1);
                        }
                    } else {
                        for (u32 i = 0; i < count; i++, s0 += fs0, d += 8u) {
                            vst1q_f32(d, rsx_neon_f3(s0)); vst1q_f32(d + 4u, c1);
                        }
                    }
                    return 1;
                }
            } else if (nslots == 3u) {
                if      (k0 == K_F4 && k1 == K_CONST && k2 == K_F2) {
                    const float32x4_t c1 = vld1q_f32(prep[1].defv);
                    u32 i = 0;
                    for (; i + 4u <= count; i += 4u, s0 += (size_t)fs0 * 4u, s2 += (size_t)fs2 * 4u, d += 48u) {
                        if (i + 16u < count) {
                            __builtin_prefetch(s0 + (size_t)fs0 * 16u, 0, 0);
                            if (fs2 != fs0 || (size_t)(s2 > s0 ? s2 - s0 : s0 - s2) >= 64u)
                                __builtin_prefetch(s2 + (size_t)fs2 * 16u, 0, 0);
                        }
                        const float32x4_t a0 = rsx_neon_f4(s0),                  a2 = rsx_neon_f2(s2);
                        const float32x4_t b0 = rsx_neon_f4(s0 + fs0),            b2 = rsx_neon_f2(s2 + fs2);
                        const float32x4_t c0 = rsx_neon_f4(s0 + (size_t)fs0*2u), c2 = rsx_neon_f2(s2 + (size_t)fs2*2u);
                        const float32x4_t d0 = rsx_neon_f4(s0 + (size_t)fs0*3u), d2 = rsx_neon_f2(s2 + (size_t)fs2*3u);
                        vst1q_f32(d,       a0); vst1q_f32(d + 4u,  c1); vst1q_f32(d + 8u,  a2);
                        vst1q_f32(d + 12u, b0); vst1q_f32(d + 16u, c1); vst1q_f32(d + 20u, b2);
                        vst1q_f32(d + 24u, c0); vst1q_f32(d + 28u, c1); vst1q_f32(d + 32u, c2);
                        vst1q_f32(d + 36u, d0); vst1q_f32(d + 40u, c1); vst1q_f32(d + 44u, d2);
                    }
                    for (; i < count; i++, s0 += fs0, s2 += fs2, d += 12u) {
                        vst1q_f32(d,      rsx_neon_f4(s0));
                        vst1q_f32(d + 4u, c1);
                        vst1q_f32(d + 8u, rsx_neon_f2(s2));
                    }
                    return 1;
                }
                else if (k0 == K_F3 && k1 == K_CONST && k2 == K_F2) {
                    const float32x4_t c1 = vld1q_f32(prep[1].defv);
                    u32 i = 0;
                    for (; i + 4u <= count; i += 4u, s0 += (size_t)fs0 * 4u, s2 += (size_t)fs2 * 4u, d += 48u) {
                        if (i + 16u < count) {
                            __builtin_prefetch(s0 + (size_t)fs0 * 16u, 0, 0);
                            if (fs2 != fs0 || (size_t)(s2 > s0 ? s2 - s0 : s0 - s2) >= 64u)
                                __builtin_prefetch(s2 + (size_t)fs2 * 16u, 0, 0);
                        }
                        const float32x4_t a0 = rsx_neon_f3(s0),                  a2 = rsx_neon_f2(s2);
                        const float32x4_t b0 = rsx_neon_f3(s0 + fs0),            b2 = rsx_neon_f2(s2 + fs2);
                        const float32x4_t c0 = rsx_neon_f3(s0 + (size_t)fs0*2u), c2 = rsx_neon_f2(s2 + (size_t)fs2*2u);
                        const float32x4_t d0 = rsx_neon_f3(s0 + (size_t)fs0*3u), d2 = rsx_neon_f2(s2 + (size_t)fs2*3u);
                        vst1q_f32(d,       a0); vst1q_f32(d + 4u,  c1); vst1q_f32(d + 8u,  a2);
                        vst1q_f32(d + 12u, b0); vst1q_f32(d + 16u, c1); vst1q_f32(d + 20u, b2);
                        vst1q_f32(d + 24u, c0); vst1q_f32(d + 28u, c1); vst1q_f32(d + 32u, c2);
                        vst1q_f32(d + 36u, d0); vst1q_f32(d + 40u, c1); vst1q_f32(d + 44u, d2);
                    }
                    for (; i < count; i++, s0 += fs0, s2 += fs2, d += 12u) {
                        vst1q_f32(d,      rsx_neon_f3(s0));
                        vst1q_f32(d + 4u, c1);
                        vst1q_f32(d + 8u, rsx_neon_f2(s2));
                    }
                    return 1;
                }
                else if ((k0 == K_F4 || k0 == K_F3) && k1 == K_F2 && k2 == K_CONST) {
                    const float32x4_t c2 = vld1q_f32(prep[2].defv);
                    if (k0 == K_F4) {
                        for (u32 i = 0; i < count; i++, s0 += fs0, s1 += fs1, d += 12u) {
                            vst1q_f32(d, rsx_neon_f4(s0)); vst1q_f32(d + 4u, rsx_neon_f2(s1)); vst1q_f32(d + 8u, c2);
                        }
                    } else {
                        for (u32 i = 0; i < count; i++, s0 += fs0, s1 += fs1, d += 12u) {
                            vst1q_f32(d, rsx_neon_f3(s0)); vst1q_f32(d + 4u, rsx_neon_f2(s1)); vst1q_f32(d + 8u, c2);
                        }
                    }
                    return 1;
                }
                else if (k0 == K_F3 && k1 == K_F3 && k2 == K_F2)     RSX_WC_LOOP3(rsx_neon_f3, rsx_neon_f3, rsx_neon_f2);
                else if (k0 == K_F3 && k1 == K_F3 && k2 == K_U8N4)   RSX_WC_LOOP3(rsx_neon_f3, rsx_neon_f3, rsx_neon_u8n4);
                else if (k0 == K_F3 && k1 == K_U8N4 && k2 == K_F2)   RSX_WC_LOOP3(rsx_neon_f3, rsx_neon_u8n4, rsx_neon_f2);
                else if (k0 == K_F3 && (k1 == K_CMP32 || k1 == K_CMP32_4) && k2 == K_F2) RSX_WC_LOOP3(rsx_neon_f3, rsx_neon_cmp32, rsx_neon_f2);
                else if (k0 == K_F3 && k1 == K_H3 && k2 == K_H2)     RSX_WC_LOOP3(rsx_neon_f3, rsx_neon_h3, rsx_neon_h2);
                else if (k0 == K_F3 && k1 == K_H4 && k2 == K_H2)     RSX_WC_LOOP3(rsx_neon_f3, rsx_neon_h4, rsx_neon_h2);
            } else if (nslots == 4u) {
                if      (k0 == K_F3 && k1 == K_F3 && k2 == K_U8N4 && k3 == K_F2) RSX_WC_LOOP4(rsx_neon_f3, rsx_neon_f3, rsx_neon_u8n4, rsx_neon_f2);
                else if (k0 == K_F3 && k1 == K_F3 && k2 == K_F2 && k3 == K_U8N4) RSX_WC_LOOP4(rsx_neon_f3, rsx_neon_f3, rsx_neon_f2, rsx_neon_u8n4);
                else if (k0 == K_F3 && k1 == K_F2 && k2 == K_U8_4 && k3 == K_U8N4) RSX_WC_LOOP4(rsx_neon_f3, rsx_neon_f2, rsx_neon_u8_4, rsx_neon_u8n4);
                else if (k0 == K_F3 && k1 == K_F2 && k2 == K_U8_4 && k3 == K_F3) RSX_WC_LOOP4(rsx_neon_f3, rsx_neon_f2, rsx_neon_u8_4, rsx_neon_f3);
                else if (k0 == K_F3 && k1 == K_F2 && k2 == K_U8_4 && k3 == K_F4) RSX_WC_LOOP4(rsx_neon_f3, rsx_neon_f2, rsx_neon_u8_4, rsx_neon_f4);
                else if (k0 == K_F3 && k1 == K_F2 && k2 == K_U8_4 && k3 == K_S16N3) RSX_WC_LOOP4(rsx_neon_f3, rsx_neon_f2, rsx_neon_u8_4, rsx_neon_s16n3);
            }
            /* General fused 1-pass NEON micro-tile for any 3..8-slot layout (covers n7/st112 & n4/st64) */
            if (nslots >= 3u && nslots <= 8u) {
                u32 kinds[8];
                int all_supported = 1;
                for (u32 slot = 0; slot < nslots; slot++) {
                    const u32 k = (!prep[slot].type || !prep[slot].n) ? 0u : ((prep[slot].type << 4) | prep[slot].n);
                    kinds[slot] = k;
                    switch (k) {
                    case K_CONST: case K_F1: case K_F2: case K_F3: case K_F4:
                    case K_H2: case K_H3: case K_H4:
                    case K_U8N4: case K_U8_4:
                    case K_S16N2: case K_S16N3: case K_S16N4:
                    case K_S16_3: case K_S16_4:
                    case K_CMP32: case K_CMP32_4:
                        break;
                    default:
                        all_supported = 0;
                        break;
                    }
                    if (!all_supported) break;
                }
                if (all_supported) {
                    _Alignas(64) float l1[16u * 8u * 4u];
                    const u32 vfloats = nslots * 4u;
                    const u8* sptrs[8];
                    u32 fstrides_loc[8];
                    for (u32 slot = 0; slot < nslots; slot++) {
                        sptrs[slot] = src_ptr[slot];
                        fstrides_loc[slot] = prep[slot].fstride;
                    }
                    for (u32 i = 0; i < count; ) {
                        const u32 chunk = (count - i >= 16u) ? 16u : (count - i);
                        for (u32 slot = 0; slot < nslots; slot++) {
                            const u32 k = kinds[slot];
                            float* dst_slot = l1 + slot * 4u;
                            if (k == K_CONST) {
                                const float32x4_t cv = vld1q_f32(prep[slot].defv);
                                for (u32 v = 0; v < chunk; v++) vst1q_f32(dst_slot + v * vfloats, cv);
                                continue;
                            }
                            const u8* sp = sptrs[slot];
                            const u32 fs = fstrides_loc[slot];
                            if (i + 12u < count) __builtin_prefetch(sp + (size_t)fs * 12u, 0, 0);
                            for (u32 v = 0; v < chunk; v++, sp += fs) {
                                float32x4_t fv;
                                switch (k) {
                                case K_F4:      fv = rsx_neon_f4(sp); break;
                                case K_F3:      fv = rsx_neon_f3(sp); break;
                                case K_F2:      fv = rsx_neon_f2(sp); break;
                                case K_F1:      fv = rsx_neon_f1(sp); break;
                                case K_H4:      fv = rsx_neon_h4(sp); break;
                                case K_H3:      fv = rsx_neon_h3(sp); break;
                                case K_H2:      fv = rsx_neon_h2(sp); break;
                                case K_U8N4:    fv = rsx_neon_u8n4(sp); break;
                                case K_U8_4:    fv = rsx_neon_u8_4(sp); break;
                                case K_S16N3:   fv = rsx_neon_s16n3(sp); break;
                                case K_S16N4:   fv = rsx_neon_s16n4(sp); break;
                                case K_S16N2:   fv = rsx_neon_s16n2(sp); break;
                                case K_S16_3:   fv = rsx_neon_s16_3(sp); break;
                                case K_S16_4:   fv = rsx_neon_s16_4(sp); break;
                                default:        fv = rsx_neon_cmp32(sp); break;
                                }
                                vst1q_f32(dst_slot + v * vfloats, fv);
                            }
                            sptrs[slot] = sp;
                        }
                        rsx_wc_stream_copy((u8*)(d + (size_t)i * vfloats), (const u8*)l1, (size_t)chunk * stride);
                        i += chunk;
                    }
                    return 1;
                }
            }
            #undef K_CONST
            #undef K_F1
            #undef K_F2
            #undef K_F3
            #undef K_F4
            #undef K_H2
            #undef K_H3
            #undef K_H4
            #undef K_U8N4
            #undef K_U8_4
            #undef K_S16N2
            #undef K_S16N3
            #undef K_S16N4
            #undef K_S16_3
            #undef K_S16_4
            #undef K_CMP32
            #undef K_CMP32_4
            #undef RSX_WC_LOOP2
            #undef RSX_WC_LOOP3
            #undef RSX_WC_LOOP4
        }
#endif
    }
    if (!stride)
        return rsx_vertex_fetch_range_impl(plan, first_elem, count, out, NULL, RSX_VTX_TILE);
    _Alignas(64) u8 tile_buf[16384];
    u32 tile_cap = (u32)(sizeof(tile_buf) / stride);
    if (tile_cap > RSX_VTX_TILE) tile_cap = RSX_VTX_TILE;
    if (!tile_cap)
        return rsx_vertex_fetch_range_impl(plan, first_elem, count, out, NULL, RSX_VTX_TILE);
    return rsx_vertex_fetch_range_impl(plan, first_elem, count, out, tile_buf, tile_cap);
}

static int rsx_vertex_fetch_many_impl(
    const rsx_vertex_fetch_plan* plan, const rsx_vertex_ref* refs, u32 count,
    u8* out, u8* tile_buf, u32 tile_cap)
{
    if (!plan || (!refs && count) || (!out && plan->layout.stride && count))
        return 0;
    const u32 stride = plan->layout.stride;
    const u32 nslots = plan->layout.count;
    if (!count || !nslots) return 1;

    /* L1-resident tile with slot-outer loop hoists attribute type/size
     * switches out of the inner decode loop while keeping output writes in L1. */
    if (nslots <= RSX_DSP_NUM_VERTEX_ATTR) {
        rsx_slot_prep prep[RSX_DSP_NUM_VERTEX_ATTR];
        for (u32 slot = 0; slot < nslots; slot++) {
            const u32 attr = plan->layout.attrs[slot];
            const rsx_vertex_fetch_attr* fetch = &plan->attr[attr];
            rsx_slot_prep* sp = &prep[slot];
            sp->attr = attr;
            sp->base = fetch->stable_base;
            sp->first = fetch->stable_first;
            sp->span = fetch->stable_last - fetch->stable_first;
            sp->fstride = fetch->stride;
            sp->type = fetch->desc.type;
            sp->n = fetch->desc.size < 4u ? fetch->desc.size : 4u;
            sp->frequency = fetch->desc.frequency;
            sp->modulo = (plan->divider_mask >> attr) & 1u;
            sp->plain = rsx_vertex_freq_plain(sp->frequency, sp->modulo);
            sp->use_stable = (sp->base != NULL && sp->type && fetch->desc.size &&
                              sp->type >= RSX_VTX_TYPE_SNORM16 &&
                              sp->type <= RSX_VTX_TYPE_UINT8);
            memcpy(sp->defv, fetch->default_value, 16u);
        }
        for (u32 t0 = 0; t0 < count; t0 += tile_cap) {
            const u32 tile_n = (count - t0 < tile_cap) ? (count - t0) : tile_cap;
            const rsx_vertex_ref* tref = refs + t0;
            u8* tile_out = tile_buf ? tile_buf : (out + (size_t)t0 * stride);

            u32 tile_elems[RSX_VTX_TILE];
            u32 tile_min = 0xFFFFFFFFu, tile_max = 0u;
            for (u32 i = 0; i < tile_n; i++) {
                const u32 e = (tref[i].vertex_id + tref[i].base_index) & 0x000FFFFFu;
                tile_elems[i] = e;
                if (e < tile_min) tile_min = e;
                if (e > tile_max) tile_max = e;
            }

            for (u32 slot = 0; slot < nslots; slot++) {
                const rsx_slot_prep* sp = &prep[slot];
                u8* slot_out = tile_out + slot * 16u;
                if (!sp->type || !sp->n) {
                    for (u32 i = 0; i < tile_n; i++, slot_out += stride)
                        memcpy(slot_out, sp->defv, 16u);
                    continue;
                }
                if (!sp->use_stable) {
                    for (u32 i = 0; i < tile_n; i++, slot_out += stride)
                        if (!rsx_vertex_fetch_attr_value(plan, sp->attr, &tref[i], (float*)slot_out))
                            return 0;
                    continue;
                }
                if (sp->plain && tile_min >= sp->first && (tile_max - sp->first) <= sp->span) {
                    rsx_decode_slot_indexed(sp, tile_elems, tile_n, slot_out, stride);
                    continue;
                }
                const u8* base = sp->base;
                const u32 first = sp->first;
                const u32 span = sp->span;
                const u32 fstride = sp->fstride;
                const int plain = sp->plain;
                for (u32 i = 0; i < tile_n; i++, slot_out += stride) {
                    const u32 element = plain
                        ? tile_elems[i]
                        : rsx_vertex_element_index(tref[i].vertex_id, tref[i].base_index,
                                                   sp->frequency, sp->modulo);
                    if (element - first > span) {
                        if (!rsx_vertex_fetch_attr_value(plan, sp->attr, &tref[i], (float*)slot_out))
                            return 0;
                        continue;
                    }
                    rsx_decode_slot_fast(
                        sp, base + (u64)(element - first) * fstride,
                        (float*)slot_out);
                }
            }
            if (tile_buf && stride)
                rsx_wc_stream_copy(out + (size_t)t0 * stride, tile_buf, (size_t)tile_n * stride);
        }
        return 1;
    }

    for (u32 slot = 0; slot < nslots; slot++) {
        const u32 attr = plan->layout.attrs[slot];
        const rsx_vertex_fetch_attr* fetch = &plan->attr[attr];
        const u8* base = fetch->stable_base;
        const u32 type = fetch->desc.type;
        if (!type || !fetch->desc.size || !base ||
            type < RSX_VTX_TYPE_SNORM16 || type > RSX_VTX_TYPE_UINT8) {
            for (u32 i = 0; i < count; i++)
                if (!rsx_vertex_fetch_attr_value(plan, attr, &refs[i],
                        (float*)(out + (size_t)i * stride + slot * 16u)))
                    return 0;
            continue;
        }
        const u32 first = fetch->stable_first;
        const u32 span = fetch->stable_last - first;
        const u32 fstride = fetch->stride;
        const u32 modulo = (plan->divider_mask >> attr) & 1u;
        const int plain = rsx_vertex_freq_plain(fetch->desc.frequency, modulo);
        const u32 n = fetch->desc.size < 4 ? fetch->desc.size : 4;
        switch (type) {
        case RSX_VTX_TYPE_FLOAT:
            RSX_FETCH_LOOP(v[c] = rsx_compact_be_f32(src + c * 4))
            break;
        case RSX_VTX_TYPE_HALF:
            RSX_FETCH_LOOP(v[c] = rsx_compact_be_f16(src + c * 2))
            break;
        case RSX_VTX_TYPE_UNORM8:
            RSX_FETCH_LOOP(v[c] = src[c] / 255.0f)
            break;
        case RSX_VTX_TYPE_UINT8:
            RSX_FETCH_LOOP(v[c] = (float)src[c])
            break;
        case RSX_VTX_TYPE_SNORM16:
            RSX_FETCH_LOOP(v[c] = (s16)((src[c * 2] << 8) | src[c * 2 + 1]) / 32767.0f)
            break;
        case RSX_VTX_TYPE_SINT16:
            RSX_FETCH_LOOP(v[c] = (float)(s16)((src[c * 2] << 8) | src[c * 2 + 1]))
            break;
        default:   /* RSX_VTX_TYPE_CMP32: one packed word, whatever the size */
            for (u32 i = 0; i < count; i++)
                if (!rsx_vertex_fetch_attr_value(plan, attr, &refs[i],
                        (float*)(out + (size_t)i * stride + slot * 16u)))
                    return 0;
            break;
        }
    }
    return 1;
}
#undef RSX_FETCH_LOOP

int rsx_vertex_fetch_many(
    const rsx_vertex_fetch_plan* plan, const rsx_vertex_ref* refs, u32 count,
    u8* out)
{
    return rsx_vertex_fetch_many_impl(plan, refs, count, out, NULL, RSX_VTX_TILE);
}

int rsx_vertex_fetch_many_wc(
    const rsx_vertex_fetch_plan* plan, const rsx_vertex_ref* refs, u32 count,
    u8* out)
{
    if (!plan || (!refs && count))
        return 0;
    const u32 stride = plan->layout.stride;
    const u32 nslots = plan->layout.count;
    if (!count || !nslots || !stride)
        return rsx_vertex_fetch_range_impl(plan, 0u, 0u, out, NULL, RSX_VTX_TILE);
    if (!out)
        return 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (stride == nslots * 16u && nslots >= 2u && nslots <= 4u) {
        rsx_slot_prep prep[4];
        int all_ok = 1;
        for (u32 slot = 0; slot < nslots; slot++) {
            const u32 attr = plan->layout.attrs[slot];
            const rsx_vertex_fetch_attr* fetch = &plan->attr[attr];
            rsx_slot_prep* sp = &prep[slot];
            sp->attr = attr;
            sp->base = fetch->stable_base;
            sp->first = fetch->stable_first;
            sp->span = fetch->stable_last - fetch->stable_first;
            sp->fstride = fetch->stride;
            sp->type = fetch->desc.type;
            sp->n = fetch->desc.size < 4u ? fetch->desc.size : 4u;
            sp->frequency = fetch->desc.frequency;
            sp->modulo = (plan->divider_mask >> attr) & 1u;
            sp->plain = rsx_vertex_freq_plain(sp->frequency, sp->modulo);
            sp->use_stable = (sp->base != NULL && sp->type && fetch->desc.size &&
                              sp->type >= RSX_VTX_TYPE_SNORM16 &&
                              sp->type <= RSX_VTX_TYPE_UINT8);
            memcpy(sp->defv, fetch->default_value, 16u);
            if ((sp->type && sp->n) && !(sp->use_stable && sp->plain)) {
                all_ok = 0;
                break;
            }
        }
        if (all_ok) {
            u32 min_e = 0xFFFFFFFFu, max_e = 0u;
            for (u32 i = 0; i < count; i++) {
                const u32 e = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                if (e < min_e) min_e = e;
                if (e > max_e) max_e = e;
            }
            for (u32 slot = 0; slot < nslots; slot++) {
                if (prep[slot].type && prep[slot].n &&
                    (min_e < prep[slot].first || (max_e - prep[slot].first) > prep[slot].span)) {
                    all_ok = 0;
                    break;
                }
            }
        }
        if (all_ok) {
            const u32 k0 = (!prep[0].type || !prep[0].n) ? 0u : ((prep[0].type << 4) | prep[0].n);
            const u32 k1 = (!prep[1].type || !prep[1].n) ? 0u : ((prep[1].type << 4) | prep[1].n);
            const u32 k2 = (nslots > 2u && prep[2].type && prep[2].n) ? ((prep[2].type << 4) | prep[2].n) : 0u;
            const u32 k3 = (nslots > 3u && prep[3].type && prep[3].n) ? ((prep[3].type << 4) | prep[3].n) : 0u;
            const u8* const b0 = prep[0].base; const u32 f0 = prep[0].first; const u32 fs0 = prep[0].fstride;
            const u8* const b1 = prep[1].base; const u32 f1 = prep[1].first; const u32 fs1 = prep[1].fstride;
            const u8* const b2 = (nslots > 2u) ? prep[2].base : NULL; const u32 f2 = (nslots > 2u) ? prep[2].first : 0u; const u32 fs2 = (nslots > 2u) ? prep[2].fstride : 0u;
            const u8* const b3 = (nslots > 3u) ? prep[3].base : NULL; const u32 f3 = (nslots > 3u) ? prep[3].first : 0u; const u32 fs3 = (nslots > 3u) ? prep[3].fstride : 0u;
            float* d = (float*)out;
            #define K_CONST 0u
            #define K_F2 ((RSX_VTX_TYPE_FLOAT << 4) | 2u)
            #define K_F3 ((RSX_VTX_TYPE_FLOAT << 4) | 3u)
            #define K_F4 ((RSX_VTX_TYPE_FLOAT << 4) | 4u)
            #define K_H2 ((RSX_VTX_TYPE_HALF << 4) | 2u)
            #define K_H3 ((RSX_VTX_TYPE_HALF << 4) | 3u)
            #define K_H4 ((RSX_VTX_TYPE_HALF << 4) | 4u)
            #define K_U8N4 ((RSX_VTX_TYPE_UNORM8 << 4) | 4u)
            #define K_U8_4 ((RSX_VTX_TYPE_UINT8 << 4) | 4u)
            #define K_S16N3 ((RSX_VTX_TYPE_SNORM16 << 4) | 3u)
            #define K_CMP32 ((RSX_VTX_TYPE_CMP32 << 4) | 1u)
            #define K_CMP32_4 ((RSX_VTX_TYPE_CMP32 << 4) | 4u)
            #define RSX_MANY_WC2(FN0, FN1) do { \
                for (u32 i = 0; i < count; i++, d += 8u) { \
                    if (i + 4u < count) { \
                        const u32 pe = (refs[i + 4u].vertex_id + refs[i + 4u].base_index) & 0x000FFFFFu; \
                        __builtin_prefetch(b0 + (u64)(pe - f0) * fs0, 0, 0); \
                        __builtin_prefetch(b1 + (u64)(pe - f1) * fs1, 0, 0); \
                    } \
                    const u32 e = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu; \
                    vst1q_f32(d,      FN0(b0 + (u64)(e - f0) * fs0)); \
                    vst1q_f32(d + 4u, FN1(b1 + (u64)(e - f1) * fs1)); \
                } \
                return 1; \
            } while (0)
            #define RSX_MANY_WC3(FN0, FN1, FN2) do { \
                for (u32 i = 0; i < count; i++, d += 12u) { \
                    if (i + 4u < count) { \
                        const u32 pe = (refs[i + 4u].vertex_id + refs[i + 4u].base_index) & 0x000FFFFFu; \
                        __builtin_prefetch(b0 + (u64)(pe - f0) * fs0, 0, 0); \
                        __builtin_prefetch(b1 + (u64)(pe - f1) * fs1, 0, 0); \
                        __builtin_prefetch(b2 + (u64)(pe - f2) * fs2, 0, 0); \
                    } \
                    const u32 e = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu; \
                    vst1q_f32(d,      FN0(b0 + (u64)(e - f0) * fs0)); \
                    vst1q_f32(d + 4u, FN1(b1 + (u64)(e - f1) * fs1)); \
                    vst1q_f32(d + 8u, FN2(b2 + (u64)(e - f2) * fs2)); \
                } \
                return 1; \
            } while (0)
            #define RSX_MANY_WC4(FN0, FN1, FN2, FN3) do { \
                for (u32 i = 0; i < count; i++, d += 16u) { \
                    if (i + 4u < count) { \
                        const u32 pe = (refs[i + 4u].vertex_id + refs[i + 4u].base_index) & 0x000FFFFFu; \
                        __builtin_prefetch(b0 + (u64)(pe - f0) * fs0, 0, 0); \
                        __builtin_prefetch(b1 + (u64)(pe - f1) * fs1, 0, 0); \
                        __builtin_prefetch(b2 + (u64)(pe - f2) * fs2, 0, 0); \
                        __builtin_prefetch(b3 + (u64)(pe - f3) * fs3, 0, 0); \
                    } \
                    const u32 e = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu; \
                    vst1q_f32(d,       FN0(b0 + (u64)(e - f0) * fs0)); \
                    vst1q_f32(d + 4u,  FN1(b1 + (u64)(e - f1) * fs1)); \
                    vst1q_f32(d + 8u,  FN2(b2 + (u64)(e - f2) * fs2)); \
                    vst1q_f32(d + 12u, FN3(b3 + (u64)(e - f3) * fs3)); \
                } \
                return 1; \
            } while (0)
            if (nslots == 2u) {
                if      (k0 == K_F3 && k1 == K_F2)   RSX_MANY_WC2(rsx_neon_f3, rsx_neon_f2);
                else if (k0 == K_F3 && k1 == K_U8N4) RSX_MANY_WC2(rsx_neon_f3, rsx_neon_u8n4);
                else if (k0 == K_F3 && k1 == K_H2)   RSX_MANY_WC2(rsx_neon_f3, rsx_neon_h2);
                else if (k0 == K_F4 && k1 == K_F2)   RSX_MANY_WC2(rsx_neon_f4, rsx_neon_f2);
                else if (k0 == K_F4 && k1 == K_U8N4) RSX_MANY_WC2(rsx_neon_f4, rsx_neon_u8n4);
            } else if (nslots == 3u) {
                if      (k0 == K_F3 && k1 == K_U8N4 && k2 == K_F2)   RSX_MANY_WC3(rsx_neon_f3, rsx_neon_u8n4, rsx_neon_f2);
                else if (k0 == K_F3 && k1 == K_F3 && k2 == K_F2)     RSX_MANY_WC3(rsx_neon_f3, rsx_neon_f3, rsx_neon_f2);
                else if (k0 == K_F3 && k1 == K_F3 && k2 == K_U8N4)   RSX_MANY_WC3(rsx_neon_f3, rsx_neon_f3, rsx_neon_u8n4);
                else if (k0 == K_F3 && k1 == K_H3 && k2 == K_H2)     RSX_MANY_WC3(rsx_neon_f3, rsx_neon_h3, rsx_neon_h2);
                else if (k0 == K_F3 && k1 == K_H4 && k2 == K_H2)     RSX_MANY_WC3(rsx_neon_f3, rsx_neon_h4, rsx_neon_h2);
                else if (k0 == K_F3 && (k1 == K_CMP32 || k1 == K_CMP32_4) && k2 == K_F2) RSX_MANY_WC3(rsx_neon_f3, rsx_neon_cmp32, rsx_neon_f2);
                else if ((k0 == K_F4 || k0 == K_F3) && k1 == K_CONST && k2 == K_F2) {
                    const float32x4_t c1 = vld1q_f32(prep[1].defv);
                    if (k0 == K_F4) {
                        for (u32 i = 0; i < count; i++, d += 12u) {
                            if (i + 4u < count) {
                                const u32 pe = (refs[i + 4u].vertex_id + refs[i + 4u].base_index) & 0x000FFFFFu;
                                __builtin_prefetch(b0 + (u64)(pe - f0) * fs0, 0, 0);
                                __builtin_prefetch(b2 + (u64)(pe - f2) * fs2, 0, 0);
                            }
                            const u32 e = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                            vst1q_f32(d,      rsx_neon_f4(b0 + (u64)(e - f0) * fs0));
                            vst1q_f32(d + 4u, c1);
                            vst1q_f32(d + 8u, rsx_neon_f2(b2 + (u64)(e - f2) * fs2));
                        }
                    } else {
                        for (u32 i = 0; i < count; i++, d += 12u) {
                            if (i + 4u < count) {
                                const u32 pe = (refs[i + 4u].vertex_id + refs[i + 4u].base_index) & 0x000FFFFFu;
                                __builtin_prefetch(b0 + (u64)(pe - f0) * fs0, 0, 0);
                                __builtin_prefetch(b2 + (u64)(pe - f2) * fs2, 0, 0);
                            }
                            const u32 e = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                            vst1q_f32(d,      rsx_neon_f3(b0 + (u64)(e - f0) * fs0));
                            vst1q_f32(d + 4u, c1);
                            vst1q_f32(d + 8u, rsx_neon_f2(b2 + (u64)(e - f2) * fs2));
                        }
                    }
                    return 1;
                }
            } else if (nslots == 4u) {
                if      (k0 == K_F3 && k1 == K_F2 && k2 == K_U8_4 && k3 == K_U8N4)  RSX_MANY_WC4(rsx_neon_f3, rsx_neon_f2, rsx_neon_u8_4, rsx_neon_u8n4);
                else if (k0 == K_F3 && k1 == K_F2 && k2 == K_U8_4 && k3 == K_F3)    RSX_MANY_WC4(rsx_neon_f3, rsx_neon_f2, rsx_neon_u8_4, rsx_neon_f3);
                else if (k0 == K_F3 && k1 == K_F2 && k2 == K_U8_4 && k3 == K_F4)    RSX_MANY_WC4(rsx_neon_f3, rsx_neon_f2, rsx_neon_u8_4, rsx_neon_f4);
                else if (k0 == K_F3 && k1 == K_F2 && k2 == K_U8_4 && k3 == K_S16N3) RSX_MANY_WC4(rsx_neon_f3, rsx_neon_f2, rsx_neon_u8_4, rsx_neon_s16n3);
                else if (k0 == K_F3 && k1 == K_F3 && k2 == K_U8N4 && k3 == K_F2)    RSX_MANY_WC4(rsx_neon_f3, rsx_neon_f3, rsx_neon_u8n4, rsx_neon_f2);
                else if (k0 == K_F3 && k1 == K_F3 && k2 == K_F2 && k3 == K_U8N4)    RSX_MANY_WC4(rsx_neon_f3, rsx_neon_f3, rsx_neon_f2, rsx_neon_u8n4);
            }
            #undef K_CONST
            #undef K_F2
            #undef K_F3
            #undef K_F4
            #undef K_H2
            #undef K_H3
            #undef K_H4
            #undef K_U8N4
            #undef K_U8_4
            #undef K_S16N3
            #undef K_CMP32
            #undef K_CMP32_4
            #undef RSX_MANY_WC2
            #undef RSX_MANY_WC3
            #undef RSX_MANY_WC4
        }
    }
#endif
    _Alignas(64) u8 tile_buf[16384];
    u32 tile_cap = (u32)(sizeof(tile_buf) / stride);
    if (tile_cap > RSX_VTX_TILE) tile_cap = RSX_VTX_TILE;
    if (!tile_cap)
        return rsx_vertex_fetch_many_impl(plan, refs, count, out, NULL, RSX_VTX_TILE);
    return rsx_vertex_fetch_many_impl(plan, refs, count, out, tile_buf, tile_cap);
}

static u64 rsx_vertex_remap_hash(u64 value)
{
    value ^= value >> 33;
    value *= 0xff51afd7ed558ccdull;
    value ^= value >> 33;
    value *= 0xc4ceb9fe1a85ec53ull;
    value ^= value >> 33;
    return value;
}

int rsx_vertex_remap_build(
    rsx_vertex_remap* remap, rsx_vertex_ref* refs, u32 count,
    u32* unique_count)
{
    if (!remap || (!refs && count) || !unique_count)
        return 0;
    *unique_count = count;
    if (!count)
        return 1;

    if (count > remap->occurrence_capacity) {
        u32* occurrences = (u32*)realloc(
            remap->occurrence_to_unique, (size_t)count * sizeof(u32));
        if (!occurrences)
            return 0;
        remap->occurrence_to_unique = occurrences;
        remap->occurrence_capacity = count;
    }

    if (count > UINT_MAX / 2u)
        return 0;

    /* Fast O(1) generation-stamped LUT when all indices are 16-bit with a single base_index. */
    if (count >= 16u) {
        const u32 base0 = refs[0].base_index;
        u32 bad = 0u;
        for (u32 i = 0; i < count; i++)
            bad |= (refs[i].base_index ^ base0) | (refs[i].vertex_id >> 16);
        if (!bad) {
            if (!remap->u16_gen) {
                remap->u16_gen = (u32*)calloc(65536u, sizeof(u32));
                remap->u16_val = (u32*)malloc(65536u * sizeof(u32));
                remap->u16_cur_gen = 0u;
            }
            if (remap->u16_gen && remap->u16_val) {
                remap->u16_cur_gen++;
                if (!remap->u16_cur_gen) {
                    memset(remap->u16_gen, 0, 65536u * sizeof(u32));
                    remap->u16_cur_gen = 1u;
                }
                const u32 gen = remap->u16_cur_gen;
                u32* const gen_tbl = remap->u16_gen;
                u32* const val_tbl = remap->u16_val;
                u32* const occ = remap->occurrence_to_unique;
                u32 unique = 0u;
                for (u32 occurrence = 0; occurrence < count; occurrence++) {
                    const u32 vid = refs[occurrence].vertex_id;
                    if (gen_tbl[vid] != gen) {
                        gen_tbl[vid] = gen;
                        val_tbl[vid] = unique;
                        refs[unique].vertex_id = vid;
                        refs[unique].base_index = base0;
                        occ[occurrence] = unique;
                        unique++;
                    } else {
                        occ[occurrence] = val_tbl[vid];
                    }
                }
                *unique_count = unique;
                return 1;
            }
        }
    }

    u32 slot_capacity = 16u;
    const u32 required_slots = count * 2u;
    while (slot_capacity < required_slots) {
        if (slot_capacity > UINT_MAX / 2u)
            return 0;
        slot_capacity *= 2u;
    }
    if (slot_capacity > remap->slot_capacity) {
        rsx_vertex_remap_slot* slots = (rsx_vertex_remap_slot*)realloc(
            remap->slots, (size_t)slot_capacity * sizeof(*slots));
        if (!slots)
            return 0;
        remap->slots = slots;
        remap->slot_capacity = slot_capacity;
        memset(remap->slots, 0,
               (size_t)remap->slot_capacity * sizeof(*remap->slots));
        remap->generation = 1u;
    } else {
        remap->generation++;
        if (!remap->generation) {
            memset(remap->slots, 0,
                   (size_t)remap->slot_capacity * sizeof(*remap->slots));
            remap->generation = 1u;
        }
    }

    u32 unique = 0;
    const u32 mask = remap->slot_capacity - 1u;
    for (u32 occurrence = 0; occurrence < count; occurrence++) {
        const rsx_vertex_ref ref = refs[occurrence];
        const u64 key = ((u64)ref.base_index << 32) | ref.vertex_id;
        u32 slot_index = (u32)rsx_vertex_remap_hash(key) & mask;
        for (;;) {
            rsx_vertex_remap_slot* slot = &remap->slots[slot_index];
            if (slot->generation != remap->generation) {
                slot->key = key;
                slot->value = unique;
                slot->generation = remap->generation;
                refs[unique] = ref;
                remap->occurrence_to_unique[occurrence] = unique;
                unique++;
                break;
            }
            if (slot->key == key) {
                remap->occurrence_to_unique[occurrence] = slot->value;
                break;
            }
            slot_index = (slot_index + 1u) & mask;
        }
    }
    *unique_count = unique;
    return 1;
}

u32 rsx_vertex_remap_index(
    const rsx_vertex_remap* remap, u32 occurrence)
{
    return remap && occurrence < remap->occurrence_capacity
        ? remap->occurrence_to_unique[occurrence] : occurrence;
}

void rsx_vertex_remap_destroy(rsx_vertex_remap* remap)
{
    if (!remap)
        return;
    free(remap->occurrence_to_unique);
    free(remap->slots);
    free(remap->u16_gen);
    free(remap->u16_val);
    memset(remap, 0, sizeof(*remap));
}

int rsx_vertex_topology_plan(
    u32 primitive, int refs_remapped, int* indexed)
{
    if (!indexed)
        return 0;
    switch (primitive) {
    case RSX_PRIMITIVE_TRIANGLES:
        *indexed = refs_remapped != 0;
        return 1;
    case RSX_PRIMITIVE_TRIANGLE_STRIP:
    case RSX_PRIMITIVE_TRIANGLE_FAN:
    case RSX_PRIMITIVE_QUADS:
        *indexed = 1;
        return 1;
    default:
        *indexed = 0;
        return 0;
    }
}

static u32 rsx_compact_fmt_bytes(u8 fmt)
{
    switch (fmt) {
    case RSX_BE_VTX_F32x4:      return 16u;
    case RSX_BE_VTX_F32x3:      return 12u;
    case RSX_BE_VTX_F32x2:      return 8u;
    case RSX_BE_VTX_F32x1:      return 4u;
    case RSX_BE_VTX_UNORM8x4:   return 4u;
    case RSX_BE_VTX_USCALED8x4: return 4u;
    case RSX_BE_VTX_F16x4:      return 8u;
    case RSX_BE_VTX_F16x2:      return 4u;
    case RSX_BE_VTX_SNORM16x4:  return 8u;
    case RSX_BE_VTX_SNORM16x2:  return 4u;
    default:                    return 16u;
    }
}

int rsx_vertex_compact_plan_build(
    const rsx_vertex_fetch_plan* plan, rsx_compact_vtx_plan* out)
{
    if (!plan || !out) return 0;
    const u32 nslots = plan->layout.count;
    if (!nslots || nslots > RSX_DSP_NUM_VERTEX_ATTR) return 0;

    out->slot_count = nslots;
    out->const_count = 0u;
    out->has_nonplain = 0u;
    u32 v_off = 0u;

    for (u32 slot = 0; slot < nslots; slot++) {
        const u32 attr = plan->layout.attrs[slot];
        const rsx_vertex_fetch_attr* fetch = &plan->attr[attr];
        const u32 type = fetch->desc.type;
        const u32 size = fetch->desc.size;
        const u32 n = size < 4u ? size : 4u;

        out->src_type[slot] = (u8)type;
        out->src_n[slot] = (u8)n;
        out->src_freq[slot] = 0u;
        out->src_modulo[slot] = 0u;

        if (!type || !size) {
            const u32 cidx = out->const_count++;
            memcpy(out->const_vals[cidx], fetch->default_value, 16u);
            out->attribs[slot].buffer_id = 1u;
            out->attribs[slot].fmt = (u8)RSX_BE_VTX_F32x4;
            out->attribs[slot].offset = (u16)(cidx * 16u);
            out->src_base[slot] = NULL;
            out->src_first[slot] = 0u;
            out->src_span[slot] = 0u;
            out->src_fstride[slot] = 0u;
            continue;
        }

        if (!fetch->stable_base)
            return 0;

        const u32 freq = fetch->desc.frequency;
        const u32 modulo = (plan->divider_mask >> attr) & 1u;
        if (!rsx_vertex_freq_plain(freq, modulo)) {
            if (modulo && freq == 1u && fetch->stable_first == 0u) {
                if (rsx_vertex_decode_element(type, size, fetch->stable_base,
                                              out->const_vals[out->const_count])) {
                    const u32 cidx = out->const_count++;
                    out->attribs[slot].buffer_id = 1u;
                    out->attribs[slot].fmt = (u8)RSX_BE_VTX_F32x4;
                    out->attribs[slot].offset = (u16)(cidx * 16u);
                    out->src_base[slot] = NULL;
                    out->src_first[slot] = 0u;
                    out->src_span[slot] = 0u;
                    out->src_fstride[slot] = 0u;
                    continue;
                }
            }
            if (!((modulo && freq > 0u && freq <= 65535u) ||
                  (!modulo && freq > 1u && freq <= 65535u))) {
                return 0;
            }
            out->src_freq[slot] = (u16)freq;
            out->src_modulo[slot] = (u8)modulo;
            out->has_nonplain = 1u;
        }

        u8 cfmt = (u8)RSX_BE_VTX_F32x4;
        switch (type) {
        case RSX_VTX_TYPE_FLOAT:
            if      (n == 4u) cfmt = RSX_BE_VTX_F32x4;
            else if (n == 3u) cfmt = RSX_BE_VTX_F32x3;
            else if (n == 2u) cfmt = RSX_BE_VTX_F32x2;
            else if (n == 1u) cfmt = RSX_BE_VTX_F32x1;
            break;
        case RSX_VTX_TYPE_UNORM8:
            if (n == 4u || n == 3u) cfmt = RSX_BE_VTX_UNORM8x4;
            break;
        case RSX_VTX_TYPE_UINT8:
            if (n == 4u || n == 3u) cfmt = RSX_BE_VTX_USCALED8x4;
            break;
        case RSX_VTX_TYPE_HALF:
            if      (n == 4u || n == 3u) cfmt = RSX_BE_VTX_F16x4;
            else if (n == 2u) cfmt = RSX_BE_VTX_F16x2;
            break;
        case RSX_VTX_TYPE_SNORM16:
            if      (n == 4u || n == 3u) cfmt = RSX_BE_VTX_SNORM16x4;
            else if (n == 2u) cfmt = RSX_BE_VTX_SNORM16x2;
            break;
        case RSX_VTX_TYPE_CMP32:
            cfmt = RSX_BE_VTX_SNORM16x4;
            break;
        default:
            cfmt = RSX_BE_VTX_F32x4;
            break;
        }

        out->attribs[slot].buffer_id = 0u;
        out->attribs[slot].fmt = cfmt;
        out->attribs[slot].offset = (u16)v_off;
        v_off += rsx_compact_fmt_bytes(cfmt);

        out->src_base[slot] = fetch->stable_base;
        out->src_first[slot] = fetch->stable_first;
        out->src_span[slot] = fetch->stable_last - fetch->stable_first;
        out->src_fstride[slot] = fetch->stride;
    }

    out->compact_stride = v_off;
    return (v_off > 0u && v_off < plan->layout.stride) ? 1 : 0;
}

static inline void rsx_pack_be32_3(u8* __restrict d, const u8* __restrict s)
{
#if defined(__aarch64__) && defined(__ARM_NEON)
    vst1_u8(d, vrev32_u8(vld1_u8(s)));
#else
    u32 w0, w1;
    memcpy(&w0, s, 4u); memcpy(&w1, s + 4u, 4u);
    w0 = __builtin_bswap32(w0); w1 = __builtin_bswap32(w1);
    memcpy(d, &w0, 4u); memcpy(d + 4u, &w1, 4u);
#endif
    u32 w2;
    memcpy(&w2, s + 8u, 4u);
    w2 = __builtin_bswap32(w2);
    memcpy(d + 8u, &w2, 4u);
}

static inline void rsx_pack_be32_4(u8* __restrict d, const u8* __restrict s)
{
#if defined(__aarch64__) && defined(__ARM_NEON)
    vst1q_u8(d, vrev32q_u8(vld1q_u8(s)));
#else
    for (u32 c = 0; c < 4u; c++) {
        u32 w; memcpy(&w, s + c * 4u, 4u);
        w = __builtin_bswap32(w); memcpy(d + c * 4u, &w, 4u);
    }
#endif
}

static inline void rsx_pack_be32_2(u8* __restrict d, const u8* __restrict s)
{
#if defined(__aarch64__) && defined(__ARM_NEON)
    vst1_u8(d, vrev32_u8(vld1_u8(s)));
#else
    u32 w0, w1;
    memcpy(&w0, s, 4u); memcpy(&w1, s + 4u, 4u);
    w0 = __builtin_bswap32(w0); w1 = __builtin_bswap32(w1);
    memcpy(d, &w0, 4u); memcpy(d + 4u, &w1, 4u);
#endif
}

static inline void rsx_pack_cmp32_f32x4(u8* __restrict d, const u8* __restrict s)
{
    u32 word;
    memcpy(&word, s, 4u);
    word = __builtin_bswap32(word);
    const s32 ix = ((s32)(word << 21)) >> 21;
    const s32 iy = ((s32)(word << 10)) >> 21;
    const s32 iz = ((s32)word) >> 22;
#if defined(__aarch64__) && defined(__ARM_NEON)
    static const float kCmpScale[4] = { 1.0f / 1023.0f, 1.0f / 1023.0f, 1.0f / 511.0f, 1.0f };
    int32x4_t sv = { ix, iy, iz, 0 };
    float32x4_t fv = vmulq_f32(vcvtq_f32_s32(sv), vld1q_f32(kCmpScale));
    vst1q_f32((float*)d, vsetq_lane_f32(1.0f, fv, 3));
#else
    float* f = (float*)d;
    f[0] = (float)ix * (1.0f / 1023.0f);
    f[1] = (float)iy * (1.0f / 1023.0f);
    f[2] = (float)iz * (1.0f / 511.0f);
    f[3] = 1.0f;
#endif
}

static inline void rsx_pack_snorm16x3_f32x4(u8* __restrict d, const u8* __restrict s)
{
#if defined(__aarch64__) && defined(__ARM_NEON)
    static const float kInv32767 = 1.0f / 32767.0f;
    u32 h01; u16 h2;
    memcpy(&h01, s, 4u);
    memcpy(&h2, s + 4u, 2u);
    int16x4_t s16 = vreinterpret_s16_u8(vrev16_u8(
        vreinterpret_u8_u32(vcreate_u32((u64)h01 | ((u64)h2 << 32)))));
    float32x4_t fv = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(s16)), kInv32767);
    vst1q_f32((float*)d, vsetq_lane_f32(1.0f, fv, 3));
#else
    float* f = (float*)d;
    for (u32 c = 0; c < 3u; c++) {
        u16 w; memcpy(&w, s + c * 2u, 2u);
        f[c] = (float)(s16)__builtin_bswap16(w) * (1.0f / 32767.0f);
    }
    f[3] = 1.0f;
#endif
}

static inline void rsx_pack_u16x4_bswap(u8* __restrict d, const u8* __restrict s)
{
#if defined(__aarch64__) && defined(__ARM_NEON)
    vst1_u8(d, vrev16_u8(vld1_u8(s)));
#else
    for (u32 c = 0; c < 4u; c++) {
        u16 h; memcpy(&h, s + c * 2u, 2u); h = __builtin_bswap16(h); memcpy(d + c * 2u, &h, 2u);
    }
#endif
}

static inline void rsx_pack_u16x3_pad(u8* __restrict d, const u8* __restrict s, u16 w_val)
{
#if defined(__aarch64__) && defined(__ARM_NEON)
    u32 h01; u16 h2;
    memcpy(&h01, s, 4u);
    memcpy(&h2, s + 4u, 2u);
    uint16x4_t raw = vreinterpret_u16_u32(vcreate_u32((u64)h01 | ((u64)h2 << 32)));
    uint16x4_t swapped = vreinterpret_u16_u8(vrev16_u8(vreinterpret_u8_u16(raw)));
    swapped = vset_lane_u16(w_val, swapped, 3);
    vst1_u16((u16*)d, swapped);
#else
    for (u32 c = 0; c < 3u; c++) {
        u16 h; memcpy(&h, s + c * 2u, 2u); h = __builtin_bswap16(h); memcpy(d + c * 2u, &h, 2u);
    }
    memcpy(d + 6u, &w_val, 2u);
#endif
}

static inline void rsx_pack_u8x3_u8x4(u8* __restrict d, const u8* __restrict s, u8 w_val)
{
    u32 v = (u32)s[0] | ((u32)s[1] << 8) | ((u32)s[2] << 16) | ((u32)w_val << 24);
    memcpy(d, &v, 4u);
}

static inline s16 rsx_cmp_to_snorm16(s32 val, s32 max_abs)
{
    s32 scaled = (val * 32767) / max_abs;
    if (scaled > 32767) scaled = 32767;
    if (scaled < -32767) scaled = -32767;
    return (s16)scaled;
}

static inline void rsx_pack_cmp32_snorm16x4(u8* __restrict d, const u8* __restrict s)
{
    u32 word;
    memcpy(&word, s, 4u);
    word = __builtin_bswap32(word);
    const s32 ix = ((s32)(word << 21)) >> 21;
    const s32 iy = ((s32)(word << 10)) >> 21;
    const s32 iz = ((s32)word) >> 22;
    s16 out[4];
    out[0] = rsx_cmp_to_snorm16(ix, 1023);
    out[1] = rsx_cmp_to_snorm16(iy, 1023);
    out[2] = rsx_cmp_to_snorm16(iz, 511);
    out[3] = (s16)32767;
    memcpy(d, out, 8u);
}

static inline void rsx_pack_elem_compact(
    const rsx_compact_vtx_plan* cp, u32 slot, const u8* __restrict s, u8* __restrict d)
{
    switch (cp->attribs[slot].fmt) {
    case RSX_BE_VTX_F32x4:
        if (cp->src_type[slot] == RSX_VTX_TYPE_FLOAT && cp->src_n[slot] == 4u) {
            rsx_pack_be32_4(d, s);
            return;
        }
        if (cp->src_type[slot] == RSX_VTX_TYPE_CMP32) {
            rsx_pack_cmp32_f32x4(d, s);
            return;
        }
        if (cp->src_type[slot] == RSX_VTX_TYPE_SNORM16 && cp->src_n[slot] == 3u) {
            rsx_pack_snorm16x3_f32x4(d, s);
            return;
        }
        break;
    case RSX_BE_VTX_F32x3:
        rsx_pack_be32_3(d, s);
        return;
    case RSX_BE_VTX_F32x2:
        rsx_pack_be32_2(d, s);
        return;
    case RSX_BE_VTX_F32x1: {
        u32 w; memcpy(&w, s, 4u); w = __builtin_bswap32(w); memcpy(d, &w, 4u);
        return;
    }
    case RSX_BE_VTX_UNORM8x4:
        if (cp->src_n[slot] == 3u) { rsx_pack_u8x3_u8x4(d, s, 0xFFu); return; }
        memcpy(d, s, 4u);
        return;
    case RSX_BE_VTX_USCALED8x4:
        if (cp->src_n[slot] == 3u) { rsx_pack_u8x3_u8x4(d, s, 0x01u); return; }
        memcpy(d, s, 4u);
        return;
    case RSX_BE_VTX_F16x4:
        if (cp->src_n[slot] == 3u) { rsx_pack_u16x3_pad(d, s, 0x3C00u); return; }
        rsx_pack_u16x4_bswap(d, s);
        return;
    case RSX_BE_VTX_SNORM16x4:
        if (cp->src_type[slot] == RSX_VTX_TYPE_CMP32) { rsx_pack_cmp32_snorm16x4(d, s); return; }
        if (cp->src_n[slot] == 3u) { rsx_pack_u16x3_pad(d, s, 0x7FFFu); return; }
        rsx_pack_u16x4_bswap(d, s);
        return;
    case RSX_BE_VTX_F16x2:
    case RSX_BE_VTX_SNORM16x2: {
        u32 w; memcpy(&w, s, 4u);
        w = ((w & 0x00FF00FFu) << 8) | ((w & 0xFF00FF00u) >> 8);
        memcpy(d, &w, 4u);
        return;
    }
    default:
        break;
    }
    /* Fallback to F32x4 decode for non-native types (e.g., CMP32, UNORM8x3). */
    rsx_slot_prep tmp;
    memset(&tmp, 0, sizeof(tmp));
    tmp.type = cp->src_type[slot];
    tmp.n = cp->src_n[slot];
    rsx_decode_slot_fast(&tmp, s, (float*)d);
}

static inline void rsx_compact_mod_range(u32 first_elem, u32 count, u32 freq, u32* rmin, u32* rmax)
{
    if (count >= freq) {
        *rmin = 0u;
        *rmax = freq - 1u;
    } else {
        const u32 r0 = first_elem % freq;
        const u32 r1 = (first_elem + count - 1u) % freq;
        if (r0 <= r1) {
            *rmin = r0;
            *rmax = r1;
        } else {
            *rmin = 0u;
            *rmax = freq - 1u;
        }
    }
}

/* Hoisted-switch tile packers: evaluate format once per (tile, slot) rather than per vertex. */
#define RSX_SLOT_CASE_LOOP(PREFETCH_FN, SRC_FN, PACK_BODY) \
    do { \
        for (u32 i = 0; i < tn; i++, d += cstride) { \
            PREFETCH_FN; \
            const u8* __restrict s = SRC_FN; \
            PACK_BODY; \
        } \
    } while (0)

#define RSX_DISPATCH_SLOT_TILE(PREFETCH_FN, SRC_FN) \
    do { \
        switch (cp->attribs[slot].fmt) { \
        case RSX_BE_VTX_F32x4: \
            if (cp->src_type[slot] == RSX_VTX_TYPE_FLOAT && cp->src_n[slot] == 4u) { \
                RSX_SLOT_CASE_LOOP(PREFETCH_FN, SRC_FN, rsx_pack_be32_4(d, s)); \
            } else if (cp->src_type[slot] == RSX_VTX_TYPE_CMP32) { \
                RSX_SLOT_CASE_LOOP(PREFETCH_FN, SRC_FN, rsx_pack_cmp32_f32x4(d, s)); \
            } else if (cp->src_type[slot] == RSX_VTX_TYPE_SNORM16 && cp->src_n[slot] == 3u) { \
                RSX_SLOT_CASE_LOOP(PREFETCH_FN, SRC_FN, rsx_pack_snorm16x3_f32x4(d, s)); \
            } else { \
                RSX_SLOT_CASE_LOOP(PREFETCH_FN, SRC_FN, rsx_pack_elem_compact(cp, slot, s, d)); \
            } \
            break; \
        case RSX_BE_VTX_F32x3: \
            RSX_SLOT_CASE_LOOP(PREFETCH_FN, SRC_FN, rsx_pack_be32_3(d, s)); \
            break; \
        case RSX_BE_VTX_F32x2: \
            RSX_SLOT_CASE_LOOP(PREFETCH_FN, SRC_FN, rsx_pack_be32_2(d, s)); \
            break; \
        case RSX_BE_VTX_F32x1: \
            RSX_SLOT_CASE_LOOP(PREFETCH_FN, SRC_FN, { u32 w; memcpy(&w, s, 4u); w = __builtin_bswap32(w); memcpy(d, &w, 4u); }); \
            break; \
        case RSX_BE_VTX_UNORM8x4: \
            if (cp->src_n[slot] == 3u) { \
                RSX_SLOT_CASE_LOOP(PREFETCH_FN, SRC_FN, rsx_pack_u8x3_u8x4(d, s, 0xFFu)); \
            } else { \
                RSX_SLOT_CASE_LOOP(PREFETCH_FN, SRC_FN, memcpy(d, s, 4u)); \
            } \
            break; \
        case RSX_BE_VTX_USCALED8x4: \
            if (cp->src_n[slot] == 3u) { \
                RSX_SLOT_CASE_LOOP(PREFETCH_FN, SRC_FN, rsx_pack_u8x3_u8x4(d, s, 0x01u)); \
            } else { \
                RSX_SLOT_CASE_LOOP(PREFETCH_FN, SRC_FN, memcpy(d, s, 4u)); \
            } \
            break; \
        case RSX_BE_VTX_F16x4: \
            if (cp->src_n[slot] == 3u) { \
                RSX_SLOT_CASE_LOOP(PREFETCH_FN, SRC_FN, rsx_pack_u16x3_pad(d, s, 0x3C00u)); \
            } else { \
                RSX_SLOT_CASE_LOOP(PREFETCH_FN, SRC_FN, rsx_pack_u16x4_bswap(d, s)); \
            } \
            break; \
        case RSX_BE_VTX_SNORM16x4: \
            if (cp->src_type[slot] == RSX_VTX_TYPE_CMP32) { \
                RSX_SLOT_CASE_LOOP(PREFETCH_FN, SRC_FN, rsx_pack_cmp32_snorm16x4(d, s)); \
            } else if (cp->src_n[slot] == 3u) { \
                RSX_SLOT_CASE_LOOP(PREFETCH_FN, SRC_FN, rsx_pack_u16x3_pad(d, s, 0x7FFFu)); \
            } else { \
                RSX_SLOT_CASE_LOOP(PREFETCH_FN, SRC_FN, rsx_pack_u16x4_bswap(d, s)); \
            } \
            break; \
        case RSX_BE_VTX_F16x2: \
        case RSX_BE_VTX_SNORM16x2: \
            RSX_SLOT_CASE_LOOP(PREFETCH_FN, SRC_FN, { u32 w; memcpy(&w, s, 4u); w = ((w & 0x00FF00FFu) << 8) | ((w & 0xFF00FF00u) >> 8); memcpy(d, &w, 4u); }); \
            break; \
        default: \
            RSX_SLOT_CASE_LOOP(PREFETCH_FN, SRC_FN, rsx_pack_elem_compact(cp, slot, s, d)); \
            break; \
        } \
    } while (0)

static void rsx_pack_slot_seq(
    const rsx_compact_vtx_plan* cp, u32 slot, const u8* s_in, u8* d, u32 tn, u32 fs, u32 cstride)
{
    RSX_DISPATCH_SLOT_TILE(
        { if (i + 8u < tn) __builtin_prefetch(s_in + (u64)(i + 8u) * fs, 0, 0); },
        (s_in + (u64)i * fs));
}

static void rsx_pack_slot_idx(
    const rsx_compact_vtx_plan* cp, u32 slot, const u8* base, u32 first,
    const u32* elems, u8* d, u32 tn, u32 fs, u32 cstride)
{
    RSX_DISPATCH_SLOT_TILE(
        { if (i + 4u < tn) __builtin_prefetch(base + (u64)(elems[i + 4u] - first) * fs, 0, 0); },
        (base + (u64)(elems[i] - first) * fs));
}

#undef RSX_DISPATCH_SLOT_TILE
#undef RSX_SLOT_CASE_LOOP

int rsx_vertex_pack_compact_range(
    const rsx_vertex_fetch_plan* plan, const rsx_compact_vtx_plan* cp,
    u32 first_elem, u32 count, u8* out)
{
    (void)plan;
    if (!cp || !out || !count) return 0;
    const u32 el0 = first_elem & 0x000FFFFFu;

    const u32 nslots = cp->slot_count;
    const u32 cstride = cp->compact_stride;
    const u8* sptrs[RSX_DSP_NUM_VERTEX_ATTR];
    for (u32 slot = 0; slot < nslots; slot++) {
        if (cp->attribs[slot].buffer_id != 0u) { sptrs[slot] = NULL; continue; }
        if (cp->src_modulo[slot]) {
            const u32 freq = cp->src_freq[slot];
            if (!freq || (u64)first_elem + (u64)(count - 1u) > 0xFFFFFFFFull) return 0;
            u32 rmin = 0u, rmax = 0u;
            rsx_compact_mod_range(first_elem, count, freq, &rmin, &rmax);
            if (rmin < cp->src_first[slot] || (rmax - cp->src_first[slot]) > cp->src_span[slot])
                return 0;
            sptrs[slot] = cp->src_base[slot];
        } else if (cp->src_freq[slot] > 1u) {
            const u32 freq = cp->src_freq[slot];
            if ((u64)first_elem + (u64)(count - 1u) > 0xFFFFFFFFull) return 0;
            const u32 dmin = first_elem / freq;
            const u32 dmax = (first_elem + count - 1u) / freq;
            if (dmin < cp->src_first[slot] || (dmax - cp->src_first[slot]) > cp->src_span[slot])
                return 0;
            sptrs[slot] = cp->src_base[slot] + (u64)(dmin - cp->src_first[slot]) * cp->src_fstride[slot];
        } else {
            if (el0 + count > 0x00100000u) return 0;
            if (el0 < cp->src_first[slot] || (el0 - cp->src_first[slot]) + count - 1u > cp->src_span[slot])
                return 0;
            sptrs[slot] = cp->src_base[slot] + (u64)(el0 - cp->src_first[slot]) * cp->src_fstride[slot];
        }
    }

    if (!cp->has_nonplain) {
        /* Fast path #1: top0 grass = F32x4 + CONST + F32x2 -> 24 B/vert */
        if (nslots == 3u && cstride == 24u &&
            cp->attribs[0].buffer_id == 0u && cp->attribs[0].fmt == RSX_BE_VTX_F32x4 &&
            cp->src_type[0] == RSX_VTX_TYPE_FLOAT && cp->src_n[0] == 4u &&
            cp->attribs[1].buffer_id == 1u &&
            cp->attribs[2].buffer_id == 0u && cp->attribs[2].fmt == RSX_BE_VTX_F32x2) {
            const u8* s0 = sptrs[0];
            const u8* s2 = sptrs[2];
            const u32 fs0 = cp->src_fstride[0];
            const u32 fs2 = cp->src_fstride[2];
            u8* __restrict d = out;
            if (fs0 == 24u && fs2 == 24u && s2 == s0 + 16u) {
                const size_t total = (size_t)count * 24u;
                size_t b = 0;
                for (; b + 48u <= total; b += 48u) {
                    if ((b & 255u) == 0u && b + 512u <= total)
                        __builtin_prefetch(s0 + b + 512u, 0, 0);
                    rsx_pack_be32_4(d + b,       s0 + b);
                    rsx_pack_be32_4(d + b + 16u, s0 + b + 16u);
                    rsx_pack_be32_4(d + b + 32u, s0 + b + 32u);
                }
                for (; b + 24u <= total; b += 24u) {
                    rsx_pack_be32_4(d + b,       s0 + b);
                    rsx_pack_be32_2(d + b + 16u, s0 + b + 16u);
                }
                return 1;
            }
            u32 i = 0;
            for (; i + 4u <= count; i += 4u, s0 += (size_t)fs0 * 4u, s2 += (size_t)fs2 * 4u, d += 96u) {
                if (i + 16u < count) {
                    __builtin_prefetch(s0 + (size_t)fs0 * 16u, 0, 0);
                    if (fs2 != fs0 || (size_t)(s2 > s0 ? s2 - s0 : s0 - s2) >= 64u)
                        __builtin_prefetch(s2 + (size_t)fs2 * 16u, 0, 0);
                }
                rsx_pack_be32_4(d,       s0);                  rsx_pack_be32_2(d + 16u, s2);
                rsx_pack_be32_4(d + 24u, s0 + fs0);            rsx_pack_be32_2(d + 40u, s2 + fs2);
                rsx_pack_be32_4(d + 48u, s0 + (size_t)fs0*2u); rsx_pack_be32_2(d + 64u, s2 + (size_t)fs2*2u);
                rsx_pack_be32_4(d + 72u, s0 + (size_t)fs0*3u); rsx_pack_be32_2(d + 88u, s2 + (size_t)fs2*3u);
            }
            for (; i < count; i++, s0 += fs0, s2 += fs2, d += 24u) {
                rsx_pack_be32_4(d, s0);
                rsx_pack_be32_2(d + 16u, s2);
            }
            return 1;
        }

        /* Fast path #2: top1 = F32x3 + UNORM8x4 + F32x2 -> 24 B/vert */
        if (nslots == 3u && cstride == 24u &&
            cp->attribs[0].buffer_id == 0u && cp->attribs[0].fmt == RSX_BE_VTX_F32x3 &&
            cp->attribs[1].buffer_id == 0u && cp->attribs[1].fmt == RSX_BE_VTX_UNORM8x4 &&
            cp->src_n[1] == 4u &&
            cp->attribs[2].buffer_id == 0u && cp->attribs[2].fmt == RSX_BE_VTX_F32x2) {
            const u8* s0 = sptrs[0];
            const u8* s1 = sptrs[1];
            const u8* s2 = sptrs[2];
            const u32 fs0 = cp->src_fstride[0];
            const u32 fs1 = cp->src_fstride[1];
            const u32 fs2 = cp->src_fstride[2];
            u8* __restrict d = out;
            u32 i = 0;
            for (; i + 4u <= count; i += 4u, s0 += (size_t)fs0 * 4u, s1 += (size_t)fs1 * 4u, s2 += (size_t)fs2 * 4u, d += 96u) {
                if (i + 16u < count) {
                    __builtin_prefetch(s0 + (size_t)fs0 * 16u, 0, 0);
                    if (fs1 != fs0 || (size_t)(s1 > s0 ? s1 - s0 : s0 - s1) >= 64u)
                        __builtin_prefetch(s1 + (size_t)fs1 * 16u, 0, 0);
                    if (fs2 != fs0 || (size_t)(s2 > s0 ? s2 - s0 : s0 - s2) >= 64u)
                        __builtin_prefetch(s2 + (size_t)fs2 * 16u, 0, 0);
                }
                rsx_pack_be32_3(d,       s0);                  memcpy(d + 12u, s1,                  4u); rsx_pack_be32_2(d + 16u, s2);
                rsx_pack_be32_3(d + 24u, s0 + fs0);            memcpy(d + 36u, s1 + fs1,            4u); rsx_pack_be32_2(d + 40u, s2 + fs2);
                rsx_pack_be32_3(d + 48u, s0 + (size_t)fs0*2u); memcpy(d + 60u, s1 + (size_t)fs1*2u, 4u); rsx_pack_be32_2(d + 64u, s2 + (size_t)fs2*2u);
                rsx_pack_be32_3(d + 72u, s0 + (size_t)fs0*3u); memcpy(d + 84u, s1 + (size_t)fs1*3u, 4u); rsx_pack_be32_2(d + 88u, s2 + (size_t)fs2*3u);
            }
            for (; i < count; i++, s0 += fs0, s1 += fs1, s2 += fs2, d += 24u) {
                rsx_pack_be32_3(d, s0);
                memcpy(d + 12u, s1, 4u);
                rsx_pack_be32_2(d + 16u, s2);
            }
            return 1;
        }

        /* Fast path #3: F32x3 + CONST + F32x2 -> 20 B/vert */
        if (nslots == 3u && cstride == 20u &&
            cp->attribs[0].buffer_id == 0u && cp->attribs[0].fmt == RSX_BE_VTX_F32x3 &&
            cp->attribs[1].buffer_id == 1u &&
            cp->attribs[2].buffer_id == 0u && cp->attribs[2].fmt == RSX_BE_VTX_F32x2) {
            const u8* s0 = sptrs[0];
            const u8* s2 = sptrs[2];
            const u32 fs0 = cp->src_fstride[0];
            const u32 fs2 = cp->src_fstride[2];
            u8* __restrict d = out;
            for (u32 i = 0; i < count; i++, s0 += fs0, s2 += fs2, d += 20u) {
                rsx_pack_be32_3(d, s0);
                rsx_pack_be32_2(d + 12u, s2);
            }
            return 1;
        }

        /* Fast path #4: F32x3 + F32x2 -> 20 B/vert */
        if (nslots == 2u && cstride == 20u &&
            cp->attribs[0].buffer_id == 0u && cp->attribs[0].fmt == RSX_BE_VTX_F32x3 &&
            cp->attribs[1].buffer_id == 0u && cp->attribs[1].fmt == RSX_BE_VTX_F32x2) {
            const u8* s0 = sptrs[0];
            const u8* s1 = sptrs[1];
            const u32 fs0 = cp->src_fstride[0];
            const u32 fs1 = cp->src_fstride[1];
            u8* __restrict d = out;
            for (u32 i = 0; i < count; i++, s0 += fs0, s1 += fs1, d += 20u) {
                rsx_pack_be32_3(d, s0);
                rsx_pack_be32_2(d + 12u, s1);
            }
            return 1;
        }

        /* Fast path #5: F32x3 + SNORM16x4(SNORM16x3) + UNORM8x4 + F32x2 -> 32 B/vert */
        if (nslots == 4u && cstride == 32u &&
            cp->attribs[0].buffer_id == 0u && cp->attribs[0].fmt == RSX_BE_VTX_F32x3 &&
            cp->attribs[1].buffer_id == 0u && cp->attribs[1].fmt == RSX_BE_VTX_SNORM16x4 &&
            cp->src_type[1] == RSX_VTX_TYPE_SNORM16 && cp->src_n[1] == 3u &&
            cp->attribs[2].buffer_id == 0u && cp->attribs[2].fmt == RSX_BE_VTX_UNORM8x4 &&
            cp->src_n[2] == 4u &&
            cp->attribs[3].buffer_id == 0u && cp->attribs[3].fmt == RSX_BE_VTX_F32x2) {
            const u8* s0 = sptrs[0];
            const u8* s1 = sptrs[1];
            const u8* s2 = sptrs[2];
            const u8* s3 = sptrs[3];
            const u32 fs0 = cp->src_fstride[0];
            const u32 fs1 = cp->src_fstride[1];
            const u32 fs2 = cp->src_fstride[2];
            const u32 fs3 = cp->src_fstride[3];
            u8* __restrict d = out;
            u32 i = 0;
            for (; i + 4u <= count; i += 4u, s0 += (size_t)fs0 * 4u, s1 += (size_t)fs1 * 4u, s2 += (size_t)fs2 * 4u, s3 += (size_t)fs3 * 4u, d += 128u) {
                if (i + 16u < count) __builtin_prefetch(s0 + (size_t)fs0 * 16u, 0, 0);
                rsx_pack_be32_3(d,       s0);                  rsx_pack_u16x3_pad(d + 12u,  s1,                  0x7FFFu); memcpy(d + 20u,  s2,                  4u); rsx_pack_be32_2(d + 24u,  s3);
                rsx_pack_be32_3(d + 32u, s0 + fs0);            rsx_pack_u16x3_pad(d + 44u,  s1 + fs1,            0x7FFFu); memcpy(d + 52u,  s2 + fs2,            4u); rsx_pack_be32_2(d + 56u,  s3 + fs3);
                rsx_pack_be32_3(d + 64u, s0 + (size_t)fs0*2u); rsx_pack_u16x3_pad(d + 76u,  s1 + (size_t)fs1*2u, 0x7FFFu); memcpy(d + 84u,  s2 + (size_t)fs2*2u, 4u); rsx_pack_be32_2(d + 88u,  s3 + (size_t)fs3*2u);
                rsx_pack_be32_3(d + 96u, s0 + (size_t)fs0*3u); rsx_pack_u16x3_pad(d + 108u, s1 + (size_t)fs1*3u, 0x7FFFu); memcpy(d + 116u, s2 + (size_t)fs2*3u, 4u); rsx_pack_be32_2(d + 120u, s3 + (size_t)fs3*3u);
            }
            for (; i < count; i++, s0 += fs0, s1 += fs1, s2 += fs2, s3 += fs3, d += 32u) {
                rsx_pack_be32_3(d, s0);
                rsx_pack_u16x3_pad(d + 12u, s1, 0x7FFFu);
                memcpy(d + 20u, s2, 4u);
                rsx_pack_be32_2(d + 24u, s3);
            }
            return 1;
        }

        /* Fast path #6: F32x3 + F32x2 + USCALED8x4 + (F32x2 | UNORM8x4) */
        if (nslots == 4u &&
            cp->attribs[0].buffer_id == 0u && cp->attribs[0].fmt == RSX_BE_VTX_F32x3 &&
            cp->attribs[1].buffer_id == 0u && cp->attribs[1].fmt == RSX_BE_VTX_F32x2 &&
            cp->attribs[2].buffer_id == 0u && cp->attribs[2].fmt == RSX_BE_VTX_USCALED8x4 && cp->src_n[2] == 4u &&
            cp->attribs[3].buffer_id == 0u &&
            ((cp->attribs[3].fmt == RSX_BE_VTX_F32x2) ||
             (cp->attribs[3].fmt == RSX_BE_VTX_UNORM8x4 && cp->src_n[3] == 4u))) {
            const u8* s0 = sptrs[0];
            const u8* s1 = sptrs[1];
            const u8* s2 = sptrs[2];
            const u8* s3 = sptrs[3];
            const u32 fs0 = cp->src_fstride[0];
            const u32 fs1 = cp->src_fstride[1];
            const u32 fs2 = cp->src_fstride[2];
            const u32 fs3 = cp->src_fstride[3];
            const u32 o1 = cp->attribs[1].offset;
            const u32 o2 = cp->attribs[2].offset;
            const u32 o3 = cp->attribs[3].offset;
            u8* __restrict d = out;
            if (cp->attribs[3].fmt == RSX_BE_VTX_F32x2) {
                for (u32 i = 0; i < count; i++, s0 += fs0, s1 += fs1, s2 += fs2, s3 += fs3, d += cstride) {
                    if ((i & 7u) == 0u && i + 16u < count) __builtin_prefetch(s0 + (size_t)fs0 * 16u, 0, 0);
                    rsx_pack_be32_3(d, s0);
                    rsx_pack_be32_2(d + o1, s1);
                    memcpy(d + o2, s2, 4u);
                    rsx_pack_be32_2(d + o3, s3);
                }
            } else {
                for (u32 i = 0; i < count; i++, s0 += fs0, s1 += fs1, s2 += fs2, s3 += fs3, d += cstride) {
                    if ((i & 7u) == 0u && i + 16u < count) __builtin_prefetch(s0 + (size_t)fs0 * 16u, 0, 0);
                    rsx_pack_be32_3(d, s0);
                    rsx_pack_be32_2(d + o1, s1);
                    memcpy(d + o2, s2, 4u);
                    memcpy(d + o3, s3, 4u);
                }
            }
            return 1;
        }

        /* For large multi-slot draws, use L1-tiled slot-major packing + WC burst stream */
        if (count < 16u) {
            u32 a_slot[16];
            u32 a_off[16];
            u32 a_fs[16];
            const u8* a_ptr[16];
            u32 a_cnt = 0u;
            for (u32 slot = 0; slot < nslots; slot++) {
                if (cp->attribs[slot].buffer_id != 0u) continue;
                a_slot[a_cnt] = slot;
                a_off[a_cnt]  = cp->attribs[slot].offset;
                a_fs[a_cnt]   = cp->src_fstride[slot];
                a_ptr[a_cnt]  = sptrs[slot];
                a_cnt++;
            }
            u8* __restrict d = out;
            for (u32 i = 0; i < count; i++, d += cstride) {
                for (u32 k = 0; k < a_cnt; k++) {
                    rsx_pack_elem_compact(cp, a_slot[k], a_ptr[k], d + a_off[k]);
                    a_ptr[k] += a_fs[k];
                }
            }
            return 1;
        }
    } else if (nslots == 3u && cstride == 24u &&
               cp->attribs[0].buffer_id == 0u && cp->attribs[0].fmt == RSX_BE_VTX_F32x4 &&
               cp->src_type[0] == RSX_VTX_TYPE_FLOAT && cp->src_n[0] == 4u &&
               !cp->src_modulo[0] && cp->src_freq[0] <= 1u &&
               cp->attribs[1].buffer_id == 1u &&
               cp->attribs[2].buffer_id == 0u && cp->attribs[2].fmt == RSX_BE_VTX_F32x2 &&
               cp->src_modulo[2] && cp->src_freq[2] > 0u && cp->src_freq[2] <= 16u) {
        /* Fast path #1B: top0 grass = F32x4 (plain) + CONST + F32x2 (modulo <= 16 LUT) */
        const u32 freq = cp->src_freq[2];
        u32 rmin2 = 0u, rmax2 = 0u;
        rsx_compact_mod_range(first_elem, count, freq, &rmin2, &rmax2);
        u64 uv_lut[16];
        memset(uv_lut, 0, sizeof(uv_lut));
        for (u32 k = rmin2; k <= rmax2; k++) {
            rsx_pack_be32_2((u8*)&uv_lut[k],
                            cp->src_base[2] + (u64)(k - cp->src_first[2]) * cp->src_fstride[2]);
        }
        const u8* s0 = sptrs[0];
        const u32 fs0 = cp->src_fstride[0];
        u8* __restrict d = out;
        if (freq == 4u && (first_elem & 3u) == 0u) {
            const u64 uv0 = uv_lut[0], uv1 = uv_lut[1], uv2 = uv_lut[2], uv3 = uv_lut[3];
            u32 i = 0;
            for (; i + 4u <= count; i += 4u, s0 += (size_t)fs0 * 4u, d += 96u) {
                if (i + 16u < count) __builtin_prefetch(s0 + (size_t)fs0 * 16u, 0, 0);
                rsx_pack_be32_4(d,       s0);                  memcpy(d + 16u, &uv0, 8u);
                rsx_pack_be32_4(d + 24u, s0 + fs0);            memcpy(d + 40u, &uv1, 8u);
                rsx_pack_be32_4(d + 48u, s0 + (size_t)fs0*2u); memcpy(d + 64u, &uv2, 8u);
                rsx_pack_be32_4(d + 72u, s0 + (size_t)fs0*3u); memcpy(d + 88u, &uv3, 8u);
            }
            u32 rem = 0u;
            for (; i < count; i++, s0 += fs0, d += 24u) {
                rsx_pack_be32_4(d, s0);
                memcpy(d + 16u, &uv_lut[rem], 8u);
                if (++rem == 4u) rem = 0u;
            }
            return 1;
        }
        u32 rem = first_elem % freq;
        for (u32 i = 0; i < count; i++, s0 += fs0, d += 24u) {
            rsx_pack_be32_4(d, s0);
            memcpy(d + 16u, &uv_lut[rem], 8u);
            if (++rem == freq) rem = 0u;
        }
        return 1;
    } else if (nslots == 3u && cstride == 24u &&
               cp->attribs[0].buffer_id == 0u && cp->attribs[0].fmt == RSX_BE_VTX_F32x4 &&
               cp->src_type[0] == RSX_VTX_TYPE_FLOAT && cp->src_n[0] == 4u &&
               !cp->src_modulo[0] &&
               cp->attribs[1].buffer_id == 1u &&
               cp->attribs[2].buffer_id == 0u && cp->attribs[2].fmt == RSX_BE_VTX_F32x2 &&
               !cp->src_modulo[2]) {
        /* Fast path #1C: top0 F32x4 + CONST + F32x2 with divisor freq > 1 */
        const u8* s0 = sptrs[0];
        const u8* s2 = sptrs[2];
        const u32 fs0 = cp->src_fstride[0];
        const u32 fs2 = cp->src_fstride[2];
        const u32 f0 = cp->src_freq[0] > 1u ? cp->src_freq[0] : 1u;
        const u32 f2 = cp->src_freq[2] > 1u ? cp->src_freq[2] : 1u;
        u32 rep0 = (f0 > 1u) ? (first_elem % f0) : 0u;
        u32 rep2 = (f2 > 1u) ? (first_elem % f2) : 0u;
        u8* __restrict d = out;
        for (u32 i = 0; i < count; i++, d += 24u) {
            rsx_pack_be32_4(d, s0);
            rsx_pack_be32_2(d + 16u, s2);
            if (++rep0 == f0) { rep0 = 0u; s0 += fs0; }
            if (++rep2 == f2) { rep2 = 0u; s2 += fs2; }
        }
        return 1;
    }

    /* General tiled compact packer for any multi-slot layout (including non-plain) */
    _Alignas(64) u8 tile[16384];
    u32 tile_cap = (u32)(sizeof(tile) / cstride);
    if (tile_cap > RSX_VTX_TILE) tile_cap = RSX_VTX_TILE;
    if (!tile_cap) return 0;

    for (u32 t0 = 0; t0 < count; t0 += tile_cap) {
        const u32 tn = (count - t0 < tile_cap) ? (count - t0) : tile_cap;
        for (u32 slot = 0; slot < nslots; slot++) {
            if (cp->attribs[slot].buffer_id != 0u) continue;
            const u32 off = cp->attribs[slot].offset;
            const u32 fs = cp->src_fstride[slot];
            u8* d = tile + off;
            if (cp->src_modulo[slot]) {
                const u32 freq = cp->src_freq[slot];
                const u8* const base = cp->src_base[slot];
                const u32 f0 = cp->src_first[slot];
                u32 rem = (first_elem + t0) % freq;
                for (u32 i = 0; i < tn; i++, d += cstride) {
                    rsx_pack_elem_compact(cp, slot, base + (u64)(rem - f0) * fs, d);
                    if (++rem == freq) rem = 0u;
                }
            } else if (cp->src_freq[slot] > 1u) {
                const u32 freq = cp->src_freq[slot];
                const u32 elem0 = first_elem + t0;
                const u32 cur = elem0 / freq;
                u32 rep = elem0 % freq;
                const u8* s = cp->src_base[slot] + (u64)(cur - cp->src_first[slot]) * fs;
                for (u32 i = 0; i < tn; i++, d += cstride) {
                    rsx_pack_elem_compact(cp, slot, s, d);
                    if (++rep == freq) { rep = 0u; s += fs; }
                }
            } else {
                rsx_pack_slot_seq(cp, slot, sptrs[slot] + (u64)t0 * fs, d, tn, fs, cstride);
            }
        }
        rsx_wc_stream_copy(out + (size_t)t0 * cstride, tile, (size_t)tn * cstride);
    }
    return 1;
}

int rsx_vertex_pack_compact_many(
    const rsx_vertex_fetch_plan* plan, const rsx_compact_vtx_plan* cp,
    const rsx_vertex_ref* refs, u32 count, u8* out)
{
    (void)plan;
    if (!cp || !refs || !out || !count) return 0;
    const u32 nslots = cp->slot_count;
    const u32 cstride = cp->compact_stride;

    if (!cp->has_nonplain) {
        u32 min_e = 0xFFFFFFFFu, max_e = 0u;
        for (u32 i = 0; i < count; i++) {
            const u32 e = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
            if (e < min_e) min_e = e;
            if (e > max_e) max_e = e;
        }
        for (u32 slot = 0; slot < nslots; slot++) {
            if (cp->attribs[slot].buffer_id != 0u) continue;
            if (min_e < cp->src_first[slot] || (max_e - cp->src_first[slot]) > cp->src_span[slot])
                return 0;
        }

        if (nslots == 3u && cstride == 24u &&
            cp->attribs[0].buffer_id == 0u && cp->attribs[0].fmt == RSX_BE_VTX_F32x4 &&
            cp->src_type[0] == RSX_VTX_TYPE_FLOAT && cp->src_n[0] == 4u &&
            cp->attribs[1].buffer_id == 1u &&
            cp->attribs[2].buffer_id == 0u && cp->attribs[2].fmt == RSX_BE_VTX_F32x2) {
            const u8* const b0 = cp->src_base[0]; const u32 f0 = cp->src_first[0]; const u32 fs0 = cp->src_fstride[0];
            const u8* const b2 = cp->src_base[2]; const u32 f2 = cp->src_first[2]; const u32 fs2 = cp->src_fstride[2];
            u8* __restrict d = out;
            for (u32 i = 0; i < count; i++, d += 24u) {
                if (i + 4u < count) {
                    const u32 pe = (refs[i + 4u].vertex_id + refs[i + 4u].base_index) & 0x000FFFFFu;
                    __builtin_prefetch(b0 + (u64)(pe - f0) * fs0, 0, 0);
                    __builtin_prefetch(b2 + (u64)(pe - f2) * fs2, 0, 0);
                }
                const u32 e = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                rsx_pack_be32_4(d,       b0 + (u64)(e - f0) * fs0);
                rsx_pack_be32_2(d + 16u, b2 + (u64)(e - f2) * fs2);
            }
            return 1;
        }

        if (nslots == 3u && cstride == 24u &&
            cp->attribs[0].buffer_id == 0u && cp->attribs[0].fmt == RSX_BE_VTX_F32x3 &&
            cp->attribs[1].buffer_id == 0u && cp->attribs[1].fmt == RSX_BE_VTX_UNORM8x4 &&
            cp->src_n[1] == 4u &&
            cp->attribs[2].buffer_id == 0u && cp->attribs[2].fmt == RSX_BE_VTX_F32x2) {
            const u8* const b0 = cp->src_base[0]; const u32 f0 = cp->src_first[0]; const u32 fs0 = cp->src_fstride[0];
            const u8* const b1 = cp->src_base[1]; const u32 f1 = cp->src_first[1]; const u32 fs1 = cp->src_fstride[1];
            const u8* const b2 = cp->src_base[2]; const u32 f2 = cp->src_first[2]; const u32 fs2 = cp->src_fstride[2];
            u8* __restrict d = out;
            for (u32 i = 0; i < count; i++, d += 24u) {
                if (i + 4u < count) {
                    const u32 pe = (refs[i + 4u].vertex_id + refs[i + 4u].base_index) & 0x000FFFFFu;
                    __builtin_prefetch(b0 + (u64)(pe - f0) * fs0, 0, 0);
                    __builtin_prefetch(b1 + (u64)(pe - f1) * fs1, 0, 0);
                    __builtin_prefetch(b2 + (u64)(pe - f2) * fs2, 0, 0);
                }
                const u32 e = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                rsx_pack_be32_3(d, b0 + (u64)(e - f0) * fs0);
                memcpy(d + 12u,    b1 + (u64)(e - f1) * fs1, 4u);
                rsx_pack_be32_2(d + 16u, b2 + (u64)(e - f2) * fs2);
            }
            return 1;
        }

        /* For large indexed multi-slot draws, use L1-tiled slot-major packing + WC burst stream */
        if (count < 16u) {
            u32 a_slot[16];
            u32 a_off[16];
            u32 a_first[16];
            u32 a_fs[16];
            const u8* a_base[16];
            u32 a_cnt = 0u;
            for (u32 slot = 0; slot < nslots; slot++) {
                if (cp->attribs[slot].buffer_id != 0u) continue;
                a_slot[a_cnt]  = slot;
                a_off[a_cnt]   = cp->attribs[slot].offset;
                a_first[a_cnt] = cp->src_first[slot];
                a_fs[a_cnt]    = cp->src_fstride[slot];
                a_base[a_cnt]  = cp->src_base[slot];
                a_cnt++;
            }
            u8* __restrict d = out;
            for (u32 i = 0; i < count; i++, d += cstride) {
                const u32 e = (refs[i].vertex_id + refs[i].base_index) & 0x000FFFFFu;
                for (u32 k = 0; k < a_cnt; k++) {
                    rsx_pack_elem_compact(cp, a_slot[k], a_base[k] + (u64)(e - a_first[k]) * a_fs[k], d + a_off[k]);
                }
            }
            return 1;
        }
    }

    _Alignas(64) u8 tile[16384];
    u32 tile_cap = (u32)(sizeof(tile) / cstride);
    if (tile_cap > RSX_VTX_TILE) tile_cap = RSX_VTX_TILE;
    if (!tile_cap) return 0;

    if (cp->has_nonplain) {
        for (u32 slot = 0; slot < nslots; slot++) {
            if (cp->attribs[slot].buffer_id != 0u) continue;
            const u32 freq = cp->src_freq[slot];
            const u32 mod = cp->src_modulo[slot];
            const u32 first = cp->src_first[slot];
            const u32 span = cp->src_span[slot];
            for (u32 i = 0; i < count; i++) {
                const u32 e = rsx_vertex_element_index(refs[i].vertex_id, refs[i].base_index, freq, mod);
                if (e < first || (e - first) > span) return 0;
            }
        }
    }

    for (u32 t0 = 0; t0 < count; t0 += tile_cap) {
        const u32 tn = (count - t0 < tile_cap) ? (count - t0) : tile_cap;
        const rsx_vertex_ref* tref = refs + t0;
        u32 tile_elems[RSX_VTX_TILE];
        if (!cp->has_nonplain) {
            for (u32 i = 0; i < tn; i++)
                tile_elems[i] = (tref[i].vertex_id + tref[i].base_index) & 0x000FFFFFu;
        }
        for (u32 slot = 0; slot < nslots; slot++) {
            if (cp->attribs[slot].buffer_id != 0u) continue;
            const u32 off = cp->attribs[slot].offset;
            const u8* const base = cp->src_base[slot];
            const u32 first = cp->src_first[slot];
            const u32 fs = cp->src_fstride[slot];
            const u32 freq = cp->src_freq[slot];
            const u32 mod = cp->src_modulo[slot];
            u8* d = tile + off;
            if (!cp->has_nonplain) {
                rsx_pack_slot_idx(cp, slot, base, first, tile_elems, d, tn, fs, cstride);
            } else if (!mod && freq <= 1u) {
                for (u32 i = 0; i < tn; i++, d += cstride) {
                    const u32 e = (tref[i].vertex_id + tref[i].base_index) & 0x000FFFFFu;
                    rsx_pack_elem_compact(cp, slot, base + (u64)(e - first) * fs, d);
                }
            } else {
                for (u32 i = 0; i < tn; i++, d += cstride) {
                    const u32 e = rsx_vertex_element_index(tref[i].vertex_id, tref[i].base_index, freq, mod);
                    rsx_pack_elem_compact(cp, slot, base + (u64)(e - first) * fs, d);
                }
            }
        }
        rsx_wc_stream_copy(out + (size_t)t0 * cstride, tile, (size_t)tn * cstride);
    }
    return 1;
}
