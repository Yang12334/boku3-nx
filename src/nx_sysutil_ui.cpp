#include "nx_sysutil_ui.h"

#include <switch.h>
#include "stb_truetype.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

extern "C" uint64_t ps3_nx_pad_poll_raw_buttons(void);

namespace {

constexpr uint32_t kUiWidth  = 960u;
constexpr uint32_t kUiHeight = 540u;

/* PS3 cellMsgDialog constants (matches cellMsgDialog.h) */
constexpr uint32_t kMsgBtnMask         = 0x00000030u;
constexpr uint32_t kMsgBtnNone         = 0x00000000u;
constexpr uint32_t kMsgBtnYesNo        = 0x00000010u;
constexpr uint32_t kMsgBtnOk           = 0x00000020u;
constexpr uint32_t kMsgDisableCancel   = 0x00000080u;
constexpr uint32_t kMsgDefaultCursorNo = 0x00000100u;

constexpr int kMsgRetNone   = -1;
constexpr int kMsgRetOk     = 1;
constexpr int kMsgRetYes    = 1;
constexpr int kMsgRetNo     = 2;
constexpr int kMsgRetEscape = 3;

constexpr uint64_t kSuppressGraceNs = 180000000ULL;

static inline constexpr uint32_t rgba32(uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255u)
{
    return (uint32_t(a) << 24) | (uint32_t(b) << 16) | (uint32_t(g) << 8) | uint32_t(r);
}

static inline uint64_t now_ns_mono(void)
{
    return armTicksToNs(armGetSystemTick());
}

enum class UiMode : int {
    NONE = 0,
    MSG_DIALOG,
    STATUS,
    SAVE_PICKER,
};

struct FontSlot {
    PlFontData     pl{};
    stbtt_fontinfo info{};
    bool           loaded = false;
    float          scales[3]{};
    int            ascents[3]{};
    int            line_h[3]{};
};

struct GlyphEntry {
    uint64_t key = 0; /* (codepoint << 2) | size_idx | valid(1<<63) */
    int      w = 0;
    int      h = 0;
    int      xoff = 0;
    int      yoff = 0;
    int      advance = 0;
    std::vector<uint8_t> alpha;
};

constexpr size_t kGlyphCacheSlots = 1024u;

struct UiState {
    std::mutex mu;
    bool inited = false;
    bool pl_inited = false;
    FontSlot fonts[3]{}; /* 0=CHS, 1=CHT, 2=Standard */
    GlyphEntry glyph_cache[kGlyphCacheSlots]{};

    std::vector<uint32_t> canvas;
    uint32_t version = 1;

    UiMode mode = UiMode::NONE;

    /* Msg dialog state */
    uint32_t msg_type = 0;
    std::string msg_title;
    std::string msg_body;
    int msg_cursor = 0; /* 0 = OK/YES, 1 = NO */

    /* Status dialog state */
    std::string status_title;
    std::string status_body;
    int status_show_bar = 0;
    int status_percent = 0;

    /* Save picker state */
    int picker_is_save = 0;
    std::vector<NxSaveSlotItem> picker_items;
    int picker_cursor = 0;
    int picker_scroll = 0;

    /* Toast state (non-blocking) */
    std::string toast_msg;
    uint64_t toast_expire_ns = 0;
};

static UiState g_ui;
static std::atomic<int> g_modal_active{0};
static std::atomic<int> g_toast_active{0};
static std::atomic<uint64_t> g_suppress_until_ns{0};

/* Fallback 5x7 ASCII font when Switch shared font service is unavailable */
static const uint8_t* fallback_glyph_5x7(uint32_t cp)
{
    static const uint8_t kSpace[7] = {0,0,0,0,0,0,0};
    static const uint8_t kQMark[7] = {0x0E,0x11,0x02,0x04,0x04,0x00,0x04};
    static const uint8_t kUpper[26][7] = {
        {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11},{0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E},
        {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E},{0x1C,0x12,0x11,0x11,0x11,0x12,0x1C},
        {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F},{0x1F,0x10,0x10,0x1E,0x10,0x10,0x10},
        {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F},{0x11,0x11,0x11,0x1F,0x11,0x11,0x11},
        {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E},{0x07,0x02,0x02,0x02,0x12,0x12,0x0C},
        {0x11,0x12,0x14,0x18,0x14,0x12,0x11},{0x10,0x10,0x10,0x10,0x10,0x10,0x1F},
        {0x11,0x1B,0x15,0x15,0x11,0x11,0x11},{0x11,0x19,0x15,0x13,0x11,0x11,0x11},
        {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E},{0x1E,0x11,0x11,0x1E,0x10,0x10,0x10},
        {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D},{0x1E,0x11,0x11,0x1E,0x14,0x12,0x11},
        {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E},{0x1F,0x04,0x04,0x04,0x04,0x04,0x04},
        {0x11,0x11,0x11,0x11,0x11,0x11,0x0E},{0x11,0x11,0x11,0x11,0x11,0x0A,0x04},
        {0x11,0x11,0x11,0x15,0x15,0x1B,0x11},{0x11,0x11,0x0A,0x04,0x0A,0x11,0x11},
        {0x11,0x11,0x0A,0x04,0x04,0x04,0x04},{0x1F,0x01,0x02,0x04,0x08,0x10,0x1F},
    };
    static const uint8_t kDigits[10][7] = {
        {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E},{0x04,0x0C,0x04,0x04,0x04,0x04,0x0E},
        {0x0E,0x11,0x01,0x02,0x04,0x08,0x1F},{0x1F,0x02,0x04,0x02,0x01,0x11,0x0E},
        {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02},{0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E},
        {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E},{0x1F,0x01,0x02,0x04,0x08,0x08,0x08},
        {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E},{0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C},
    };
    if (cp == ' ') return kSpace;
    if (cp >= '0' && cp <= '9') return kDigits[cp - '0'];
    if (cp >= 'A' && cp <= 'Z') return kUpper[cp - 'A'];
    if (cp >= 'a' && cp <= 'z') return kUpper[cp - 'a'];
    return kQMark;
}

static uint32_t next_utf8(const char*& p)
{
    const unsigned char c0 = static_cast<unsigned char>(*p);
    if (!c0) return 0u;
    if (c0 < 0x80u) {
        p++;
        return c0;
    }
    if ((c0 & 0xE0u) == 0xC0u) {
        const unsigned char c1 = static_cast<unsigned char>(p[1]);
        if ((c1 & 0xC0u) == 0x80u) {
            p += 2;
            return ((uint32_t)(c0 & 0x1Fu) << 6) | (uint32_t)(c1 & 0x3Fu);
        }
    } else if ((c0 & 0xF0u) == 0xE0u) {
        const unsigned char c1 = static_cast<unsigned char>(p[1]);
        const unsigned char c2 = static_cast<unsigned char>(p[2]);
        if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u) {
            p += 3;
            return ((uint32_t)(c0 & 0x0Fu) << 12) |
                   ((uint32_t)(c1 & 0x3Fu) << 6) |
                    (uint32_t)(c2 & 0x3Fu);
        }
    } else if ((c0 & 0xF8u) == 0xF0u) {
        const unsigned char c1 = static_cast<unsigned char>(p[1]);
        const unsigned char c2 = static_cast<unsigned char>(p[2]);
        const unsigned char c3 = static_cast<unsigned char>(p[3]);
        if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u && (c3 & 0xC0u) == 0x80u) {
            p += 4;
            return ((uint32_t)(c0 & 0x07u) << 18) |
                   ((uint32_t)(c1 & 0x3Fu) << 12) |
                   ((uint32_t)(c2 & 0x3Fu) << 6) |
                    (uint32_t)(c3 & 0x3Fu);
        }
    }
    p++;
    return 0xFFFDu;
}

static void init_shared_font_slot(FontSlot& slot, PlSharedFontType type)
{
    Result rc = plGetSharedFontByType(&slot.pl, type);
    if (R_FAILED(rc) || !slot.pl.address || !slot.pl.size) {
        fprintf(stderr, "[nx_sysutil_ui] plGetSharedFontByType(%d) failed: 0x%x\n",
                int(type), rc);
        return;
    }
    const unsigned char* base = static_cast<const unsigned char*>(slot.pl.address);
    int off = stbtt_GetFontOffsetForIndex(base, 0);
    if (off < 0) off = 0;
    if (!stbtt_InitFont(&slot.info, base, off)) {
        fprintf(stderr, "[nx_sysutil_ui] stbtt_InitFont(%d) failed\n", int(type));
        return;
    }
    static constexpr float kPxSizes[3] = { 21.0f, 25.0f, 17.0f };
    int asc = 0, desc = 0, gap = 0;
    stbtt_GetFontVMetrics(&slot.info, &asc, &desc, &gap);
    for (int s = 0; s < 3; s++) {
        slot.scales[s]  = stbtt_ScaleForPixelHeight(&slot.info, kPxSizes[s]);
        slot.ascents[s] = static_cast<int>(asc * slot.scales[s] + 0.5f);
        slot.line_h[s]  = static_cast<int>((asc - desc + gap) * slot.scales[s] + 0.5f);
        if (slot.line_h[s] < int(kPxSizes[s])) slot.line_h[s] = int(kPxSizes[s]);
    }
    slot.loaded = true;
}

static const GlyphEntry* get_glyph(uint32_t cp, int size_idx)
{
    if (size_idx < 0 || size_idx > 2) size_idx = 0;
    const uint64_t key = (1ULL << 63) | (uint64_t(cp) << 2) | uint64_t(size_idx);
    const size_t mask = kGlyphCacheSlots - 1u;
    const size_t h = ((cp * 2654435761u) ^ uint32_t(size_idx * 17)) & mask;
    GlyphEntry& slot = g_ui.glyph_cache[h];
    if (slot.key == key) return &slot;

    slot.key = key;
    slot.w = slot.h = slot.xoff = slot.yoff = 0;
    slot.advance = (size_idx == 1) ? 14 : ((size_idx == 2) ? 10 : 12);
    slot.alpha.clear();

    for (int fi = 0; fi < 3; fi++) {
        const FontSlot& f = g_ui.fonts[fi];
        if (!f.loaded) continue;
        const int gi = stbtt_FindGlyphIndex(&f.info, static_cast<int>(cp));
        if (gi == 0) continue;

        const float sc = f.scales[size_idx];
        int adv = 0, lsb = 0;
        stbtt_GetGlyphHMetrics(&f.info, gi, &adv, &lsb);
        slot.advance = std::max(1, static_cast<int>(adv * sc + 0.5f));

        int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
        stbtt_GetGlyphBitmapBox(&f.info, gi, sc, sc, &x0, &y0, &x1, &y1);
        const int gw = x1 - x0;
        const int gh = y1 - y0;
        if (gw > 0 && gh > 0 && gw <= 64 && gh <= 64) {
            slot.w = gw;
            slot.h = gh;
            slot.xoff = x0;
            slot.yoff = f.ascents[size_idx] + y0;
            slot.alpha.resize(size_t(gw) * size_t(gh));
            stbtt_MakeGlyphBitmap(&f.info, slot.alpha.data(), gw, gh, gw, sc, sc, gi);
        }
        return &slot;
    }

    /* Fallback 5x7 bitmap (scaled 2x) when no system font matched */
    if (cp >= 0x20u && cp < 0x80u) {
        const uint8_t* bits = fallback_glyph_5x7(cp);
        slot.w = 10;
        slot.h = 14;
        slot.xoff = 1;
        slot.yoff = 4;
        slot.advance = 12;
        slot.alpha.assign(10u * 14u, 0u);
        for (int r = 0; r < 7; r++) {
            for (int c = 0; c < 5; c++) {
                if (bits[r] & (0x10u >> c)) {
                    for (int dy = 0; dy < 2; dy++) {
                        for (int dx = 0; dx < 2; dx++) {
                            slot.alpha[size_t(r * 2 + dy) * 10u + size_t(c * 2 + dx)] = 255u;
                        }
                    }
                }
            }
        }
    }
    return &slot;
}

static int font_line_height(int size_idx)
{
    for (int fi = 0; fi < 3; fi++) {
        if (g_ui.fonts[fi].loaded) return g_ui.fonts[fi].line_h[size_idx];
    }
    return (size_idx == 1) ? 30 : ((size_idx == 2) ? 20 : 25);
}

static inline void blend_px(int x, int y, uint32_t fg, uint8_t cov)
{
    if (x < 0 || y < 0 || x >= int(kUiWidth) || y >= int(kUiHeight) || cov == 0) return;
    const uint32_t fa = ((fg >> 24) & 0xFFu) * cov / 255u;
    if (fa == 0) return;
    uint32_t& dst = g_ui.canvas[size_t(y) * kUiWidth + size_t(x)];
    if (fa == 255u) {
        dst = (fg & 0x00FFFFFFu) | 0xFF000000u;
        return;
    }
    const uint32_t da = (dst >> 24) & 0xFFu;
    const uint32_t inv = 255u - fa;
    const uint32_t sr =  fg        & 0xFFu;
    const uint32_t sg = (fg >>  8) & 0xFFu;
    const uint32_t sb = (fg >> 16) & 0xFFu;
    const uint32_t dr =  dst        & 0xFFu;
    const uint32_t dg = (dst >>  8) & 0xFFu;
    const uint32_t db = (dst >> 16) & 0xFFu;

    /* Straight-alpha over straight-alpha destination */
    const uint32_t out_a = fa + (da * inv + 127u) / 255u;
    if (out_a == 0) {
        dst = 0;
        return;
    }
    const uint32_t nr = std::min(255u, (sr * fa + (dr * da * inv + 127u) / 255u + out_a / 2u) / out_a);
    const uint32_t ng = std::min(255u, (sg * fa + (dg * da * inv + 127u) / 255u + out_a / 2u) / out_a);
    const uint32_t nb = std::min(255u, (sb * fa + (db * da * inv + 127u) / 255u + out_a / 2u) / out_a);
    dst = (out_a << 24) | (nb << 16) | (ng << 8) | nr;
}

static void fill_rect(int x, int y, int w, int h, uint32_t col)
{
    const int x0 = std::max(0, x);
    const int y0 = std::max(0, y);
    const int x1 = std::min(int(kUiWidth), x + w);
    const int y1 = std::min(int(kUiHeight), y + h);
    if (x0 >= x1 || y0 >= y1) return;
    const uint32_t a = (col >> 24) & 0xFFu;
    if (a == 0u) return;
    if (a == 255u) {
        for (int py = y0; py < y1; py++) {
            uint32_t* row = &g_ui.canvas[size_t(py) * kUiWidth];
            for (int px = x0; px < x1; px++) row[px] = col;
        }
        return;
    }
    for (int py = y0; py < y1; py++) {
        for (int px = x0; px < x1; px++) blend_px(px, py, col, 255u);
    }
}

static void fill_rounded_rect(int x, int y, int w, int h, int rad, uint32_t fill, uint32_t border)
{
    const int x0 = std::max(0, x);
    const int y0 = std::max(0, y);
    const int x1 = std::min(int(kUiWidth), x + w);
    const int y1 = std::min(int(kUiHeight), y + h);
    if (x0 >= x1 || y0 >= y1) return;
    const int r2 = rad * rad;
    const int ir2 = std::max(0, (rad - 2) * (rad - 2));
    for (int py = y0; py < y1; py++) {
        const int dy_top = (py < y + rad) ? (y + rad - 1 - py) : 0;
        const int dy_bot = (py >= y + h - rad) ? (py - (y + h - rad)) : 0;
        const int dy = std::max(dy_top, dy_bot);
        for (int px = x0; px < x1; px++) {
            const int dx_l = (px < x + rad) ? (x + rad - 1 - px) : 0;
            const int dx_r = (px >= x + w - rad) ? (px - (x + w - rad)) : 0;
            const int dx = std::max(dx_l, dx_r);
            if (dx > 0 && dy > 0 && (dx * dx + dy * dy) > r2) continue;
            const bool is_edge =
                (px <= x + 1 || px >= x + w - 2 || py <= y + 1 || py >= y + h - 2 ||
                 (dx > 0 && dy > 0 && (dx * dx + dy * dy) >= ir2));
            blend_px(px, py, (is_edge && (border >> 24)) ? border : fill, 255u);
        }
    }
}

static int measure_text(const char* text, int size_idx)
{
    if (!text) return 0;
    const char* p = text;
    int w = 0;
    while (*p) {
        const uint32_t cp = next_utf8(p);
        if (!cp || cp == '\n') break;
        if (cp == '\r') continue;
        const GlyphEntry* g = get_glyph(cp, size_idx);
        w += g->advance;
    }
    return w;
}

static std::vector<std::string> wrap_text(const char* text, int size_idx, int max_w)
{
    std::vector<std::string> lines;
    if (!text || !*text) return lines;
    const char* p = text;
    std::string cur;
    int cur_w = 0;
    while (*p) {
        const char* prev_p = p;
        const uint32_t cp = next_utf8(p);
        if (!cp) break;
        if (cp == '\r') continue;
        if (cp == '\n') {
            lines.push_back(cur);
            cur.clear();
            cur_w = 0;
            continue;
        }
        const GlyphEntry* g = get_glyph(cp, size_idx);
        if (!cur.empty() && cur_w + g->advance > max_w) {
            lines.push_back(cur);
            cur.clear();
            cur_w = 0;
            if (cp == ' ') continue;
        }
        cur.append(prev_p, size_t(p - prev_p));
        cur_w += g->advance;
    }
    if (!cur.empty() || lines.empty()) lines.push_back(cur);
    return lines;
}

static void draw_text(int x, int y, int size_idx, uint32_t col, const char* text, bool shadow = true)
{
    if (!text) return;
    const char* p = text;
    int cx = x;
    while (*p) {
        const uint32_t cp = next_utf8(p);
        if (!cp) break;
        if (cp == '\r' || cp == '\n') continue;
        const GlyphEntry* g = get_glyph(cp, size_idx);
        if (!g->alpha.empty()) {
            const int gx = cx + g->xoff;
            const int gy = y + g->yoff;
            if (shadow) {
                for (int r = 0; r < g->h; r++) {
                    for (int c = 0; c < g->w; c++) {
                        const uint8_t a = g->alpha[size_t(r) * size_t(g->w) + size_t(c)];
                        if (a) blend_px(gx + c + 1, gy + r + 1, rgba32(0, 0, 0, 175), a);
                    }
                }
            }
            for (int r = 0; r < g->h; r++) {
                for (int c = 0; c < g->w; c++) {
                    const uint8_t a = g->alpha[size_t(r) * size_t(g->w) + size_t(c)];
                    if (a) blend_px(gx + c, gy + r, col, a);
                }
            }
        }
        cx += g->advance;
    }
}

static void render_ui_locked(void)
{
    if (g_ui.canvas.size() != size_t(kUiWidth) * kUiHeight) {
        g_ui.canvas.assign(size_t(kUiWidth) * kUiHeight, 0u);
    } else {
        std::fill(g_ui.canvas.begin(), g_ui.canvas.end(), 0u);
    }

    const uint32_t kScrim      = rgba32(8, 12, 20, 170);
    const uint32_t kCardBg     = rgba32(25, 31, 44, 240);
    const uint32_t kCardBorder = rgba32(138, 165, 208, 220);
    const uint32_t kHeaderBg   = rgba32(36, 48, 68, 245);
    const uint32_t kTextWhite  = rgba32(242, 246, 255, 255);
    const uint32_t kTextMuted  = rgba32(180, 194, 218, 255);
    const uint32_t kAccentBg   = rgba32(54, 118, 214, 245);
    const uint32_t kAccentEdge = rgba32(150, 205, 255, 255);
    const uint32_t kBtnBg      = rgba32(44, 52, 70, 230);
    const uint32_t kBtnEdge    = rgba32(106, 122, 152, 200);

    if (g_ui.mode == UiMode::MSG_DIALOG) {
        fill_rect(0, 0, int(kUiWidth), int(kUiHeight), kScrim);
        const std::vector<std::string> lines = wrap_text(g_ui.msg_body.c_str(), 0, 560);
        const int lh = font_line_height(0) + 4;
        const int text_h = std::max(lh, int(lines.size()) * lh);
        const int card_w = 640;
        const int card_h = std::clamp(text_h + 150, 210, 440);
        const int cx = (int(kUiWidth) - card_w) / 2;
        const int cy = (int(kUiHeight) - card_h) / 2;

        fill_rounded_rect(cx, cy, card_w, card_h, 14, kCardBg, kCardBorder);
        fill_rounded_rect(cx + 2, cy + 2, card_w - 4, 46, 12, kHeaderBg, 0);
        draw_text(cx + 24, cy + 12, 1, kTextWhite, g_ui.msg_title.c_str());

        const int body_top = cy + 66;
        const int max_lines = std::max(1, (card_h - 144) / lh);
        const int nlines = std::min(int(lines.size()), max_lines);
        const int y_pad = std::max(0, (card_h - 144 - nlines * lh) / 2);
        for (int i = 0; i < nlines; i++) {
            const int tw = measure_text(lines[i].c_str(), 0);
            const int lx = cx + (card_w - tw) / 2;
            draw_text(lx, body_top + y_pad + i * lh, 0, kTextWhite, lines[i].c_str());
        }

        const uint32_t btype = g_ui.msg_type & kMsgBtnMask;
        const int btn_y = cy + card_h - 62;
        if (btype == kMsgBtnYesNo) {
            const int bw = 136, bh = 40, gap = 36;
            const int bx0 = cx + card_w / 2 - bw - gap / 2;
            const int bx1 = cx + card_w / 2 + gap / 2;
            const bool yes_sel = (g_ui.msg_cursor == 0);
            fill_rounded_rect(bx0, btn_y, bw, bh, 8, yes_sel ? kAccentBg : kBtnBg,
                              yes_sel ? kAccentEdge : kBtnEdge);
            fill_rounded_rect(bx1, btn_y, bw, bh, 8, !yes_sel ? kAccentBg : kBtnBg,
                              !yes_sel ? kAccentEdge : kBtnEdge);
            const char* yes_lbl = "是 (A)";
            const char* no_lbl  = "否 (B)";
            draw_text(bx0 + (bw - measure_text(yes_lbl, 0)) / 2, btn_y + 9, 0, kTextWhite, yes_lbl);
            draw_text(bx1 + (bw - measure_text(no_lbl, 0)) / 2, btn_y + 9, 0, kTextWhite, no_lbl);
        } else if (btype == kMsgBtnOk) {
            const int bw = 156, bh = 40;
            const int bx = cx + (card_w - bw) / 2;
            fill_rounded_rect(bx, btn_y, bw, bh, 8, kAccentBg, kAccentEdge);
            const char* ok_lbl = "确认 (A)";
            draw_text(bx + (bw - measure_text(ok_lbl, 0)) / 2, btn_y + 9, 0, kTextWhite, ok_lbl);
        }
    } else if (g_ui.mode == UiMode::STATUS) {
        fill_rect(0, 0, int(kUiWidth), int(kUiHeight), kScrim);
        const std::vector<std::string> lines = wrap_text(g_ui.status_body.c_str(), 0, 500);
        const int lh = font_line_height(0) + 4;
        const int card_w = 560;
        const int card_h = g_ui.status_show_bar ? 210 : 175;
        const int cx = (int(kUiWidth) - card_w) / 2;
        const int cy = (int(kUiHeight) - card_h) / 2;

        fill_rounded_rect(cx, cy, card_w, card_h, 14, kCardBg, kCardBorder);
        fill_rounded_rect(cx + 2, cy + 2, card_w - 4, 44, 12, kHeaderBg, 0);
        draw_text(cx + 22, cy + 11, 1, kTextWhite, g_ui.status_title.c_str());

        const int nlines = std::min(int(lines.size()), 3);
        const int body_y = cy + 68;
        for (int i = 0; i < nlines; i++) {
            const int tw = measure_text(lines[i].c_str(), 0);
            draw_text(cx + (card_w - tw) / 2, body_y + i * lh, 0, kTextWhite, lines[i].c_str());
        }

        if (g_ui.status_show_bar) {
            const int bar_w = 420, bar_h = 18;
            const int bx = cx + (card_w - bar_w) / 2;
            const int by = cy + card_h - 46;
            const int pct = std::clamp(g_ui.status_percent, 0, 100);
            fill_rounded_rect(bx, by, bar_w, bar_h, 6, rgba32(18, 22, 32, 240), kBtnEdge);
            const int fw = (bar_w - 4) * pct / 100;
            if (fw > 0) fill_rounded_rect(bx + 2, by + 2, fw, bar_h - 4, 4, kAccentBg, 0);
        }
    } else if (g_ui.mode == UiMode::SAVE_PICKER) {
        fill_rect(0, 0, int(kUiWidth), int(kUiHeight), kScrim);
        const int card_w = 780, card_h = 440;
        const int cx = (int(kUiWidth) - card_w) / 2;
        const int cy = (int(kUiHeight) - card_h) / 2;
        fill_rounded_rect(cx, cy, card_w, card_h, 14, kCardBg, kCardBorder);
        fill_rounded_rect(cx + 2, cy + 2, card_w - 4, 48, 12, kHeaderBg, 0);

        const char* hdr = g_ui.picker_is_save ? "保存游戏 - 请选择存档位置" : "读取游戏 - 请选择存档";
        draw_text(cx + 24, cy + 13, 1, kTextWhite, hdr);

        char count_buf[32];
        snprintf(count_buf, sizeof(count_buf), "%d / %d",
                 g_ui.picker_items.empty() ? 0 : (g_ui.picker_cursor + 1),
                 int(g_ui.picker_items.size()));
        draw_text(cx + card_w - 24 - measure_text(count_buf, 2), cy + 16, 2, kTextMuted, count_buf);

        constexpr int kVisRows = 5;
        const int row_h = 62;
        const int list_x = cx + 22;
        const int list_y = cy + 64;
        const int list_w = card_w - 54;
        const int total = int(g_ui.picker_items.size());

        for (int vi = 0; vi < kVisRows; vi++) {
            const int idx = g_ui.picker_scroll + vi;
            if (idx < 0 || idx >= total) break;
            const NxSaveSlotItem& it = g_ui.picker_items[size_t(idx)];
            const int ry = list_y + vi * (row_h + 4);
            const bool sel = (idx == g_ui.picker_cursor);
            fill_rounded_rect(list_x, ry, list_w, row_h, 8,
                              sel ? kAccentBg : rgba32(34, 41, 56, 225),
                              sel ? kAccentEdge : rgba32(72, 84, 108, 170));

            char line1[200];
            if (it.is_new_slot) {
                snprintf(line1, sizeof(line1), "[新建存档] %s",
                         it.subtitle[0] ? it.subtitle : (it.title[0] ? it.title : it.dir_name));
            } else {
                const char* sub = it.subtitle[0] ? it.subtitle : (it.title[0] ? it.title : it.dir_name);
                snprintf(line1, sizeof(line1), "%d. %s", idx + 1, sub);
            }
            draw_text(list_x + 16, ry + 8, 0, kTextWhite, line1);

            if (it.timestamp[0]) {
                const int tw = measure_text(it.timestamp, 2);
                draw_text(list_x + list_w - 16 - tw, ry + 11, 2, kTextMuted, it.timestamp);
            }

            const char* sub2 = it.detail[0] ? it.detail : it.dir_name;
            draw_text(list_x + 18, ry + 35, 2, kTextMuted, sub2);
        }

        if (total > kVisRows) {
            const int sb_x = cx + card_w - 20;
            const int sb_y = list_y;
            const int sb_h = kVisRows * (row_h + 4) - 4;
            fill_rounded_rect(sb_x, sb_y, 6, sb_h, 3, rgba32(20, 24, 34, 200), 0);
            const int thumb_h = std::max(28, sb_h * kVisRows / total);
            const int max_scr = std::max(1, total - kVisRows);
            const int thumb_y = sb_y + (sb_h - thumb_h) * g_ui.picker_scroll / max_scr;
            fill_rounded_rect(sb_x, thumb_y, 6, thumb_h, 3, kAccentEdge, 0);
        }

        const char* footer = "A 确认   B 返回   十字键/左摇杆 选择";
        draw_text(cx + (card_w - measure_text(footer, 2)) / 2, cy + card_h - 32, 2, kTextMuted, footer);
    }

    if (g_toast_active.load(std::memory_order_acquire) && !g_ui.toast_msg.empty()) {
        const int tw = measure_text(g_ui.toast_msg.c_str(), 2);
        const int pw = std::clamp(tw + 48, 180, 440);
        const int ph = 38;
        const int px = int(kUiWidth) - pw - 20;
        const int py = int(kUiHeight) - ph - 20;
        fill_rounded_rect(px, py, pw, ph, 10, rgba32(22, 28, 40, 232), kCardBorder);
        fill_rounded_rect(px + 14, py + 13, 12, 12, 6, rgba32(95, 225, 140, 255), 0);
        draw_text(px + 34, py + 9, 2, kTextWhite, g_ui.toast_msg.c_str());
    }

    g_ui.version++;
}

static void mark_modal_closed_locked(void)
{
    g_ui.mode = UiMode::NONE;
    g_modal_active.store(0, std::memory_order_release);
    g_suppress_until_ns.store(now_ns_mono() + kSuppressGraceNs, std::memory_order_release);
    render_ui_locked();
}

} /* namespace */

extern "C" void nx_sysutil_ui_init(void)
{
    std::lock_guard<std::mutex> lk(g_ui.mu);
    if (g_ui.inited) return;
    g_ui.canvas.assign(size_t(kUiWidth) * kUiHeight, 0u);
    Result rc = plInitialize(PlServiceType_User);
    if (R_SUCCEEDED(rc)) {
        g_ui.pl_inited = true;
        init_shared_font_slot(g_ui.fonts[0], PlSharedFontType_ChineseSimplified);
        init_shared_font_slot(g_ui.fonts[1], PlSharedFontType_ChineseTraditional);
        init_shared_font_slot(g_ui.fonts[2], PlSharedFontType_Standard);
    } else {
        fprintf(stderr, "[nx_sysutil_ui] plInitialize failed: 0x%x (using fallback font)\n", rc);
    }
    g_ui.inited = true;
    g_ui.version = 1;
}

extern "C" void nx_sysutil_ui_shutdown(void)
{
    std::lock_guard<std::mutex> lk(g_ui.mu);
    if (!g_ui.inited) return;
    g_ui.mode = UiMode::NONE;
    g_modal_active.store(0, std::memory_order_release);
    g_toast_active.store(0, std::memory_order_release);
    if (g_ui.pl_inited) {
        plExit();
        g_ui.pl_inited = false;
    }
    for (int i = 0; i < 3; i++) g_ui.fonts[i].loaded = false;
    g_ui.inited = false;
}

extern "C" int nx_sysutil_ui_is_modal_active(void)
{
    return g_modal_active.load(std::memory_order_acquire);
}

extern "C" int nx_sysutil_ui_suppress_game_input(void)
{
    if (g_modal_active.load(std::memory_order_acquire)) return 1;
    const uint64_t until = g_suppress_until_ns.load(std::memory_order_acquire);
    return (until != 0 && now_ns_mono() < until) ? 1 : 0;
}

extern "C" int nx_sysutil_ui_acquire_frame(const uint32_t** out_rgba,
                                           uint32_t* out_w,
                                           uint32_t* out_h,
                                           uint32_t* out_ver)
{
    if (!g_modal_active.load(std::memory_order_acquire) &&
        !g_toast_active.load(std::memory_order_acquire)) {
        return 0;
    }
    g_ui.mu.lock();
    if (g_toast_active.load(std::memory_order_acquire) &&
        g_ui.toast_expire_ns != 0 && now_ns_mono() >= g_ui.toast_expire_ns) {
        g_ui.toast_expire_ns = 0;
        g_ui.toast_msg.clear();
        g_toast_active.store(0, std::memory_order_release);
        render_ui_locked();
    }
    if (g_ui.mode == UiMode::NONE && !g_toast_active.load(std::memory_order_acquire)) {
        g_ui.mu.unlock();
        return 0;
    }
    if (out_rgba) *out_rgba = g_ui.canvas.data();
    if (out_w)    *out_w    = kUiWidth;
    if (out_h)    *out_h    = kUiHeight;
    if (out_ver)  *out_ver  = g_ui.version;
    return 1;
}

extern "C" void nx_sysutil_ui_release_frame(void)
{
    g_ui.mu.unlock();
}

extern "C" int nx_sysutil_ui_show_msg_dialog(uint32_t type, const char* msg_utf8)
{
    const uint32_t btype = type & kMsgBtnMask;
    const bool allow_cancel = (type & kMsgDisableCancel) == 0;
    int initial_cursor = ((type & kMsgDefaultCursorNo) != 0 && btype == kMsgBtnYesNo) ? 1 : 0;

    {
        std::lock_guard<std::mutex> lk(g_ui.mu);
        g_ui.mode = UiMode::MSG_DIALOG;
        g_ui.msg_type = type;
        g_ui.msg_title = "系统提示";
        g_ui.msg_body = (msg_utf8 && *msg_utf8) ? msg_utf8 : "";
        g_ui.msg_cursor = initial_cursor;
        g_modal_active.store(1, std::memory_order_release);
        render_ui_locked();
    }

    const uint64_t open_ns = now_ns_mono();
    uint64_t prev_btns = ps3_nx_pad_poll_raw_buttons();
    int ret = kMsgRetOk;

    while (appletMainLoop()) {
        svcSleepThread(16000000LL);
        const uint64_t cur = ps3_nx_pad_poll_raw_buttons();
        const uint64_t pressed = cur & ~prev_btns;
        prev_btns = cur;

        if (now_ns_mono() - open_ns < 150000000ULL) continue;

        if (btype == kMsgBtnYesNo) {
            if (pressed & (HidNpadButton_Left | HidNpadButton_StickLLeft |
                           HidNpadButton_Right | HidNpadButton_StickLRight)) {
                std::lock_guard<std::mutex> lk(g_ui.mu);
                g_ui.msg_cursor ^= 1;
                render_ui_locked();
            } else if (pressed & HidNpadButton_A) {
                ret = (g_ui.msg_cursor == 0) ? kMsgRetYes : kMsgRetNo;
                break;
            } else if (pressed & HidNpadButton_B) {
                ret = allow_cancel ? kMsgRetEscape : kMsgRetNo;
                break;
            }
        } else if (btype == kMsgBtnOk) {
            if (pressed & HidNpadButton_A) {
                ret = kMsgRetOk;
                break;
            } else if ((pressed & HidNpadButton_B) && allow_cancel) {
                ret = kMsgRetEscape;
                break;
            }
        } else {
            if (pressed & (HidNpadButton_A | HidNpadButton_B)) {
                ret = kMsgRetNone;
                break;
            }
        }
    }

    if (!appletMainLoop()) ret = kMsgRetEscape;

    {
        std::lock_guard<std::mutex> lk(g_ui.mu);
        mark_modal_closed_locked();
    }
    return ret;
}

extern "C" void nx_sysutil_ui_open_status(const char* title_utf8, const char* msg_utf8,
                                            int show_bar, int percent)
{
    std::lock_guard<std::mutex> lk(g_ui.mu);
    g_ui.mode = UiMode::STATUS;
    g_ui.status_title = (title_utf8 && *title_utf8) ? title_utf8 : "系统提示";
    g_ui.status_body  = (msg_utf8 && *msg_utf8) ? msg_utf8 : "";
    g_ui.status_show_bar = show_bar ? 1 : 0;
    g_ui.status_percent = std::clamp(percent, 0, 100);
    g_modal_active.store(1, std::memory_order_release);
    render_ui_locked();
}

extern "C" void nx_sysutil_ui_update_status(const char* msg_utf8, int percent)
{
    std::lock_guard<std::mutex> lk(g_ui.mu);
    if (g_ui.mode != UiMode::STATUS) return;
    if (msg_utf8) g_ui.status_body = msg_utf8;
    if (percent >= 0) g_ui.status_percent = std::clamp(percent, 0, 100);
    render_ui_locked();
}

extern "C" void nx_sysutil_ui_close_status(void)
{
    std::lock_guard<std::mutex> lk(g_ui.mu);
    if (g_ui.mode == UiMode::STATUS) {
        mark_modal_closed_locked();
    }
}

extern "C" void nx_sysutil_ui_show_toast(const char* msg_utf8, uint32_t duration_ms)
{
    std::lock_guard<std::mutex> lk(g_ui.mu);
    if (!msg_utf8 || !*msg_utf8 || duration_ms == 0u) {
        g_ui.toast_msg.clear();
        g_ui.toast_expire_ns = 0;
        g_toast_active.store(0, std::memory_order_release);
    } else {
        g_ui.toast_msg = msg_utf8;
        g_ui.toast_expire_ns = now_ns_mono() + uint64_t(duration_ms) * 1000000ULL;
        g_toast_active.store(1, std::memory_order_release);
    }
    render_ui_locked();
}

extern "C" int nx_sysutil_ui_pick_save_slot(int is_save,
                                             const NxSaveSlotItem* items,
                                             int count,
                                             int initial_focus)
{
    if (!items || count <= 0) return -1;
    const int init_cur = std::clamp(initial_focus, 0, count - 1);

    {
        std::lock_guard<std::mutex> lk(g_ui.mu);
        g_ui.mode = UiMode::SAVE_PICKER;
        g_ui.picker_is_save = is_save ? 1 : 0;
        g_ui.picker_items.assign(items, items + count);
        g_ui.picker_cursor = init_cur;
        g_ui.picker_scroll = std::max(0, init_cur - 4);
        g_modal_active.store(1, std::memory_order_release);
        render_ui_locked();
    }

    const uint64_t open_ns = now_ns_mono();
    uint64_t prev_btns = ps3_nx_pad_poll_raw_buttons();
    int hold_dir = 0;
    uint64_t hold_next_ns = 0;
    int selected = -1;

    while (appletMainLoop()) {
        svcSleepThread(16000000LL);
        const uint64_t now = now_ns_mono();
        const uint64_t cur = ps3_nx_pad_poll_raw_buttons();
        const uint64_t pressed = cur & ~prev_btns;
        prev_btns = cur;

        if (now - open_ns < 150000000ULL) continue;

        const bool up_held   = (cur & (HidNpadButton_Up | HidNpadButton_StickLUp)) != 0;
        const bool down_held = (cur & (HidNpadButton_Down | HidNpadButton_StickLDown)) != 0;
        const bool up_edge   = (pressed & (HidNpadButton_Up | HidNpadButton_StickLUp)) != 0;
        const bool down_edge = (pressed & (HidNpadButton_Down | HidNpadButton_StickLDown)) != 0;

        int move = 0;
        if (up_edge) {
            move = -1;
            hold_dir = -1;
            hold_next_ns = now + 320000000ULL;
        } else if (down_edge) {
            move = 1;
            hold_dir = 1;
            hold_next_ns = now + 320000000ULL;
        } else if (hold_dir == -1 && up_held && now >= hold_next_ns) {
            move = -1;
            hold_next_ns = now + 95000000ULL;
        } else if (hold_dir == 1 && down_held && now >= hold_next_ns) {
            move = 1;
            hold_next_ns = now + 95000000ULL;
        } else if (!up_held && !down_held) {
            hold_dir = 0;
        }

        if (move != 0 && count > 1) {
            std::lock_guard<std::mutex> lk(g_ui.mu);
            int next = (g_ui.picker_cursor + move + count) % count;
            g_ui.picker_cursor = next;
            if (next < g_ui.picker_scroll) g_ui.picker_scroll = next;
            else if (next >= g_ui.picker_scroll + 5) g_ui.picker_scroll = next - 4;
            render_ui_locked();
        } else if (pressed & HidNpadButton_A) {
            selected = g_ui.picker_cursor;
            break;
        } else if (pressed & HidNpadButton_B) {
            selected = -1;
            break;
        }
    }

    {
        std::lock_guard<std::mutex> lk(g_ui.mu);
        mark_modal_closed_locked();
    }
    return selected;
}
