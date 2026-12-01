#include "ppu_recomp.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

extern "C" {
extern uint8_t* vm_base;
void ps3_indirect_call(ppu_context* ctx);
int* ps3_ppu_dispatch_depth_slot(void);

struct Boku3HostRegs {
    uint64_t x19, x20;
    uint64_t x21, x22;
    uint64_t x23, x24;
    uint64_t x25, x26;
    uint64_t x27, x28;
    uint64_t x29, x30;
    uint64_t sp;
    uint64_t pad;
    double   d8, d9;
    double   d10, d11;
    double   d12, d13;
    double   d14, d15;
};

static_assert(sizeof(Boku3HostRegs) == 176, "Boku3HostRegs size must match boku3_fiber_asm.S");
static_assert(offsetof(Boku3HostRegs, sp) == 96, "sp offset mismatch");
static_assert(offsetof(Boku3HostRegs, d8) == 112, "d8 offset mismatch");

void boku3_fiber_swap_asm(Boku3HostRegs* from, const Boku3HostRegs* to);
void boku3_fiber_entry_asm(void);
void boku3_fiber_entry_c(void* fiber_ptr, void* ctx_ptr);
void boku3_fiber_swap_guest(ppu_context* ctx);
void boku3_fiber_switch_dead_guest(ppu_context* ctx);
uint64_t ps3_mono_ns(void);
void     ps3_main_wait_record(int cat, uint64_t dt_ns);
} /* extern "C" */

namespace {

constexpr size_t kFiberStackSize = 1024u * 1024u; /* 1 MiB per cooperative task */

struct Boku3Fiber {
    Boku3HostRegs regs{};
    uint8_t* host_stack = nullptr;
    bool     started    = false;
    int      dispatch_depth = 0;

    /* Saved guest callee-saved state while suspended */
    uint64_t gpr1 = 0;
    uint64_t gpr2 = 0;
    uint64_t gpr13_31[19]{};
    double   fpr14_31[18]{};
    ppu_vr   vr20_31[12]{};
    uint32_t cr = 0;
    uint64_t lr = 0;

    /* Initial startup state for freshly created/recycled tasks */
    uint32_t entry_pc = 0;
    uint32_t exit_lr  = 0;
    uint32_t init_sp  = 0;
    uint32_t init_arg = 0;
    uint32_t init_cr  = 0;
    uint64_t init_r2  = 0;
    uint64_t init_r13 = 0;
};

static std::mutex s_fiber_mu;
static std::unordered_map<uint32_t, Boku3Fiber*> s_fibers;

static Boku3Fiber* get_or_create_fiber(uint32_t task_ea)
{
    std::lock_guard<std::mutex> lk(s_fiber_mu);
    auto it = s_fibers.find(task_ea);
    if (it != s_fibers.end()) {
        return it->second;
    }
    Boku3Fiber* f = new Boku3Fiber();
    s_fibers.emplace(task_ea, f);
    if ((s_fibers.size() & 63u) == 0u) {
        fprintf(stderr, "[fiber] active fiber table size=%zu (task=0x%08X)\n", s_fibers.size(), task_ea);
        fflush(stderr);
    }
    return f;
}

static void save_guest_state(Boku3Fiber* f, uint32_t task_ea, const ppu_context* ctx)
{
    f->gpr1 = ctx->gpr[1];
    f->gpr2 = ctx->gpr[2];
    for (int i = 0; i < 19; ++i) {
        f->gpr13_31[i] = ctx->gpr[13 + i];
    }
    for (int i = 0; i < 18; ++i) {
        f->fpr14_31[i] = ctx->fpr[14 + i];
    }
    for (int i = 0; i < 12; ++i) {
        f->vr20_31[i] = ctx->vr[20 + i];
    }
    f->cr = ctx->cr;
    f->lr = ctx->lr;
    f->dispatch_depth = *ps3_ppu_dispatch_depth_slot();

    /* Mirror guest task struct layout used by func_0005D770 */
    vm_write32(task_ea + 0x0u, (uint32_t)ctx->lr);
    vm_write32(task_ea + 0xCu, (uint32_t)ctx->lr);
    vm_write32(task_ea + 0x4u, (uint32_t)(ctx->gpr[1] - 0x230u));
    vm_write32(task_ea + 0x10u, ctx->cr);
}

static void restore_guest_state(const Boku3Fiber* f, ppu_context* ctx)
{
    ctx->gpr[1] = f->gpr1;
    ctx->gpr[2] = f->gpr2;
    for (int i = 0; i < 19; ++i) {
        ctx->gpr[13 + i] = f->gpr13_31[i];
    }
    for (int i = 0; i < 18; ++i) {
        ctx->fpr[14 + i] = f->fpr14_31[i];
    }
    for (int i = 0; i < 12; ++i) {
        ctx->vr[20 + i] = f->vr20_31[i];
    }
    ctx->cr = f->cr;
    ctx->lr = f->lr;
    *ps3_ppu_dispatch_depth_slot() = f->dispatch_depth;
}

static void prepare_target_fiber(Boku3Fiber* to, uint32_t to_ea, ppu_context* ctx)
{
    uint32_t to_pc = vm_read32(to_ea + 0xCu);
    if (!to->started || to_pc != 0x0005C604u) {
        if (!to->host_stack) {
            to->host_stack = static_cast<uint8_t*>(std::aligned_alloc(16, kFiberStackSize));
            if (!to->host_stack) {
                fprintf(stderr, "[fiber] FATAL: cannot allocate %zu KiB stack for task 0x%08X\n",
                        kFiberStackSize >> 10, to_ea);
                fflush(stderr);
                std::abort();
            }
        }
        std::memset(&to->regs, 0, sizeof(to->regs));
        uintptr_t top = (reinterpret_cast<uintptr_t>(to->host_stack) + kFiberStackSize) & ~uintptr_t(15);
        to->regs.sp  = static_cast<uint64_t>(top);
        to->regs.x29 = 0;
        to->regs.x30 = reinterpret_cast<uint64_t>(&boku3_fiber_entry_asm);
        to->regs.x19 = reinterpret_cast<uint64_t>(to);
        to->regs.x20 = reinterpret_cast<uint64_t>(ctx);

        to->entry_pc       = to_pc;
        to->exit_lr        = vm_read32(to_ea + 0x0u);
        to->init_sp        = vm_read32(to_ea + 0x4u) + 0x230u;
        to->init_arg       = vm_read32(to_ea + 0x8u);
        to->init_cr        = vm_read32(to_ea + 0x10u);
        to->init_r2        = ctx->gpr[2];
        to->init_r13       = ctx->gpr[13];
        to->dispatch_depth = 0;
        to->started        = true;
    }
    *ps3_ppu_dispatch_depth_slot() = to->dispatch_depth;
}

} /* namespace */

extern "C" __thread ppu_context* g_active_ctx;

extern "C" void boku3_fiber_entry_c(void* fiber_ptr, void* ctx_ptr)
{
    Boku3Fiber*  f   = static_cast<Boku3Fiber*>(fiber_ptr);
    ppu_context* ctx = static_cast<ppu_context*>(ctx_ptr);
    g_active_ctx = ctx;

    ctx->gpr[1]  = f->init_sp;
    ctx->gpr[2]  = f->init_r2;
    ctx->gpr[3]  = f->init_arg;
    ctx->gpr[13] = f->init_r13;
    ctx->cr      = f->init_cr;
    ctx->lr      = f->exit_lr;
    ctx->ctr     = f->entry_pc;

    ps3_indirect_call(ctx);

    if (f->exit_lr != 0) {
        ctx->ctr = f->exit_lr;
        ps3_indirect_call(ctx);
    }

    fprintf(stderr, "[fiber] FATAL: task entry 0x%08X returned past exit_lr=0x%08X\n",
            f->entry_pc, f->exit_lr);
    fflush(stderr);
    std::abort();
}

extern "C" void boku3_fiber_swap_guest(ppu_context* ctx)
{
    g_active_ctx = ctx;
    uint32_t from_ea = static_cast<uint32_t>(ctx->gpr[3]);
    uint32_t to_ea   = static_cast<uint32_t>(ctx->gpr[4]);

    if (from_ea == to_ea) {
        ctx->gpr[3] = ctx->gpr[1];
        return;
    }

    Boku3Fiber* from = get_or_create_fiber(from_ea);
    Boku3Fiber* to   = get_or_create_fiber(to_ea);

    from->started = true;
    save_guest_state(from, from_ea, ctx);
    prepare_target_fiber(to, to_ea, ctx);

    const uint64_t _wt0 = (ctx && ctx->thread_id == 1) ? ps3_mono_ns() : 0;
    boku3_fiber_swap_asm(&from->regs, &to->regs);
    if (_wt0) ps3_main_wait_record(9, ps3_mono_ns() - _wt0);

    restore_guest_state(from, ctx);
    g_active_ctx = ctx;
    ctx->gpr[3] = ctx->gpr[1];
}

extern "C" void boku3_fiber_switch_dead_guest(ppu_context* ctx)
{
    g_active_ctx = ctx;
    uint32_t from_ea = static_cast<uint32_t>(ctx->gpr[3]);
    uint32_t to_ea   = static_cast<uint32_t>(ctx->gpr[4]);

    if (from_ea != 0 && from_ea != to_ea) {
        Boku3Fiber* from = get_or_create_fiber(from_ea);
        from->started = false;
    }

    Boku3Fiber* to = get_or_create_fiber(to_ea);
    prepare_target_fiber(to, to_ea, ctx);

    Boku3HostRegs discard_regs{};
    boku3_fiber_swap_asm(&discard_regs, &to->regs);
}
