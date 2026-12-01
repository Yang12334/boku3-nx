#if defined(__SWITCH__)

#define u128 nx_u128
#define s128 nx_s128
#include <switch.h>
#undef u128
#undef s128

#include <atomic>
#include <cinttypes>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <unistd.h>
#include <cxxabi.h>

#include "ppu_recomp.h"

extern "C" {
extern uint8_t* vm_base;
extern u8 _start[];
extern __thread ppu_context* g_active_ctx;
uint32_t ppu_prof_resolve_host(void* ra);
void ppu_dump_guest_stack(ppu_context* ctx, const char* tag);

alignas(16) u8 __nx_exception_stack[0x8000];
u64 __nx_exception_stack_size = sizeof(__nx_exception_stack);
}

namespace {

static char s_crash_dir[256] = "sdmc:/switch/boku3-nx";

struct CrashBuf {
    char data[8192];
    size_t len = 0;

    void append(const char* fmt, ...)
    {
        if (len + 1 >= sizeof(data)) return;
        va_list ap;
        va_start(ap, fmt);
        int n = vsnprintf(data + len, sizeof(data) - len, fmt, ap);
        va_end(ap);
        if (n > 0) {
            size_t add = (size_t)n;
            if (len + add >= sizeof(data)) add = sizeof(data) - len - 1;
            len += add;
        }
    }
};

static void write_crash_file(const char* text, size_t len)
{
    char path[320];
    snprintf(path, sizeof(path), "%s/boku3_crash.log", s_crash_dir);
    int fd = open(path, O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd < 0) {
        fd = open("sdmc:/boku3_crash.log", O_WRONLY | O_CREAT | O_APPEND, 0644);
    }
    if (fd >= 0) {
        write(fd, text, len);
        close(fd);
    }
}

static u32 resolve_guest_from_host(u64 addr, u64 base)
{
    if (addr < base || (addr - base) >= 0x08000000ULL) {
        return 0u;
    }
    const u64 query = (addr - base >= 4ULL) ? (addr - 4ULL) : addr;
    return ppu_prof_resolve_host((void*)(uintptr_t)query);
}

static void log_crash(const char* reason, const ThreadExceptionDump* ctx, u64 pc, u64 initial_fp)
{
    static std::atomic_flag s_busy = ATOMIC_FLAG_INIT;
    if (s_busy.test_and_set()) {
        return;
    }

    CrashBuf b;
    const u64 base = (u64)(uintptr_t)&_start;
    u64 tid = 0;
    svcGetThreadId(&tid, CUR_THREAD_HANDLE);

    b.append("==== CRASH: %s ====\n", reason ? reason : "unknown");
    b.append("tid=%" PRIu64 " image=0x%016" PRIx64 " pc=0x%016" PRIx64 " (off=0x%" PRIx64 ", guest=0x%08x)\n",
             tid, base, pc, pc >= base ? pc - base : 0ULL, resolve_guest_from_host(pc, base));

    if (ctx) {
        u32 esr = ctx->esr;
        b.append("lr=0x%016" PRIx64 " (off=0x%" PRIx64 ", guest=0x%08x) sp=0x%016" PRIx64 " fp=0x%016" PRIx64 "\n",
                 ctx->lr.x, ctx->lr.x >= base ? ctx->lr.x - base : 0ULL,
                 resolve_guest_from_host(ctx->lr.x, base),
                 ctx->sp.x, ctx->fp.x);
        b.append("esr=0x%08x (EC=0x%02x) far=0x%016" PRIx64 " error_desc=0x%x pstate=0x%08x\n",
                 esr, esr >> 26, ctx->far.x, ctx->error_desc, ctx->pstate);

        if (vm_base) {
            u64 vmb = (u64)(uintptr_t)vm_base;
            if (ctx->far.x >= vmb && ctx->far.x < vmb + 0x100000000ULL) {
                b.append("guest_ea=0x%08" PRIx64 " (inside vm_base)\n", ctx->far.x - vmb);
            }
        }

        for (int i = 0; i < 29; ++i) {
            b.append("x%-2d=0x%016" PRIx64 "%s", i, ctx->cpu_gprs[i].x,
                     (i % 3 == 2 || i == 28) ? "\n" : "  ");
        }
    }

    b.append("\n");
    write_crash_file(b.data, b.len);
    const size_t base_len = b.len;

    /* Host AArch64 frame pointer backtrace (appended separately so a corrupt fp cannot lose the crash header) */
    u64 fp = initial_fp;
    const bool sp_ok = (!ctx) || (ctx->sp.x == 0ULL) ||
                       (fp >= ctx->sp.x && (fp - ctx->sp.x) < 0x200000ULL);
    if (fp >= 0x10000ULL && (fp & 7ULL) == 0ULL && sp_ok) {
        b.append("Host backtrace:\n");
        for (int depth = 0; depth < 16 && fp >= 0x10000ULL && (fp & 7ULL) == 0ULL; ++depth) {
            const u64* frame = (const u64*)(uintptr_t)fp;
            const u64 next_fp = frame[0];
            const u64 ra      = frame[1];
            const u64 off     = (ra >= base) ? (ra - base) : 0ULL;
            const u32 gfn     = resolve_guest_from_host(ra, base);
            b.append("  #%02d ra=0x%016" PRIx64 " (off=0x%" PRIx64 ", guest=0x%08x)\n",
                     depth, ra, off, gfn);
            if (next_fp <= fp || (next_fp & 7ULL) != 0ULL || (next_fp - initial_fp) >= 0x200000ULL) {
                break;
            }
            fp = next_fp;
        }
    }

    if (g_active_ctx) {
        b.append("\nGuest ctx: tid=%" PRIu64 " cia=0x%08" PRIx64 " lr=0x%08" PRIx64 " sp=0x%08" PRIx64 "\n",
                 g_active_ctx->thread_id, g_active_ctx->cia, g_active_ctx->lr, g_active_ctx->gpr[1]);
        b.append("  r2=0x%08" PRIx64 " r3=0x%08" PRIx64 " r4=0x%08" PRIx64 " r5=0x%08" PRIx64
                 " r28=0x%08" PRIx64 " r29=0x%08" PRIx64 " r30=0x%08" PRIx64 " r31=0x%08" PRIx64 "\n",
                 g_active_ctx->gpr[2], g_active_ctx->gpr[3], g_active_ctx->gpr[4], g_active_ctx->gpr[5],
                 g_active_ctx->gpr[28], g_active_ctx->gpr[29], g_active_ctx->gpr[30], g_active_ctx->gpr[31]);
    }

    b.append("\n");
    if (b.len > base_len) {
        write_crash_file(b.data + base_len, b.len - base_len);
    }

    if (stderr) {
        fwrite(b.data, 1, b.len, stderr);
        if (g_active_ctx && vm_base) {
            ppu_dump_guest_stack(g_active_ctx, "crash");
        }
        fflush(stderr);
    }
}

[[noreturn]] static void switch_terminate_handler()
{
    char reason[512] = "std::terminate without active exception";
    if (std::exception_ptr cur = std::current_exception()) {
        const std::type_info* ti = abi::__cxa_current_exception_type();
        int st = -1;
        char* demangled = ti ? abi::__cxa_demangle(ti->name(), nullptr, nullptr, &st) : nullptr;
        const char* tname = demangled ? demangled : (ti ? ti->name() : "?");
        try {
            std::rethrow_exception(cur);
        } catch (const std::exception& e) {
            snprintf(reason, sizeof(reason), "std::terminate: %s: %s", tname, e.what());
        } catch (...) {
            snprintf(reason, sizeof(reason), "std::terminate: %s", tname);
        }
        std::free(demangled);
    }
    log_crash(reason, nullptr,
              (u64)(uintptr_t)__builtin_return_address(0),
              (u64)(uintptr_t)__builtin_frame_address(0));
    diagAbortWithResult(MAKERESULT(Module_Libnx, 104));
}

__attribute__((constructor(101))) static void install_terminate_handler()
{
    std::set_terminate(switch_terminate_handler);
}

} /* namespace */

extern "C" void boku3_set_crash_log_dir(const char* dir)
{
    if (dir && dir[0]) {
        snprintf(s_crash_dir, sizeof(s_crash_dir), "%s", dir);
    }
}

/* -Wl,--wrap=abort: abort() on libnx ends the process without going through
 * __libnx_exception_handler, which is how earlier runs vanished without a
 * crash log. Record who called it, then abort for real. */
extern "C" [[noreturn]] void __real_abort(void);
extern "C" [[noreturn]] void __wrap_abort(void)
{
    const u64 lr = (u64)(uintptr_t)__builtin_return_address(0);
    const u64 fp = (u64)(uintptr_t)__builtin_frame_address(0);
    fprintf(stderr, "[FATAL] abort() called from lr=0x%016" PRIx64 " (off=0x%" PRIx64 ")\n",
            lr, lr - (u64)(uintptr_t)&_start);
    fflush(stderr);
    log_crash("abort() called", nullptr, lr, fp);
    __real_abort();
}

extern "C" void __libnx_exception_handler(ThreadExceptionDump* ctx)
{
    const char* kind = "cpu_exception";
    if (ctx) {
        u32 ec = ctx->esr >> 26;
        if (ec == 0x24 || ec == 0x25) {
            kind = "data_abort";
        } else if (ec == 0x20 || ec == 0x21) {
            kind = "instruction_abort";
        }
    }
    log_crash(kind, ctx, ctx ? ctx->pc.x : 0ULL, ctx ? ctx->fp.x : 0ULL);
    diagAbortWithResult(MAKERESULT(Module_Libnx, 105));
}

#endif /* __SWITCH__ */
