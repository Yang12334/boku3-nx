#define u128 nx_u128
#define s128 nx_s128
#include <switch.h>
#undef u128
#undef s128
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <atomic>
#include <sys/stat.h>
#include <unistd.h>

#include "ppu_recomp.h"
#include "win32_compat.h"
#include "vm.h"
#include "rsx_deko3d_backend.h"
#include "nx_sysutil_ui.h"

extern "C" {
uint8_t* vm_base = nullptr;
uint32_t ppu_load_elf(const char* path);
void     ppu_recomp_register(void);
void     ppu_hle_init(void);
void     ppu_sysprx_register(void);
void     ppu_fs_register(void);
void     lv2_init_syscalls(void);
int      ppu_run(uint32_t entry_opd, uint32_t stack_top);
void     ps3_load_prx_modules(void);
void     ps3_register_game_stubs(void);
void     boku3_set_crash_log_dir(const char* dir);
uint64_t ps3_nx_core_mask(void);
int      ps3_nx_has_core3(void);
void     boku3_spu_register_all(void);
unsigned spu_workload_count(void);
int      boku3_spu_fast_job_dispatch(int image_id, uint32_t job_ea, uint32_t job_desc_size);
void     spurs_job_register_fast_hook(int (*fn)(int, uint32_t, uint32_t));

extern const char* ppu_vfs_root;
void     ps3_host_quit(const char* why);
extern uint32_t g_ppu_main_stack_addr;
extern uint32_t g_ppu_main_stack_size;
extern int      g_sys_process_exit_called;
extern int32_t  g_sys_process_exit_code;

extern uint32_t ppu_vm_size;

typedef void (*ps3_guest_caller_fn)(uint32_t, uint64_t, uint64_t, uint64_t, uint64_t,
                                    uint64_t, uint64_t, uint64_t, uint64_t);
extern ps3_guest_caller_fn g_ps3_guest_caller;
uint64_t ppu_guest_call(uint32_t, uint64_t, uint64_t, uint64_t, uint64_t,
                        uint64_t, uint64_t, uint64_t, uint64_t);

void     cellGcmTickVBlank(void);
void     cellGcmTickFlip(void);
int      cellGcm_take_flip_pending(void);
int      cellGcm_take_flip_pending_synced(void);
void     cellGcm_rsx_process_fifo(void);
void     cellGcm_fifo_kick_wait(unsigned ms);
unsigned cellGcm_flip_request_count(void);
extern ppu_context* volatile g_ppu_main_ctx;
extern uint64_t g_ps3_main_wait_ns[10];
extern uint64_t g_ps3_main_wait_cnt[10];
} /* extern "C" */

static char s_app_dir[256] = "sdmc:/switch/boku3-nx";
static char s_log_path[320] = "sdmc:/switch/boku3-nx/boku3_nx.log";

static void init_app_dir_and_logs(int argc, char* argv[])
{
    if (argc > 0 && argv && argv[0] && argv[0][0]) {
        const char* last_slash = strrchr(argv[0], '/');
        if (last_slash && last_slash > argv[0]) {
            size_t len = (size_t)(last_slash - argv[0]);
            if (len < sizeof(s_app_dir)) {
                memcpy(s_app_dir, argv[0], len);
                s_app_dir[len] = '\0';
            }
        }
    }

    mkdir("sdmc:/switch", 0755);
    mkdir("sdmc:/switch/boku3-nx", 0755);
    mkdir(s_app_dir, 0755);
    boku3_set_crash_log_dir(s_app_dir);

    snprintf(s_log_path, sizeof(s_log_path), "%s/boku3_nx.log", s_app_dir);
    /* Truncate, then reopen in append mode: every thread writes to stderr, and
     * O_APPEND keeps concurrent writes from leaving NUL-filled holes. */
    remove(s_log_path);
    FILE* errf = freopen(s_log_path, "a", stderr);
    if (!errf) {
        snprintf(s_log_path, sizeof(s_log_path), "sdmc:/boku3_nx.log");
        remove(s_log_path);
        errf = freopen(s_log_path, "a", stderr);
    }
    if (errf) {
        setvbuf(stderr, nullptr, _IOLBF, 4096);
        dup2(fileno(stderr), fileno(stdout));
        setvbuf(stdout, nullptr, _IOLBF, 4096);
    }
}

static void show_fatal_error_and_wait(const char* title, const char* detail)
{
    fprintf(stderr, "[FATAL] %s: %s\n", title ? title : "", detail ? detail : "");

    consoleInit(NULL);
    printf("\n=== Boku no Natsuyasumi 3 (Switch) Error ===\n\n");
    printf("%s\n", title ? title : "Fatal error");
    if (detail && detail[0]) {
        printf("%s\n", detail);
    }
    printf("\nApplet type: %s\n",
           appletGetAppletType() == AppletType_Application
               ? "Application (Full RAM)"
               : "Applet (Low RAM - hold R on a game!)");
    printf("App dir: %s\n", s_app_dir);
    printf("Log file: %s\n", s_log_path);
    printf("\nPress + or B to exit...\n");
    consoleUpdate(NULL);

    padConfigureInput(1, HidNpadStyleSet_NpadStandard);
    PadState pad;
    padInitializeDefault(&pad);

    while (appletMainLoop()) {
        padUpdate(&pad);
        u64 kDown = padGetButtonsDown(&pad);
        if (kDown & (HidNpadButton_Plus | HidNpadButton_B)) {
            break;
        }
        consoleUpdate(NULL);
    }
    consoleExit(NULL);
}

static void harness_guest_caller(uint32_t opd,
                                 uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3,
                                 uint64_t a4, uint64_t a5, uint64_t a6, uint64_t a7)
{
    ppu_guest_call(opd, a0, a1, a2, a3, a4, a5, a6, a7);
}

static std::atomic<bool> s_frame_clock_run{false};
static std::atomic<bool> s_frame_clock_ready{false};
static std::atomic<int>  s_dk_init_rc{0};

static void* frame_clock_thread(void* arg)
{
    (void)arg;
    svcSetThreadPriority(CUR_THREAD_HANDLE, 0x26);
    svcSetThreadCoreMask(CUR_THREAD_HANDLE, 1, 0x2);

    int init_rc = rsx_deko3d_backend_init(1280, 720, "Boku no Natsuyasumi 3");
    s_dk_init_rc.store(init_rc, std::memory_order_release);
    if (init_rc != 0) {
        fprintf(stderr, "[main-nx] rsx_deko3d_backend_init failed (%d)\n", init_rc);
    } else {
        fprintf(stderr, "[main-nx] rsx_deko3d_backend_init OK (1280x720)\n");
    }
    s_frame_clock_ready.store(true, std::memory_order_release);

    constexpr u64 kVBlankPeriodNs = 1001000000ULL / 60ULL; /* 59.94 Hz NTSC */
    u64 next_tick_ns = armTicksToNs(armGetSystemTick());
    u64 last_boot_present_ns = 0;

    while (s_frame_clock_run.load(std::memory_order_acquire)) {
        if (rsx_deko3d_backend_pump_messages() != 0) {
            fprintf(stderr, "[main-nx] Switch applet exit requested; shutting down\n");
            rsx_deko3d_backend_shutdown();
            fflush(stderr);
            _Exit(0);
        }

        const u64 now_ns = armTicksToNs(armGetSystemTick());
        while ((int64_t)(now_ns - next_tick_ns) >= 0) {
            cellGcmTickVBlank();
            cellGcmTickFlip();
            next_tick_ns += kVBlankPeriodNs;
            if ((int64_t)(now_ns - next_tick_ns) > 1000000000LL) {
                next_tick_ns = now_ns + kVBlankPeriodNs;
                break;
            }
        }

        const uint64_t f0 = armTicksToNs(armGetSystemTick());
        cellGcm_rsx_process_fifo();
        const uint64_t f1 = armTicksToNs(armGetSystemTick());

        bool did_flip = false;
        bool did_boot = false;
        uint64_t p0 = f1, p1 = f1;
        if (cellGcm_take_flip_pending_synced()) {
            const uint64_t dt_pr0 = p0;
            rsx_deko3d_backend_present();
            const uint64_t dt_pr1 = armTicksToNs(armGetSystemTick());
            cellGcmTickFlip();
            rsx_deko3d_backend_prepare_next_frame();
            p1 = armTicksToNs(armGetSystemTick());
            if ((dt_pr1 - dt_pr0) >= 1000000000ULL || (p1 - dt_pr1) >= 1000000000ULL) {
                fprintf(stderr, "[FC-STALL] present=%.1fms prepare=%.1fms\n",
                        double(dt_pr1 - dt_pr0) / 1e6, double(p1 - dt_pr1) / 1e6);
                fflush(stderr);
            }
            last_boot_present_ns = now_ns;
            did_flip = true;
        } else if (cellGcm_flip_request_count() == 0 &&
                   (now_ns - last_boot_present_ns) >= 33333333ULL) {
            rsx_deko3d_backend_present();
            rsx_deko3d_backend_prepare_next_frame();
            p1 = armTicksToNs(armGetSystemTick());
            last_boot_present_ns = now_ns;
            did_boot = true;
        } else if (nx_sysutil_ui_is_modal_active() &&
                   (now_ns - last_boot_present_ns) >= 33333333ULL) {
            rsx_deko3d_backend_present_overlay_only();
            rsx_deko3d_backend_prepare_next_frame();
            p1 = armTicksToNs(armGetSystemTick());
            last_boot_present_ns = now_ns;
            did_boot = true;
        }

        {
            static uint64_t s_perf_last_ns = 0;
            static uint64_t s_fifo_ns = 0, s_pres_ns = 0;
            static uint32_t s_loops = 0, s_flips = 0, s_boots = 0;
            static uint32_t s_ppu_lrs[64];
            static uint32_t s_ppu_cnts[64];
            static int      s_ppu_n = 0;
            static uint32_t s_ppu_samples = 0, s_ppu_last_cia = 0;
            s_loops++;
            s_fifo_ns += (f1 - f0);
            s_pres_ns += (p1 - p0);
            if (did_flip) s_flips++;
            if (did_boot) s_boots++;
            if (ppu_context* mctx = __atomic_load_n(&g_ppu_main_ctx, __ATOMIC_ACQUIRE)) {
                uint32_t lr = (uint32_t)__atomic_load_n(&mctx->lr, __ATOMIC_RELAXED);
                s_ppu_last_cia = (uint32_t)__atomic_load_n(&mctx->cia, __ATOMIC_RELAXED);
                s_ppu_samples++;
                int slot = -1;
                for (int i = 0; i < s_ppu_n; i++) {
                    if (s_ppu_lrs[i] == lr) { slot = i; break; }
                }
                if (slot < 0 && s_ppu_n < 64) {
                    slot = s_ppu_n++;
                    s_ppu_lrs[slot] = lr;
                    s_ppu_cnts[slot] = 0;
                }
                if (slot >= 0) s_ppu_cnts[slot]++;
            }
            if (!s_perf_last_ns) s_perf_last_ns = p1;
            else if (p1 - s_perf_last_ns >= 1000000000ULL) {
                uint64_t w_ns[10], w_cnt[10];
                for (int wi = 0; wi < 10; wi++) {
                    w_ns[wi]  = __atomic_exchange_n(&g_ps3_main_wait_ns[wi],  0ULL, __ATOMIC_RELAXED);
                    w_cnt[wi] = __atomic_exchange_n(&g_ps3_main_wait_cnt[wi], 0ULL, __ATOMIC_RELAXED);
                }
                uint32_t top_lr[4] = {0, 0, 0, 0}, top_cnt[4] = {0, 0, 0, 0};
                for (int ti = 0; ti < 4; ti++) {
                    int best = -1;
                    for (int i = 0; i < s_ppu_n; i++) {
                        if (s_ppu_cnts[i] && (best < 0 || s_ppu_cnts[i] > s_ppu_cnts[best])) best = i;
                    }
                    if (best < 0) break;
                    top_lr[ti]  = s_ppu_lrs[best];
                    top_cnt[ti] = s_ppu_cnts[best];
                    s_ppu_cnts[best] = 0;
                }
                fprintf(stderr,
                        "[PERF-FC] loops=%u flips=%u boot_pres=%u fifo_ms=%.1f pres_ms=%.1f\n"
                        "[PERF-WAIT] usleep=%.1fms(%llu) u0=%.1fms(%llu) sem=%.1fms(%llu) lwm=%.1fms(%llu) lwc=%.1fms(%llu) ef=%.1fms(%llu) evq=%.1fms(%llu) flip=%.1fms(%llu) rec=%.1fms(%llu) fiber=%.1fms(%llu)\n"
                        "[PERF-PPU] samples=%u top=0x%08X(%u) 0x%08X(%u) 0x%08X(%u) 0x%08X(%u) cia=0x%08X\n",
                        s_loops, s_flips, s_boots,
                        double(s_fifo_ns) / 1000000.0,
                        double(s_pres_ns) / 1000000.0,
                        double(w_ns[0]) / 1e6, (unsigned long long)w_cnt[0],
                        double(w_ns[1]) / 1e6, (unsigned long long)w_cnt[1],
                        double(w_ns[2]) / 1e6, (unsigned long long)w_cnt[2],
                        double(w_ns[3]) / 1e6, (unsigned long long)w_cnt[3],
                        double(w_ns[4]) / 1e6, (unsigned long long)w_cnt[4],
                        double(w_ns[5]) / 1e6, (unsigned long long)w_cnt[5],
                        double(w_ns[6]) / 1e6, (unsigned long long)w_cnt[6],
                        double(w_ns[7]) / 1e6, (unsigned long long)w_cnt[7],
                        double(w_ns[8]) / 1e6, (unsigned long long)w_cnt[8],
                        double(w_ns[9]) / 1e6, (unsigned long long)w_cnt[9],
                        s_ppu_samples,
                        top_lr[0], top_cnt[0], top_lr[1], top_cnt[1],
                        top_lr[2], top_cnt[2], top_lr[3], top_cnt[3],
                        s_ppu_last_cia);
                s_perf_last_ns = p1;
                s_fifo_ns = s_pres_ns = 0;
                s_loops = s_flips = s_boots = 0;
                s_ppu_n = 0;
                s_ppu_samples = 0;
            }
        }

        if (!did_flip && !did_boot) {
            cellGcm_fifo_kick_wait(1);
        }
    }

    rsx_deko3d_backend_shutdown();
    return nullptr;
}

static char s_elf_buf[320];
static char s_vfs_buf[256];

static const char* locate_eboot_elf(void)
{
    static char c0[320], c1[320];
    snprintf(c0, sizeof(c0), "%s/EBOOT.ELF", s_app_dir);
    snprintf(c1, sizeof(c1), "%s/USRDIR/EBOOT.ELF", s_app_dir);

    const char* candidates[] = {
        c0,
        c1,
        "sdmc:/switch/boku3-nx/EBOOT.ELF",
        "sdmc:/switch/boku3-nx/USRDIR/EBOOT.ELF",
        "romfs:/EBOOT.ELF",
    };
    struct stat st;
    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
        if (stat(candidates[i], &st) == 0 && st.st_size > 0) {
            snprintf(s_elf_buf, sizeof(s_elf_buf), "%s", candidates[i]);
            if (strncmp(candidates[i], "sdmc:/switch/boku3-nx/", 22) == 0) {
                snprintf(s_vfs_buf, sizeof(s_vfs_buf), "sdmc:/switch/boku3-nx");
            } else if (strncmp(candidates[i], s_app_dir, strlen(s_app_dir)) == 0) {
                snprintf(s_vfs_buf, sizeof(s_vfs_buf), "%s", s_app_dir);
            } else {
                snprintf(s_vfs_buf, sizeof(s_vfs_buf), "%s", s_app_dir);
            }
            return s_elf_buf;
        }
    }
    snprintf(s_vfs_buf, sizeof(s_vfs_buf), "%s", s_app_dir);
    snprintf(s_elf_buf, sizeof(s_elf_buf), "%s/EBOOT.ELF", s_app_dir);
    return s_elf_buf;
}

int main(int argc, char* argv[])
{
    /* Keep main below worker/SPURS/decompress threads (0x2A..0x2B) so tight
     * poll waits on Core 0 never starve ps3Gzip, BgFuncThread, or SPURS. */
    svcSetThreadPriority(CUR_THREAD_HANDLE, 0x2A);
    svcSetThreadCoreMask(CUR_THREAD_HANDLE, 0, 0x1);
    init_app_dir_and_logs(argc, argv);
    setenv("PS3_STDIO_UNBUFFERED", "0", 1);
    setenv("PS3_NULL_READ_STACK", "1", 1);
    setenv("PS3_VERBOSE", "0", 1);
    setenv("RSX_FP_SAFE_DIV", "1", 1);
    setenv("PS3RECOMP_RSX_SINGLE_PRESENT", "1", 1);
    setenv("PS3RECOMP_GCM_FLIP_PACING", "adaptive", 0);
    setvbuf(stdout, nullptr, _IOLBF, 4096);

    bool sock_ok  = R_SUCCEEDED(socketInitializeDefault());
    bool romfs_ok = R_SUCCEEDED(romfsInit());

    AppletType at = appletGetAppletType();
    fprintf(stderr, "[boku3-nx] Starting Boku no Natsuyasumi 3 (BCJS30010) on Switch + deko3D\n");
    fprintf(stderr, "[boku3-nx] argv[0]=%s app_dir=%s\n",
            (argc > 0 && argv && argv[0]) ? argv[0] : "(null)", s_app_dir);
    fprintf(stderr, "[boku3-nx] AppletType=%d (%s) sock=%d romfs=%d\n",
            (int)at,
            at == AppletType_Application ? "Application (Full RAM)" : "Applet (Low RAM)",
            sock_ok ? 1 : 0, romfs_ok ? 1 : 0);
    fprintf(stderr, "[boku3-nx] CoreMask=0x%llx (Core 3 %s)\n",
            (unsigned long long)ps3_nx_core_mask(),
            ps3_nx_has_core3() ? "ENABLED" : "unavailable, 3-core mode");

    if (vm_init() != 0 || !vm_base) {
        show_fatal_error_and_wait("vm_init() failed",
            "Could not reserve/map the 4 GiB PS3 virtual memory arena.\n"
            "Make sure you launch via Title Takeover (hold R on a game), not Album!");
        if (romfs_ok) romfsExit();
        if (sock_ok) socketExit();
        
        return 1;
    }
    fprintf(stderr, "[boku3-nx] vm_init OK: vm_base=%p\n", (void*)vm_base);

    /* Allow ppu_load_elf to place segments at 0x00010000 and 0x10000000+ without vm_size rejection,
     * and back the 0x10000000..0x11000000 data/BSS/TLS window before loading EBOOT.ELF. */
    ppu_vm_size = 0;
    if (vm_commit(0x10000000u, 0x01000000u) != 0) {
        show_fatal_error_and_wait("vm_commit(0x10000000, 16MB) failed",
            "Could not back ELF data/BSS segment at 0x10000000.");
        vm_shutdown();
        if (romfs_ok) romfsExit();
        if (sock_ok) socketExit();
        
        return 1;
    }
    fprintf(stderr, "[boku3-nx] vm_commit(0x10000000, 16MB) OK\n");

    const char* elf_path = locate_eboot_elf();
    ppu_vfs_root = s_vfs_buf;
    fprintf(stderr, "[boku3-nx] Loading ELF: %s (ppu_vfs_root=%s)\n", elf_path, ppu_vfs_root);

    uint32_t entry_opd = ppu_load_elf(elf_path);
    if (entry_opd == 0) {
        char msg[400];
        snprintf(msg, sizeof(msg), "Could not load EBOOT.ELF from:\n%s", elf_path);
        show_fatal_error_and_wait("ppu_load_elf() failed", msg);
        vm_shutdown();
        if (romfs_ok) romfsExit();
        if (sock_ok) socketExit();
        
        return 1;
    }
    fprintf(stderr, "[boku3-nx] ppu_load_elf OK: entry_opd=0x%08X\n", entry_opd);

    ppu_recomp_register();
    ps3_load_prx_modules();

    {
        char gamedata_dir[320], hdd0_dir[340], tmp_dir[384];
        snprintf(gamedata_dir, sizeof(gamedata_dir), "%s/gamedata", s_app_dir);
        snprintf(hdd0_dir, sizeof(hdd0_dir), "%s/dev_hdd0", gamedata_dir);
        mkdir(gamedata_dir, 0755);
        mkdir(hdd0_dir, 0755);
        snprintf(tmp_dir, sizeof(tmp_dir), "%s/game", hdd0_dir);
        mkdir(tmp_dir, 0755);
        snprintf(tmp_dir, sizeof(tmp_dir), "%s/home", hdd0_dir);
        mkdir(tmp_dir, 0755);
        snprintf(tmp_dir, sizeof(tmp_dir), "%s/home/00000001", hdd0_dir);
        mkdir(tmp_dir, 0755);
        snprintf(tmp_dir, sizeof(tmp_dir), "%s/home/00000001/savedata", hdd0_dir);
        mkdir(tmp_dir, 0755);
        setenv("PS3_GAMEDATA_ROOT", gamedata_dir, 1);
        setenv("PS3_HDD0_ROOT", hdd0_dir, 1);
        fprintf(stderr, "[boku3-nx] Save/HDD0 root: %s\n", gamedata_dir);
    }

    ppu_hle_init();
    boku3_spu_register_all();
    spurs_job_register_fast_hook(boku3_spu_fast_job_dispatch);
    fprintf(stderr, "[boku3-nx] SPU jobs registered: %u\n", spu_workload_count());
    ps3_register_game_stubs();
    ppu_sysprx_register();
    ppu_fs_register();
    lv2_init_syscalls();
    g_ps3_guest_caller = harness_guest_caller;
    fprintf(stderr, "[boku3-nx] HLE & syscalls registered\n");

    nx_sysutil_ui_init();
    rsx_deko3d_backend_set_config_dir(s_app_dir);

    s_frame_clock_run.store(true, std::memory_order_release);
    s_frame_clock_ready.store(false, std::memory_order_release);

    pthread_t clock_tid{};
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    /* This thread walks the RSX FIFO and runs the draw engine (texture decode,
     * pipeline creation) and the present: give it a generous stack. */
    pthread_attr_setstacksize(&attr, 8 * 1024 * 1024);
    int rc = pthread_create(&clock_tid, &attr, frame_clock_thread, nullptr);
    pthread_attr_destroy(&attr);

    if (rc == 0) {
        while (!s_frame_clock_ready.load(std::memory_order_acquire)) {
            svcSleepThread(1000000ULL);
        }
    } else {
        fprintf(stderr, "[boku3-nx] pthread_create(frame_clock) failed (%d)\n", rc);
    }

    constexpr uint32_t kStackSize = 0x00100000u; /* 1 MiB */
    constexpr uint32_t kStackTop  = 0xD0F00000u; /* inside committed 0xD0000000..0xD1000000 */
    g_ppu_main_stack_addr = kStackTop - kStackSize;
    g_ppu_main_stack_size = kStackSize;

    fprintf(stderr, "[boku3-nx] Entering ppu_run(entry_opd=0x%08X, stack_top=0x%08X)\n",
            entry_opd, kStackTop);
    int run_rc = ppu_run(entry_opd, kStackTop);
    unsigned flips = cellGcm_flip_request_count();
    fprintf(stderr, "[boku3-nx] ppu_run returned %d (exit_called=%d, exit_code=%d, flips=%u)\n",
            run_rc, g_sys_process_exit_called, g_sys_process_exit_code, flips);

    s_frame_clock_run.store(false, std::memory_order_release);
    if (rc == 0) {
        pthread_join(clock_tid, nullptr);
    }
    nx_sysutil_ui_shutdown();

    if (flips == 0) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "ppu_run returned %d (exit_called=%d, exit_code=%d) before first frame flip.",
                 run_rc, g_sys_process_exit_called, g_sys_process_exit_code);
        show_fatal_error_and_wait("Game exited before rendering", msg);
    }

    vm_shutdown();
    if (romfs_ok) romfsExit();
    if (sock_ok) socketExit();
    
    return g_sys_process_exit_called ? g_sys_process_exit_code : run_rc;
}
