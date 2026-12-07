#if defined(__SWITCH__)

#define u128 nx_u128
#define s128 nx_s128
#include <switch.h>
#undef u128
#undef s128

#include <malloc.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#include "ps3emu/error_codes.h"

extern uint8_t* vm_base;

#define NX_VM_TOTAL_SIZE   0x100000000ULL
#define NX_VM_BLOCK_SHIFT  16u
#define NX_VM_BLOCK_SIZE   (1u << NX_VM_BLOCK_SHIFT)          /* 64 KB granularity */
#define NX_VM_MAX_CHUNK    0x01000000u                          /* 16 MiB max per alloc */
#define NX_VM_NUM_BLOCKS   (1u << (32u - NX_VM_BLOCK_SHIFT))    /* 65536 blocks */

typedef struct NxBackingChunk {
    void*    backing;
    void*    shadow;     /* non-NULL when mapped via code-memory alias fallback */
    uint32_t guest_addr;
    uint32_t size;
    struct NxBackingChunk* next;
} NxBackingChunk;

static VirtmemReservation* s_vm_res = NULL;
static pthread_mutex_t     s_vm_lock = PTHREAD_MUTEX_INITIALIZER;
uint8_t                    g_vm_nx_committed[NX_VM_NUM_BLOCKS / 8];
static NxBackingChunk*     s_chunks = NULL;
static int                 s_use_code_alias = 0;

static int blk_is_committed(uint32_t blk)
{
    return (g_vm_nx_committed[blk >> 3] & (1u << (blk & 7u))) != 0;
}

static void blk_set_committed(uint32_t blk)
{
    __atomic_fetch_or(&g_vm_nx_committed[blk >> 3], (uint8_t)(1u << (blk & 7u)), __ATOMIC_RELEASE);
}

static int32_t map_chunk_locked(uint32_t run_addr, uint32_t run_bytes)
{
    void* backing = memalign(0x1000, run_bytes);
    if (!backing) {
        fprintf(stderr, "[vm-nx] memalign(%u bytes) failed for 0x%08X\n", run_bytes, run_addr);
        return CELL_ENOMEM;
    }
    memset(backing, 0, run_bytes);

    void* shadow = NULL;
    if (!s_use_code_alias) {
        Result rc = svcMapMemory(vm_base + run_addr, backing, run_bytes);
        if (R_FAILED(rc)) {
            fprintf(stderr, "[vm-nx] svcMapMemory(0x%08X, %u) failed: 0x%X\n",
                    run_addr, run_bytes, rc);
            free(backing);
            return CELL_ENOMEM;
        }
    } else {
        Handle self = envGetOwnProcessHandle();
        virtmemLock();
        shadow = virtmemFindCodeMemory(run_bytes, 0x10000);
        Result rc = shadow
            ? svcMapProcessCodeMemory(self, (u64)shadow, (u64)backing, run_bytes)
            : MAKERESULT(Module_Libnx, 1);
        virtmemUnlock();

        if (!shadow || R_FAILED(rc)) {
            fprintf(stderr, "[vm-nx] svcMapProcessCodeMemory(0x%08X, %u) failed: 0x%X\n",
                    run_addr, run_bytes, rc);
            free(backing);
            return CELL_ENOMEM;
        }

        rc = svcSetProcessMemoryPermission(self, (u64)shadow, run_bytes, Perm_Rw);
        if (R_FAILED(rc)) {
            fprintf(stderr, "[vm-nx] svcSetProcessMemoryPermission(0x%08X, %u) failed: 0x%X\n",
                    run_addr, run_bytes, rc);
            svcUnmapProcessCodeMemory(self, (u64)shadow, (u64)backing, run_bytes);
            free(backing);
            return CELL_ENOMEM;
        }

        rc = svcMapProcessMemory(vm_base + run_addr, self, (u64)shadow, run_bytes);
        if (R_FAILED(rc)) {
            fprintf(stderr, "[vm-nx] svcMapProcessMemory(0x%08X, %u) failed: 0x%X\n",
                    run_addr, run_bytes, rc);
            svcUnmapProcessCodeMemory(self, (u64)shadow, (u64)backing, run_bytes);
            free(backing);
            return CELL_ENOMEM;
        }
    }

    NxBackingChunk* chunk = (NxBackingChunk*)malloc(sizeof(NxBackingChunk));
    if (chunk) {
        chunk->backing    = backing;
        chunk->shadow     = shadow;
        chunk->guest_addr = run_addr;
        chunk->size       = run_bytes;
        chunk->next       = s_chunks;
        s_chunks          = chunk;
    }
    return CELL_OK;
}

static int32_t map_range_locked(uint32_t addr, uint32_t size)
{
    if (!vm_base || size == 0) return CELL_OK;

    uint64_t a0 = (uint64_t)addr & ~(uint64_t)(NX_VM_BLOCK_SIZE - 1u);
    uint64_t a1 = ((uint64_t)addr + (uint64_t)size + NX_VM_BLOCK_SIZE - 1u)
                  & ~(uint64_t)(NX_VM_BLOCK_SIZE - 1u);
    if (a1 > NX_VM_TOTAL_SIZE) a1 = NX_VM_TOTAL_SIZE;

    uint32_t b0 = (uint32_t)(a0 >> NX_VM_BLOCK_SHIFT);
    uint32_t b1 = (uint32_t)(a1 >> NX_VM_BLOCK_SHIFT);
    const uint32_t max_blocks = NX_VM_MAX_CHUNK >> NX_VM_BLOCK_SHIFT;

    uint32_t b = b0;
    while (b < b1) {
        if (blk_is_committed(b)) {
            b++;
            continue;
        }
        uint32_t run_start = b;
        while (b < b1 && !blk_is_committed(b) && (b - run_start) < max_blocks) {
            b++;
        }
        uint32_t run_blocks = b - run_start;
        uint32_t run_addr   = run_start << NX_VM_BLOCK_SHIFT;
        uint32_t run_bytes  = run_blocks << NX_VM_BLOCK_SHIFT;

        int32_t rc = map_chunk_locked(run_addr, run_bytes);
        if (rc != CELL_OK) {
            return rc;
        }

        for (uint32_t k = run_start; k < b; k++) {
            blk_set_committed(k);
        }
    }
    return CELL_OK;
}

int32_t vm_switch_init(void)
{
    if (vm_base) return CELL_OK;

    s_use_code_alias = 0;

    uintptr_t aligned = 0;
    virtmemLock();
    void* probe = virtmemFindStack(NX_VM_TOTAL_SIZE * 2ULL, 0x10000);
    if (probe) {
        aligned = ((uintptr_t)probe + 0xFFFFFFFFULL) & ~0xFFFFFFFFULL;
        s_vm_res = virtmemAddReservation((void*)aligned, NX_VM_TOTAL_SIZE);
    }
    if (!s_vm_res) {
        s_use_code_alias = 1;
        probe = virtmemFindAslr(NX_VM_TOTAL_SIZE * 2ULL, 0x10000);
        if (probe) {
            aligned = ((uintptr_t)probe + 0xFFFFFFFFULL) & ~0xFFFFFFFFULL;
            s_vm_res = virtmemAddReservation((void*)aligned, NX_VM_TOTAL_SIZE);
        }
    }
    virtmemUnlock();

    if (!s_vm_res || !aligned) {
        fprintf(stderr, "[vm-nx] virtmem 4 GiB-aligned reservation failed\n");
        return CELL_ENOMEM;
    }

    vm_base = (uint8_t*)aligned;
    memset(g_vm_nx_committed, 0, sizeof(g_vm_nx_committed));
    fprintf(stderr, "[vm-nx] 4 GiB guest arena reserved at %p (low32=0x%llX, mode=%s)\n",
            (void*)vm_base,
            (unsigned long long)((uintptr_t)vm_base & 0xFFFFFFFFULL),
            s_use_code_alias ? "code-alias/aslr" : "svcMapMemory/stack");

    AppletType at = appletGetAppletType();
    uint32_t main_commit = (at == AppletType_Application) ? 0x10000000u : 0x02000000u;

    pthread_mutex_lock(&s_vm_lock);
    int32_t rc = map_range_locked(0x00010000u, main_commit);
    if (rc == CELL_OK) rc = map_range_locked(0x20000000u, 0x01000000u); /* HLE inject */
    if (rc == CELL_OK) rc = map_range_locked(0xD0000000u, 0x01000000u); /* stack */
    if (rc == CELL_OK) {
        const uint32_t cb_commit =
            (at == AppletType_Application) ? 0x01000000u : 0x00800000u;
        rc = map_range_locked(0xDF000000u, cb_commit); /* callback stacks */
    }
    if (at == AppletType_Application) {
        if (rc == CELL_OK) rc = map_range_locked(0x50000000u, 0x02000000u); /* HLE heap */
        if (rc == CELL_OK) rc = map_range_locked(0x58000000u, 0x01000000u); /* audio */
        if (rc == CELL_OK) rc = map_range_locked(0xE0000000u, 0x00800000u); /* raw SPU */
    }
    pthread_mutex_unlock(&s_vm_lock);

    if (rc != CELL_OK) {
        return rc;
    }
    fprintf(stderr, "[vm-nx] pre-commit OK (main=0x%X)\n", main_commit);
    return CELL_OK;
}

void vm_switch_shutdown(void)
{
    pthread_mutex_lock(&s_vm_lock);
    NxBackingChunk* c = s_chunks;
    s_chunks = NULL;
    Handle self = envGetOwnProcessHandle();
    while (c) {
        NxBackingChunk* nxt = c->next;
        if (vm_base) {
            if (c->shadow) {
                svcUnmapProcessMemory(vm_base + c->guest_addr, self, (u64)c->shadow, c->size);
                svcUnmapProcessCodeMemory(self, (u64)c->shadow, (u64)c->backing, c->size);
            } else {
                svcUnmapMemory(vm_base + c->guest_addr, c->backing, c->size);
            }
        }
        free(c->backing);
        free(c);
        c = nxt;
    }
    memset(g_vm_nx_committed, 0, sizeof(g_vm_nx_committed));
    pthread_mutex_unlock(&s_vm_lock);

    if (s_vm_res) {
        virtmemLock();
        virtmemRemoveReservation(s_vm_res);
        virtmemUnlock();
        s_vm_res = NULL;
    }
    vm_base = NULL;
}

int32_t vm_switch_commit(uint32_t addr, uint32_t size)
{
    pthread_mutex_lock(&s_vm_lock);
    int32_t rc = map_range_locked(addr, size);
    pthread_mutex_unlock(&s_vm_lock);
    return rc;
}

int32_t vm_switch_protect(uint32_t addr, uint32_t size, int read, int write, int exec)
{
    (void)exec;
    if (read || write) {
        return vm_switch_commit(addr, size);
    }
    return CELL_OK;
}

int vm_switch_is_mapped(uint32_t addr)
{
    if (!vm_base) return 0;
    uint32_t blk = addr >> NX_VM_BLOCK_SHIFT;
    uint8_t byte = __atomic_load_n(&g_vm_nx_committed[blk >> 3], __ATOMIC_ACQUIRE);
    return (byte & (1u << (blk & 7u))) != 0;
}

int boku3_nx_page_readable(const void* addr, size_t len)
{
    if (!addr || len == 0) return 0;
    const uintptr_t page_sz = 0x1000u;
    uintptr_t first = (uintptr_t)addr & ~(page_sz - 1u);
    uintptr_t end = (uintptr_t)addr + len;
    if (end < (uintptr_t)addr) return 0;
    uintptr_t last = (end - 1u) & ~(page_sz - 1u);
    for (uintptr_t cur = first; cur <= last; ) {
        MemoryInfo mem = {0};
        u32 pageinfo = 0;
        Result rc = svcQueryMemory(&mem, &pageinfo, (u64)cur);
        if (R_FAILED(rc)) return 0;
        if (mem.type == MemType_Unmapped || (mem.perm & Perm_R) == 0) return 0;
        uintptr_t region_end = (uintptr_t)(mem.addr + mem.size);
        if (region_end <= cur) return 0;
        if (region_end > last) break;
        cur = region_end;
    }
    return 1;
}

uint64_t ps3_nx_core_mask(void)
{
    static uint64_t s_mask = 0;
    static int s_init = 0;
    if (!__atomic_load_n(&s_init, __ATOMIC_ACQUIRE)) {
        u64 m = 0;
        Result rc = svcGetInfo(&m, InfoType_CoreMask, CUR_PROCESS_HANDLE, 0);
        uint64_t val = R_SUCCEEDED(rc) ? (uint64_t)m : 0x7ULL;
        __atomic_store_n(&s_mask, val, __ATOMIC_RELAXED);
        __atomic_store_n(&s_init, 1, __ATOMIC_RELEASE);
    }
    return __atomic_load_n(&s_mask, __ATOMIC_RELAXED);
}

int ps3_nx_has_core3(void)
{
    return (ps3_nx_core_mask() & (1ULL << 3)) ? 1 : 0;
}

#endif /* __SWITCH__ */
