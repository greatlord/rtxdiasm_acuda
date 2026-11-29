#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#if defined(_WIN32)
#include <windows.h>
#else
#include <sys/mman.h>
#endif
#include "acuda/driver/arena.h"

typedef struct {
    size_t offset, size; // free span within arena
} span_t;

typedef struct {
    int committed;
    VkDeviceMemory mem;
    void *mapped;
} arena_t;

typedef struct {
    uint64_t virt;
    size_t size;
    VkBuffer buf;
    int arena;
} alloc_t;

static acuda_context_t g_ctx;
static arena_t g_arenas[ACUDA_ARENA_SLOTS];
static span_t *g_spans[ACUDA_ARENA_SLOTS];
static size_t g_nspans[ACUDA_ARENA_SLOTS], g_span_cap[ACUDA_ARENA_SLOTS];
static alloc_t *g_allocs;
static size_t g_nallocs, g_acap;
static size_t g_live;
// Bumped whenever the set of arenas with live allocations changes, i.e.
// whenever the token table handed to the shader changes.  The launch cache
// keys pipelines on it so a kernel cannot keep using a table that predates
// an arena's first allocation.
static int g_laa;
static uint64_t g_token_epoch;

static int commit_arena(int idx);

// Size of one arena slot's virtual window.
static size_t arena_vsize(int idx) {
#if ACUDA_ARENA_SLOTS > ACUDA_ARENA_MAX
    if (idx >= ACUDA_ARENA_MAX)
        return (size_t)ACUDA_ARENA_BIG_SIZE;
#endif
    (void)idx;
    return (size_t)ACUDA_ARENA_SIZE;
}

// Base virtual address of one arena slot's window.  On 32-bit hosts the
// app-visible CUdeviceptr is the Vulkan mapping itself: a separate PROT_NONE
// window would cost another 32 MiB (small) / 272 MiB (big) of the already
// exhausted 2 GiB address space.  Mappings are stable for the lifetime of the
// VkDeviceMemory, so they are valid, collision-free tokens.
static uint64_t arena_vbase(int idx) {
    return (uint64_t)(uintptr_t)g_arenas[idx].mapped;
}

int acuda_arena_boot(acuda_context_t ctx) {
    g_ctx = ctx;
    {
        // PhysX 2.8.x reserves its GPU heap (256 MB) and the fluid working
        // set inside the calling process's 32-bit VA.  Without LAA that is
        // ~2 GB total, which is usually not enough.  The loader fixes the
        // size from the executable's PE header before any of our code runs,
        // so all we can do is say so.
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        g_laa = (uintptr_t)si.lpMaximumApplicationAddress > 0x7fffffffu;
        if (!g_laa)
            fprintf(stderr,
                    "acuda-arena: process is not LARGE_ADDRESSAWARE (user VA "
                    "tops out below 2 GB); PhysX 2.8.x needs ~4 GB for its GPU "
                    "heap. Set the flag on the executable before launching "
                    "(editbin /LARGEADDRESSAWARE, or "
                    "src/acuda/tools/laa/enable_laa.py --patch).\n");
        else
            ACUDA_DEBUG_PRINT("acuda-arena: LAA process, max VA %p\n",
                              si.lpMaximumApplicationAddress);
    }
    // No PROT_NONE pointer window: the app-visible CUdeviceptr is taken
    // directly from the persistent Vulkan mapping (see arena_vbase).  On a
    // non-LAA 32-bit client the 2 GiB address space is the scarce resource;
    // the old windows alone cost 4*32 MiB + 272 MiB of it.
    //
    // Commit the small-object arenas now, while the address space is still
    // unfragmented.  Deferring a 32 MiB host-visible commit until the fluid
    // solver asks for its first large buffer used to fail with
    // VK_ERROR_OUT_OF_DEVICE_MEMORY even though the heap was empty.
    for (int i = 0; i < 2 && i < ACUDA_ARENA_MAX; i++) {
        if (!g_arenas[i].committed)
            (void)commit_arena(i); // best effort; retried on demand
    }
#if ACUDA_ARENA_SLOTS > ACUDA_ARENA_MAX
    // Committed eagerly: a late 256 MiB host-visible commit faces the same
    // fragmentation the small arenas avoid by booting early.  The mapping
    // (272 MiB) is the only address-space cost now -- no extra window.
    if (!getenv("ACUDA_NO_BIG_ARENA"))
        (void)commit_arena(ACUDA_ARENA_BIG_INDEX); // best effort
#endif
    return 0;
}

void acuda_arena_shutdown(void) {
    // Buffers freed per-allocation; arenas released here.
    if (!g_ctx)
        return;
    for (int i = 0; i < ACUDA_ARENA_SLOTS; i++) {
        if (g_arenas[i].committed) {
            vkUnmapMemory(g_ctx->device, g_arenas[i].mem);
            vkFreeMemory(g_ctx->device, g_arenas[i].mem, NULL);
        }
        free(g_spans[i]);
        g_spans[i] = NULL;
        g_nspans[i] = 0;
        g_span_cap[i] = 0;
        g_arenas[i].committed = 0;
        g_arenas[i].mem = VK_NULL_HANDLE;
    }
    free(g_allocs);
    g_allocs = NULL;
    g_nallocs = g_acap = 0;
    g_live = 0;
}

static int commit_arena(int idx) {
    // A 32-bit client can be too fragmented late in a run for a large
    // host-visible Vulkan allocation even though the heap has room: the
    // loader has to map the whole allocation into the low 2 GiB.  Retry
    // progressively smaller chunks instead of failing the first CUDA
    // allocation outright.  The virtual window stays at the arena's slot
    // size; only the committed span shrinks.
    size_t try_size = arena_vsize(idx);
    while (try_size >= (4ull << 20)) {
        VkBufferCreateInfo bci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = try_size,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                     (g_ctx->bda_ok ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0),
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };
        VkBuffer tmp = VK_NULL_HANDLE;
        if (vkCreateBuffer(g_ctx->device, &bci, NULL, &tmp) != VK_SUCCESS) {
            try_size >>= 1;
            continue;
        }
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(g_ctx->device, tmp, &req);
        vkDestroyBuffer(g_ctx->device, tmp, NULL);
        if (req.size > arena_vsize(idx)) {
            // Alignment pushed the allocation past this arena's slot in
            // the shared virtual window; try the next smaller chunk.
            try_size >>= 1;
            continue;
        }
        VkMemoryAllocateFlagsInfo addr_flags = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
        };
        VkMemoryAllocateInfo mai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = req.size,
            .memoryTypeIndex = g_ctx->mem_type,
            .pNext = g_ctx->bda_ok ? &addr_flags : NULL,
        };
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkResult ar = vkAllocateMemory(g_ctx->device, &mai, NULL, &mem);
        if (ar != VK_SUCCESS) {
            ACUDA_DEBUG_PRINT(
                    "acuda-arena commit[%d] vkAllocateMemory failed "
                    "size=%llu type=%u r=%d\n",
                    idx, (unsigned long long)req.size,
                    (unsigned)g_ctx->mem_type, (int)ar);
            try_size >>= 1;
            continue;
        }
        void *mapped = NULL;
        VkResult mr = vkMapMemory(g_ctx->device, mem, 0, req.size, 0, &mapped);
        if (mr != VK_SUCCESS) {
            ACUDA_DEBUG_PRINT(
                    "acuda-arena commit[%d] vkMapMemory failed "
                    "size=%llu r=%d\n",
                    idx, (unsigned long long)req.size, (int)mr);
            vkFreeMemory(g_ctx->device, mem, NULL);
            try_size >>= 1;
            continue;
        }
        g_arenas[idx].mem = mem;
        g_arenas[idx].mapped = mapped;
        g_arenas[idx].committed = 1;
        /* Vulkan device memory is not guaranteed zero-initialised, but CUDA
         * clients (PhysX's GPU heap, sort/hash buffers) assume a fresh
         * allocation reads as zero.  Garbage indices otherwise turn into
         * out-of-bounds reads and VK_ERROR_DEVICE_LOST. */
        memset(mapped, 0, req.size);
        ACUDA_DEBUG_PRINT(
                "acuda-arena commit[%d] mapped=%p size=%llu %s\n",
                idx, mapped, (unsigned long long)req.size,
                ((uintptr_t)mapped >= (uintptr_t)0x80000000u)
                    ? "(above 2GiB)" : "(below 2GiB)");
        g_spans[idx] = malloc(sizeof(span_t));
        if (!g_spans[idx]) {
            vkUnmapMemory(g_ctx->device, mem);
            vkFreeMemory(g_ctx->device, mem, NULL);
            g_arenas[idx].committed = 0;
            return -1;
        }
        g_spans[idx][0].offset = 0;
        g_spans[idx][0].size = req.size;
        g_nspans[idx] = 1;
        g_span_cap[idx] = 1;
        if (req.size != arena_vsize(idx))
            ACUDA_DEBUG_PRINT(
                    "acuda-arena commit[%d] shrank to %llu bytes\n",
                    idx, (unsigned long long)req.size);
        return 0;
    }
    return -1;
}

static size_t align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

int acuda_arena_alloc(size_t size, uint64_t *virt_out, VkBuffer *buf_out) {
    if (!g_ctx || size == 0)
        return -1;
    if (!g_laa && size >= (64u << 20))
        fprintf(stderr,
                "acuda-arena: %zu MB request in a non-LAA process (~2 GB VA "
                "ceiling) - this is the allocation LAA exists to enable\n",
                size >> 20);
    size = align_up(size, ACUDA_ARENA_ALIGN);
    // Arena 1 is reserved for large objects: keep it empty so a 32 MiB
    // cuMemAlloc has a contiguous span that is not fragmented by the
    // many small kernel global/constant allocations.  Small objects use
    // arena 0 and then the on-demand arenas; large objects try arena 1
    // first and may still fall back to the others.
    int order[ACUDA_ARENA_SLOTS];
    int norder = 0;
#if ACUDA_ARENA_SLOTS > ACUDA_ARENA_MAX
    // Requests that cannot fit a standard slot go to the big slots only.
    // PhysX's 256 MiB GPU heap is one such request, and the big slot that
    // served an earlier large solver buffer may no longer have a fitting
    // span: try every big slot so a fresh one is committed on demand.
    if (size > (size_t)ACUDA_ARENA_SIZE) {
        for (int i = ACUDA_ARENA_MAX; i < ACUDA_ARENA_SLOTS; i++)
            order[norder++] = i;
    } else
#endif
    if (size >= (16u << 20)) {
        if (ACUDA_ARENA_MAX > 1)
            order[norder++] = 1;
        order[norder++] = 0;
        for (int i = 2; i < ACUDA_ARENA_MAX; i++)
            order[norder++] = i;
    } else {
        order[norder++] = 0;
        for (int i = 2; i < ACUDA_ARENA_MAX; i++)
            order[norder++] = i;
        if (ACUDA_ARENA_MAX > 1)
            order[norder++] = 1; // last resort
    }
    for (int oi = 0; oi < norder; oi++) {
        int i = order[oi];
        if (!g_arenas[i].committed) {
            if (commit_arena(i) != 0)
                continue;
        }
        for (size_t s = 0; s < g_nspans[i]; s++) {
            size_t off = align_up(g_spans[i][s].offset, ACUDA_ARENA_ALIGN);
            size_t pad = off - g_spans[i][s].offset;
            if (g_spans[i][s].size < pad + size)
                continue;
            VkBufferCreateInfo bci = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = size,
                .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                         VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                         VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                         (g_ctx->bda_ok
                              ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0),
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            };
            VkBuffer buf = VK_NULL_HANDLE;
            if (vkCreateBuffer(g_ctx->device, &bci, NULL, &buf) != VK_SUCCESS) {
                ACUDA_DEBUG_PRINT("acuda-arena vkCreateBuffer failed size=%zu\n", size);
                return -1;
            }
            VkMemoryRequirements req;
            vkGetBufferMemoryRequirements(g_ctx->device, buf, &req);
            size_t aligned = align_up(off, req.alignment > 0 ? req.alignment : 1);
            size_t pad2 = aligned - g_spans[i][s].offset;
            if (g_spans[i][s].size < pad2 + size) {
                vkDestroyBuffer(g_ctx->device, buf, NULL);
                continue;
            }
            if (vkBindBufferMemory(g_ctx->device, buf, g_arenas[i].mem,
                                   aligned) != VK_SUCCESS) {
                ACUDA_DEBUG_PRINT("acuda-arena vkBindBufferMemory failed\n");
                vkDestroyBuffer(g_ctx->device, buf, NULL);
                return -1;
            }
            // Carve [aligned, aligned+size) out of the span.
            size_t span_end = g_spans[i][s].offset + g_spans[i][s].size;
            size_t alloc_end = aligned + size;
            if (aligned == g_spans[i][s].offset) {
                g_spans[i][s].offset = alloc_end;
                g_spans[i][s].size = span_end - alloc_end;
                if (g_spans[i][s].size == 0) {
                    memmove(&g_spans[i][s], &g_spans[i][s + 1],
                            sizeof(span_t) * (g_nspans[i] - s - 1));
                    g_nspans[i]--;
                }
            } else {
                // Split: shrink current span to the head fragment.
                size_t head = aligned - g_spans[i][s].offset;
                g_spans[i][s].size = head;
                if (alloc_end < span_end) {
                    // Append tail fragment (grow list if needed).
                    if (g_nspans[i] == g_span_cap[i]) {
                        size_t ncap = g_span_cap[i] * 2;
                        span_t *ns = malloc(sizeof(*ns) * ncap);
                        if (!ns) {
                            vkDestroyBuffer(g_ctx->device, buf, NULL);
                            // NOTE: span left shrunk (leaks head pad); acceptable
                            // on OOM path only.
                            return -1;
                        }
                        memcpy(ns, g_spans[i], sizeof(*ns) * g_nspans[i]);
                        free(g_spans[i]);
                        g_spans[i] = ns;
                        g_span_cap[i] = ncap;
                    }
                    g_spans[i][g_nspans[i]].offset = alloc_end;
                    g_spans[i][g_nspans[i]].size = span_end - alloc_end;
                    g_nspans[i]++;
                }
            }
            if (g_nallocs == g_acap) {
                size_t ncap = g_acap ? g_acap * 2 : 16;
                alloc_t *na = malloc(sizeof(*na) * ncap);
                if (!na) {
                    vkDestroyBuffer(g_ctx->device, buf, NULL);
                    return -1;
                }
                memcpy(na, g_allocs, sizeof(*na) * g_nallocs);
                free(g_allocs);
                g_allocs = na;
                g_acap = ncap;
            }
            uint64_t virt = arena_vbase(i) + aligned;
            /* CUDA clients assume a fresh cuMemAlloc reads as zero; Vulkan
             * does not guarantee it.  The arena reuses freed blocks, so zero
             * this range on every allocation (not only on first commit). */
            memset((unsigned char *)g_arenas[i].mapped + aligned, 0, size);
            g_allocs[g_nallocs].virt = virt;
            g_allocs[g_nallocs].size = size;
            g_allocs[g_nallocs].buf = buf;
            g_allocs[g_nallocs].arena = i;
            {
                int first_in_arena = 1;
                for (size_t k = 0; k < g_nallocs; k++)
                    if (g_allocs[k].arena == i) {
                        first_in_arena = 0;
                        break;
                    }
                if (first_in_arena)
                    g_token_epoch++;
            }
            g_nallocs++;
            g_live += size;
            *virt_out = virt;
            *buf_out = buf;
            return 0;
        }
    }
    return -1;
}

static alloc_t *find_alloc(uint64_t virt, size_t size) {
    for (size_t i = 0; i < g_nallocs; i++) {
        if (virt >= g_allocs[i].virt &&
            virt + size <= g_allocs[i].virt + g_allocs[i].size)
            return &g_allocs[i];
    }
    return NULL;
}

int acuda_arena_free(uint64_t virt) {
    for (size_t i = 0; i < g_nallocs; i++) {
        if (g_allocs[i].virt == virt) {
            int ai = g_allocs[i].arena;
            size_t off = (size_t)(virt - arena_vbase(ai));
            size_t size = g_allocs[i].size;
            {
                int others = 0;
                for (size_t k = 0; k < g_nallocs; k++)
                    if (k != i && g_allocs[k].arena == ai)
                        others++;
                if (!others)
                    g_token_epoch++;
            }
            vkDestroyBuffer(g_ctx->device, g_allocs[i].buf, NULL);
            // Return span, coalescing neighbors.
            size_t lo = off, hi = off + size;
            size_t w = 0;
            for (size_t s = 0; s < g_nspans[ai]; s++) {
                size_t so = g_spans[ai][s].offset;
                size_t se = so + g_spans[ai][s].size;
                if (se == lo) {
                    lo = so;
                    continue;
                }
                if (so == hi) {
                    hi = se;
                    continue;
                }
                g_spans[ai][w++] = g_spans[ai][s];
            }
            if (w == g_nspans[ai]) {
                if (g_nspans[ai] == g_span_cap[ai]) {
                    size_t ncap = g_span_cap[ai] * 2;
                    span_t *ns = malloc(sizeof(*ns) * ncap);
                    if (!ns)
                        return -1;
                    memcpy(ns, g_spans[ai], sizeof(*ns) * g_nspans[ai]);
                    free(g_spans[ai]);
                    g_spans[ai] = ns;
                    g_span_cap[ai] = ncap;
                }
                g_spans[ai][w].offset = lo;
                g_spans[ai][w].size = hi - lo;
                w++;
            } else {
                // Coalesced away existing span(s); append merged.
                g_spans[ai][w].offset = lo;
                g_spans[ai][w].size = hi - lo;
                w++;
            }
            g_nspans[ai] = w;
            g_live -= size;
            memmove(&g_allocs[i], &g_allocs[i + 1],
                    sizeof(alloc_t) * (g_nallocs - i - 1));
            g_nallocs--;
            return 0;
        }
    }
    return -1;
}

int acuda_arena_host(uint64_t virt, size_t size, void **host_out) {
    alloc_t *a = find_alloc(virt, size);
    if (!a)
        return -1;
    size_t base = (size_t)arena_vbase(a->arena);
    *host_out = (unsigned char *)g_arenas[a->arena].mapped + (virt - base);
    return 0;
}

int acuda_arena_host_bda(uint64_t bda, size_t size, void **host_out) {
    if (!g_ctx || !bda || !host_out)
        return -1;
    for (size_t i = 0; i < g_nallocs; i++) {
        alloc_t *a = &g_allocs[i];
        VkBufferDeviceAddressInfo bdai = {
            VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, NULL, a->buf
        };
        VkDeviceAddress addr = vkGetBufferDeviceAddress(g_ctx->device, &bdai);
        if (bda >= (uint64_t)addr &&
            bda + size <= (uint64_t)addr + a->size) {
            size_t base = (size_t)arena_vbase(a->arena);
            size_t off_in_arena = (size_t)(a->virt - base);
            *host_out = (unsigned char *)g_arenas[a->arena].mapped +
                        off_in_arena + (size_t)(bda - (uint64_t)addr);
            return 0;
        }
    }
    return -1;
}

int acuda_arena_bind(uint64_t virt, size_t size, VkBuffer *buf_out,
                     size_t *offset_out) {
    alloc_t *a = find_alloc(virt, size);
    if (!a)
        return -1;
    *buf_out = a->buf;
    // The buffer starts at the allocation base; the descriptor carries
    // the intra-allocation offset.
    *offset_out = (size_t)(virt - a->virt);
    return 0;
}

int acuda_arena_capacity(uint64_t virt, size_t *remain_out) {
    for (size_t i = 0; i < g_nallocs; i++) {
        if (virt >= g_allocs[i].virt &&
            virt < g_allocs[i].virt + g_allocs[i].size) {
            *remain_out = (size_t)(g_allocs[i].virt + g_allocs[i].size - virt);
            return 0;
        }
    }
    return -1;
}


int acuda_arena_lookup(uint64_t virt, uint64_t *base_out, size_t *size_out) {
    for (size_t i = 0; i < g_nallocs; i++) {
        if (virt >= g_allocs[i].virt &&
            virt < g_allocs[i].virt + g_allocs[i].size) {
            if (base_out) *base_out = g_allocs[i].virt;
            if (size_out) *size_out = g_allocs[i].size;
            return 0;
        }
    }
    return -1;
}
size_t acuda_arena_live(void) {
    return g_live;
}

// Token translation table for the shader: a 32-bit CUdeviceptr is the
// arena's host mapping, while the GPU needs the buffer's device address.
// For each arena with a live allocation, report the token window
// (base, size) and the signed delta such that
//   device_addr = (uint64_t)token + delta.
// Returns the number of entries written; slots whose delta does not fit a
// signed 32-bit value are omitted (their tokens then stay unusable on the
// GPU, which is the pre-existing behaviour).
int acuda_arena_token_table(uint32_t *base, uint32_t *size, uint32_t *dlo,
                            uint32_t *dhi, int max) {
    int n = 0;
    if (!g_ctx)
        return 0;
    for (int i = 0; i < ACUDA_ARENA_SLOTS && n < max; i++) {
        alloc_t *a = NULL;
        for (size_t k = 0; k < g_nallocs; k++)
            if (g_allocs[k].arena == i) {
                a = &g_allocs[k];
                break;
            }
        if (!a)
            continue;
        VkBufferDeviceAddressInfo bdai = {
            VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, NULL, a->buf
        };
        VkDeviceAddress bda = vkGetBufferDeviceAddress(g_ctx->device, &bdai);
        uint32_t mb = (uint32_t)(uintptr_t)g_arenas[i].mapped;
        if (bda == 0 || (uint64_t)mb + arena_vsize(i) > 0x100000000ull)
            continue;
        // The token is the host mapping plus the allocation's offset.
        size_t aoff = (size_t)(a->virt - (uint64_t)(uintptr_t)
                                            g_arenas[i].mapped);
        // Wraps modulo 2^64 for arenas whose device address lies below the
        // mapping; the shader adds it with wrapping 64-bit arithmetic.
        uint64_t d = (uint64_t)bda - ((uint64_t)mb + (uint64_t)aoff);
        base[n] = mb;
        size[n] = (uint32_t)arena_vsize(i);
        dlo[n] = (uint32_t)d;
        dhi[n] = (uint32_t)(d >> 32);
        n++;
    }
    return n;
}

// Monotonic counter that changes whenever acuda_arena_token_table() would
// return a different set of entries.
uint64_t acuda_arena_token_epoch(void) {
    return g_token_epoch;
}
