/* Production-grade LD_PRELOAD OS-page allocator backend for balanced_dram_bw_mmap_hook (`bdram`).
 *
 * Purpose:
 *   Intercepts anonymous mmap/mmap64 requests >= BDRAM_MIN_BYTES (default 2 MiB) and serves them
 *   from a pre-striped multi-tier /dev/shm pool built by `bdram up` (highest-channel-width tier
 *   first, cascading cleanly down lower-width tiers and finally to normal OS mmap on exhaustion).
 *
 * Key architecture (O(1) Contiguous Virtual Arena + Lock-Free Atomic Page Bitmaps):
 *   At initialization, each process reserves one 64 MiB-aligned PROT_NONE | MAP_NORESERVE virtual
 *   arena `[g_arena_base, g_arena_end)` of size `total_chunks * 2 MiB` (0 bytes of physical RAM).
 *   Pool chunk `c` is always mapped at `g_arena_base + c * 2 MiB`, and `munmap` restores unmapped
 *   pages to `PROT_NONE | MAP_NORESERVE` in place instead of punching VMA holes. Consequently:
 *     1. O(1) lock-free lookup: mapping any VA to `(chunk c, 4 KiB page p)` is a single subtraction
 *        and bit-shift (`(va - g_arena_base) >> 21`), eliminating linear scans and global rwlocks.
 *     2. Zero contention on 64-thread madvise & mprotect storms: mimalloc/jemalloc workloads issuing
 *        hundreds of thousands of 64 KiB madvise(MADV_DONTNEED) and mprotect(PROT_RW) calls execute
 *        completely lock-free on disjoint per-chunk atomic bitmaps.
 *     3. Zero VMA-reuse aliasing: OS mmap can never land inside `[g_arena_base, g_arena_end)`, and
 *        chunk `c` has a unique VA slot until all 512 of its 4 KiB pages are unmapped.
 *     4. Allocator-native alignment: 64 MiB-aligned `g_arena_base` + aligned chunk stepping serves
 *        32 MiB mimalloc segments (including non-MAP_FIXED hints) and 64 MiB glibc heaps in 1 syscall.
 *     5. Lazy PROT_NONE reservation: multi-GiB PROT_NONE arenas fault 0 pages until mprotect() commits
 *        individual slices, and already-zero pages skip redundant DRAM writes.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "bdram_meta.h"

#define BDRAM_PAGE_SHIFT 12U
#define BDRAM_PAGE_BYTES (1ULL << BDRAM_PAGE_SHIFT) /* 4096 */
#define BDRAM_CHUNK_SHIFT 21U                       /* 2 MiB */
#define BDRAM_PAGES_PER_CHUNK (BDRAM_CHUNK_BYTES / BDRAM_PAGE_BYTES) /* 512 */
#define BDRAM_BITMAP_WORDS (BDRAM_PAGES_PER_CHUNK / 64ULL)           /* 8 */
#define BDRAM_DEFAULT_MIN_BYTES (2ULL * 1024ULL * 1024ULL)
#define BDRAM_SEGMENT_ALIGN_BYTES (32ULL * 1024ULL * 1024ULL) /* mimalloc MI_SEGMENT_ALIGN = 32 MiB */
#define BDRAM_LARGE_ALIGN_BYTES (64ULL * 1024ULL * 1024ULL)   /* glibc 64 MiB & 2x mimalloc 32 MiB */
#define BDRAM_UNMAP_LOCK_STRIPES 64U

#ifndef MADV_FREE
#define MADV_FREE 8
#endif
#ifndef MADV_HUGEPAGE
#define MADV_HUGEPAGE 14
#endif
#ifndef MAP_FIXED_NOREPLACE
#define MAP_FIXED_NOREPLACE 0x100000
#endif

typedef void* (*mmap_fn)(void*, size_t, int, int, int, off_t);
typedef int (*munmap_fn)(void*, size_t);
typedef int (*mprotect_fn)(void*, size_t, int);
typedef int (*madvise_fn)(void*, size_t, int);
typedef void* (*mremap_fn)(void*, size_t, size_t, int, ...);

static pthread_mutex_t g_init_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_unmap_locks[BDRAM_UNMAP_LOCK_STRIPES];
static mmap_fn g_real_mmap = NULL;
static mmap_fn g_real_mmap64 = NULL;
static munmap_fn g_real_munmap = NULL;
static mprotect_fn g_real_mprotect = NULL;
static madvise_fn g_real_madvise = NULL;
static mremap_fn g_real_mremap = NULL;

static int g_initialized = 0;
static int g_pool_fd = -1;
static struct BdramPoolMeta* g_meta = NULL;
static uintptr_t g_arena_base = 0;
static uintptr_t g_arena_end = 0;
static uint32_t g_start_chunk = 0;
static size_t g_min_intercept_bytes = BDRAM_DEFAULT_MIN_BYTES;
static int32_t g_my_pid = 0;
static uint32_t g_max_touched_chunk = 0;

/* Lock-free per-chunk 4 KiB page bitmaps indexed directly by `c = (va - g_arena_base) >> 21`. */
static uint64_t g_page_mapped[BDRAM_MAX_POOL_CHUNKS][BDRAM_BITMAP_WORDS];
static uint64_t g_page_uncommitted[BDRAM_MAX_POOL_CHUNKS][BDRAM_BITMAP_WORDS];
static uint64_t g_page_writable[BDRAM_MAX_POOL_CHUNKS][BDRAM_BITMAP_WORDS];
static __thread int g_in_hook = 0;

static size_t round_up_page(size_t n) { return (n + BDRAM_PAGE_BYTES - 1ULL) & ~(BDRAM_PAGE_BYTES - 1ULL); }

/* Direct x86_64 kernel syscall instruction so our exported `syscall()` wrapper never recurses into itself. */
static long linux_raw_syscall6(long nr, long a1, long a2, long a3, long a4, long a5, long a6)
{
#if defined(__x86_64__)
  long ret;
  register long r10 __asm__("r10") = a4;
  register long r8 __asm__("r8") = a5;
  register long r9 __asm__("r9") = a6;
  __asm__ volatile("syscall"
                   : "=a"(ret)
                   : "a"(nr), "D"(a1), "S"(a2), "d"(a3), "r"(r10), "r"(r8), "r"(r9)
                   : "rcx", "r11", "memory");
  if ((unsigned long)ret >= (unsigned long)-4095L) {
    errno = (int)(-ret);
    return -1L;
  }
  return ret;
#else
#error "bdram currently requires x86_64 Linux"
#endif
}

static void* raw_syscall_mmap(void* addr, size_t length, int prot, int flags, int fd, off_t offset)
{
  return (void*)linux_raw_syscall6(SYS_mmap, (long)addr, (long)length, prot, flags, fd, (long)offset);
}

static int raw_syscall_munmap(void* addr, size_t length)
{
  return (int)linux_raw_syscall6(SYS_munmap, (long)addr, (long)length, 0, 0, 0, 0);
}

static int raw_syscall_mprotect(void* addr, size_t length, int prot)
{
  return (int)linux_raw_syscall6(SYS_mprotect, (long)addr, (long)length, prot, 0, 0, 0);
}

static int raw_syscall_madvise(void* addr, size_t length, int advice)
{
  return (int)linux_raw_syscall6(SYS_madvise, (long)addr, (long)length, advice, 0, 0, 0);
}

static void* call_real_mmap(void* addr, size_t length, int prot, int flags, int fd, off_t offset, int is64)
{
  mmap_fn fn = is64 ? (g_real_mmap64 ? g_real_mmap64 : g_real_mmap) : g_real_mmap;
  return fn ? fn(addr, length, prot, flags, fd, offset) : raw_syscall_mmap(addr, length, prot, flags, fd, offset);
}

static int call_real_munmap(void* addr, size_t length)
{
  return g_real_munmap ? g_real_munmap(addr, length) : raw_syscall_munmap(addr, length);
}

static int call_real_mprotect(void* addr, size_t length, int prot)
{
  return g_real_mprotect ? g_real_mprotect(addr, length, prot) : raw_syscall_mprotect(addr, length, prot);
}

static void init_unmap_locks(void)
{
  for (uint32_t i = 0; i < BDRAM_UNMAP_LOCK_STRIPES; ++i) {
    pthread_mutex_init(&g_unmap_locks[i], NULL);
  }
}

/* Reserve a single 64 MiB-aligned PROT_NONE | MAP_NORESERVE arena so chunk `c` maps at `g_arena_base + c * 2 MiB`. */
static int reserve_contiguous_arena(uint32_t total_chunks)
{
  size_t const arena_bytes = (size_t)total_chunks * BDRAM_CHUNK_BYTES;
  size_t const reserve_len = arena_bytes + BDRAM_LARGE_ALIGN_BYTES;
  void* raw = call_real_mmap(NULL, reserve_len, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0, 0);
  if (raw == MAP_FAILED) { return -1; }

  uintptr_t const res_beg = (uintptr_t)raw;
  uintptr_t const res_end = res_beg + reserve_len;
  uintptr_t const aligned = (res_beg + BDRAM_LARGE_ALIGN_BYTES - 1ULL) & ~(BDRAM_LARGE_ALIGN_BYTES - 1ULL);
  if (aligned > res_beg) { call_real_munmap((void*)res_beg, aligned - res_beg); }
  if (aligned + arena_bytes < res_end) {
    call_real_munmap((void*)(aligned + arena_bytes), res_end - (aligned + arena_bytes));
  }
  g_arena_base = aligned;
  g_arena_end = aligned + arena_bytes;
  return 0;
}

/* Read-before-write page zeroing: skips clean/already-zero pages without dirtying cache lines or PTEs. */
static int page_has_nonzero(const void* page_va)
{
  const uint64_t* words = (const uint64_t*)page_va;
  for (size_t i = 0; i < BDRAM_PAGE_BYTES / sizeof(uint64_t); ++i) {
    if (words[i] != 0ULL) { return 1; }
  }
  return 0;
}

static void zero_pages_if_needed(void* start_va, size_t byte_len)
{
  uint8_t* cur = (uint8_t*)start_va;
  uint8_t* const end = cur + byte_len;
  while (cur < end) {
    uint64_t* words = (uint64_t*)cur;
    for (size_t i = 0; i < BDRAM_PAGE_BYTES / sizeof(uint64_t); ++i) {
      if (words[i] != 0ULL) {
        memset(&words[i], 0, BDRAM_PAGE_BYTES - i * sizeof(uint64_t));
        break;
      }
    }
    cur += BDRAM_PAGE_BYTES;
  }
}

static uint64_t make_word_mask(uint32_t bit_beg, uint32_t n_bits)
{
  return (n_bits >= 64U) ? ~0ULL : (((1ULL << n_bits) - 1ULL) << bit_beg);
}

/* Reclaim chunks still marked as owned by processes that have already terminated (e.g. SIGKILL). */
static uint32_t reap_dead_pids_locked(void)
{
  uint32_t reaped = 0;
  uint32_t const total = g_meta->total_chunks;
  for (uint32_t c = 0; c < total && c < BDRAM_MAX_POOL_CHUNKS; ++c) {
    int32_t const pid = g_meta->owner_pid[c];
    if (pid > 0 && pid != g_my_pid) {
      if (kill((pid_t)pid, 0) == -1 && errno == ESRCH) {
        g_meta->owner_pid[c] = 0;
        __atomic_fetch_add(&g_meta->reaped_chunks, 1ULL, __ATOMIC_RELAXED);
        ++reaped;
      }
    }
  }
  return reaped;
}

static void meta_lock(void)
{
  int const rc = pthread_mutex_lock(&g_meta->lock);
  if (rc == EOWNERDEAD) {
    pthread_mutex_consistent(&g_meta->lock);
    reap_dead_pids_locked();
  }
}

static void meta_unlock(void) { pthread_mutex_unlock(&g_meta->lock); }

static void on_child_after_fork(void)
{
  /* Leave parent's inherited arena untouched so child never releases parent's owner_pid; reserve a fresh arena. */
  g_my_pid = (int32_t)getpid();
  init_unmap_locks();
  uint32_t const touched = __atomic_load_n(&g_max_touched_chunk, __ATOMIC_RELAXED);
  if (touched > 0) {
    memset(g_page_mapped, 0, (size_t)touched * sizeof(g_page_mapped[0]));
    memset(g_page_uncommitted, 0, (size_t)touched * sizeof(g_page_uncommitted[0]));
    memset(g_page_writable, 0, (size_t)touched * sizeof(g_page_writable[0]));
    __atomic_store_n(&g_max_touched_chunk, 0U, __ATOMIC_RELEASE);
  }
  g_arena_base = 0;
  g_arena_end = 0;
  if (g_meta != NULL) {
    if (reserve_contiguous_arena(g_meta->total_chunks) != 0) { g_meta = NULL; }
  }
}

static void ensure_initialized(void)
{
  if (__atomic_load_n(&g_initialized, __ATOMIC_ACQUIRE)) { return; }
  pthread_mutex_lock(&g_init_lock);
  if (!g_initialized) {
    g_my_pid = (int32_t)getpid();
    init_unmap_locks();
    g_real_mmap = (mmap_fn)dlsym(RTLD_NEXT, "mmap");
    g_real_mmap64 = (mmap_fn)dlsym(RTLD_NEXT, "mmap64");
    g_real_munmap = (munmap_fn)dlsym(RTLD_NEXT, "munmap");
    g_real_mprotect = (mprotect_fn)dlsym(RTLD_NEXT, "mprotect");
    g_real_madvise = (madvise_fn)dlsym(RTLD_NEXT, "madvise");
    g_real_mremap = (mremap_fn)dlsym(RTLD_NEXT, "mremap");
    pthread_atfork(NULL, NULL, on_child_after_fork);

    const char* min_env = getenv("BDRAM_MIN_BYTES");
    if (min_env != NULL && min_env[0] != '\0') {
      unsigned long long mb = strtoull(min_env, NULL, 10);
      if (mb >= BDRAM_PAGE_BYTES) { g_min_intercept_bytes = (size_t)mb; }
    }

    const char* path = getenv("BDRAM_POOL_PATH");
    if (path != NULL && path[0] != '\0') {
      char meta_path[1024];
      int const n = snprintf(meta_path, sizeof(meta_path), "%s.meta", path);
      if (n > 0 && (size_t)n < sizeof(meta_path)) {
        int fd = open(path, O_RDWR | O_CLOEXEC);
        int mfd = open(meta_path, O_RDWR | O_CLOEXEC);
        if (fd >= 0 && mfd >= 0) {
          struct stat st;
          struct stat mst;
          if (fstat(fd, &st) == 0 && fstat(mfd, &mst) == 0 && (size_t)mst.st_size >= sizeof(struct BdramPoolMeta)) {
            void* mraw =
                call_real_mmap(NULL, sizeof(struct BdramPoolMeta), PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0, 0);
            if (mraw != MAP_FAILED) {
              struct BdramPoolMeta* meta = (struct BdramPoolMeta*)mraw;
              if (__atomic_load_n(&meta->magic, __ATOMIC_ACQUIRE) == BDRAM_MAGIC && meta->version == BDRAM_VERSION &&
                  meta->total_chunks > 0 && meta->total_chunks <= BDRAM_MAX_POOL_CHUNKS &&
                  (uint64_t)st.st_size >= (uint64_t)meta->total_chunks * BDRAM_CHUNK_BYTES &&
                  reserve_contiguous_arena(meta->total_chunks) == 0) {
                g_pool_fd = fd;
                g_meta = meta;
                const char* start_env = getenv("BDRAM_START_CHUNK");
                if (start_env != NULL && start_env[0] != '\0') {
                  unsigned long long sc = strtoull(start_env, NULL, 10);
                  if (sc < meta->total_chunks) { g_start_chunk = (uint32_t)sc; }
                }
                close(mfd);
                mfd = -1;
                fd = -1;
              } else {
                call_real_munmap(mraw, sizeof(struct BdramPoolMeta));
              }
            }
          }
        }
        if (fd >= 0) { close(fd); }
        if (mfd >= 0) { close(mfd); }
      }
    }
    __atomic_store_n(&g_initialized, 1, __ATOMIC_RELEASE);
  }
  pthread_mutex_unlock(&g_init_lock);
}

__attribute__((constructor)) static void preload_ctor(void)
{
  g_in_hook = 1;
  ensure_initialized();
  g_in_hook = 0;
}

__attribute__((destructor)) static void preload_dtor(void)
{
  g_in_hook = 1;
  if (g_meta != NULL) {
    meta_lock();
    uint32_t const total = g_meta->total_chunks;
    for (uint32_t c = 0; c < total && c < BDRAM_MAX_POOL_CHUNKS; ++c) {
      if (g_meta->owner_pid[c] == g_my_pid) { g_meta->owner_pid[c] = 0; }
    }
    uint64_t const served = __atomic_load_n(&g_meta->served_calls, __ATOMIC_RELAXED);
    uint64_t const fallback = __atomic_load_n(&g_meta->fallback_calls, __ATOMIC_RELAXED);
    uint64_t const madv = __atomic_load_n(&g_meta->madvise_zeroed_calls, __ATOMIC_RELAXED);
    uint64_t const mrem = __atomic_load_n(&g_meta->mremap_calls, __ATOMIC_RELAXED);
    uint64_t const reaped = __atomic_load_n(&g_meta->reaped_chunks, __ATOMIC_RELAXED);
    uint32_t const pool_chunks = g_meta->total_chunks;
    meta_unlock();

    const char* verb = getenv("BDRAM_VERBOSE");
    if (verb != NULL && verb[0] != '\0' && verb[0] != '0') {
      fprintf(stderr,
              "[bdram] pid=%d served=%llu fallback=%llu madvise_zeroed=%llu mremap=%llu reaped=%llu "
              "start_chunk=%u pool_chunks=%u\n",
              (int)g_my_pid, (unsigned long long)served, (unsigned long long)fallback, (unsigned long long)madv,
              (unsigned long long)mrem, (unsigned long long)reaped, g_start_chunk, pool_chunks);
    }
    /* Keep `[g_arena_base, g_arena_end)` mapped until kernel `exit_group` tears down the address space:
     * LD_PRELOAD destructors run before allocator destructors (e.g. mimalloc `_mi_process_done`) and
     * detached runtime threads (e.g. Tokio workers) may still touch heap pages during process exit. */
    call_real_munmap(g_meta, sizeof(struct BdramPoolMeta));
    g_meta = NULL;
  }
  if (g_pool_fd >= 0) {
    close(g_pool_fd);
    g_pool_fd = -1;
  }
  g_in_hook = 0;
}

static uint32_t find_free_run_locked(uint32_t need, uint32_t align_chunks, int require_clean)
{
  uint32_t const total = g_meta->total_chunks;
  uint32_t run = 0;
  for (uint32_t c = g_start_chunk; c < total; ++c) {
    if (run == 0 && align_chunks > 1U && (c % align_chunks) != 0U) {
      uint32_t const next_aligned = ((c + align_chunks - 1U) / align_chunks) * align_chunks;
      if (next_aligned >= total) { break; }
      c = next_aligned - 1U;
      continue;
    }
    int const is_free = (g_meta->owner_pid[c] == 0) && (!require_clean || g_meta->chunk_dirty[c] == 0);
    if (is_free) {
      if (++run == need) { return c + 1U - need; }
    } else {
      run = 0;
    }
  }
  return total;
}

static void release_chunks_to_pool(const uint32_t* freed, uint32_t count)
{
  if (count == 0 || g_meta == NULL) { return; }
  meta_lock();
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t const c = freed[i];
    if (g_meta->owner_pid[c] == g_my_pid) { g_meta->owner_pid[c] = 0; }
  }
  meta_unlock();
}

/* Clear page bitmaps for `[ov_beg, ov_end)` inside `[g_arena_base, g_arena_end)` and return chunks that hit 0 pages. */
static void clear_arena_pages_and_release(uintptr_t ov_beg, uintptr_t ov_end)
{
  uint32_t const c_first = (uint32_t)((ov_beg - g_arena_base) >> BDRAM_CHUNK_SHIFT);
  uint32_t const c_last = (uint32_t)((ov_end - 1ULL - g_arena_base) >> BDRAM_CHUNK_SHIFT);

  uint32_t freed_stack[256];
  uint32_t* freed = freed_stack;
  uint32_t cap = 256U;
  uint32_t count = 0;

  for (uint32_t c = c_first; c <= c_last; ++c) {
    uintptr_t const c_beg = g_arena_base + (uintptr_t)c * BDRAM_CHUNK_BYTES;
    uintptr_t const c_end = c_beg + BDRAM_CHUNK_BYTES;
    uintptr_t const s_beg = ov_beg > c_beg ? ov_beg : c_beg;
    uintptr_t const s_end = ov_end < c_end ? ov_end : c_end;
    uint32_t p_cur = (uint32_t)((s_beg - c_beg) >> BDRAM_PAGE_SHIFT);
    uint32_t const p_end = (uint32_t)((s_end - c_beg) >> BDRAM_PAGE_SHIFT);

    pthread_mutex_lock(&g_unmap_locks[c & (BDRAM_UNMAP_LOCK_STRIPES - 1U)]);
    uint64_t cleared_any = 0ULL;
    while (p_cur < p_end) {
      uint32_t const w = p_cur >> 6;
      uint32_t const bit_beg = p_cur & 63U;
      uint32_t const rem = p_end - p_cur;
      uint32_t const n_bits = (rem < 64U - bit_beg) ? rem : (64U - bit_beg);
      uint64_t const wmask = make_word_mask(bit_beg, n_bits);
      __atomic_fetch_and(&g_page_uncommitted[c][w], ~wmask, __ATOMIC_RELAXED);
      __atomic_fetch_and(&g_page_writable[c][w], ~wmask, __ATOMIC_RELAXED);
      uint64_t const prev = __atomic_fetch_and(&g_page_mapped[c][w], ~wmask, __ATOMIC_ACQ_REL);
      cleared_any |= (prev & wmask);
      p_cur += n_bits;
    }

    int became_empty = 0;
    if (cleared_any != 0ULL) {
      uint64_t rem_bits = 0ULL;
      for (size_t w = 0; w < BDRAM_BITMAP_WORDS; ++w) {
        rem_bits |= __atomic_load_n(&g_page_mapped[c][w], __ATOMIC_RELAXED);
      }
      became_empty = (rem_bits == 0ULL);
    }
    pthread_mutex_unlock(&g_unmap_locks[c & (BDRAM_UNMAP_LOCK_STRIPES - 1U)]);

    if (became_empty) {
      if (count == cap) {
        size_t const new_bytes = (size_t)cap * 2ULL * sizeof(uint32_t);
        uint32_t* bigger = (uint32_t*)raw_syscall_mmap(
            NULL, round_up_page(new_bytes), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (bigger != MAP_FAILED) {
          memcpy(bigger, freed, (size_t)count * sizeof(uint32_t));
          if (freed != freed_stack) { raw_syscall_munmap(freed, round_up_page((size_t)cap * sizeof(uint32_t))); }
          freed = bigger;
          cap *= 2U;
        }
      }
      if (count < cap) { freed[count++] = c; }
    }
  }

  release_chunks_to_pool(freed, count);
  if (freed != freed_stack) { raw_syscall_munmap(freed, round_up_page((size_t)cap * sizeof(uint32_t))); }
}

static void* alloc_pool_or_os_internal(void* addr, size_t length, int prot, int flags, int fd, off_t offset, int is64)
{
  int const fixed_flag = (flags & (MAP_FIXED | MAP_FIXED_NOREPLACE));
  int const overwrite_fixed = ((flags & MAP_FIXED) != 0 && (flags & MAP_FIXED_NOREPLACE) == 0);

  /* Non-MAP_FIXED `addr` is an advisory hint (e.g., mimalloc _mi_os_get_aligned_hint); serve it from the pool. */
  int const eligible = (g_pool_fd >= 0 && g_meta != NULL && g_arena_base != 0 && fixed_flag == 0 && fd == -1 &&
                        (flags & MAP_ANONYMOUS) != 0 && (flags & MAP_SHARED) == 0 && length >= g_min_intercept_bytes);
  if (!eligible) {
    void* fixed_res = call_real_mmap(addr, length, prot, flags, fd, offset, is64);
    if (overwrite_fixed && fixed_res != MAP_FAILED && g_arena_base != 0 && addr != NULL && length > 0) {
      uintptr_t const u_beg = (uintptr_t)addr & ~(BDRAM_PAGE_BYTES - 1ULL);
      uintptr_t const u_end = round_up_page((uintptr_t)addr + length);
      if (u_end > g_arena_base && u_beg < g_arena_end) {
        uintptr_t const ov_beg = u_beg > g_arena_base ? u_beg : g_arena_base;
        uintptr_t const ov_end = u_end < g_arena_end ? u_end : g_arena_end;
        clear_arena_pages_and_release(ov_beg, ov_end);
      }
    }
    return fixed_res;
  }

  size_t const map_len = round_up_page(length);
  uint64_t const need64 = (map_len + BDRAM_CHUNK_BYTES - 1ULL) / BDRAM_CHUNK_BYTES;
  if (need64 == 0 || need64 > g_meta->total_chunks - g_start_chunk) {
    __atomic_fetch_add(&g_meta->fallback_calls, 1ULL, __ATOMIC_RELAXED);
    return call_real_mmap(addr, length, prot, flags, fd, offset, is64);
  }
  uint32_t const need = (uint32_t)need64;
  uint32_t const align_chunks =
      (map_len >= BDRAM_LARGE_ALIGN_BYTES)
          ? (uint32_t)(BDRAM_LARGE_ALIGN_BYTES / BDRAM_CHUNK_BYTES)
          : ((map_len >= BDRAM_SEGMENT_ALIGN_BYTES || addr != NULL)
                 ? (uint32_t)(BDRAM_SEGMENT_ALIGN_BYTES / BDRAM_CHUNK_BYTES)
                 : 1U);

  meta_lock();
  /* Prefer clean (already-zeroed) runs first so measured passes avoid synchronous single-thread eager_zero. */
  uint32_t found = find_free_run_locked(need, align_chunks, 1);
  if (found == g_meta->total_chunks && align_chunks > 1U) { found = find_free_run_locked(need, 1U, 1); }
  if (found == g_meta->total_chunks) { found = find_free_run_locked(need, align_chunks, 0); }
  if (found == g_meta->total_chunks && align_chunks > 1U) { found = find_free_run_locked(need, 1U, 0); }
  if (found == g_meta->total_chunks && reap_dead_pids_locked() > 0) {
    found = find_free_run_locked(need, align_chunks, 1);
    if (found == g_meta->total_chunks && align_chunks > 1U) { found = find_free_run_locked(need, 1U, 1); }
    if (found == g_meta->total_chunks) { found = find_free_run_locked(need, align_chunks, 0); }
    if (found == g_meta->total_chunks && align_chunks > 1U) { found = find_free_run_locked(need, 1U, 0); }
  }
  if (found == g_meta->total_chunks) {
    __atomic_fetch_add(&g_meta->fallback_calls, 1ULL, __ATOMIC_RELAXED);
    meta_unlock();
    return call_real_mmap(addr, length, prot, flags, fd, offset, is64);
  }

  int any_dirty = 0;
  for (uint32_t c = found; c < found + need; ++c) {
    g_meta->owner_pid[c] = g_my_pid;
    if (g_meta->chunk_dirty[c]) { any_dirty = 1; }
    if ((prot & PROT_WRITE) != 0) { g_meta->chunk_dirty[c] = 1; }
  }
  meta_unlock();

  uintptr_t const target_va = g_arena_base + (uintptr_t)found * BDRAM_CHUNK_BYTES;
  off_t const file_off = (off_t)((uint64_t)found * BDRAM_CHUNK_BYTES);
  int const eager_zero = (prot != PROT_NONE && any_dirty);
  int const map_prot = eager_zero ? (prot | PROT_READ | PROT_WRITE) : prot;

  void* ptr = call_real_mmap((void*)target_va, map_len, map_prot, MAP_SHARED | MAP_FIXED, g_pool_fd, file_off, is64);
  if (ptr == MAP_FAILED) {
    call_real_mmap((void*)target_va, map_len, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0,
                   is64);
    meta_lock();
    for (uint32_t c = found; c < found + need; ++c) { g_meta->owner_pid[c] = 0; }
    meta_unlock();
    __atomic_fetch_add(&g_meta->fallback_calls, 1ULL, __ATOMIC_RELAXED);
    return call_real_mmap(addr, length, prot, flags, fd, offset, is64);
  }

  /* Opt in to 2 MiB PMD mappings (ShmemPmdMapped) when shmem_enabled=advise is active on the host. */
  if (map_len >= BDRAM_CHUNK_BYTES) {
    size_t const huge_len = map_len & ~(BDRAM_CHUNK_BYTES - 1ULL);
    raw_syscall_madvise(ptr, huge_len, MADV_HUGEPAGE);
  }

  if (eager_zero) {
    size_t rem = map_len;
    for (uint32_t i = 0; i < need; ++i) {
      size_t const slice = rem >= BDRAM_CHUNK_BYTES ? (size_t)BDRAM_CHUNK_BYTES : rem;
      if (__atomic_load_n(&g_meta->chunk_dirty[found + i], __ATOMIC_RELAXED)) {
        zero_pages_if_needed((uint8_t*)ptr + (size_t)i * BDRAM_CHUNK_BYTES, slice);
      }
      rem -= slice;
    }
    if (map_prot != prot && call_real_mprotect(ptr, map_len, prot) != 0) {
      call_real_mmap((void*)target_va, map_len, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1,
                     0, is64);
      meta_lock();
      for (uint32_t c = found; c < found + need; ++c) { g_meta->owner_pid[c] = 0; }
      meta_unlock();
      __atomic_fetch_add(&g_meta->fallback_calls, 1ULL, __ATOMIC_RELAXED);
      return call_real_mmap(addr, length, prot, flags, fd, offset, is64);
    }
  }

  /* Publish per-chunk page bitmaps before returning `ptr` to caller (no lock needed: `found..found+need` is ours). */
  size_t rem = map_len;
  for (uint32_t i = 0; i < need; ++i) {
    uint32_t const c = found + i;
    size_t const slice = rem >= BDRAM_CHUNK_BYTES ? (size_t)BDRAM_CHUNK_BYTES : rem;
    uint32_t const pages = (uint32_t)(slice >> BDRAM_PAGE_SHIFT);
    for (uint32_t w = 0; w < BDRAM_BITMAP_WORDS; ++w) {
      uint32_t const w_beg = w * 64U;
      uint64_t const m = (pages <= w_beg) ? 0ULL : make_word_mask(0U, (pages - w_beg >= 64U) ? 64U : (pages - w_beg));
      __atomic_store_n(&g_page_uncommitted[c][w], (prot == PROT_NONE) ? m : 0ULL, __ATOMIC_RELAXED);
      __atomic_store_n(&g_page_writable[c][w], ((prot & PROT_WRITE) != 0) ? m : 0ULL, __ATOMIC_RELAXED);
      __atomic_store_n(&g_page_mapped[c][w], m, __ATOMIC_RELEASE);
    }
    rem -= slice;
  }

  uint32_t cur_max = __atomic_load_n(&g_max_touched_chunk, __ATOMIC_RELAXED);
  while (found + need > cur_max) {
    if (__atomic_compare_exchange_n(&g_max_touched_chunk, &cur_max, found + need, 1, __ATOMIC_RELEASE,
                                    __ATOMIC_RELAXED)) {
      break;
    }
  }

  __atomic_fetch_add(&g_meta->served_calls, 1ULL, __ATOMIC_RELAXED);
  return ptr;
}

static int munmap_internal(void* addr, size_t length)
{
  if (addr == NULL || length == 0) { return call_real_munmap(addr, length); }
  uintptr_t const u_beg = (uintptr_t)addr & ~(BDRAM_PAGE_BYTES - 1ULL);
  uintptr_t const u_end = round_up_page((uintptr_t)addr + length);
  if (g_arena_base == 0 || u_end <= g_arena_base || u_beg >= g_arena_end) {
    return call_real_munmap(addr, length);
  }

  if (u_beg < g_arena_base) {
    if (call_real_munmap((void*)u_beg, g_arena_base - u_beg) != 0) { return -1; }
  }
  if (u_end > g_arena_end) {
    if (call_real_munmap((void*)g_arena_end, u_end - g_arena_end) != 0) { return -1; }
  }

  uintptr_t const ov_beg = u_beg > g_arena_base ? u_beg : g_arena_base;
  uintptr_t const ov_end = u_end < g_arena_end ? u_end : g_arena_end;
  /* Replace pool pages in place with PROT_NONE | MAP_NORESERVE so OS mmap never steals arena virtual addresses. */
  void* res = call_real_mmap((void*)ov_beg, ov_end - ov_beg, PROT_NONE,
                             MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0, 0);
  if (res == MAP_FAILED) { return -1; }

  clear_arena_pages_and_release(ov_beg, ov_end);
  return 0;
}

void* mmap(void* addr, size_t length, int prot, int flags, int fd, off_t offset)
{
  if (g_in_hook) { return raw_syscall_mmap(addr, length, prot, flags, fd, offset); }
  g_in_hook = 1;
  ensure_initialized();
  void* res = alloc_pool_or_os_internal(addr, length, prot, flags, fd, offset, 0);
  g_in_hook = 0;
  return res;
}

void* mmap64(void* addr, size_t length, int prot, int flags, int fd, off64_t offset)
{
  if (g_in_hook) { return raw_syscall_mmap(addr, length, prot, flags, fd, (off_t)offset); }
  g_in_hook = 1;
  ensure_initialized();
  void* res = alloc_pool_or_os_internal(addr, length, prot, flags, fd, (off_t)offset, 1);
  g_in_hook = 0;
  return res;
}

int munmap(void* addr, size_t length)
{
  if (g_in_hook) { return raw_syscall_munmap(addr, length); }
  g_in_hook = 1;
  ensure_initialized();
  int const rc = munmap_internal(addr, length);
  g_in_hook = 0;
  return rc;
}

int mprotect(void* addr, size_t length, int prot)
{
  if (g_in_hook) { return raw_syscall_mprotect(addr, length, prot); }
  g_in_hook = 1;
  ensure_initialized();

  if (g_meta == NULL || g_arena_base == 0 || addr == NULL || length == 0) {
    int const rc = call_real_mprotect(addr, length, prot);
    g_in_hook = 0;
    return rc;
  }

  uintptr_t const u_beg = (uintptr_t)addr & ~(BDRAM_PAGE_BYTES - 1ULL);
  uintptr_t const u_end = round_up_page((uintptr_t)addr + length);
  if (u_end <= g_arena_base || u_beg >= g_arena_end) {
    int const rc = call_real_mprotect(addr, length, prot);
    g_in_hook = 0;
    return rc;
  }

  uintptr_t const ov_beg = u_beg > g_arena_base ? u_beg : g_arena_base;
  uintptr_t const ov_end = u_end < g_arena_end ? u_end : g_arena_end;
  int const writable_req = ((prot & PROT_WRITE) != 0);

  /* O(1) lock-free word walk across `[ov_beg, ov_end)`: zero newly committed PROT_NONE pages on dirty chunks. */
  uintptr_t cur = ov_beg;
  while (cur < ov_end) {
    size_t const gp = (cur - g_arena_base) >> BDRAM_PAGE_SHIFT;
    uint32_t const c = (uint32_t)(gp >> 9U);
    uint32_t const p = (uint32_t)(gp & 511U);
    uint32_t const w = p >> 6U;
    uint32_t const bit_beg = p & 63U;
    size_t const rem_pages = (ov_end - cur) >> BDRAM_PAGE_SHIFT;
    uint32_t const n_bits = (rem_pages < (size_t)(64U - bit_beg)) ? (uint32_t)rem_pages : (64U - bit_beg);
    uint64_t const wmask = make_word_mask(bit_beg, n_bits);

    uint64_t const mapped = __atomic_load_n(&g_page_mapped[c][w], __ATOMIC_ACQUIRE) & wmask;
    if (mapped != 0ULL) {
      int const chunk_was_dirty = __atomic_load_n(&g_meta->chunk_dirty[c], __ATOMIC_ACQUIRE);
      if (writable_req && !chunk_was_dirty) {
        __atomic_store_n(&g_meta->chunk_dirty[c], 1U, __ATOMIC_RELEASE);
      }
      if (prot != PROT_NONE) {
        uint64_t const newly = __atomic_fetch_and(&g_page_uncommitted[c][w], ~mapped, __ATOMIC_ACQ_REL) & mapped;
        if (newly != 0ULL && chunk_was_dirty) {
          uintptr_t const word_base_va = g_arena_base + (((uintptr_t)c << 9U) + ((uintptr_t)w << 6U)) * BDRAM_PAGE_BYTES;
          if (newly == wmask) {
            void* const run_va = (void*)(word_base_va + (uintptr_t)bit_beg * BDRAM_PAGE_BYTES);
            size_t const run_bytes = (size_t)n_bits * BDRAM_PAGE_BYTES;
            call_real_mprotect(run_va, run_bytes, PROT_READ | PROT_WRITE);
            zero_pages_if_needed(run_va, run_bytes);
          } else {
            uint64_t bits = newly;
            while (bits != 0ULL) {
              uint32_t const b = (uint32_t)__builtin_ctzll(bits);
              void* const p_va = (void*)(word_base_va + (uintptr_t)b * BDRAM_PAGE_BYTES);
              call_real_mprotect(p_va, BDRAM_PAGE_BYTES, PROT_READ | PROT_WRITE);
              zero_pages_if_needed(p_va, BDRAM_PAGE_BYTES);
              bits &= (bits - 1ULL);
            }
          }
        }
      }
      if (writable_req) {
        __atomic_fetch_or(&g_page_writable[c][w], mapped, __ATOMIC_RELEASE);
      } else {
        __atomic_fetch_and(&g_page_writable[c][w], ~mapped, __ATOMIC_RELEASE);
      }
    }
    cur += (size_t)n_bits * BDRAM_PAGE_BYTES;
  }

  int const rc = call_real_mprotect(addr, length, prot);
  g_in_hook = 0;
  return rc;
}

int madvise(void* addr, size_t length, int advice)
{
  if (g_in_hook) { return raw_syscall_madvise(addr, length, advice); }
  g_in_hook = 1;
  ensure_initialized();

  if (g_meta != NULL && g_arena_base != 0 && addr != NULL && length > 0 &&
      (advice == MADV_DONTNEED || advice == MADV_FREE)) {
    uintptr_t const req_beg = (uintptr_t)addr & ~(BDRAM_PAGE_BYTES - 1ULL);
    uintptr_t const req_end = round_up_page((uintptr_t)addr + length);
    if (req_end > g_arena_base && req_beg < g_arena_end) {
      if (advice == MADV_FREE) {
        g_in_hook = 0;
        return 0;
      }

      uintptr_t const ov_beg = req_beg > g_arena_base ? req_beg : g_arena_base;
      uintptr_t const ov_end = req_end < g_arena_end ? req_end : g_arena_end;
      uintptr_t cur = ov_beg;
      while (cur < ov_end) {
        size_t const gp = (cur - g_arena_base) >> BDRAM_PAGE_SHIFT;
        uint32_t const c = (uint32_t)(gp >> 9U);
        uint32_t const p = (uint32_t)(gp & 511U);
        uint32_t const w = p >> 6U;
        uint32_t const bit_beg = p & 63U;
        size_t const rem_pages = (ov_end - cur) >> BDRAM_PAGE_SHIFT;
        uint32_t const n_bits = (rem_pages < (size_t)(64U - bit_beg)) ? (uint32_t)rem_pages : (64U - bit_beg);
        uint64_t const wmask = make_word_mask(bit_beg, n_bits);

        uint64_t const mapped = __atomic_load_n(&g_page_mapped[c][w], __ATOMIC_ACQUIRE) & wmask;
        uint64_t const uncomm = __atomic_load_n(&g_page_uncommitted[c][w], __ATOMIC_ACQUIRE) & wmask;
        uint64_t const active = mapped & ~uncomm;
        if (active != 0ULL) {
          uint64_t const wr = __atomic_load_n(&g_page_writable[c][w], __ATOMIC_ACQUIRE) & active;
          if (active == wmask && wr == wmask) {
            zero_pages_if_needed((void*)cur, (size_t)n_bits * BDRAM_PAGE_BYTES);
          } else {
            uintptr_t const word_base_va =
                g_arena_base + (((uintptr_t)c << 9U) + ((uintptr_t)w << 6U)) * BDRAM_PAGE_BYTES;
            uint64_t bits = active;
            while (bits != 0ULL) {
              uint32_t const b = (uint32_t)__builtin_ctzll(bits);
              void* const p_va = (void*)(word_base_va + (uintptr_t)b * BDRAM_PAGE_BYTES);
              if ((wr & (1ULL << b)) != 0ULL) {
                zero_pages_if_needed(p_va, BDRAM_PAGE_BYTES);
              } else if (page_has_nonzero(p_va)) {
                call_real_mprotect(p_va, BDRAM_PAGE_BYTES, PROT_READ | PROT_WRITE);
                memset(p_va, 0, BDRAM_PAGE_BYTES);
                call_real_mprotect(p_va, BDRAM_PAGE_BYTES, PROT_READ);
              }
              bits &= (bits - 1ULL);
            }
          }
        }
        cur += (size_t)n_bits * BDRAM_PAGE_BYTES;
      }
      __atomic_fetch_add(&g_meta->madvise_zeroed_calls, 1ULL, __ATOMIC_RELAXED);
      g_in_hook = 0;
      return 0;
    }
  }

  int const rc = g_real_madvise ? g_real_madvise(addr, length, advice) : raw_syscall_madvise(addr, length, advice);
  g_in_hook = 0;
  return rc;
}

void* mremap(void* old_address, size_t old_size, size_t new_size, int flags, ...)
{
  void* new_address = NULL;
  if ((flags & MREMAP_FIXED) != 0) {
    va_list ap;
    va_start(ap, flags);
    new_address = va_arg(ap, void*);
    va_end(ap);
  }
  if (g_in_hook) {
    return (void*)linux_raw_syscall6(SYS_mremap, (long)old_address, (long)old_size, (long)new_size, flags,
                                     (long)new_address, 0);
  }
  g_in_hook = 1;
  ensure_initialized();

  uintptr_t const req_beg = (uintptr_t)old_address & ~(BDRAM_PAGE_BYTES - 1ULL);
  uintptr_t const req_end = round_up_page((uintptr_t)old_address + old_size);
  int const in_pool = (g_meta != NULL && g_arena_base != 0 && old_address != NULL && old_size > 0 &&
                       req_end > g_arena_base && req_beg < g_arena_end);
  if (in_pool) { __atomic_fetch_add(&g_meta->mremap_calls, 1ULL, __ATOMIC_RELAXED); }

  if (!in_pool) {
    void* res = NULL;
    if (g_real_mremap != NULL) {
      res = (flags & MREMAP_FIXED) ? g_real_mremap(old_address, old_size, new_size, flags, new_address)
                                   : g_real_mremap(old_address, old_size, new_size, flags);
    } else {
      res = (void*)linux_raw_syscall6(SYS_mremap, (long)old_address, (long)old_size, (long)new_size, flags,
                                      (long)new_address, 0);
    }
    g_in_hook = 0;
    return res;
  }

  /* Pool-backed mremap: shrink by unmapping tail; grow via allocate + copy + unmap so adjacent chunks are untouched. */
  size_t const old_aligned = round_up_page(old_size);
  size_t const new_aligned = round_up_page(new_size);
  if (new_aligned <= old_aligned) {
    if (new_aligned < old_aligned) {
      munmap_internal((uint8_t*)old_address + new_aligned, old_aligned - new_aligned);
    }
    g_in_hook = 0;
    return old_address;
  }

  if ((flags & MREMAP_MAYMOVE) == 0 || (flags & MREMAP_FIXED) != 0) {
    errno = ENOMEM;
    g_in_hook = 0;
    return MAP_FAILED;
  }

  void* np = alloc_pool_or_os_internal(NULL, new_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0, 0);
  if (np == MAP_FAILED) {
    g_in_hook = 0;
    return MAP_FAILED;
  }
  memcpy(np, old_address, old_size);
  munmap_internal(old_address, old_size);
  g_in_hook = 0;
  return np;
}

/* Intercept `syscall(SYS_mmap / munmap / mprotect / madvise / mremap, ...)` used by runtimes such as PyArrow's
 * bundled mimalloc v2.1+ (`unix_mmap_prim` invokes `syscall@GLIBC_2.2.5` instead of `mmap()`). */
long syscall(long number, ...)
{
  va_list ap;
  va_start(ap, number);
  long const a1 = va_arg(ap, long);
  long const a2 = va_arg(ap, long);
  long const a3 = va_arg(ap, long);
  long const a4 = va_arg(ap, long);
  long const a5 = va_arg(ap, long);
  long const a6 = va_arg(ap, long);
  va_end(ap);

  if (g_in_hook) { return linux_raw_syscall6(number, a1, a2, a3, a4, a5, a6); }
  switch (number) {
    case SYS_mmap:
      return (long)mmap((void*)a1, (size_t)a2, (int)a3, (int)a4, (int)a5, (off_t)a6);
    case SYS_munmap:
      return (long)munmap((void*)a1, (size_t)a2);
    case SYS_mprotect:
      return (long)mprotect((void*)a1, (size_t)a2, (int)a3);
    case SYS_madvise:
      return (long)madvise((void*)a1, (size_t)a2, (int)a3);
    case SYS_mremap:
      return (long)mremap((void*)a1, (size_t)a2, (size_t)a3, (int)a4, (void*)a5);
    default:
      return linux_raw_syscall6(number, a1, a2, a3, a4, a5, a6);
  }
}
