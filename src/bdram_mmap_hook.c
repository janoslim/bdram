/* Production-grade LD_PRELOAD OS-page allocator backend for balanced_dram_bw_mmap_hook (`bdram`).
 *
 * Purpose:
 *   Intercepts anonymous mmap/mmap64 requests >= BDRAM_MIN_BYTES (default 2 MiB) and serves them
 *   from a pre-striped multi-tier /dev/shm pool built by `bdram up` (highest-channel-width tier
 *   first, cascading cleanly down lower-width tiers and finally to normal OS mmap on exhaustion).
 *
 * Guarantees for real analytical and HPC runtimes (DuckDB jemalloc, Velox glibc, DataFusion mimalloc):
 *   1. Bandwidth-priority tier allocation: scans from lowest chunk index (Tier 1 -> Tier 2 -> ...
 *      -> OS fallback) and immediately reuses Tier 1 once earlier mappings are unmapped.
 *   2. Allocator-friendly virtual alignment: returns 64 MiB-aligned pointers for >= 32 MiB or hinted
 *      segment requests (satisfying glibc 64 MiB heaps, mimalloc 32 MiB segments, and jemalloc 4 MiB
 *      extents on the first call, including non-MAP_FIXED alignment hints) and 2 MiB otherwise.
 *   3. Lazy PROT_NONE reservation & mprotect commit zero-fill: PROT_NONE arena reservations avoid
 *      eager multi-GiB memset/page-fault storms; individual pages are zeroed on demand when committed
 *      via mprotect(), and already-zero pages skip redundant DRAM writes during madvise(MADV_DONTNEED).
 *   4. Race-free 4 KiB page bitmap tracking: holds a writer-preferring rwlock across kernel munmap
 *      and MAP_FIXED overwrites so concurrent threads never alias a reused VA to a live pool chunk,
 *      while accurately tracking head trims, tail trims, and middle-hole unmaps.
 *   5. Starvation-free multi-threaded madvise(MADV_DONTNEED): PTHREAD_RWLOCK_PREFER_WRITER_NONRECURSIVE_NP
 *      plus dense owned-chunk indexing lets 64 threads run madvise in parallel without starving mmap/munmap.
 *   6. mremap interception: growing or shrinking pool mappings never extends into adjacent
 *      MAP_SHARED pool chunks owned by other allocations.
 *   7. Cross-process safety & crash recovery: PTHREAD_MUTEX_ROBUST + per-chunk owner_pid in
 *      `<pool>.meta`, pthread_atfork child reset, automatic exit cleanup, and dead-PID reaping.
 *
 * Environment variables:
 *   BDRAM_POOL_PATH   Path to pool file created by `bdram up` (expects `<path>.meta` alongside).
 *   BDRAM_MIN_BYTES   Minimum anonymous mmap size to intercept (default: 2097152 = 2 MiB).
 *   BDRAM_START_CHUNK Optional starting chunk index (default: 0; useful for testing lower tiers).
 *   BDRAM_VERBOSE     If set (non-empty), prints per-process summary counters to stderr on exit.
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

#define BDRAM_PAGE_BYTES 4096ULL
#define BDRAM_PAGES_PER_CHUNK (BDRAM_CHUNK_BYTES / BDRAM_PAGE_BYTES) /* 512 pages = 8 uint64_t words */
#define BDRAM_BITMAP_WORDS (BDRAM_PAGES_PER_CHUNK / 64ULL)
#define BDRAM_DEFAULT_MIN_BYTES (2ULL * 1024ULL * 1024ULL)
#define BDRAM_SEGMENT_ALIGN_TRIGGER (32ULL * 1024ULL * 1024ULL) /* mimalloc MI_SEGMENT_ALIGN = 32 MiB */
#define BDRAM_LARGE_ALIGN_BYTES (64ULL * 1024ULL * 1024ULL)     /* satisfies 64 MiB glibc & 32 MiB mimalloc */

#ifndef MADV_FREE
#define MADV_FREE 8
#endif
#ifndef MAP_FIXED_NOREPLACE
#define MAP_FIXED_NOREPLACE 0x100000
#endif

typedef void* (*mmap_fn)(void*, size_t, int, int, int, off_t);
typedef int (*munmap_fn)(void*, size_t);
typedef int (*mprotect_fn)(void*, size_t, int);
typedef int (*madvise_fn)(void*, size_t, int);
typedef void* (*mremap_fn)(void*, size_t, size_t, int, ...);

struct BdramVaRange {
  uintptr_t beg;
  uintptr_t end;
  int writable;
};

static pthread_mutex_t g_init_lock = PTHREAD_MUTEX_INITIALIZER;
static mmap_fn g_real_mmap = NULL;
static mmap_fn g_real_mmap64 = NULL;
static munmap_fn g_real_munmap = NULL;
static mprotect_fn g_real_mprotect = NULL;
static madvise_fn g_real_madvise = NULL;
static mremap_fn g_real_mremap = NULL;

static int g_initialized = 0;
static int g_pool_fd = -1;
static struct BdramPoolMeta* g_meta = NULL;
static uint32_t g_start_chunk = 0;
static size_t g_min_intercept_bytes = BDRAM_DEFAULT_MIN_BYTES;
static int32_t g_my_pid = 0;

/* Process-local page-exact state for chunks owned by g_my_pid.
 * Lock ordering rule: never hold g_local_lock and meta_lock() simultaneously. */
static pthread_rwlock_t g_local_lock;
static uintptr_t g_local_va_base[BDRAM_MAX_POOL_CHUNKS];
static uint64_t g_local_mapped[BDRAM_MAX_POOL_CHUNKS][BDRAM_BITMAP_WORDS];
static uint64_t g_local_uncommitted[BDRAM_MAX_POOL_CHUNKS][BDRAM_BITMAP_WORDS];
static uint64_t g_local_writable[BDRAM_MAX_POOL_CHUNKS][BDRAM_BITMAP_WORDS];
static uint32_t g_owned_chunks[BDRAM_MAX_POOL_CHUNKS];
static uint32_t g_owned_idx_plus1[BDRAM_MAX_POOL_CHUNKS];
static uint32_t g_owned_len = 0;
static uintptr_t g_local_min_va = UINTPTR_MAX;
static uintptr_t g_local_max_va = 0;
static __thread int g_in_hook = 0;

static size_t round_up_page(size_t n) { return (n + BDRAM_PAGE_BYTES - 1ULL) & ~(BDRAM_PAGE_BYTES - 1ULL); }

static void* raw_syscall_mmap(void* addr, size_t length, int prot, int flags, int fd, off_t offset)
{
  return (void*)syscall(SYS_mmap, addr, length, prot, flags, fd, offset);
}

static int raw_syscall_munmap(void* addr, size_t length) { return (int)syscall(SYS_munmap, addr, length); }

static int raw_syscall_mprotect(void* addr, size_t length, int prot)
{
  return (int)syscall(SYS_mprotect, addr, length, prot);
}

static int raw_syscall_madvise(void* addr, size_t length, int advice)
{
  return (int)syscall(SYS_madvise, addr, length, advice);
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

static void init_writer_preferred_rwlock(pthread_rwlock_t* rwlock)
{
  /* Writer preference prevents 64-thread madvise(rdlock) bursts from starving mmap/munmap(wrlock). */
  pthread_rwlockattr_t attr;
  pthread_rwlockattr_init(&attr);
  pthread_rwlockattr_setkind_np(&attr, PTHREAD_RWLOCK_PREFER_WRITER_NONRECURSIVE_NP);
  pthread_rwlock_init(rwlock, &attr);
  pthread_rwlockattr_destroy(&attr);
}

/* Scan 8-byte words first so already-zero pages incur zero dirty cache-line writebacks or page faults. */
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

static void bitmap_set_range(uint64_t words[BDRAM_BITMAP_WORDS], uint32_t p_beg, uint32_t p_end)
{
  for (uint32_t p = p_beg; p < p_end; ++p) {
    words[p >> 6] |= (1ULL << (p & 63U));
  }
}

static void bitmap_clear_range(uint64_t words[BDRAM_BITMAP_WORDS], uint32_t p_beg, uint32_t p_end)
{
  for (uint32_t p = p_beg; p < p_end; ++p) {
    words[p >> 6] &= ~(1ULL << (p & 63U));
  }
}

static int bitmap_is_empty(const uint64_t words[BDRAM_BITMAP_WORDS])
{
  uint64_t acc = 0;
  for (size_t w = 0; w < BDRAM_BITMAP_WORDS; ++w) { acc |= words[w]; }
  return acc == 0ULL;
}

static void owned_add_locked(uint32_t c)
{
  if (g_owned_idx_plus1[c] != 0) { return; }
  uint32_t const idx = __atomic_load_n(&g_owned_len, __ATOMIC_RELAXED);
  g_owned_chunks[idx] = c;
  g_owned_idx_plus1[c] = idx + 1U;
  __atomic_store_n(&g_owned_len, idx + 1U, __ATOMIC_RELEASE);
}

static void owned_remove_locked(uint32_t c)
{
  uint32_t const plus1 = g_owned_idx_plus1[c];
  if (plus1 == 0) { return; }
  uint32_t const idx = plus1 - 1U;
  uint32_t const new_len = __atomic_load_n(&g_owned_len, __ATOMIC_RELAXED) - 1U;
  if (idx != new_len) {
    uint32_t const last_chunk = g_owned_chunks[new_len];
    g_owned_chunks[idx] = last_chunk;
    g_owned_idx_plus1[last_chunk] = idx + 1U;
  }
  g_owned_idx_plus1[c] = 0;
  __atomic_store_n(&g_owned_len, new_len, __ATOMIC_RELEASE);
  if (new_len == 0) {
    __atomic_store_n(&g_local_min_va, UINTPTR_MAX, __ATOMIC_RELEASE);
    __atomic_store_n(&g_local_max_va, 0ULL, __ATOMIC_RELEASE);
  }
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
  /* A forked child inherits shared mappings from its parent and must not release parent's owner_pid entries. */
  g_my_pid = (int32_t)getpid();
  init_writer_preferred_rwlock(&g_local_lock);
  uint32_t const old_len = __atomic_load_n(&g_owned_len, __ATOMIC_RELAXED);
  for (uint32_t i = 0; i < old_len; ++i) {
    uint32_t const c = g_owned_chunks[i];
    g_local_va_base[c] = 0;
    memset(g_local_mapped[c], 0, sizeof(g_local_mapped[c]));
    memset(g_local_uncommitted[c], 0, sizeof(g_local_uncommitted[c]));
    memset(g_local_writable[c], 0, sizeof(g_local_writable[c]));
    g_owned_idx_plus1[c] = 0;
  }
  __atomic_store_n(&g_owned_len, 0U, __ATOMIC_RELEASE);
  __atomic_store_n(&g_local_min_va, UINTPTR_MAX, __ATOMIC_RELEASE);
  __atomic_store_n(&g_local_max_va, 0ULL, __ATOMIC_RELEASE);
}

static void ensure_initialized(void)
{
  if (__atomic_load_n(&g_initialized, __ATOMIC_ACQUIRE)) { return; }
  pthread_mutex_lock(&g_init_lock);
  if (!g_initialized) {
    g_my_pid = (int32_t)getpid();
    init_writer_preferred_rwlock(&g_local_lock);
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
                  (uint64_t)st.st_size >= (uint64_t)meta->total_chunks * BDRAM_CHUNK_BYTES) {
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
    call_real_munmap(g_meta, sizeof(struct BdramPoolMeta));
    g_meta = NULL;
  }
  if (g_pool_fd >= 0) {
    close(g_pool_fd);
    g_pool_fd = -1;
  }
  g_in_hook = 0;
}

static uint32_t find_free_run_locked(uint32_t need)
{
  uint32_t const total = g_meta->total_chunks;
  uint32_t run = 0;
  for (uint32_t c = g_start_chunk; c < total; ++c) {
    if (g_meta->owner_pid[c] == 0) {
      if (++run == need) { return c + 1U - need; }
    } else {
      run = 0;
    }
  }
  return total;
}

/* Remove [u_beg, u_end) from g_local_mapped while holding g_local_lock wrlock; append fully unmapped chunks to freed.
 * Caller must release owner_pid[] under meta_lock() AFTER releasing g_local_lock. */
static uint32_t unmap_local_range_locked(uintptr_t u_beg, uintptr_t u_end, uint32_t** freed_out, uint32_t* cap_io)
{
  uint32_t* freed = *freed_out;
  uint32_t cap = *cap_io;
  uint32_t count = 0;

  uint32_t i = 0;
  while (i < g_owned_len) {
    uint32_t const c = g_owned_chunks[i];
    uintptr_t const c_beg = g_local_va_base[c];
    uintptr_t const c_end = c_beg + BDRAM_CHUNK_BYTES;
    if (u_end <= c_beg || u_beg >= c_end) {
      ++i;
      continue;
    }

    uintptr_t const ov_beg = u_beg > c_beg ? u_beg : c_beg;
    uintptr_t const ov_end = u_end < c_end ? u_end : c_end;
    uint32_t const p_beg = (uint32_t)((ov_beg - c_beg) / BDRAM_PAGE_BYTES);
    uint32_t const p_end = (uint32_t)((ov_end - c_beg) / BDRAM_PAGE_BYTES);
    bitmap_clear_range(g_local_mapped[c], p_beg, p_end);
    bitmap_clear_range(g_local_uncommitted[c], p_beg, p_end);
    bitmap_clear_range(g_local_writable[c], p_beg, p_end);

    if (bitmap_is_empty(g_local_mapped[c])) {
      g_local_va_base[c] = 0;
      owned_remove_locked(c);
      if (count == cap) {
        size_t const new_bytes = (size_t)cap * 2ULL * sizeof(uint32_t);
        uint32_t* bigger = (uint32_t*)raw_syscall_mmap(
            NULL, round_up_page(new_bytes), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (bigger != MAP_FAILED) {
          memcpy(bigger, freed, (size_t)count * sizeof(uint32_t));
          if (cap > 256U) { raw_syscall_munmap(freed, round_up_page((size_t)cap * sizeof(uint32_t))); }
          freed = bigger;
          cap *= 2U;
        }
      }
      if (count < cap) { freed[count++] = c; }
    } else {
      ++i;
    }
  }

  *freed_out = freed;
  *cap_io = cap;
  return count;
}

static void release_chunks_to_pool(const uint32_t* freed, uint32_t count)
{
  if (count == 0) { return; }
  meta_lock();
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t const c = freed[i];
    if (g_meta->owner_pid[c] == g_my_pid) { g_meta->owner_pid[c] = 0; }
  }
  meta_unlock();
}

/* Allocate an aligned slice from the tiered pool, or fall back transparently to OS mmap. Caller sets g_in_hook=1. */
static void* alloc_pool_or_os_internal(void* addr, size_t length, int prot, int flags, int fd, off_t offset, int is64)
{
  int const fixed_flag = (flags & (MAP_FIXED | MAP_FIXED_NOREPLACE));
  int const overwrite_fixed = ((flags & MAP_FIXED) != 0 && (flags & MAP_FIXED_NOREPLACE) == 0);

  /* Non-MAP_FIXED `addr` is an advisory hint (e.g., mimalloc _mi_os_get_aligned_hint); serve it from the pool. */
  int const eligible = (g_pool_fd >= 0 && g_meta != NULL && fixed_flag == 0 && fd == -1 &&
                        (flags & MAP_ANONYMOUS) != 0 && (flags & MAP_SHARED) == 0 && length >= g_min_intercept_bytes);
  if (!eligible) {
    if (overwrite_fixed && addr != NULL && length > 0 && __atomic_load_n(&g_owned_len, __ATOMIC_ACQUIRE) > 0) {
      uintptr_t const u_beg = (uintptr_t)addr & ~(BDRAM_PAGE_BYTES - 1ULL);
      uintptr_t const u_end = round_up_page((uintptr_t)addr + length);
      uint32_t freed_stack[256];
      uint32_t* freed = freed_stack;
      uint32_t cap = 256U;
      pthread_rwlock_wrlock(&g_local_lock);
      void* fixed_res = call_real_mmap(addr, length, prot, flags, fd, offset, is64);
      uint32_t const freed_count =
          (fixed_res != MAP_FAILED) ? unmap_local_range_locked(u_beg, u_end, &freed, &cap) : 0U;
      pthread_rwlock_unlock(&g_local_lock);
      release_chunks_to_pool(freed, freed_count);
      if (freed != freed_stack) { raw_syscall_munmap(freed, round_up_page((size_t)cap * sizeof(uint32_t))); }
      return fixed_res;
    }
    return call_real_mmap(addr, length, prot, flags, fd, offset, is64);
  }

  uint64_t const need64 = (length + BDRAM_CHUNK_BYTES - 1ULL) / BDRAM_CHUNK_BYTES;
  if (need64 == 0 || need64 > g_meta->total_chunks - g_start_chunk) {
    __atomic_fetch_add(&g_meta->fallback_calls, 1ULL, __ATOMIC_RELAXED);
    return call_real_mmap(addr, length, prot, flags, fd, offset, is64);
  }
  uint32_t const need = (uint32_t)need64;

  meta_lock();
  uint32_t found = find_free_run_locked(need);
  if (found == g_meta->total_chunks && reap_dead_pids_locked() > 0) { found = find_free_run_locked(need); }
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

  /* Use 64 MiB alignment when length >= 32 MiB or caller supplied an aligned hint (mimalloc 32 MiB / glibc 64 MiB). */
  size_t const map_len = round_up_page(length);
  size_t const align_bytes =
      (map_len >= BDRAM_SEGMENT_ALIGN_TRIGGER || addr != NULL) ? BDRAM_LARGE_ALIGN_BYTES : BDRAM_CHUNK_BYTES;
  size_t const reserve_len = map_len + align_bytes;
  void* raw_res = call_real_mmap(NULL, reserve_len, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0, is64);
  if (raw_res == MAP_FAILED) {
    release_chunks_to_pool(NULL, 0);
    meta_lock();
    for (uint32_t c = found; c < found + need; ++c) { g_meta->owner_pid[c] = 0; }
    meta_unlock();
    __atomic_fetch_add(&g_meta->fallback_calls, 1ULL, __ATOMIC_RELAXED);
    return call_real_mmap(addr, length, prot, flags, fd, offset, is64);
  }

  uintptr_t const res_beg = (uintptr_t)raw_res;
  uintptr_t const res_end = res_beg + reserve_len;
  uintptr_t const aligned = (res_beg + align_bytes - 1ULL) & ~(align_bytes - 1ULL);
  if (aligned > res_beg) { call_real_munmap((void*)res_beg, aligned - res_beg); }
  if (aligned + map_len < res_end) { call_real_munmap((void*)(aligned + map_len), res_end - (aligned + map_len)); }

  /* Lazy PROT_NONE reservation: never fault/zero multi-GiB PROT_NONE arenas up front; zero on mprotect() commit. */
  int const eager_zero = (prot != PROT_NONE && any_dirty);
  int const map_prot = eager_zero ? (prot | PROT_READ | PROT_WRITE) : prot;
  off_t const file_off = (off_t)((uint64_t)found * BDRAM_CHUNK_BYTES);
  void* ptr = call_real_mmap((void*)aligned, map_len, map_prot, MAP_SHARED | MAP_FIXED, g_pool_fd, file_off, is64);
  if (ptr == MAP_FAILED) {
    call_real_munmap((void*)aligned, map_len);
    meta_lock();
    for (uint32_t c = found; c < found + need; ++c) { g_meta->owner_pid[c] = 0; }
    meta_unlock();
    __atomic_fetch_add(&g_meta->fallback_calls, 1ULL, __ATOMIC_RELAXED);
    return call_real_mmap(addr, length, prot, flags, fd, offset, is64);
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
      call_real_munmap(ptr, map_len);
      meta_lock();
      for (uint32_t c = found; c < found + need; ++c) { g_meta->owner_pid[c] = 0; }
      meta_unlock();
      __atomic_fetch_add(&g_meta->fallback_calls, 1ULL, __ATOMIC_RELAXED);
      return call_real_mmap(addr, length, prot, flags, fd, offset, is64);
    }
  }

  pthread_rwlock_wrlock(&g_local_lock);
  size_t rem = map_len;
  for (uint32_t i = 0; i < need; ++i) {
    uint32_t const c = found + i;
    size_t const slice = rem >= BDRAM_CHUNK_BYTES ? (size_t)BDRAM_CHUNK_BYTES : rem;
    uint32_t const pages = (uint32_t)(slice / BDRAM_PAGE_BYTES);
    g_local_va_base[c] = aligned + (uintptr_t)i * BDRAM_CHUNK_BYTES;
    memset(g_local_mapped[c], 0, sizeof(g_local_mapped[c]));
    memset(g_local_uncommitted[c], 0, sizeof(g_local_uncommitted[c]));
    memset(g_local_writable[c], 0, sizeof(g_local_writable[c]));
    bitmap_set_range(g_local_mapped[c], 0U, pages);
    if (prot == PROT_NONE) { bitmap_set_range(g_local_uncommitted[c], 0U, pages); }
    if ((prot & PROT_WRITE) != 0) { bitmap_set_range(g_local_writable[c], 0U, pages); }
    owned_add_locked(c);
    rem -= slice;
  }
  uintptr_t const cur_min = __atomic_load_n(&g_local_min_va, __ATOMIC_RELAXED);
  uintptr_t const cur_max = __atomic_load_n(&g_local_max_va, __ATOMIC_RELAXED);
  if (aligned < cur_min) { __atomic_store_n(&g_local_min_va, aligned, __ATOMIC_RELEASE); }
  if (aligned + map_len > cur_max) { __atomic_store_n(&g_local_max_va, aligned + map_len, __ATOMIC_RELEASE); }
  pthread_rwlock_unlock(&g_local_lock);

  __atomic_fetch_add(&g_meta->served_calls, 1ULL, __ATOMIC_RELAXED);
  return ptr;
}

static int munmap_internal(void* addr, size_t length)
{
  if (g_meta == NULL || addr == NULL || length == 0 || __atomic_load_n(&g_owned_len, __ATOMIC_ACQUIRE) == 0) {
    return call_real_munmap(addr, length);
  }

  uintptr_t const u_beg = (uintptr_t)addr & ~(BDRAM_PAGE_BYTES - 1ULL);
  uintptr_t const u_end = round_up_page((uintptr_t)addr + length);
  uintptr_t const min_va = __atomic_load_n(&g_local_min_va, __ATOMIC_ACQUIRE);
  uintptr_t const max_va = __atomic_load_n(&g_local_max_va, __ATOMIC_ACQUIRE);
  if (u_end <= min_va || u_beg >= max_va) { return call_real_munmap(addr, length); }

  uint32_t freed_stack[256];
  uint32_t* freed = freed_stack;
  uint32_t cap = 256U;

  /* Hold wrlock across kernel munmap so no concurrent mmap can register the reused VA before bitmap cleanup. */
  pthread_rwlock_wrlock(&g_local_lock);
  int const rc = call_real_munmap(addr, length);
  uint32_t const freed_count = (rc == 0) ? unmap_local_range_locked(u_beg, u_end, &freed, &cap) : 0U;
  pthread_rwlock_unlock(&g_local_lock);

  release_chunks_to_pool(freed, freed_count);
  if (freed != freed_stack) { raw_syscall_munmap(freed, round_up_page((size_t)cap * sizeof(uint32_t))); }
  return rc;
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

  if (g_meta == NULL || addr == NULL || length == 0 || __atomic_load_n(&g_owned_len, __ATOMIC_ACQUIRE) == 0) {
    int const rc = call_real_mprotect(addr, length, prot);
    g_in_hook = 0;
    return rc;
  }

  uintptr_t const u_beg = (uintptr_t)addr & ~(BDRAM_PAGE_BYTES - 1ULL);
  uintptr_t const u_end = round_up_page((uintptr_t)addr + length);
  uintptr_t const min_va = __atomic_load_n(&g_local_min_va, __ATOMIC_ACQUIRE);
  uintptr_t const max_va = __atomic_load_n(&g_local_max_va, __ATOMIC_ACQUIRE);
  if (u_end <= min_va || u_beg >= max_va) {
    int const rc = call_real_mprotect(addr, length, prot);
    g_in_hook = 0;
    return rc;
  }

  /* Collect newly committed PROT_NONE pages on dirty chunks, mark writable chunks dirty, and apply mprotect. */
  struct BdramVaRange to_zero[64];
  size_t zero_count = 0;
  uint32_t newly_dirty_chunks[64];
  size_t dirty_chunk_count = 0;

  pthread_rwlock_wrlock(&g_local_lock);
  int const writable_req = ((prot & PROT_WRITE) != 0);
  for (uint32_t i = 0; i < g_owned_len; ++i) {
    uint32_t const c = g_owned_chunks[i];
    uintptr_t const c_beg = g_local_va_base[c];
    uintptr_t const c_end = c_beg + BDRAM_CHUNK_BYTES;
    if (u_end <= c_beg || u_beg >= c_end) { continue; }

    uintptr_t const ov_beg = u_beg > c_beg ? u_beg : c_beg;
    uintptr_t const ov_end = u_end < c_end ? u_end : c_end;
    uint32_t const p_beg = (uint32_t)((ov_beg - c_beg) / BDRAM_PAGE_BYTES);
    uint32_t const p_end = (uint32_t)((ov_end - c_beg) / BDRAM_PAGE_BYTES);
    int const chunk_was_dirty = __atomic_load_n(&g_meta->chunk_dirty[c], __ATOMIC_RELAXED);

    if (writable_req && !chunk_was_dirty) {
      if (dirty_chunk_count < 64U) {
        newly_dirty_chunks[dirty_chunk_count++] = c;
      } else {
        __atomic_store_n(&g_meta->chunk_dirty[c], 1U, __ATOMIC_RELEASE);
      }
    }

    for (uint32_t p = p_beg; p < p_end; ++p) {
      uint64_t const mask = 1ULL << (p & 63U);
      if ((g_local_mapped[c][p >> 6] & mask) == 0) { continue; }
      if (prot != PROT_NONE && (g_local_uncommitted[c][p >> 6] & mask) != 0) {
        g_local_uncommitted[c][p >> 6] &= ~mask;
        if (chunk_was_dirty) {
          uintptr_t const p_va = c_beg + (uintptr_t)p * BDRAM_PAGE_BYTES;
          if (zero_count > 0 && to_zero[zero_count - 1].end == p_va) {
            to_zero[zero_count - 1].end += BDRAM_PAGE_BYTES;
          } else if (zero_count < 64U) {
            to_zero[zero_count].beg = p_va;
            to_zero[zero_count].end = p_va + BDRAM_PAGE_BYTES;
            to_zero[zero_count].writable = writable_req;
            ++zero_count;
          } else {
            call_real_mprotect((void*)p_va, BDRAM_PAGE_BYTES, PROT_READ | PROT_WRITE);
            zero_pages_if_needed((void*)p_va, BDRAM_PAGE_BYTES);
          }
        }
      }
      if (writable_req) {
        g_local_writable[c][p >> 6] |= mask;
      } else {
        g_local_writable[c][p >> 6] &= ~mask;
      }
    }
  }

  for (size_t z = 0; z < zero_count; ++z) {
    size_t const len = to_zero[z].end - to_zero[z].beg;
    call_real_mprotect((void*)to_zero[z].beg, len, PROT_READ | PROT_WRITE);
    zero_pages_if_needed((void*)to_zero[z].beg, len);
  }
  int const rc = call_real_mprotect(addr, length, prot);
  pthread_rwlock_unlock(&g_local_lock);

  for (size_t d = 0; d < dirty_chunk_count; ++d) {
    __atomic_store_n(&g_meta->chunk_dirty[newly_dirty_chunks[d]], 1U, __ATOMIC_RELEASE);
  }
  g_in_hook = 0;
  return rc;
}

int madvise(void* addr, size_t length, int advice)
{
  if (g_in_hook) { return raw_syscall_madvise(addr, length, advice); }
  g_in_hook = 1;
  ensure_initialized();

  if (g_meta != NULL && addr != NULL && length > 0 && (advice == MADV_DONTNEED || advice == MADV_FREE) &&
      __atomic_load_n(&g_owned_len, __ATOMIC_ACQUIRE) > 0) {
    uintptr_t const req_beg = (uintptr_t)addr & ~(BDRAM_PAGE_BYTES - 1ULL);
    uintptr_t const req_end = round_up_page((uintptr_t)addr + length);
    uintptr_t const min_va = __atomic_load_n(&g_local_min_va, __ATOMIC_ACQUIRE);
    uintptr_t const max_va = __atomic_load_n(&g_local_max_va, __ATOMIC_ACQUIRE);
    if (req_end > min_va && req_beg < max_va) {
      int in_pool = 0;
      struct BdramVaRange ranges[64];
      size_t range_count = 0;
      int overflow = 0;

      pthread_rwlock_rdlock(&g_local_lock);
      for (uint32_t i = 0; i < g_owned_len; ++i) {
        uint32_t const c = g_owned_chunks[i];
        uintptr_t const c_beg = g_local_va_base[c];
        uintptr_t const c_end = c_beg + BDRAM_CHUNK_BYTES;
        if (req_end <= c_beg || req_beg >= c_end) { continue; }

        uintptr_t const ov_beg = req_beg > c_beg ? req_beg : c_beg;
        uintptr_t const ov_end = req_end < c_end ? req_end : c_end;
        uint32_t const p_beg = (uint32_t)((ov_beg - c_beg) / BDRAM_PAGE_BYTES);
        uint32_t const p_end = (uint32_t)((ov_end - c_beg) / BDRAM_PAGE_BYTES);
        for (uint32_t p = p_beg; p < p_end; ++p) {
          uint64_t const mask = 1ULL << (p & 63U);
          if ((g_local_mapped[c][p >> 6] & mask) == 0) { continue; }
          in_pool = 1;
          if (advice != MADV_DONTNEED || (g_local_uncommitted[c][p >> 6] & mask) != 0) { continue; }
          int const is_wr = ((g_local_writable[c][p >> 6] & mask) != 0);
          uintptr_t const p_va = c_beg + (uintptr_t)p * BDRAM_PAGE_BYTES;
          if (range_count > 0 && ranges[range_count - 1].end == p_va && ranges[range_count - 1].writable == is_wr) {
            ranges[range_count - 1].end += BDRAM_PAGE_BYTES;
          } else if (range_count < 64U) {
            ranges[range_count].beg = p_va;
            ranges[range_count].end = p_va + BDRAM_PAGE_BYTES;
            ranges[range_count].writable = is_wr;
            ++range_count;
          } else {
            overflow = 1;
          }
        }
      }

      if (in_pool && advice == MADV_DONTNEED && overflow) {
        /* Rare >64 fragmented hole case: zero directly while still holding rdlock so nothing is missed. */
        for (uint32_t i = 0; i < g_owned_len; ++i) {
          uint32_t const c = g_owned_chunks[i];
          uintptr_t const c_beg = g_local_va_base[c];
          uintptr_t const c_end = c_beg + BDRAM_CHUNK_BYTES;
          if (req_end <= c_beg || req_beg >= c_end) { continue; }
          uintptr_t const ov_beg = req_beg > c_beg ? req_beg : c_beg;
          uintptr_t const ov_end = req_end < c_end ? req_end : c_end;
          uint32_t const p_beg = (uint32_t)((ov_beg - c_beg) / BDRAM_PAGE_BYTES);
          uint32_t const p_end = (uint32_t)((ov_end - c_beg) / BDRAM_PAGE_BYTES);
          for (uint32_t p = p_beg; p < p_end; ++p) {
            uint64_t const mask = 1ULL << (p & 63U);
            if ((g_local_mapped[c][p >> 6] & mask) == 0 || (g_local_uncommitted[c][p >> 6] & mask) != 0) { continue; }
            void* const p_va = (void*)(c_beg + (uintptr_t)p * BDRAM_PAGE_BYTES);
            if ((g_local_writable[c][p >> 6] & mask) != 0) {
              zero_pages_if_needed(p_va, BDRAM_PAGE_BYTES);
            } else if (page_has_nonzero(p_va)) {
              call_real_mprotect(p_va, BDRAM_PAGE_BYTES, PROT_READ | PROT_WRITE);
              memset(p_va, 0, BDRAM_PAGE_BYTES);
              call_real_mprotect(p_va, BDRAM_PAGE_BYTES, PROT_READ);
            }
          }
        }
        range_count = 0;
      }
      pthread_rwlock_unlock(&g_local_lock);

      if (in_pool) {
        if (advice == MADV_DONTNEED) {
          for (size_t r = 0; r < range_count; ++r) {
            size_t const len = ranges[r].end - ranges[r].beg;
            if (ranges[r].writable) {
              zero_pages_if_needed((void*)ranges[r].beg, len);
            } else {
              for (uintptr_t va = ranges[r].beg; va < ranges[r].end; va += BDRAM_PAGE_BYTES) {
                if (page_has_nonzero((const void*)va)) {
                  call_real_mprotect((void*)va, BDRAM_PAGE_BYTES, PROT_READ | PROT_WRITE);
                  memset((void*)va, 0, BDRAM_PAGE_BYTES);
                  call_real_mprotect((void*)va, BDRAM_PAGE_BYTES, PROT_READ);
                }
              }
            }
          }
          __atomic_fetch_add(&g_meta->madvise_zeroed_calls, 1ULL, __ATOMIC_RELAXED);
        }
        g_in_hook = 0;
        return 0;
      }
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
  if (g_in_hook) { return (void*)syscall(SYS_mremap, old_address, old_size, new_size, flags, new_address); }
  g_in_hook = 1;
  ensure_initialized();

  int in_pool = 0;
  if (g_meta != NULL && __atomic_load_n(&g_owned_len, __ATOMIC_ACQUIRE) > 0 && old_address != NULL && old_size > 0) {
    uintptr_t const req_beg = (uintptr_t)old_address & ~(BDRAM_PAGE_BYTES - 1ULL);
    uintptr_t const req_end = round_up_page((uintptr_t)old_address + old_size);
    pthread_rwlock_rdlock(&g_local_lock);
    for (uint32_t i = 0; i < g_owned_len; ++i) {
      uint32_t const c = g_owned_chunks[i];
      uintptr_t const c_beg = g_local_va_base[c];
      uintptr_t const c_end = c_beg + BDRAM_CHUNK_BYTES;
      if (req_end <= c_beg || req_beg >= c_end) { continue; }
      uintptr_t const ov_beg = req_beg > c_beg ? req_beg : c_beg;
      uintptr_t const ov_end = req_end < c_end ? req_end : c_end;
      uint32_t const p_beg = (uint32_t)((ov_beg - c_beg) / BDRAM_PAGE_BYTES);
      uint32_t const p_end = (uint32_t)((ov_end - c_beg) / BDRAM_PAGE_BYTES);
      for (uint32_t p = p_beg; p < p_end; ++p) {
        if ((g_local_mapped[c][p >> 6] & (1ULL << (p & 63U))) != 0) {
          in_pool = 1;
          break;
        }
      }
      if (in_pool) { break; }
    }
    pthread_rwlock_unlock(&g_local_lock);
    if (in_pool) { __atomic_fetch_add(&g_meta->mremap_calls, 1ULL, __ATOMIC_RELAXED); }
  }

  if (!in_pool) {
    void* res = NULL;
    if (g_real_mremap != NULL) {
      res = (flags & MREMAP_FIXED) ? g_real_mremap(old_address, old_size, new_size, flags, new_address)
                                   : g_real_mremap(old_address, old_size, new_size, flags);
    } else {
      res = (void*)syscall(SYS_mremap, old_address, old_size, new_size, flags, new_address);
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
