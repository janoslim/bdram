/* Production-grade LD_PRELOAD OS-page allocator backend for balanced_dram_bw_mmap_hook (`bdram`).
 *
 * Purpose:
 *   Intercepts anonymous mmap/mmap64 requests >= BDRAM_MIN_BYTES (default 2 MiB) and serves them
 *   from a pre-striped multi-tier /dev/shm pool built by `bdram up` (highest-channel-width tier
 *   first, cascading cleanly down lower-width tiers and finally to normal OS mmap on exhaustion).
 *
 * Guarantees for real analytical and HPC runtimes (DuckDB jemalloc, Velox MmapAllocator, glibc, Rust):
 *   1. Bandwidth-priority tier allocation: scans from lowest chunk index (Tier 1 -> Tier 2 -> ...
 *      -> OS fallback) and immediately reuses Tier 1 once earlier mappings are unmapped.
 *   2. 2 MiB virtual alignment: every pool-backed mmap returns a 2 MiB-aligned pointer so aligned
 *      extent allocators (jemalloc, mimalloc) succeed without wasting syscalls trimming prefixes.
 *   3. Exact partial munmap tracking: per-chunk VA & length tracking safely handles head trims,
 *      tail trims, and splits without premature frees or leaks.
 *   4. mremap interception: growing or shrinking pool mappings never extends into adjacent
 *      MAP_SHARED pool chunks owned by other allocations.
 *   5. madvise(MADV_DONTNEED) zero-fill semantics: zeroes pool ranges in place so jemalloc purge
 *      assumptions hold without breaking the pre-striped physical page placement.
 *   6. Cross-process safety & crash recovery: PTHREAD_MUTEX_ROBUST + per-chunk owner_pid in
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
#define BDRAM_DEFAULT_MIN_BYTES (2ULL * 1024ULL * 1024ULL)
#ifndef MADV_FREE
#define MADV_FREE 8
#endif

typedef void* (*mmap_fn)(void*, size_t, int, int, int, off_t);
typedef int (*munmap_fn)(void*, size_t);
typedef int (*madvise_fn)(void*, size_t, int);
typedef void* (*mremap_fn)(void*, size_t, size_t, int, ...);

static pthread_mutex_t g_init_lock = PTHREAD_MUTEX_INITIALIZER;
static mmap_fn g_real_mmap = NULL;
static mmap_fn g_real_mmap64 = NULL;
static munmap_fn g_real_munmap = NULL;
static madvise_fn g_real_madvise = NULL;
static mremap_fn g_real_mremap = NULL;

static int g_initialized = 0;
static int g_pool_fd = -1;
static struct BdramPoolMeta* g_meta = NULL;
static uint32_t g_start_chunk = 0;
static size_t g_min_intercept_bytes = BDRAM_DEFAULT_MIN_BYTES;
static int32_t g_my_pid = 0;

/* Process-local mapping state for chunks currently owned by g_my_pid (reset in forked children). */
static uintptr_t g_local_va[BDRAM_MAX_POOL_CHUNKS];
static uint32_t g_local_bytes[BDRAM_MAX_POOL_CHUNKS];
static uint32_t g_local_owned_count = 0;
static __thread int g_in_hook = 0;

static size_t round_up_page(size_t n) { return (n + BDRAM_PAGE_BYTES - 1ULL) & ~(BDRAM_PAGE_BYTES - 1ULL); }

static void* raw_syscall_mmap(void* addr, size_t length, int prot, int flags, int fd, off_t offset)
{
  return (void*)syscall(SYS_mmap, addr, length, prot, flags, fd, offset);
}

static int raw_syscall_munmap(void* addr, size_t length) { return (int)syscall(SYS_munmap, addr, length); }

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
        ++g_meta->reaped_chunks;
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
  memset(g_local_va, 0, sizeof(g_local_va));
  memset(g_local_bytes, 0, sizeof(g_local_bytes));
  g_local_owned_count = 0;
}

static void ensure_initialized(void)
{
  if (__atomic_load_n(&g_initialized, __ATOMIC_ACQUIRE)) { return; }
  pthread_mutex_lock(&g_init_lock);
  if (!g_initialized) {
    g_my_pid = (int32_t)getpid();
    g_real_mmap = (mmap_fn)dlsym(RTLD_NEXT, "mmap");
    g_real_mmap64 = (mmap_fn)dlsym(RTLD_NEXT, "mmap64");
    g_real_munmap = (munmap_fn)dlsym(RTLD_NEXT, "munmap");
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
    uint64_t const served = g_meta->served_calls;
    uint64_t const fallback = g_meta->fallback_calls;
    uint64_t const madv = g_meta->madvise_zeroed_calls;
    uint64_t const mrem = g_meta->mremap_calls;
    uint64_t const reaped = g_meta->reaped_chunks;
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

/* Allocate a 2 MiB-aligned slice from the tiered pool, or fall back transparently to OS mmap. Caller sets g_in_hook=1. */
static void* alloc_pool_or_os_internal(void* addr, size_t length, int prot, int flags, int fd, off_t offset, int is64)
{
  int const eligible = (g_pool_fd >= 0 && g_meta != NULL && addr == NULL && fd == -1 &&
                        (flags & MAP_ANONYMOUS) != 0 && (flags & MAP_FIXED) == 0 && (flags & MAP_SHARED) == 0 &&
                        length >= g_min_intercept_bytes);
  if (!eligible) { return call_real_mmap(addr, length, prot, flags, fd, offset, is64); }

  uint64_t const need64 = (length + BDRAM_CHUNK_BYTES - 1ULL) / BDRAM_CHUNK_BYTES;
  if (need64 == 0 || need64 > g_meta->total_chunks - g_start_chunk) {
    meta_lock();
    ++g_meta->fallback_calls;
    meta_unlock();
    return call_real_mmap(addr, length, prot, flags, fd, offset, is64);
  }
  uint32_t const need = (uint32_t)need64;

  meta_lock();
  uint32_t found = find_free_run_locked(need);
  if (found == g_meta->total_chunks && reap_dead_pids_locked() > 0) { found = find_free_run_locked(need); }
  if (found == g_meta->total_chunks) {
    ++g_meta->fallback_calls;
    meta_unlock();
    return call_real_mmap(addr, length, prot, flags, fd, offset, is64);
  }

  int needs_zero = 0;
  for (uint32_t c = found; c < found + need; ++c) {
    g_meta->owner_pid[c] = g_my_pid;
    if (g_meta->chunk_dirty[c]) { needs_zero = 1; }
    if ((prot & PROT_WRITE) != 0) { g_meta->chunk_dirty[c] = 1; }
  }
  meta_unlock();

  /* Reserve 2 MiB-aligned virtual address range so jemalloc/Velox aligned allocations avoid head/tail trimming. */
  size_t const map_len = round_up_page(length);
  size_t const reserve_len = map_len + BDRAM_CHUNK_BYTES;
  void* raw_res = call_real_mmap(NULL, reserve_len, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0, is64);
  if (raw_res == MAP_FAILED) {
    meta_lock();
    for (uint32_t c = found; c < found + need; ++c) { g_meta->owner_pid[c] = 0; }
    ++g_meta->fallback_calls;
    meta_unlock();
    return call_real_mmap(addr, length, prot, flags, fd, offset, is64);
  }

  uintptr_t const res_beg = (uintptr_t)raw_res;
  uintptr_t const res_end = res_beg + reserve_len;
  uintptr_t const aligned = (res_beg + BDRAM_CHUNK_BYTES - 1ULL) & ~(BDRAM_CHUNK_BYTES - 1ULL);
  if (aligned > res_beg) { call_real_munmap((void*)res_beg, aligned - res_beg); }
  if (aligned + map_len < res_end) { call_real_munmap((void*)(aligned + map_len), res_end - (aligned + map_len)); }

  off_t const file_off = (off_t)((uint64_t)found * BDRAM_CHUNK_BYTES);
  void* ptr = call_real_mmap((void*)aligned, map_len, prot, MAP_SHARED | MAP_FIXED, g_pool_fd, file_off, is64);
  if (ptr == MAP_FAILED) {
    call_real_munmap((void*)aligned, map_len);
    meta_lock();
    for (uint32_t c = found; c < found + need; ++c) { g_meta->owner_pid[c] = 0; }
    ++g_meta->fallback_calls;
    meta_unlock();
    return call_real_mmap(addr, length, prot, flags, fd, offset, is64);
  }

  meta_lock();
  size_t rem = map_len;
  for (uint32_t i = 0; i < need; ++i) {
    uint32_t const c = found + i;
    size_t const slice = rem >= BDRAM_CHUNK_BYTES ? (size_t)BDRAM_CHUNK_BYTES : rem;
    g_local_va[c] = aligned + (uintptr_t)i * BDRAM_CHUNK_BYTES;
    g_local_bytes[c] = (uint32_t)slice;
    ++g_local_owned_count;
    rem -= slice;
  }
  ++g_meta->served_calls;
  meta_unlock();

  if (needs_zero && (prot & PROT_WRITE) != 0) { memset(ptr, 0, map_len); }
  return ptr;
}

static int munmap_internal(void* addr, size_t length)
{
  int const rc = call_real_munmap(addr, length);
  if (rc != 0 || g_meta == NULL || addr == NULL || length == 0 || g_local_owned_count == 0) { return rc; }

  uintptr_t const u_beg = (uintptr_t)addr & ~(BDRAM_PAGE_BYTES - 1ULL);
  uintptr_t const u_end = round_up_page((uintptr_t)addr + length);
  meta_lock();
  uint32_t const total = g_meta->total_chunks;
  for (uint32_t c = 0; c < total && g_local_owned_count > 0; ++c) {
    uintptr_t const c_beg = g_local_va[c];
    if (c_beg == 0) { continue; }
    uintptr_t const c_end = c_beg + g_local_bytes[c];
    if (u_end <= c_beg || u_beg >= c_end) { continue; }

    if (u_beg <= c_beg && u_end >= c_end) {
      /* Entire mapped portion of chunk c was unmapped: return chunk to pool. */
      g_local_va[c] = 0;
      g_local_bytes[c] = 0;
      --g_local_owned_count;
      if (g_meta->owner_pid[c] == g_my_pid) { g_meta->owner_pid[c] = 0; }
    } else if (u_beg <= c_beg && u_end < c_end) {
      /* Prefix trim inside chunk c: shrink tracked range until remainder is also unmapped. */
      g_local_va[c] = u_end;
      g_local_bytes[c] = (uint32_t)(c_end - u_end);
    } else if (u_beg > c_beg && u_end >= c_end) {
      /* Suffix trim inside chunk c. */
      g_local_bytes[c] = (uint32_t)(u_beg - c_beg);
    }
  }
  meta_unlock();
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

int madvise(void* addr, size_t length, int advice)
{
  if (g_in_hook) { return raw_syscall_madvise(addr, length, advice); }
  g_in_hook = 1;
  ensure_initialized();

  if (g_meta != NULL && g_local_owned_count > 0 && addr != NULL && length > 0 &&
      (advice == MADV_DONTNEED || advice == MADV_FREE)) {
    uintptr_t const req_beg = (uintptr_t)addr;
    uintptr_t const req_end = req_beg + length;
    int in_pool = 0;
    meta_lock();
    uint32_t const total = g_meta->total_chunks;
    for (uint32_t c = 0; c < total; ++c) {
      uintptr_t const c_beg = g_local_va[c];
      if (c_beg == 0) { continue; }
      uintptr_t const c_end = c_beg + g_local_bytes[c];
      if (req_beg < c_end && req_end > c_beg) {
        in_pool = 1;
        if (advice == MADV_DONTNEED) { ++g_meta->madvise_zeroed_calls; }
        break;
      }
    }
    meta_unlock();

    if (in_pool) {
      if (advice == MADV_DONTNEED) { memset(addr, 0, length); }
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
  if (g_in_hook) { return (void*)syscall(SYS_mremap, old_address, old_size, new_size, flags, new_address); }
  g_in_hook = 1;
  ensure_initialized();

  int in_pool = 0;
  if (g_meta != NULL && g_local_owned_count > 0 && old_address != NULL && old_size > 0) {
    uintptr_t const req_beg = (uintptr_t)old_address;
    uintptr_t const req_end = req_beg + old_size;
    meta_lock();
    uint32_t const total = g_meta->total_chunks;
    for (uint32_t c = 0; c < total; ++c) {
      uintptr_t const c_beg = g_local_va[c];
      if (c_beg == 0) { continue; }
      if (req_beg < c_beg + g_local_bytes[c] && req_end > c_beg) {
        in_pool = 1;
        ++g_meta->mremap_calls;
        break;
      }
    }
    meta_unlock();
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
