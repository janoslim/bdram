#!/usr/bin/env bash
# Automated test suite for balanced_dram_bw_mmap_hook (`bdram`):
#   1. Topology normalization & disjoint-channel tier synthesis unit tests (C++)
#   2. Rootless LD_PRELOAD mmap hook safety invariants (2 MiB alignment, partial head/tail munmap,
#      madvise(MADV_DONTNEED) zero-fill, mremap grow/shrink without neighbor corruption, SIGKILL reaping)
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BUILD_DIR="$REPO_ROOT/build"
POOL_PATH="/dev/shm/bdram_test_$$"

cleanup() {
  rm -f "$POOL_PATH" "${POOL_PATH}.meta" "${POOL_PATH}.report.txt"
}
trap cleanup EXIT

echo "=== 1. Running topology & tier-synthesis unit tests ==="
"$BUILD_DIR/test_topology"

echo "=== 2. Building rootless 32 MiB test pool + metadata for LD_PRELOAD hook tests ==="
gcc -O2 -I"$REPO_ROOT/include" -pthread -x c - -o "${POOL_PATH}_mk" <<'EOF'
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include "bdram_meta.h"

int main(int argc, char** argv) {
  const char* pool = argv[1];
  char meta_path[512];
  snprintf(meta_path, sizeof(meta_path), "%s.meta", pool);
  uint32_t const chunks = 16; /* 32 MiB */
  int fd = open(pool, O_CREAT | O_EXCL | O_RDWR, 0600);
  if (fd < 0 || ftruncate(fd, (off_t)((uint64_t)chunks * BDRAM_CHUNK_BYTES)) != 0) return 1;
  close(fd);
  int mfd = open(meta_path, O_CREAT | O_EXCL | O_RDWR, 0600);
  if (mfd < 0 || ftruncate(mfd, sizeof(struct BdramPoolMeta)) != 0) return 1;
  struct BdramPoolMeta* m = mmap(NULL, sizeof(struct BdramPoolMeta), PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
  close(mfd);
  memset(m, 0, sizeof(*m));
  pthread_mutexattr_t a;
  pthread_mutexattr_init(&a);
  pthread_mutexattr_setpshared(&a, PTHREAD_PROCESS_SHARED);
  pthread_mutexattr_setrobust(&a, PTHREAD_MUTEX_ROBUST);
  pthread_mutex_init(&m->lock, &a);
  pthread_mutexattr_destroy(&a);
  m->version = BDRAM_VERSION;
  m->total_chunks = chunks;
  m->num_tiers = 1;
  m->tiers[0].start_chunk = 0;
  m->tiers[0].num_chunks = chunks;
  m->tiers[0].active_channels = 8;
  m->tiers[0].cycle_pages = 2;
  __atomic_store_n(&m->magic, BDRAM_MAGIC, __ATOMIC_RELEASE);
  munmap(m, sizeof(*m));
  return 0;
}
EOF
"${POOL_PATH}_mk" "$POOL_PATH"
rm -f "${POOL_PATH}_mk"

echo "=== 3. Verifying LD_PRELOAD allocator invariants (alignment, partial munmap, madvise, mremap) ==="
BDRAM_POOL_PATH="$POOL_PATH" BDRAM_VERBOSE=1 LD_PRELOAD="$BUILD_DIR/libbdram_mmap.so" \
python3 - <<'PY'
import ctypes

libc = ctypes.CDLL(None)
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.mmap.restype = ctypes.c_void_p
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.munmap.restype = ctypes.c_int
libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
libc.madvise.restype = ctypes.c_int
libc.mremap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int]
libc.mremap.restype = ctypes.c_void_p
libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
libc.mprotect.restype = ctypes.c_int

PROT_NONE = 0
PROT_RW = 3
MAP_PRIV_ANON = 0x22
MADV_DONTNEED = 4
MREMAP_MAYMOVE = 1
MIB = 1024 * 1024

# (a) 2 MiB alignment
p = libc.mmap(None, 4 * MIB, PROT_RW, MAP_PRIV_ANON, -1, 0)
assert p and p != ctypes.c_void_p(-1).value, "mmap failed"
assert (p % (2 * MIB)) == 0, f"expected 2 MiB alignment, got {hex(p)}"
print(f"[PASS] 2 MiB alignment: {hex(p)}")

# (b) madvise(MADV_DONTNEED) zeroes pool memory in place
ctypes.memset(p, 0xA5, 4 * MIB)
assert ctypes.string_at(p, 16) == b"\xa5" * 16
assert libc.madvise(p, 4 * MIB, MADV_DONTNEED) == 0
assert ctypes.string_at(p, 4096) == b"\x00" * 4096
print("[PASS] madvise(MADV_DONTNEED) zero-fill")

# (c) partial head + tail munmap
assert libc.munmap(p, 4096) == 0
assert libc.munmap(p + 2 * MIB, 2 * MIB) == 0
assert libc.munmap(p + 4096, 2 * MIB - 4096) == 0
print("[PASS] partial head/tail munmap")

# (d) mremap grow & shrink without corrupting adjacent pool allocation
a = libc.mmap(None, 2 * MIB, PROT_RW, MAP_PRIV_ANON, -1, 0)
b = libc.mmap(None, 2 * MIB, PROT_RW, MAP_PRIV_ANON, -1, 0)
ctypes.memset(a, 0x33, 2 * MIB)
ctypes.memset(b, 0x77, 2 * MIB)
a2 = libc.mremap(a, 2 * MIB, 4 * MIB, MREMAP_MAYMOVE)
assert a2 and a2 != ctypes.c_void_p(-1).value, "mremap grow failed"
assert ctypes.string_at(a2, 4096) == b"\x33" * 4096
assert ctypes.string_at(b, 4096) == b"\x77" * 4096, "neighbor chunk corrupted!"
a3 = libc.mremap(a2, 4 * MIB, 2 * MIB, 0)
assert a3 == a2
assert libc.munmap(a3, 2 * MIB) == 0
assert libc.munmap(b, 2 * MIB) == 0
print("[PASS] mremap grow/shrink + neighbor isolation")

# (e) PROT_NONE + mprotect(PROT_RW) dirty tracking and reuse zero-fill (glibc/mimalloc arena pattern)
g1 = libc.mmap(None, 4 * MIB, PROT_NONE, MAP_PRIV_ANON, -1, 0)
assert g1 and g1 != ctypes.c_void_p(-1).value
assert libc.mprotect(g1, 4 * MIB, PROT_RW) == 0
ctypes.memset(g1, 0xCC, 4 * MIB)
assert libc.munmap(g1, 4 * MIB) == 0

# Re-allocate same chunk first with PROT_RW, write, unmap, then with PROT_NONE + mprotect(PROT_RW): both must be 0!
g2 = libc.mmap(None, 4 * MIB, PROT_RW, MAP_PRIV_ANON, -1, 0)
assert ctypes.string_at(g2, 4096) == b"\x00" * 4096, "PROT_NONE+mprotect dirty chunk was not zeroed on PROT_RW reuse!"
ctypes.memset(g2, 0xDD, 4 * MIB)
assert libc.munmap(g2, 4 * MIB) == 0

g3 = libc.mmap(None, 4 * MIB, PROT_NONE, MAP_PRIV_ANON, -1, 0)
assert libc.mprotect(g3, 4 * MIB, PROT_RW) == 0
assert ctypes.string_at(g3, 4096) == b"\x00" * 4096, "dirty chunk was not zeroed on PROT_NONE reuse!"
assert libc.munmap(g3, 4 * MIB) == 0
print("[PASS] PROT_NONE + mprotect(PROT_RW) zero-fill across chunk reuse")

# (f) mimalloc-style non-NULL alignment hint + 32/64 MiB segment alignment
h1 = libc.mmap(0x20000000000, 32 * MIB, PROT_RW, MAP_PRIV_ANON, -1, 0)
assert h1 and h1 != ctypes.c_void_p(-1).value, "hinted 32 MiB mmap failed"
assert (h1 % (32 * MIB)) == 0, f"expected >=32 MiB alignment, got {hex(h1)}"
ctypes.memset(h1, 0x5A, 65536)
assert libc.munmap(h1, 32 * MIB) == 0
print(f"[PASS] non-NULL hint + 32 MiB alignment: {hex(h1)}")

# (g) middle-hole munmap + lazy PROT_NONE partial mprotect + madvise(MADV_DONTNEED) safety
m1 = libc.mmap(None, 8 * MIB, PROT_NONE, MAP_PRIV_ANON, -1, 0)
assert m1 and m1 != ctypes.c_void_p(-1).value
assert libc.mprotect(m1 + 2 * MIB, 2 * MIB, PROT_RW) == 0
assert ctypes.string_at(m1 + 2 * MIB, 4096) == b"\x00" * 4096
ctypes.memset(m1 + 2 * MIB, 0x7E, 2 * MIB)
# Punch a 4 KiB unmapped hole right inside the committed middle chunk
assert libc.munmap(m1 + 2 * MIB + 4096, 4096) == 0
# madvise across the entire 8 MiB (spanning PROT_NONE, committed RW, and unmapped hole) must not fault
assert libc.madvise(m1, 8 * MIB, MADV_DONTNEED) == 0
assert ctypes.string_at(m1 + 2 * MIB, 4096) == b"\x00" * 4096
assert ctypes.string_at(m1 + 2 * MIB + 8192, 4096) == b"\x00" * 4096
assert libc.munmap(m1, 8 * MIB) == 0
print("[PASS] middle-hole munmap + lazy PROT_NONE + mixed madvise(MADV_DONTNEED)")

# (h) direct `syscall(SYS_mmap / SYS_munmap)` interception (PyArrow mimalloc v2.1+ pattern)
libc.syscall.restype = ctypes.c_long
SYS_mmap, SYS_munmap = 9, 11
s1 = libc.syscall(
    ctypes.c_long(SYS_mmap), ctypes.c_long(0), ctypes.c_long(4 * MIB),
    ctypes.c_long(PROT_RW), ctypes.c_long(MAP_PRIV_ANON), ctypes.c_long(-1), ctypes.c_long(0)
)
assert s1 > 0, f"syscall(SYS_mmap) failed: {s1}"
assert (s1 % (2 * MIB)) == 0, f"expected >=2 MiB pool alignment from syscall(SYS_mmap), got {hex(s1)}"
ctypes.memset(s1, 0x42, 4096)
assert libc.syscall(ctypes.c_long(SYS_munmap), ctypes.c_long(s1), ctypes.c_long(4 * MIB)) == 0
print(f"[PASS] syscall(SYS_mmap / SYS_munmap) pool interception: {hex(s1)}")
PY

echo "=== 3b. Verifying 16-thread concurrent mmap/munmap/madvise isolation (no VMA-reuse aliasing or starvation) ==="
gcc -O2 -pthread -x c - -o "${POOL_PATH}_mt" <<'EOF'
#define _GNU_SOURCE
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>

#define THREADS 16
#define ITERS 80
#define CHUNK (2ULL * 1024ULL * 1024ULL)

static void* worker(void* arg) {
  uint64_t const tid = (uint64_t)(uintptr_t)arg + 1ULL;
  uint64_t const magic = 0xA5A5000000000000ULL | (tid << 32) | tid;
  for (int it = 0; it < ITERS; ++it) {
    void* p = mmap(NULL, CHUNK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(p != MAP_FAILED);
    volatile uint64_t* words = (volatile uint64_t*)p;
    assert(words[0] == 0ULL && words[511] == 0ULL);
    words[0] = magic;
    words[511] = magic;
    for (int m = 0; m < 1000; ++m) {
      assert(madvise((uint8_t*)p + 65536, 65536, MADV_DONTNEED) == 0);
    }
    assert(mprotect((uint8_t*)p + 131072, 65536, PROT_READ | PROT_WRITE) == 0);
    /* Verify no other thread aliased our live chunk via munmap VA reuse! */
    assert(words[0] == magic && words[511] == magic);
    assert(munmap(p, CHUNK) == 0);
  }
  return NULL;
}

int main(void) {
  pthread_t th[THREADS];
  for (uintptr_t t = 0; t < THREADS; ++t) assert(pthread_create(&th[t], NULL, worker, (void*)t) == 0);
  for (uintptr_t t = 0; t < THREADS; ++t) assert(pthread_join(th[t], NULL) == 0);
  puts("[PASS] 16-thread concurrent mmap/munmap/madvise zero-aliasing & zero-starvation");
  return 0;
}
EOF
BDRAM_POOL_PATH="$POOL_PATH" BDRAM_VERBOSE=1 LD_PRELOAD="$BUILD_DIR/libbdram_mmap.so" "${POOL_PATH}_mt"
rm -f "${POOL_PATH}_mt"

echo "=== 4. Verifying SIGKILL dead-PID chunk reaping ==="
BDRAM_POOL_PATH="$POOL_PATH" LD_PRELOAD="$BUILD_DIR/libbdram_mmap.so" \
python3 - <<'PY' &
import ctypes, time
libc = ctypes.CDLL(None)
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.mmap.restype = ctypes.c_void_p
p = libc.mmap(None, 8 * 1024 * 1024, 3, 0x22, -1, 0)
ctypes.memset(p, 1, 8 * 1024 * 1024)
time.sleep(30)
PY
VICTIM=$!
sleep 0.5
kill -9 "$VICTIM"
wait "$VICTIM" 2>/dev/null || true

STATUS_OUT=$("$BUILD_DIR/bdram_pool" status --pool-file "$POOL_PATH")
echo "$STATUS_OUT"
echo "$STATUS_OUT" | grep -q "reaped_chunks_now 4"
echo "$STATUS_OUT" | grep -q "used_chunks=0"
echo "[PASS] SIGKILL dead-PID reaping recovered all 4 chunks cleanly"

echo "=== 5. Verifying parallel scrub and clean-first chunk reuse ==="
SCRUB_OUT=$("$BUILD_DIR/bdram_pool" scrub --pool-file "$POOL_PATH")
echo "$SCRUB_OUT"
echo "$SCRUB_OUT" | grep -qE "scrubbed_chunks [1-9]"
STATUS_AFTER_SCRUB=$("$BUILD_DIR/bdram_pool" status --pool-file "$POOL_PATH")
echo "$STATUS_AFTER_SCRUB"
echo "$STATUS_AFTER_SCRUB" | grep -q "dirty_free_chunks=0"
BDRAM_POOL_PATH="$POOL_PATH" LD_PRELOAD="$BUILD_DIR/libbdram_mmap.so" \
python3 - <<'PY'
import ctypes
libc = ctypes.CDLL(None)
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.mmap.restype = ctypes.c_void_p
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.munmap.restype = ctypes.c_int
MIB = 1024 * 1024
# Allocate chunk 0, dirty it, free it; next 2 MiB alloc must prefer clean chunk 1 before reusing dirty chunk 0.
p0 = libc.mmap(None, 2 * MIB, 3, 0x22, -1, 0)
assert p0 and p0 != ctypes.c_void_p(-1).value
assert ctypes.string_at(p0, 4096) == b"\x00" * 4096
ctypes.memset(p0, 0x55, 2 * MIB)
assert libc.munmap(p0, 2 * MIB) == 0
p1 = libc.mmap(None, 2 * MIB, 3, 0x22, -1, 0)
assert p1 != p0, f"expected clean-first allocation to skip dirty chunk {hex(p0)}, got {hex(p1)}"
assert ctypes.string_at(p1, 4096) == b"\x00" * 4096
assert libc.munmap(p1, 2 * MIB) == 0
print(f"[PASS] clean-first selection picked {hex(p1)} over dirty {hex(p0)}")
PY
echo "=== ALL TESTS PASSED ==="
