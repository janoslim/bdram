/* Shared cross-process metadata header for balanced_dram_bw_mmap_hook (`bdram`).
 *
 * Stored in `<pool_path>.meta` (mapped MAP_SHARED by bdram_pool and libbdram_mmap.so) so
 * multiple processes, forked children, and back-to-back commands safely share one persistent
 * multi-tier /dev/shm pool and automatically reclaim chunks owned by exited or SIGKILL'd PIDs.
 */
#ifndef BDRAM_META_H
#define BDRAM_META_H

#include <pthread.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BDRAM_MAGIC 0x424452414D504F4CULL /* "BDRAMPOL" */
#define BDRAM_VERSION 2U
#define BDRAM_CHUNK_BYTES (2ULL * 1024ULL * 1024ULL)
#define BDRAM_MAX_POOL_CHUNKS 262144U /* up to 512 GiB per pool */
#define BDRAM_MAX_TIERS 16U

struct BdramTierMeta {
  uint32_t start_chunk;
  uint32_t num_chunks;
  uint32_t active_channels;
  uint32_t cycle_pages; /* stripe cycle length (in 2 MiB chunks for v2 pools) */
};

struct BdramPoolMeta {
  uint64_t magic;
  uint32_t version;
  uint32_t total_chunks;
  uint32_t num_tiers;
  uint32_t target_node_mask; /* bitmask of Linux NUMA nodes covered by this pool */
  uint32_t huge_chunks;      /* number of 2 MiB chunks backed by contiguous 2 MiB-aligned physical blocks */
  uint32_t reserved_pad;
  struct BdramTierMeta tiers[BDRAM_MAX_TIERS];
  uint64_t served_calls;
  uint64_t fallback_calls;
  uint64_t madvise_zeroed_calls;
  uint64_t mremap_calls;
  uint64_t reaped_chunks;
  uint64_t scrubbed_chunks;
  pthread_mutex_t lock; /* PTHREAD_PROCESS_SHARED + PTHREAD_MUTEX_ROBUST */
  int32_t owner_pid[BDRAM_MAX_POOL_CHUNKS];   /* 0 = free, >0 = owning process PID */
  uint8_t chunk_dirty[BDRAM_MAX_POOL_CHUNKS]; /* 1 once mapped writable; next alloc zeroes it */
};

#ifdef __cplusplus
}
#endif

#endif /* BDRAM_META_H */
