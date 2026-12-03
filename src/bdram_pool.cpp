/* Universal topology inspector, multi-tier 2 MiB THP /dev/shm pool builder, parallel scrubber,
 * and live status CLI (`bdram_pool`).
 *
 * Commands:
 *   bdram_pool inspect [--node N | --nodes 0,1] [--dmi-bin FILE]
 *   bdram_pool build   [--node N | --nodes 0,1] [--max-pool-gib 512] [--reserve-free-gib 32]
 *                      --out-file </dev/shm/...> [--report FILE]
 *   bdram_pool status  --pool-file </dev/shm/...>
 *   bdram_pool scrub   --pool-file </dev/shm/...>
 */
#include "bdram_meta.h"
#include "bdram_topology.hpp"

#include <fcntl.h>
#include <linux/falloc.h>
#include <linux/mempolicy.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef MADV_HUGEPAGE
#define MADV_HUGEPAGE 14
#endif
#ifndef MADV_NOHUGEPAGE
#define MADV_NOHUGEPAGE 15
#endif

namespace {

using namespace bdram;

constexpr std::size_t CHUNK_PAGES = BDRAM_CHUNK_BYTES / PAGE_BYTES;
constexpr std::uint64_t SCRATCH_CHUNK_BYTES = 256ULL * MiB;
constexpr std::uint64_t BUILD_DRAIN_GUARD_BYTES = 16ULL * GiB;
constexpr int MAX_FAULT_THREADS = 64;
constexpr const char* SHMEM_ENABLED_PATH = "/sys/kernel/mm/transparent_hugepage/shmem_enabled";

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error(msg); }

std::vector<int> parse_node_list(const std::string& s)
{
  std::vector<int> nodes;
  std::stringstream ss(s);
  std::string part;
  while (std::getline(ss, part, ',')) {
    if (!part.empty()) { nodes.push_back(std::stoi(part)); }
  }
  return nodes;
}

void pin_to_cpu(int cpu)
{
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  if (sched_setaffinity(0, sizeof set, &set) != 0) {
    fail("sched_setaffinity CPU " + std::to_string(cpu) + ": " + std::strerror(errno));
  }
}

void chown_if_sudo(int fd, const std::string& path)
{
  const char* u = std::getenv("SUDO_UID");
  const char* g = std::getenv("SUDO_GID");
  if (u != nullptr && g != nullptr) {
    if (::fchown(fd, static_cast<uid_t>(std::stoul(u)), static_cast<gid_t>(std::stoul(g))) != 0) {
      fail("fchown " + path + ": " + std::strerror(errno));
    }
  }
}

bool write_text_best_effort(const char* path, const std::string& content)
{
  int const fd = ::open(path, O_WRONLY | O_CLOEXEC);
  if (fd < 0) { return false; }
  ssize_t const w = ::write(fd, content.data(), content.size());
  ::close(fd);
  return w == static_cast<ssize_t>(content.size());
}

std::string read_shmem_enabled_active()
{
  std::ifstream in(SHMEM_ENABLED_PATH);
  std::string line;
  if (!std::getline(in, line)) { return ""; }
  auto const lb = line.find('[');
  auto const rb = line.find(']', lb == std::string::npos ? 0 : lb + 1);
  if (lb == std::string::npos || rb == std::string::npos || rb <= lb + 1) { return ""; }
  return line.substr(lb + 1, rb - lb - 1);
}

/* Reserve a virtual range aligned to `align` (power of two) and map anonymous RW pages over it. */
void* mmap_aligned_anon(std::uint64_t bytes, std::uint64_t align)
{
  std::uint64_t const reserve = bytes + align;
  void* raw = mmap(nullptr, reserve, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (raw == MAP_FAILED) { return MAP_FAILED; }
  std::uintptr_t const beg = reinterpret_cast<std::uintptr_t>(raw);
  std::uintptr_t const end = beg + reserve;
  std::uintptr_t const aligned = (beg + align - 1ULL) & ~(align - 1ULL);
  if (aligned > beg) { munmap(reinterpret_cast<void*>(beg), aligned - beg); }
  if (aligned + bytes < end) { munmap(reinterpret_cast<void*>(aligned + bytes), end - (aligned + bytes)); }
  void* mapped = mmap(reinterpret_cast<void*>(aligned), bytes, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0);
  if (mapped == MAP_FAILED) {
    munmap(reinterpret_cast<void*>(aligned), bytes);
    return MAP_FAILED;
  }
  return mapped;
}

/* Reserve a virtual range aligned to `align` (power of two) and MAP_SHARED the open file over it. */
void* mmap_aligned_file(int fd, std::uint64_t bytes, std::uint64_t align)
{
  std::uint64_t const reserve = bytes + align;
  void* raw = mmap(nullptr, reserve, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (raw == MAP_FAILED) { return MAP_FAILED; }
  std::uintptr_t const beg = reinterpret_cast<std::uintptr_t>(raw);
  std::uintptr_t const end = beg + reserve;
  std::uintptr_t const aligned = (beg + align - 1ULL) & ~(align - 1ULL);
  if (aligned > beg) { munmap(reinterpret_cast<void*>(beg), aligned - beg); }
  if (aligned + bytes < end) { munmap(reinterpret_cast<void*>(aligned + bytes), end - (aligned + bytes)); }
  void* mapped = mmap(reinterpret_cast<void*>(aligned), bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, 0);
  if (mapped == MAP_FAILED) {
    munmap(reinterpret_cast<void*>(aligned), bytes);
    return MAP_FAILED;
  }
  return mapped;
}

void read_pagemap_entries(int pagemap_fd, const void* addr, std::size_t page_count, std::vector<std::uint64_t>& out)
{
  out.resize(page_count);
  off_t const start_off =
      static_cast<off_t>((reinterpret_cast<std::uintptr_t>(addr) / PAGE_BYTES) * sizeof(std::uint64_t));
  std::size_t const total_bytes = page_count * sizeof(std::uint64_t);
  std::size_t done = 0;
  auto* dst = reinterpret_cast<std::uint8_t*>(out.data());
  while (done < total_bytes) {
    ssize_t const got = ::pread(pagemap_fd, dst + done, total_bytes - done, start_off + static_cast<off_t>(done));
    if (got <= 0) { fail(std::string("pread /proc/self/pagemap: ") + std::strerror(errno)); }
    done += static_cast<std::size_t>(got);
  }
}

std::uint64_t pagemap_to_pa(std::uint64_t entry)
{
  if ((entry & (1ULL << 63)) == 0) { return 0; }
  return (entry & ((1ULL << 55) - 1ULL)) << 12;
}

int find_region_index(const std::vector<PhysicalRegion>& regions, std::uint64_t pa)
{
  for (std::size_t i = 0; i < regions.size(); ++i) {
    if (pa >= regions[i].start_pa && pa < regions[i].end_pa) { return static_cast<int>(i); }
  }
  return -1;
}

bool is_contiguous_2m_huge(const std::uint64_t* chunk_entries, const std::vector<PhysicalRegion>& regs, int& out_region)
{
  std::uint64_t const pa0 = pagemap_to_pa(chunk_entries[0]);
  if (pa0 == 0 || (pa0 & (BDRAM_CHUNK_BYTES - 1ULL)) != 0) { return false; }
  int const ri = find_region_index(regs, pa0);
  if (ri < 0) { return false; }
  if (pa0 + BDRAM_CHUNK_BYTES > regs[static_cast<std::size_t>(ri)].end_pa) { return false; }
  for (std::size_t k = 1; k < CHUNK_PAGES; ++k) {
    if (pagemap_to_pa(chunk_entries[k]) != pa0 + k * PAGE_BYTES) { return false; }
  }
  out_region = ri;
  return true;
}

void fault_chunk_parallel(std::uint8_t* base, std::uint64_t bytes, const std::vector<int>& cpus)
{
  int const nt = std::min<int>(MAX_FAULT_THREADS, std::max<int>(1, static_cast<int>(cpus.size())));
  std::uint64_t const slices = bytes / BDRAM_CHUNK_BYTES;
  std::vector<std::thread> workers;
  workers.reserve(static_cast<std::size_t>(nt));
  for (int t = 0; t < nt; ++t) {
    std::uint64_t const beg = (slices * static_cast<std::uint64_t>(t)) / static_cast<std::uint64_t>(nt);
    std::uint64_t const end = (slices * static_cast<std::uint64_t>(t + 1)) / static_cast<std::uint64_t>(nt);
    int const cpu = cpus.empty() ? 0 : cpus[static_cast<std::size_t>(t) % cpus.size()];
    workers.emplace_back([base, beg, end, cpu] {
      pin_to_cpu(cpu);
      for (std::uint64_t s = beg; s < end; ++s) {
        std::uint8_t* slice_ptr = base + s * BDRAM_CHUNK_BYTES;
        /* Touch offset 0 first so MADV_HUGEPAGE faults an order-9 THP, then remaining pages in case of 4K fallback. */
        for (std::size_t p = 0; p < CHUNK_PAGES; ++p) { slice_ptr[p * PAGE_BYTES] = 1; }
      }
    });
  }
  for (auto& w : workers) { w.join(); }
}

/* Read-before-write page zeroing: skips already-zero pages without dirtying cache lines. */
void zero_chunk_if_needed(std::uint8_t* chunk_va)
{
  for (std::size_t p = 0; p < CHUNK_PAGES; ++p) {
    auto* words = reinterpret_cast<std::uint64_t*>(chunk_va + p * PAGE_BYTES);
    for (std::size_t i = 0; i < PAGE_BYTES / sizeof(std::uint64_t); ++i) {
      if (words[i] != 0ULL) {
        std::memset(&words[i], 0, PAGE_BYTES - i * sizeof(std::uint64_t));
        break;
      }
    }
  }
}

struct ScratchPool {
  std::vector<std::uint8_t*> chunks;
  void release_all()
  {
    for (std::uint8_t* p : chunks) { munmap(p, SCRATCH_CHUNK_BYTES); }
    chunks.clear();
  }
  ~ScratchPool() { release_all(); }
};

int cmd_inspect(const std::vector<int>& requested_nodes, const std::string& dmi_bin)
{
  SystemTopology const topo = discover_topology(dmi_bin);
  std::printf("Topology source: %s\n", topo.source_note.c_str());
  std::printf("Populated DIMMs: %zu\n", topo.dimms.size());
  for (const auto& d : topo.dimms) {
    std::printf("  handle=0x%04x  %-12s  size=%5.1f GiB  cfg=%u MT/s  channel_id=%2d (%s)\n",
                d.handle, d.device_locator.c_str(), double(d.size_bytes) / double(GiB),
                d.configured_speed_mts ? d.configured_speed_mts : d.speed_mts, d.channel_index, d.channel_key.c_str());
  }

  std::vector<int> nodes = requested_nodes.empty() ? list_online_numa_nodes() : requested_nodes;
  for (int node : nodes) {
    auto regs = select_regions_for_nodes(topo, {node});
    std::uint64_t const total_bytes = read_node_memtotal_bytes(node);
    std::uint64_t const free_bytes = read_node_memfree_bytes(node);
    std::printf("\n=== NUMA Node %d (total=%.1f GiB, free=%.1f GiB, %zu regions above 4 GiB) ===\n",
                node, double(total_bytes) / double(GiB), double(free_bytes) / double(GiB), regs.size());
    std::vector<std::size_t> cap_pages;
    std::uint64_t all_channels = 0;
    for (std::size_t i = 0; i < regs.size(); ++i) {
      const auto& r = regs[i];
      std::uint32_t const w = r.channel_mask ? static_cast<std::uint32_t>(__builtin_popcountll(r.channel_mask))
                                             : std::max<std::uint32_t>(1U, r.partition_width);
      all_channels |= r.channel_mask;
      cap_pages.push_back((r.end_pa - r.start_pa) / PAGE_BYTES);
      std::string labels;
      for (std::size_t k = 0; k < r.dimm_labels.size(); ++k) {
        if (k) { labels += ","; }
        labels += r.dimm_labels[k];
      }
      std::printf("  R%zu: [0x%011llx .. 0x%011llx)  %6.1f GiB  width=%u-ch  mask=0x%llx  [%s]\n",
                  i, static_cast<unsigned long long>(r.start_pa), static_cast<unsigned long long>(r.end_pa),
                  double(r.end_pa - r.start_pa) / double(GiB), w, static_cast<unsigned long long>(r.channel_mask),
                  labels.c_str());
    }

    std::uint32_t const max_node_ch =
        all_channels ? static_cast<std::uint32_t>(__builtin_popcountll(all_channels)) : 0U;
    if (regs.size() == 1 && regs[0].partition_width >= max_node_ch) {
      std::printf("  Diagnosis: Node %d is ALREADY uniformly %u-channel hardware-interleaved. No re-striping needed.\n",
                  node, regs[0].partition_width);
      continue;
    }

    if (!regs.empty()) {
      const auto& top_reg = regs.back();
      std::uint32_t const top_w = top_reg.channel_mask
                                      ? static_cast<std::uint32_t>(__builtin_popcountll(top_reg.channel_mask))
                                      : top_reg.partition_width;
      if (max_node_ch > top_w) {
        std::printf("  Diagnosis: FRAGMENTED! Socket has %u channels, but Linux top-down allocator hits "
                    "top region R%zu (%u-ch) first.\n",
                    max_node_ch, regs.size() - 1, top_w);
      }
    }

    auto tiers = synthesize_tiers(regs, cap_pages, BDRAM_MAX_POOL_CHUNKS);
    std::printf("  Projected optimal multi-tier plan (at full capacity, 2 MiB chunk striping):\n");
    for (std::size_t t = 0; t < tiers.size(); ++t) {
      std::string mix;
      for (std::size_t k = 0; k < tiers[t].region_indices.size(); ++k) {
        if (k) { mix += " + "; }
        mix += "R" + std::to_string(tiers[t].region_indices[k]) + "(w=" + std::to_string(tiers[t].region_weights[k]) + ")";
      }
      std::printf("    Tier %zu: %2u-channel balanced  %6.1f GiB  (cycle=%zu chunks: %s)\n",
                  t + 1, tiers[t].active_channels,
                  double(tiers[t].num_chunks) * double(BDRAM_CHUNK_BYTES) / double(GiB),
                  tiers[t].page_cycle.size(), mix.c_str());
    }
  }
  return 0;
}

int cmd_build(const std::vector<int>& target_nodes, double max_pool_gib, double reserve_free_gib,
              const std::string& out_file, const std::string& report_file, const std::string& dmi_bin)
{
  auto const t0 = std::chrono::steady_clock::now();
  SystemTopology const topo = discover_topology(dmi_bin);
  std::vector<PhysicalRegion> const regs = select_regions_for_nodes(topo, target_nodes);
  if (regs.empty()) { fail("no physical memory regions found for target NUMA node(s)"); }

  int const pagemap_fd = ::open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
  if (pagemap_fd < 0) { fail(std::string("open /proc/self/pagemap: ") + std::strerror(errno)); }

  // Verify CAP_SYS_ADMIN PFN visibility.
  {
    void* probe = mmap(nullptr, PAGE_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (probe == MAP_FAILED) { fail("mmap probe failed"); }
    static_cast<volatile std::uint8_t*>(probe)[0] = 1;
    std::vector<std::uint64_t> e;
    read_pagemap_entries(pagemap_fd, probe, 1, e);
    std::uint64_t const pa = pagemap_to_pa(e[0]);
    munmap(probe, PAGE_BYTES);
    if (pa == 0) { fail("pagemap returned PFN 0; run `bdram up` / `bdram_pool build` with sudo"); }
  }

  // Step 0: When root, drop clean page cache (often pinned in low-PA wide regions R0/R1), compact zones into
  // order-9 (2 MiB) blocks, and opt into shmem_enabled=advise so only MADV_HUGEPAGE VMAs receive 2 MiB THPs.
  if (::geteuid() == 0) {
    ::sync();
    write_text_best_effort("/proc/sys/vm/drop_caches", "3\n");
    write_text_best_effort("/proc/sys/vm/compact_memory", "1\n");
    std::string const prev_shmem = read_shmem_enabled_active();
    if (prev_shmem == "never" || prev_shmem == "deny") {
      std::string const saved_path = out_file + ".prev_shmem_enabled";
      int const sfd = ::open(saved_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY | O_CLOEXEC, 0644);
      if (sfd >= 0) {
        chown_if_sudo(sfd, saved_path);
        std::string const payload = prev_shmem + "\n";
        ssize_t const ignored = ::write(sfd, payload.data(), payload.size());
        (void)ignored;
        ::close(sfd);
      }
      write_text_best_effort(SHMEM_ENABLED_PATH, "advise\n");
    }
  }

  unsigned long node_mask = 0;
  std::vector<int> fault_cpus;
  for (int n : target_nodes) {
    if (n < 0 || n >= 64) { fail("invalid NUMA node " + std::to_string(n)); }
    node_mask |= (1UL << static_cast<unsigned>(n));
    auto cs = list_cpus_for_node(n);
    fault_cpus.insert(fault_cpus.end(), cs.begin(), cs.end());
  }
  int const handoff_cpu = fault_cpus.empty() ? 0 : fault_cpus[0];

  auto total_target_free_bytes = [&]() {
    std::uint64_t sum = 0;
    for (int n : target_nodes) { sum += read_node_memfree_bytes(n); }
    return sum;
  };

  // Step 1: Drain target NUMA node(s) down to a temporary 16 GiB guard so Linux's top-down allocator reaches
  // low-PA wide-channel regions (e.g., R0/R1) completely. The final pool size is still capped by reserve_free_gib
  // so scratch.release_all() immediately restores >= reserve_free_gib of free OS RAM on the target node(s).
  std::uint64_t const user_reserve_bytes = static_cast<std::uint64_t>(reserve_free_gib * double(GiB));
  std::uint64_t const build_guard_bytes = std::min<std::uint64_t>(user_reserve_bytes, BUILD_DRAIN_GUARD_BYTES);
  ScratchPool scratch;
  std::vector<std::vector<std::uint8_t*>> huge_buckets(regs.size());
  std::vector<std::vector<std::uint8_t*>> small_buckets(regs.size());
  std::vector<std::uint64_t> entries;
  std::size_t drained_chunks = 0;

  while (total_target_free_bytes() >= build_guard_bytes + SCRATCH_CHUNK_BYTES) {
    void* raw = mmap_aligned_anon(SCRATCH_CHUNK_BYTES, BDRAM_CHUNK_BYTES);
    if (raw == MAP_FAILED) { fail(std::string("mmap scratch: ") + std::strerror(errno)); }
    auto* chunk = static_cast<std::uint8_t*>(raw);
    if (syscall(SYS_mbind, chunk, SCRATCH_CHUNK_BYTES, MPOL_BIND, &node_mask, sizeof(node_mask) * 8, 0) != 0) {
      munmap(chunk, SCRATCH_CHUNK_BYTES);
      fail(std::string("mbind scratch: ") + std::strerror(errno));
    }
    madvise(chunk, SCRATCH_CHUNK_BYTES, MADV_HUGEPAGE);
    scratch.chunks.push_back(chunk);
    ++drained_chunks;
    fault_chunk_parallel(chunk, SCRATCH_CHUNK_BYTES, fault_cpus);

    std::size_t const np = SCRATCH_CHUNK_BYTES / PAGE_BYTES;
    read_pagemap_entries(pagemap_fd, chunk, np, entries);
    std::size_t const n_slices = SCRATCH_CHUNK_BYTES / BDRAM_CHUNK_BYTES;
    for (std::size_t s = 0; s < n_slices; ++s) {
      std::size_t const p0 = s * CHUNK_PAGES;
      int ri = -1;
      if (is_contiguous_2m_huge(&entries[p0], regs, ri)) {
        huge_buckets[static_cast<std::size_t>(ri)].push_back(chunk + s * BDRAM_CHUNK_BYTES);
      } else {
        for (std::size_t k = 0; k < CHUNK_PAGES; ++k) {
          int const rj = find_region_index(regs, pagemap_to_pa(entries[p0 + k]));
          if (rj >= 0) { small_buckets[static_cast<std::size_t>(rj)].push_back(chunk + (p0 + k) * PAGE_BYTES); }
        }
      }
    }
  }

  // Step 2: Synthesize optimal descending-bandwidth tiers from actual captured capacity.
  std::vector<std::size_t> usable(regs.size(), 0);
  for (std::size_t r = 0; r < regs.size(); ++r) {
    std::size_t const total_r_pages = huge_buckets[r].size() * CHUNK_PAGES + small_buckets[r].size();
    std::size_t const spare = std::min<std::size_t>(4 * CHUNK_PAGES, total_r_pages / 64);
    usable[r] = total_r_pages > spare ? (total_r_pages - spare) : 0;
  }
  std::uint64_t const total_avail_bytes =
      static_cast<std::uint64_t>(drained_chunks) * SCRATCH_CHUNK_BYTES + total_target_free_bytes();
  std::uint64_t const cap_by_reserve_bytes =
      (total_avail_bytes > user_reserve_bytes) ? (total_avail_bytes - user_reserve_bytes) : 0ULL;
  std::uint64_t const requested_bytes = static_cast<std::uint64_t>(max_pool_gib * double(GiB));
  std::uint64_t const effective_pool_bytes = std::min(requested_bytes, cap_by_reserve_bytes);
  std::uint32_t const max_chunks = std::min<std::uint32_t>(
      static_cast<std::uint32_t>(effective_pool_bytes / BDRAM_CHUNK_BYTES), BDRAM_MAX_POOL_CHUNKS);
  std::vector<TierPlan> const tiers = synthesize_tiers(regs, usable, max_chunks);
  if (tiers.empty()) { fail("could not synthesize any valid tier from free pages on target NUMA node(s)"); }

  std::uint32_t total_chunks = 0;
  for (const auto& t : tiers) { total_chunks += t.num_chunks; }
  std::uint64_t const pool_bytes = static_cast<std::uint64_t>(total_chunks) * BDRAM_CHUNK_BYTES;
  std::size_t const total_pages = static_cast<std::size_t>(total_chunks) * CHUNK_PAGES;

  std::vector<std::uint8_t> want_chunk_region(total_chunks, 0);
  std::uint32_t cpos = 0;
  for (const auto& t : tiers) {
    std::size_t const cl = t.page_cycle.size();
    for (std::uint32_t i = 0; i < t.num_chunks; ++i) {
      want_chunk_region[cpos++] = static_cast<std::uint8_t>(t.page_cycle[i % cl]);
    }
  }

  std::printf("bdram_pool: drained %.2f GiB -> building %.2f GiB 2-MiB-striped pool across %zu tiers\n",
              double(drained_chunks * SCRATCH_CHUNK_BYTES) / double(GiB),
              double(pool_bytes) / double(GiB), tiers.size());
  std::fflush(stdout);

  // Step 3: Populate /dev/shm file at 2 MiB chunk granularity via order-9 THP handoff (4 KiB fallback if fragmented).
  int const shm_fd = ::open(out_file.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
  if (shm_fd < 0) { fail("open " + out_file + ": " + std::strerror(errno)); }
  if (::ftruncate(shm_fd, static_cast<off_t>(pool_bytes)) != 0) {
    ::close(shm_fd);
    ::unlink(out_file.c_str());
    fail("ftruncate " + out_file + ": " + std::strerror(errno));
  }
  chown_if_sudo(shm_fd, out_file);
  void* shm_raw = mmap_aligned_file(shm_fd, pool_bytes, BDRAM_CHUNK_BYTES);
  if (shm_raw == MAP_FAILED) {
    ::close(shm_fd);
    ::unlink(out_file.c_str());
    fail(std::string("mmap shm pool: ") + std::strerror(errno));
  }
  madvise(shm_raw, pool_bytes, MADV_HUGEPAGE);
  auto* shm_base = static_cast<volatile std::uint8_t*>(shm_raw);

  pin_to_cpu(handoff_cpu);
  std::vector<std::size_t> huge_cursor(regs.size(), 0);
  std::vector<std::size_t> small_cursor(regs.size(), 0);
  std::vector<std::uint64_t> chunk_pm(CHUNK_PAGES);

  auto next_small_page = [&](std::size_t r) -> std::uint8_t* {
    if (small_cursor[r] < small_buckets[r].size()) { return small_buckets[r][small_cursor[r]++]; }
    if (huge_cursor[r] < huge_buckets[r].size()) {
      std::uint8_t* base = huge_buckets[r][huge_cursor[r]++];
      for (std::size_t k = 1; k < CHUNK_PAGES; ++k) { small_buckets[r].push_back(base + k * PAGE_BYTES); }
      return base;
    }
    return nullptr;
  };

  auto populate_chunk_4k = [&](std::uint32_t c, std::size_t r) {
    std::uint8_t* cptr = static_cast<std::uint8_t*>(shm_raw) + static_cast<std::size_t>(c) * BDRAM_CHUNK_BYTES;
    madvise(cptr, BDRAM_CHUNK_BYTES, MADV_NOHUGEPAGE);
    for (std::size_t p = 0; p < CHUNK_PAGES; ++p) {
      std::uint8_t* src = next_small_page(r);
      if (src != nullptr) { madvise(src, PAGE_BYTES, MADV_DONTNEED); }
      shm_base[static_cast<std::size_t>(c) * BDRAM_CHUNK_BYTES + p * PAGE_BYTES] = 0;
    }
    madvise(cptr, BDRAM_CHUNK_BYTES, MADV_HUGEPAGE);
  };

  // Probe whether tmpfs actually grants 2 MiB THPs on MADV_HUGEPAGE before attempting bulk THP handoff.
  bool tmpfs_thp_supported = true;
  std::size_t consecutive_thp_failures = 0;

  for (std::uint32_t c = 0; c < total_chunks; ++c) {
    std::size_t const r = want_chunk_region[c];
    std::uint8_t* cptr = static_cast<std::uint8_t*>(shm_raw) + static_cast<std::size_t>(c) * BDRAM_CHUNK_BYTES;
    bool placed_huge = false;
    if (tmpfs_thp_supported && huge_cursor[r] < huge_buckets[r].size()) {
      for (int attempt = 0; attempt < 2 && huge_cursor[r] < huge_buckets[r].size(); ++attempt) {
        std::uint8_t* hsrc = huge_buckets[r][huge_cursor[r]++];
        if (madvise(hsrc, BDRAM_CHUNK_BYTES, MADV_DONTNEED) != 0) { break; }
        shm_base[static_cast<std::size_t>(c) * BDRAM_CHUNK_BYTES] = 0;
        read_pagemap_entries(pagemap_fd, cptr, CHUNK_PAGES, chunk_pm);
        if (pagemap_to_pa(chunk_pm[1]) == 0) {
          /* Shmem allocated a folio without PMD-mapping all PTEs yet; touch remaining pages to populate PTEs. */
          for (std::size_t p = 1; p < CHUNK_PAGES; ++p) {
            shm_base[static_cast<std::size_t>(c) * BDRAM_CHUNK_BYTES + p * PAGE_BYTES] = 0;
          }
          read_pagemap_entries(pagemap_fd, cptr, CHUNK_PAGES, chunk_pm);
        }
        int landed = -1;
        if (is_contiguous_2m_huge(chunk_pm.data(), regs, landed) && landed == static_cast<int>(r)) {
          placed_huge = true;
          consecutive_thp_failures = 0;
          break;
        }
        /* Wrong region or split page: punch hole and retry once before falling back to 4 KiB handoff. */
        fallocate(shm_fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
                  static_cast<off_t>(static_cast<std::uint64_t>(c) * BDRAM_CHUNK_BYTES),
                  static_cast<off_t>(BDRAM_CHUNK_BYTES));
      }
      if (!placed_huge && ++consecutive_thp_failures >= 16) { tmpfs_thp_supported = false; }
    }
    if (!placed_huge) { populate_chunk_4k(c, r); }
  }

  // Step 4: Verify via /proc/self/pagemap, repair any remaining misplaced 4 KiB pages, and count 2 MiB THPs.
  std::size_t repaired = 0;
  std::size_t const batch_chunks = 128;  // 256 MiB
  for (std::uint32_t c0 = 0; c0 < total_chunks; c0 += static_cast<std::uint32_t>(batch_chunks)) {
    std::uint32_t const nc = std::min<std::uint32_t>(static_cast<std::uint32_t>(batch_chunks), total_chunks - c0);
    read_pagemap_entries(pagemap_fd, static_cast<const std::uint8_t*>(shm_raw) + static_cast<std::size_t>(c0) * BDRAM_CHUNK_BYTES,
                         static_cast<std::size_t>(nc) * CHUNK_PAGES, entries);
    for (std::uint32_t ci = 0; ci < nc; ++ci) {
      std::uint32_t const c = c0 + ci;
      int const want = static_cast<int>(want_chunk_region[c]);
      for (std::size_t p = 0; p < CHUNK_PAGES; ++p) {
        std::size_t const eidx = static_cast<std::size_t>(ci) * CHUNK_PAGES + p;
        if (find_region_index(regs, pagemap_to_pa(entries[eidx])) == want) { continue; }
        std::uint8_t* src = next_small_page(static_cast<std::size_t>(want));
        if (src == nullptr) { break; }
        std::size_t const global_p = static_cast<std::size_t>(c) * CHUNK_PAGES + p;
        if (fallocate(shm_fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, static_cast<off_t>(global_p * PAGE_BYTES),
                      static_cast<off_t>(PAGE_BYTES)) == 0 &&
            madvise(src, PAGE_BYTES, MADV_DONTNEED) == 0) {
          shm_base[global_p * PAGE_BYTES] = 0;
          ++repaired;
        }
      }
    }
  }

  std::size_t matched_pages = 0;
  std::uint32_t huge_chunks = 0;
  for (std::uint32_t c0 = 0; c0 < total_chunks; c0 += static_cast<std::uint32_t>(batch_chunks)) {
    std::uint32_t const nc = std::min<std::uint32_t>(static_cast<std::uint32_t>(batch_chunks), total_chunks - c0);
    read_pagemap_entries(pagemap_fd, static_cast<const std::uint8_t*>(shm_raw) + static_cast<std::size_t>(c0) * BDRAM_CHUNK_BYTES,
                         static_cast<std::size_t>(nc) * CHUNK_PAGES, entries);
    for (std::uint32_t ci = 0; ci < nc; ++ci) {
      std::uint32_t const c = c0 + ci;
      int const want = static_cast<int>(want_chunk_region[c]);
      const std::uint64_t* ce = &entries[static_cast<std::size_t>(ci) * CHUNK_PAGES];
      int huge_reg = -1;
      if (is_contiguous_2m_huge(ce, regs, huge_reg) && huge_reg == want) {
        ++huge_chunks;
        matched_pages += CHUNK_PAGES;
      } else {
        for (std::size_t p = 0; p < CHUNK_PAGES; ++p) {
          if (find_region_index(regs, pagemap_to_pa(ce[p])) == want) { ++matched_pages; }
        }
      }
    }
  }

  munmap(shm_raw, pool_bytes);
  ::close(shm_fd);
  ::close(pagemap_fd);
  scratch.release_all();

  // Step 5: Write cross-process shared metadata (<out_file>.meta).
  std::string const meta_path = out_file + ".meta";
  int const mfd = ::open(meta_path.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
  if (mfd < 0) { fail("open " + meta_path + ": " + std::strerror(errno)); }
  if (::ftruncate(mfd, static_cast<off_t>(sizeof(BdramPoolMeta))) != 0) {
    ::close(mfd);
    ::unlink(meta_path.c_str());
    fail("ftruncate " + meta_path + ": " + std::strerror(errno));
  }
  chown_if_sudo(mfd, meta_path);
  void* mraw = mmap(nullptr, sizeof(BdramPoolMeta), PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
  ::close(mfd);
  if (mraw == MAP_FAILED) {
    ::unlink(meta_path.c_str());
    fail("mmap " + meta_path + ": " + std::strerror(errno));
  }
  auto* meta = static_cast<BdramPoolMeta*>(mraw);
  std::memset(meta, 0, sizeof(BdramPoolMeta));
  pthread_mutexattr_t attr;
  pthread_mutexattr_init(&attr);
  pthread_mutexattr_setpshared(&attr, PTHREAD_PROCESS_SHARED);
  pthread_mutexattr_setrobust(&attr, PTHREAD_MUTEX_ROBUST);
  pthread_mutex_init(&meta->lock, &attr);
  pthread_mutexattr_destroy(&attr);
  meta->version = BDRAM_VERSION;
  meta->total_chunks = total_chunks;
  meta->num_tiers = static_cast<std::uint32_t>(tiers.size());
  meta->target_node_mask = static_cast<std::uint32_t>(node_mask & 0xFFFFFFFFU);
  meta->huge_chunks = huge_chunks;
  std::uint32_t start_c = 0;
  for (std::size_t t = 0; t < tiers.size(); ++t) {
    meta->tiers[t].start_chunk = start_c;
    meta->tiers[t].num_chunks = tiers[t].num_chunks;
    meta->tiers[t].active_channels = tiers[t].active_channels;
    meta->tiers[t].cycle_pages = static_cast<std::uint32_t>(tiers[t].page_cycle.size());
    start_c += tiers[t].num_chunks;
  }
  __atomic_store_n(&meta->magic, BDRAM_MAGIC, __ATOMIC_RELEASE);
  munmap(mraw, sizeof(BdramPoolMeta));

  double const elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::ostringstream rep;
  rep << "out_file " << out_file << "\n"
      << "meta_file " << meta_path << "\n"
      << "pool_gib " << (double(pool_bytes) / double(GiB)) << "\n"
      << "total_chunks " << total_chunks << "\n"
      << "total_pages " << total_pages << "\n"
      << "exact_match_fraction " << (double(matched_pages) / double(total_pages)) << "\n"
      << "hugepage_2m_chunks " << huge_chunks << "\n"
      << "hugepage_2m_fraction " << (double(huge_chunks) / double(total_chunks)) << "\n"
      << "repaired_pages " << repaired << "\n"
      << "num_tiers " << tiers.size() << "\n";
  for (std::size_t t = 0; t < tiers.size(); ++t) {
    rep << "tier" << (t + 1) << "_channels " << tiers[t].active_channels << "\n"
        << "tier" << (t + 1) << "_chunks " << tiers[t].num_chunks << "\n"
        << "tier" << (t + 1) << "_gib " << (double(tiers[t].num_chunks) * double(BDRAM_CHUNK_BYTES) / double(GiB))
        << "\n";
  }
  rep << "target_free_gib_after " << (double(total_target_free_bytes()) / double(GiB)) << "\n"
      << "elapsed_seconds " << elapsed_s << "\n";

  if (!report_file.empty()) {
    int const rfd = ::open(report_file.c_str(), O_CREAT | O_TRUNC | O_WRONLY | O_CLOEXEC, 0644);
    if (rfd < 0) { fail("cannot write report " + report_file + ": " + std::strerror(errno)); }
    chown_if_sudo(rfd, report_file);
    std::string const s = rep.str();
    std::size_t written = 0;
    while (written < s.size()) {
      ssize_t const w = ::write(rfd, s.data() + written, s.size() - written);
      if (w <= 0) {
        ::close(rfd);
        fail("write report " + report_file + ": " + std::strerror(errno));
      }
      written += static_cast<std::size_t>(w);
    }
    ::close(rfd);
  }
  std::printf("%s", rep.str().c_str());
  return 0;
}

int cmd_status(const std::string& pool_path)
{
  std::string const meta_path = pool_path + ".meta";
  int const fd = ::open(meta_path.c_str(), O_RDWR | O_CLOEXEC);
  if (fd < 0) { fail("open " + meta_path + ": " + std::strerror(errno)); }
  void* raw = mmap(nullptr, sizeof(BdramPoolMeta), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  ::close(fd);
  if (raw == MAP_FAILED) { fail("mmap " + meta_path + ": " + std::strerror(errno)); }
  auto* meta = static_cast<BdramPoolMeta*>(raw);
  if (meta->magic != BDRAM_MAGIC || meta->version != BDRAM_VERSION) {
    munmap(raw, sizeof(BdramPoolMeta));
    fail("invalid bdram metadata header in " + meta_path);
  }

  int const lrc = pthread_mutex_lock(&meta->lock);
  if (lrc == EOWNERDEAD) { pthread_mutex_consistent(&meta->lock); }

  std::uint32_t reaped_now = 0, used_total = 0, dirty_free = 0;
  std::vector<std::uint32_t> tier_used(meta->num_tiers, 0);
  std::set<int32_t> live_pids;
  for (std::uint32_t c = 0; c < meta->total_chunks && c < BDRAM_MAX_POOL_CHUNKS; ++c) {
    int32_t const pid = meta->owner_pid[c];
    if (pid <= 0) {
      if (meta->chunk_dirty[c] != 0) { ++dirty_free; }
      continue;
    }
    if (::kill(static_cast<pid_t>(pid), 0) == -1 && errno == ESRCH) {
      meta->owner_pid[c] = 0;
      ++meta->reaped_chunks;
      ++reaped_now;
      if (meta->chunk_dirty[c] != 0) { ++dirty_free; }
      continue;
    }
    live_pids.insert(pid);
    ++used_total;
    for (std::uint32_t t = 0; t < meta->num_tiers; ++t) {
      if (c >= meta->tiers[t].start_chunk && c < meta->tiers[t].start_chunk + meta->tiers[t].num_chunks) {
        ++tier_used[t];
        break;
      }
    }
  }

  BdramPoolMeta snap;
  std::memcpy(&snap, meta, offsetof(BdramPoolMeta, owner_pid));
  pthread_mutex_unlock(&meta->lock);
  munmap(raw, sizeof(BdramPoolMeta));

  auto to_gib = [](std::uint32_t ch) { return double(ch) * double(BDRAM_CHUNK_BYTES) / double(GiB); };
  std::printf("pool_path %s\n", pool_path.c_str());
  std::printf("total_gib %.2f (chunks=%u, used_chunks=%u, dirty_free_chunks=%u, huge_2m_chunks=%u)\n",
              to_gib(snap.total_chunks), snap.total_chunks, used_total, dirty_free, snap.huge_chunks);
  for (std::uint32_t t = 0; t < snap.num_tiers; ++t) {
    std::printf("tier%u_%uch_gib %.2f (used=%.2f GiB, %u/%u chunks, cycle=%u chunks)\n",
                t + 1, snap.tiers[t].active_channels, to_gib(snap.tiers[t].num_chunks),
                to_gib(tier_used[t]), tier_used[t], snap.tiers[t].num_chunks, snap.tiers[t].cycle_pages);
  }
  std::printf("live_owner_pids %zu\n", live_pids.size());
  std::printf("served_calls %llu\nfallback_calls %llu\nmadvise_zeroed_calls %llu\nmremap_calls %llu\n",
              static_cast<unsigned long long>(snap.served_calls), static_cast<unsigned long long>(snap.fallback_calls),
              static_cast<unsigned long long>(snap.madvise_zeroed_calls),
              static_cast<unsigned long long>(snap.mremap_calls));
  std::printf("reaped_chunks_now %u\nreaped_chunks_total %llu\nscrubbed_chunks_total %llu\n", reaped_now,
              static_cast<unsigned long long>(snap.reaped_chunks),
              static_cast<unsigned long long>(snap.scrubbed_chunks));
  return 0;
}

/* Zero all free dirty chunks in place across target-node CPUs so measured runs never stall on serial eager_zero.
 * Never punches holes, keeping all pre-striped 2 MiB shmem THPs and physical channel placement intact. */
int cmd_scrub(const std::string& pool_path)
{
  auto const t0 = std::chrono::steady_clock::now();
  std::string const meta_path = pool_path + ".meta";
  int const mfd = ::open(meta_path.c_str(), O_RDWR | O_CLOEXEC);
  if (mfd < 0) { fail("open " + meta_path + ": " + std::strerror(errno)); }
  void* mraw = mmap(nullptr, sizeof(BdramPoolMeta), PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
  ::close(mfd);
  if (mraw == MAP_FAILED) { fail("mmap " + meta_path + ": " + std::strerror(errno)); }
  auto* meta = static_cast<BdramPoolMeta*>(mraw);
  if (meta->magic != BDRAM_MAGIC || meta->version != BDRAM_VERSION) {
    munmap(mraw, sizeof(BdramPoolMeta));
    fail("invalid bdram metadata header in " + meta_path);
  }

  int32_t const my_pid = static_cast<int32_t>(::getpid());
  int const lrc = pthread_mutex_lock(&meta->lock);
  if (lrc == EOWNERDEAD) { pthread_mutex_consistent(&meta->lock); }

  std::uint32_t const total_chunks = std::min<std::uint32_t>(meta->total_chunks, BDRAM_MAX_POOL_CHUNKS);
  std::uint32_t const target_mask = meta->target_node_mask;
  std::vector<std::uint32_t> dirty_chunks;
  for (std::uint32_t c = 0; c < total_chunks; ++c) {
    int32_t const pid = meta->owner_pid[c];
    if (pid > 0 && ::kill(static_cast<pid_t>(pid), 0) == -1 && errno == ESRCH) {
      meta->owner_pid[c] = 0;
      ++meta->reaped_chunks;
    }
    if (meta->owner_pid[c] == 0 && meta->chunk_dirty[c] != 0) {
      meta->owner_pid[c] = my_pid;
      dirty_chunks.push_back(c);
    }
  }
  pthread_mutex_unlock(&meta->lock);

  if (!dirty_chunks.empty()) {
    int const pfd = ::open(pool_path.c_str(), O_RDWR | O_CLOEXEC);
    if (pfd < 0) {
      int const rc2 = pthread_mutex_lock(&meta->lock);
      if (rc2 == EOWNERDEAD) { pthread_mutex_consistent(&meta->lock); }
      for (std::uint32_t c : dirty_chunks) {
        if (meta->owner_pid[c] == my_pid) { meta->owner_pid[c] = 0; }
      }
      pthread_mutex_unlock(&meta->lock);
      munmap(mraw, sizeof(BdramPoolMeta));
      fail("open " + pool_path + ": " + std::strerror(errno));
    }

    std::uint64_t const pool_bytes = static_cast<std::uint64_t>(total_chunks) * BDRAM_CHUNK_BYTES;
    void* pool_raw = mmap_aligned_file(pfd, pool_bytes, BDRAM_CHUNK_BYTES);
    ::close(pfd);
    if (pool_raw == MAP_FAILED) {
      int const rc2 = pthread_mutex_lock(&meta->lock);
      if (rc2 == EOWNERDEAD) { pthread_mutex_consistent(&meta->lock); }
      for (std::uint32_t c : dirty_chunks) {
        if (meta->owner_pid[c] == my_pid) { meta->owner_pid[c] = 0; }
      }
      pthread_mutex_unlock(&meta->lock);
      munmap(mraw, sizeof(BdramPoolMeta));
      fail("mmap " + pool_path + ": " + std::strerror(errno));
    }
    madvise(pool_raw, pool_bytes, MADV_HUGEPAGE);

    std::vector<int> cpus;
    for (int n = 0; n < 32; ++n) {
      if ((target_mask & (1U << static_cast<unsigned>(n))) != 0U) {
        auto cs = list_cpus_for_node(n);
        cpus.insert(cpus.end(), cs.begin(), cs.end());
      }
    }
    int const max_workers = cpus.empty() ? MAX_FAULT_THREADS : std::min<int>(MAX_FAULT_THREADS, static_cast<int>(cpus.size()));
    int const nt = std::max<int>(1, std::min<int>(max_workers, static_cast<int>(dirty_chunks.size())));
    auto* base = static_cast<std::uint8_t*>(pool_raw);
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(nt));
    for (int t = 0; t < nt; ++t) {
      std::size_t const beg = (dirty_chunks.size() * static_cast<std::size_t>(t)) / static_cast<std::size_t>(nt);
      std::size_t const end = (dirty_chunks.size() * static_cast<std::size_t>(t + 1)) / static_cast<std::size_t>(nt);
      int const cpu = cpus.empty() ? -1 : cpus[static_cast<std::size_t>(t) % cpus.size()];
      workers.emplace_back([base, &dirty_chunks, beg, end, cpu] {
        if (cpu >= 0) { pin_to_cpu(cpu); }
        for (std::size_t i = beg; i < end; ++i) {
          zero_chunk_if_needed(base + static_cast<std::size_t>(dirty_chunks[i]) * BDRAM_CHUNK_BYTES);
        }
      });
    }
    for (auto& w : workers) { w.join(); }
    munmap(pool_raw, pool_bytes);

    int const rc2 = pthread_mutex_lock(&meta->lock);
    if (rc2 == EOWNERDEAD) { pthread_mutex_consistent(&meta->lock); }
    for (std::uint32_t c : dirty_chunks) {
      if (meta->owner_pid[c] == my_pid) {
        meta->chunk_dirty[c] = 0;
        meta->owner_pid[c] = 0;
        ++meta->scrubbed_chunks;
      }
    }
    pthread_mutex_unlock(&meta->lock);
  }

  munmap(mraw, sizeof(BdramPoolMeta));
  double const elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  double const gib = double(dirty_chunks.size()) * double(BDRAM_CHUNK_BYTES) / double(GiB);
  std::printf("scrubbed_chunks %zu\nscrubbed_gib %.2f\nelapsed_seconds %.4f\n", dirty_chunks.size(), gib, elapsed_s);
  return 0;
}

}  // namespace

int main(int argc, char** argv)
{
  try {
    if (argc < 2) {
      fail("usage: bdram_pool <inspect|build|status|scrub> [options]");
    }
    std::string const sub = argv[1];
    std::vector<int> nodes;
    double max_pool_gib = 512.0;
    double reserve_free_gib = 32.0;
    std::string out_file, report_file, pool_file, dmi_bin;

    for (int i = 2; i < argc; ++i) {
      std::string const arg = argv[i];
      auto next = [&]() -> std::string {
        if (i + 1 >= argc) { fail(arg + " requires a value"); }
        return argv[++i];
      };
      if (arg == "--node") { nodes = {std::stoi(next())}; }
      else if (arg == "--nodes") { nodes = parse_node_list(next()); }
      else if (arg == "--max-pool-gib") { max_pool_gib = std::stod(next()); }
      else if (arg == "--reserve-free-gib") { reserve_free_gib = std::stod(next()); }
      else if (arg == "--out-file") { out_file = next(); }
      else if (arg == "--report") { report_file = next(); }
      else if (arg == "--pool-file") { pool_file = next(); }
      else if (arg == "--dmi-bin") { dmi_bin = next(); }
      else { fail("unknown option: " + arg); }
    }

    if (sub == "inspect") { return cmd_inspect(nodes, dmi_bin); }
    if (sub == "build") {
      if (nodes.empty()) { nodes = {0}; }
      if (out_file.empty()) { fail("build requires --out-file </dev/shm/...>"); }
      return cmd_build(nodes, max_pool_gib, reserve_free_gib, out_file, report_file, dmi_bin);
    }
    if (sub == "status") {
      if (pool_file.empty()) { fail("status requires --pool-file </dev/shm/...>"); }
      return cmd_status(pool_file);
    }
    if (sub == "scrub") {
      if (pool_file.empty()) { fail("scrub requires --pool-file </dev/shm/...>"); }
      return cmd_scrub(pool_file);
    }
    fail("unknown subcommand: " + sub);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bdram_pool: %s\n", e.what());
    return 1;
  }
}
