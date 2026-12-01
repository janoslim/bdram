/* Universal topology inspector, multi-tier /dev/shm pool builder, and live status CLI (`bdram_pool`).
 *
 * Commands:
 *   bdram_pool inspect [--node N | --nodes 0,1] [--dmi-bin FILE]
 *   bdram_pool build   [--node N | --nodes 0,1] [--max-pool-gib 512] [--reserve-free-gib 32]
 *                      --out-file </dev/shm/...> [--report FILE]
 *   bdram_pool status  --pool-file </dev/shm/...>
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

namespace {

using namespace bdram;

constexpr std::size_t CHUNK_PAGES = BDRAM_CHUNK_BYTES / PAGE_BYTES;
constexpr std::uint64_t SCRATCH_CHUNK_BYTES = 256ULL * MiB;
constexpr int MAX_FAULT_THREADS = 16;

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

void fault_chunk_parallel(std::uint8_t* base, std::uint64_t bytes, const std::vector<int>& cpus)
{
  int const nt = std::min<int>(MAX_FAULT_THREADS, std::max<int>(1, static_cast<int>(cpus.size())));
  std::uint64_t const pages = bytes / PAGE_BYTES;
  std::vector<std::thread> workers;
  workers.reserve(static_cast<std::size_t>(nt));
  for (int t = 0; t < nt; ++t) {
    std::uint64_t const beg = (pages * static_cast<std::uint64_t>(t)) / static_cast<std::uint64_t>(nt);
    std::uint64_t const end = (pages * static_cast<std::uint64_t>(t + 1)) / static_cast<std::uint64_t>(nt);
    int const cpu = cpus.empty() ? 0 : cpus[static_cast<std::size_t>(t) % cpus.size()];
    workers.emplace_back([base, beg, end, cpu] {
      pin_to_cpu(cpu);
      for (std::uint64_t p = beg; p < end; ++p) { base[p * PAGE_BYTES] = 1; }
    });
  }
  for (auto& w : workers) { w.join(); }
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
    std::printf("  Projected optimal multi-tier plan (at full capacity):\n");
    for (std::size_t t = 0; t < tiers.size(); ++t) {
      std::string mix;
      for (std::size_t k = 0; k < tiers[t].region_indices.size(); ++k) {
        if (k) { mix += " + "; }
        mix += "R" + std::to_string(tiers[t].region_indices[k]) + "(w=" + std::to_string(tiers[t].region_weights[k]) + ")";
      }
      std::printf("    Tier %zu: %2u-channel balanced  %6.1f GiB  (cycle=%zu pages: %s)\n",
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

  // Step 1: Drain target NUMA node(s) down to reserve_free_gib and classify every 4 KiB page into regs[r].
  std::uint64_t const guard_bytes = static_cast<std::uint64_t>(reserve_free_gib * double(GiB));
  ScratchPool scratch;
  std::vector<std::vector<std::uint8_t*>> buckets(regs.size());
  std::vector<std::uint64_t> entries;
  std::size_t drained_chunks = 0;

  while (total_target_free_bytes() >= guard_bytes + SCRATCH_CHUNK_BYTES) {
    void* raw = mmap(nullptr, SCRATCH_CHUNK_BYTES, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (raw == MAP_FAILED) { fail(std::string("mmap scratch: ") + std::strerror(errno)); }
    auto* chunk = static_cast<std::uint8_t*>(raw);
    if (syscall(SYS_mbind, chunk, SCRATCH_CHUNK_BYTES, MPOL_BIND, &node_mask, sizeof(node_mask) * 8, 0) != 0) {
      munmap(chunk, SCRATCH_CHUNK_BYTES);
      fail(std::string("mbind scratch: ") + std::strerror(errno));
    }
    scratch.chunks.push_back(chunk);
    ++drained_chunks;
    fault_chunk_parallel(chunk, SCRATCH_CHUNK_BYTES, fault_cpus);

    std::size_t const np = SCRATCH_CHUNK_BYTES / PAGE_BYTES;
    read_pagemap_entries(pagemap_fd, chunk, np, entries);
    for (std::size_t p = 0; p < np; ++p) {
      int const ri = find_region_index(regs, pagemap_to_pa(entries[p]));
      if (ri >= 0) { buckets[static_cast<std::size_t>(ri)].push_back(chunk + p * PAGE_BYTES); }
    }
  }

  // Step 2: Synthesize optimal descending-bandwidth tiers from actual captured page counts.
  std::vector<std::size_t> usable(regs.size(), 0);
  for (std::size_t r = 0; r < regs.size(); ++r) {
    std::size_t const spare = std::min<std::size_t>(2048, buckets[r].size() / 64);
    usable[r] = buckets[r].size() - spare;
  }
  std::uint32_t const max_chunks = std::min<std::uint32_t>(
      static_cast<std::uint32_t>(max_pool_gib * double(GiB) / double(BDRAM_CHUNK_BYTES)), BDRAM_MAX_POOL_CHUNKS);
  std::vector<TierPlan> const tiers = synthesize_tiers(regs, usable, max_chunks);
  if (tiers.empty()) { fail("could not synthesize any valid tier from free pages on target NUMA node(s)"); }

  std::uint32_t total_chunks = 0;
  for (const auto& t : tiers) { total_chunks += t.num_chunks; }
  std::uint64_t const pool_bytes = static_cast<std::uint64_t>(total_chunks) * BDRAM_CHUNK_BYTES;
  std::size_t const total_pages = static_cast<std::size_t>(total_chunks) * CHUNK_PAGES;

  std::vector<std::uint8_t> want_region(total_pages, 0);
  std::size_t pos = 0;
  for (const auto& t : tiers) {
    std::size_t const tp = static_cast<std::size_t>(t.num_chunks) * CHUNK_PAGES;
    std::size_t const cl = t.page_cycle.size();
    for (std::size_t i = 0; i < tp; ++i) { want_region[pos++] = static_cast<std::uint8_t>(t.page_cycle[i % cl]); }
  }

  std::printf("bdram_pool: drained %.2f GiB -> building %.2f GiB pool across %zu tiers\n",
              double(drained_chunks * SCRATCH_CHUNK_BYTES) / double(GiB),
              double(pool_bytes) / double(GiB), tiers.size());
  std::fflush(stdout);

  // Step 3: Populate /dev/shm file via pinned-CPU pcp LIFO handoff.
  int const shm_fd = ::open(out_file.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
  if (shm_fd < 0) { fail("open " + out_file + ": " + std::strerror(errno)); }
  if (::ftruncate(shm_fd, static_cast<off_t>(pool_bytes)) != 0) {
    ::close(shm_fd);
    ::unlink(out_file.c_str());
    fail("ftruncate " + out_file + ": " + std::strerror(errno));
  }
  chown_if_sudo(shm_fd, out_file);
  void* shm_raw = mmap(nullptr, pool_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
  if (shm_raw == MAP_FAILED) {
    ::close(shm_fd);
    ::unlink(out_file.c_str());
    fail(std::string("mmap shm pool: ") + std::strerror(errno));
  }
  auto* shm_base = static_cast<volatile std::uint8_t*>(shm_raw);

  pin_to_cpu(handoff_cpu);
  std::vector<std::size_t> cursor(regs.size(), 0);
  for (std::size_t idx = 0; idx < total_pages; ++idx) {
    std::size_t const r = want_region[idx];
    if (madvise(buckets[r][cursor[r]++], PAGE_BYTES, MADV_DONTNEED) != 0) { fail("madvise DONTNEED handoff failed"); }
    shm_base[idx * PAGE_BYTES] = 0;
  }

  // Step 4: Verify via /proc/self/pagemap and run 1 repair pass using spare pages.
  std::size_t repaired = 0;
  std::size_t const batch_pages = 65536;
  for (std::size_t off = 0; off < total_pages; off += batch_pages) {
    std::size_t const n = std::min(batch_pages, total_pages - off);
    read_pagemap_entries(pagemap_fd, static_cast<const std::uint8_t*>(shm_raw) + off * PAGE_BYTES, n, entries);
    for (std::size_t i = 0; i < n; ++i) {
      std::size_t const idx = off + i;
      int const want = static_cast<int>(want_region[idx]);
      if (find_region_index(regs, pagemap_to_pa(entries[i])) == want) { continue; }
      if (cursor[static_cast<std::size_t>(want)] < buckets[static_cast<std::size_t>(want)].size()) {
        if (fallocate(shm_fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, static_cast<off_t>(idx * PAGE_BYTES),
                      static_cast<off_t>(PAGE_BYTES)) == 0 &&
            madvise(buckets[static_cast<std::size_t>(want)][cursor[static_cast<std::size_t>(want)]++], PAGE_BYTES,
                    MADV_DONTNEED) == 0) {
          shm_base[idx * PAGE_BYTES] = 0;
          ++repaired;
        }
      }
    }
  }

  std::size_t matched_pages = 0;
  for (std::size_t off = 0; off < total_pages; off += batch_pages) {
    std::size_t const n = std::min(batch_pages, total_pages - off);
    read_pagemap_entries(pagemap_fd, static_cast<const std::uint8_t*>(shm_raw) + off * PAGE_BYTES, n, entries);
    for (std::size_t i = 0; i < n; ++i) {
      if (find_region_index(regs, pagemap_to_pa(entries[i])) == static_cast<int>(want_region[off + i])) {
        ++matched_pages;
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

  std::uint32_t reaped_now = 0, used_total = 0;
  std::vector<std::uint32_t> tier_used(meta->num_tiers, 0);
  std::set<int32_t> live_pids;
  for (std::uint32_t c = 0; c < meta->total_chunks && c < BDRAM_MAX_POOL_CHUNKS; ++c) {
    int32_t const pid = meta->owner_pid[c];
    if (pid <= 0) { continue; }
    if (::kill(static_cast<pid_t>(pid), 0) == -1 && errno == ESRCH) {
      meta->owner_pid[c] = 0;
      ++meta->reaped_chunks;
      ++reaped_now;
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
  std::printf("total_gib %.2f (chunks=%u, used_chunks=%u)\n", to_gib(snap.total_chunks), snap.total_chunks, used_total);
  for (std::uint32_t t = 0; t < snap.num_tiers; ++t) {
    std::printf("tier%u_%uch_gib %.2f (used=%.2f GiB, %u/%u chunks, cycle=%u pages)\n",
                t + 1, snap.tiers[t].active_channels, to_gib(snap.tiers[t].num_chunks),
                to_gib(tier_used[t]), tier_used[t], snap.tiers[t].num_chunks, snap.tiers[t].cycle_pages);
  }
  std::printf("live_owner_pids %zu\n", live_pids.size());
  std::printf("served_calls %llu\nfallback_calls %llu\nmadvise_zeroed_calls %llu\nmremap_calls %llu\n",
              static_cast<unsigned long long>(snap.served_calls), static_cast<unsigned long long>(snap.fallback_calls),
              static_cast<unsigned long long>(snap.madvise_zeroed_calls),
              static_cast<unsigned long long>(snap.mremap_calls));
  std::printf("reaped_chunks_now %u\nreaped_chunks_total %llu\n", reaped_now,
              static_cast<unsigned long long>(snap.reaped_chunks));
  return 0;
}

}  // namespace

int main(int argc, char** argv)
{
  try {
    if (argc < 2) {
      fail("usage: bdram_pool <inspect|build|status> [options]");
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
    fail("unknown subcommand: " + sub);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bdram_pool: %s\n", e.what());
    return 1;
  }
}
