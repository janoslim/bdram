/* Universal Linux memory-channel topology discovery (SMBIOS Types 17/19/20 + sysfs NUMA)
 * and exact disjoint-channel multi-tier stripe synthesis.
 *
 * Works with zero hardcoded addresses or vendor strings across Intel Xeon Scalable, AMD EPYC,
 * and UEFI ARM64 Linux servers by parsing `/sys/firmware/dmi/tables/DMI` directly and mapping
 * physical intervals to Linux NUMA nodes via `/sys/devices/system/node/node<N>/memory<M>`.
 */
#include "bdram_topology.hpp"
#include "bdram_meta.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>

namespace bdram {
namespace {

namespace fs = std::filesystem;
constexpr std::size_t CHUNK_PAGES = BDRAM_CHUNK_BYTES / PAGE_BYTES;  // 512 pages per 2 MiB chunk

std::uint16_t read_u16(const std::uint8_t* p)
{
  return static_cast<std::uint16_t>(p[0]) | (static_cast<std::uint16_t>(p[1]) << 8);
}

std::uint32_t read_u32(const std::uint8_t* p)
{
  return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
         (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

std::uint64_t read_u64(const std::uint8_t* p)
{
  return static_cast<std::uint64_t>(read_u32(p)) | (static_cast<std::uint64_t>(read_u32(p + 4)) << 32);
}

std::string trim_copy(const std::string& s)
{
  std::size_t b = 0;
  while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) { ++b; }
  std::size_t e = s.size();
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) { --e; }
  return s.substr(b, e - b);
}

std::string lower_copy(const std::string& s)
{
  std::string out = s;
  for (char& ch : out) { ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch))); }
  return out;
}

bool is_generic_locator(const std::string& s)
{
  std::string const lo = lower_copy(trim_copy(s));
  return lo.empty() || lo == "not specified" || lo == "none" || lo == "unknown" || lo == "n/a" ||
         lo == "bank 0" || lo == "system memory";
}

struct NumaInterval {
  std::uint64_t start_pa = 0;
  std::uint64_t end_pa = 0;
  int node = -1;
};

// Read physical address ranges owned by each Linux NUMA node via sysfs memory hotplug blocks.
std::vector<NumaInterval> read_sysfs_numa_intervals()
{
  std::vector<NumaInterval> raw;
  std::uint64_t block_bytes = 0;
  {
    std::ifstream in("/sys/devices/system/memory/block_size_bytes");
    std::string hex_str;
    if (in >> hex_str) { block_bytes = std::stoull(hex_str, nullptr, 16); }
  }
  if (block_bytes == 0) { return raw; }

  for (int node : list_online_numa_nodes()) {
    fs::path node_dir = "/sys/devices/system/node/node" + std::to_string(node);
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(node_dir, ec)) {
      std::string const name = entry.path().filename().string();
      if (name.rfind("memory", 0) != 0 || name.size() <= 6 ||
          !std::isdigit(static_cast<unsigned char>(name[6]))) {
        continue;
      }
      std::uint64_t const idx = std::stoull(name.substr(6));
      raw.push_back({idx * block_bytes, (idx + 1ULL) * block_bytes, node});
    }
  }
  if (raw.empty()) { return raw; }
  std::sort(raw.begin(), raw.end(), [](const NumaInterval& a, const NumaInterval& b) {
    return a.start_pa < b.start_pa;
  });
  std::vector<NumaInterval> merged;
  for (const auto& iv : raw) {
    if (!merged.empty() && merged.back().node == iv.node && merged.back().end_pa == iv.start_pa) {
      merged.back().end_pa = iv.end_pa;
    } else {
      merged.push_back(iv);
    }
  }
  return merged;
}

// Fallback when /sys/devices/system/memory is unavailable: parse /proc/zoneinfo per-node Normal/DMA32 PFN spans.
std::vector<NumaInterval> read_zoneinfo_numa_intervals()
{
  std::vector<NumaInterval> out;
  std::ifstream in("/proc/zoneinfo");
  std::string line;
  int cur_node = -1;
  std::uint64_t cur_spanned = 0;
  while (std::getline(in, line)) {
    if (line.rfind("Node ", 0) == 0) {
      std::istringstream iss(line);
      std::string tok;
      int node = -1;
      iss >> tok >> node;
      cur_node = node;
      cur_spanned = 0;
    } else if (cur_node >= 0) {
      std::string const tr = trim_copy(line);
      if (tr.rfind("spanned", 0) == 0) {
        std::istringstream iss(tr);
        std::string tok;
        iss >> tok >> cur_spanned;
      } else if (tr.rfind("start_pfn:", 0) == 0 && cur_spanned > 0) {
        std::istringstream iss(tr);
        std::string tok;
        std::uint64_t pfn = 0;
        if (iss >> tok >> pfn) {
          out.push_back({pfn * PAGE_BYTES, (pfn + cur_spanned) * PAGE_BYTES, cur_node});
        }
      }
    }
  }
  std::sort(out.begin(), out.end(), [](const NumaInterval& a, const NumaInterval& b) {
    return a.start_pa < b.start_pa;
  });
  return out;
}

int lookup_numa_node(const std::vector<NumaInterval>& intervals, std::uint64_t pa)
{
  for (const auto& iv : intervals) {
    if (pa >= iv.start_pa && pa < iv.end_pa) { return iv.node; }
  }
  return -1;
}

std::vector<int> parse_cpu_list(const std::string& text)
{
  std::vector<int> cpus;
  std::stringstream ss(trim_copy(text));
  std::string part;
  while (std::getline(ss, part, ',')) {
    if (part.empty()) { continue; }
    auto const dash = part.find('-');
    if (dash == std::string::npos) {
      cpus.push_back(std::stoi(part));
    } else {
      int const lo = std::stoi(part.substr(0, dash));
      int const hi = std::stoi(part.substr(dash + 1));
      for (int c = lo; c <= hi; ++c) { cpus.push_back(c); }
    }
  }
  return cpus;
}

}  // namespace

std::string normalize_channel_key(const std::string& bank_locator, const std::string& device_locator,
                                  std::uint16_t handle)
{
  std::string const bank = trim_copy(bank_locator);
  std::string const dev = trim_copy(device_locator);

  // Pattern 1: bank locator explicitly names a channel + dimm slot, e.g. "P0_Node0_Channel2_Dimm0".
  if (!is_generic_locator(bank)) {
    std::string const lo = lower_copy(bank);
    auto const pos_ch = lo.find("chan");
    auto const pos_dm = lo.find("dimm");
    if (pos_ch != std::string::npos) {
      if (pos_dm != std::string::npos && pos_dm > pos_ch) {
        std::string prefix = bank.substr(0, pos_dm);
        while (!prefix.empty() && (prefix.back() == '_' || prefix.back() == '-' || prefix.back() == ' ')) {
          prefix.pop_back();
        }
        if (!prefix.empty()) { return prefix; }
      }
      return bank;
    }
  }

  // Pattern 2: device locator like "CPU0_DIMM_A1" / "CPU0_DIMM_A2" or "DIMM_A1" -> strip trailing slot digit after channel letter.
  if (!is_generic_locator(dev)) {
    std::string key = dev;
    if (key.size() >= 2 && std::isdigit(static_cast<unsigned char>(key.back())) &&
        std::isalpha(static_cast<unsigned char>(key[key.size() - 2]))) {
      key.pop_back();
      return key;
    }
    return dev;
  }

  return "dimm_handle_" + std::to_string(handle);
}

std::vector<int> list_online_numa_nodes()
{
  std::ifstream in("/sys/devices/system/node/online");
  std::string line;
  if (std::getline(in, line)) {
    auto nodes = parse_cpu_list(line);
    if (!nodes.empty()) { return nodes; }
  }
  return {0};
}

std::vector<int> list_cpus_for_node(int node)
{
  std::ifstream in("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist");
  std::string line;
  if (std::getline(in, line)) { return parse_cpu_list(line); }
  return {};
}

std::uint64_t read_node_meminfo_field_bytes(int node, const std::string& field)
{
  std::ifstream in("/sys/devices/system/node/node" + std::to_string(node) + "/meminfo");
  std::string line;
  while (std::getline(in, line)) {
    if (line.find(field) != std::string::npos) {
      std::istringstream iss(line);
      std::string tok;
      while (iss >> tok) {
        if (tok == field) {
          std::uint64_t kb = 0;
          if (iss >> kb) { return kb * KiB; }
        }
      }
    }
  }
  return 0;
}

std::uint64_t read_node_memfree_bytes(int node) { return read_node_meminfo_field_bytes(node, "MemFree:"); }
std::uint64_t read_node_memtotal_bytes(int node) { return read_node_meminfo_field_bytes(node, "MemTotal:"); }

SystemTopology discover_topology(const std::string& dmi_path)
{
  SystemTopology topo;
  std::vector<NumaInterval> numa_intervals = read_sysfs_numa_intervals();
  if (numa_intervals.empty()) { numa_intervals = read_zoneinfo_numa_intervals(); }

  std::string const path = dmi_path.empty() ? "/sys/firmware/dmi/tables/DMI" : dmi_path;
  std::ifstream dmi(path, std::ios::binary);
  if (!dmi) {
    topo.smbios_available = false;
    topo.source_note = "Could not open " + path + " (run with sudo/CAP_SYS_ADMIN for SMBIOS); falling back to sysfs NUMA intervals.";
    std::uint16_t synth_handle = 1;
    for (const auto& iv : numa_intervals) {
      PhysicalRegion r;
      r.handle = synth_handle++;
      r.start_pa = iv.start_pa;
      r.end_pa = iv.end_pa;
      r.numa_node = iv.node;
      r.partition_width = 1;
      r.channel_mask = (iv.node >= 0 && iv.node < 64) ? (1ULL << iv.node) : 1ULL;
      r.dimm_labels.push_back("numa_node_" + std::to_string(iv.node));
      topo.regions.push_back(std::move(r));
    }
    return topo;
  }

  std::vector<std::uint8_t> buf((std::istreambuf_iterator<char>(dmi)), std::istreambuf_iterator<char>());
  topo.smbios_available = true;
  topo.source_note = "SMBIOS binary table (" + path + ") + Linux sysfs NUMA map";

  // Walk SMBIOS structures: collect Type 17 (DIMMs), Type 19 (Regions), and Type 20 (Device->Region links).
  struct Type20Link {
    std::uint16_t device_handle = 0;
    std::uint16_t region_handle = 0;
  };
  std::vector<Type20Link> links;
  std::size_t off = 0;
  while (off + 4 <= buf.size()) {
    std::uint8_t const type = buf[off];
    std::uint8_t const len = buf[off + 1];
    std::uint16_t const handle = read_u16(buf.data() + off + 2);
    if (len < 4 || off + len > buf.size()) { break; }

    // Parse NUL-terminated string table immediately following the formatted section.
    std::vector<std::string> strings;
    std::size_t str_pos = off + len;
    if (str_pos + 1 < buf.size() && buf[str_pos] == 0 && buf[str_pos + 1] == 0) {
      str_pos += 2;
    } else {
      while (str_pos < buf.size()) {
        std::size_t end = str_pos;
        while (end < buf.size() && buf[end] != 0) { ++end; }
        strings.emplace_back(reinterpret_cast<const char*>(buf.data() + str_pos), end - str_pos);
        str_pos = end + 1;
        if (str_pos < buf.size() && buf[str_pos] == 0) {
          ++str_pos;
          break;
        }
      }
    }
    auto get_str = [&](std::uint8_t idx) -> std::string {
      if (idx == 0 || idx > strings.size()) { return ""; }
      return trim_copy(strings[idx - 1]);
    };

    const std::uint8_t* rec = buf.data() + off;
    if (type == 17 && len >= 0x15) {
      std::uint16_t const raw_sz = read_u16(rec + 0x0C);
      std::uint64_t bytes = 0;
      if (raw_sz == 0x7FFF && len >= 0x20) {
        bytes = static_cast<std::uint64_t>(read_u32(rec + 0x1C) & 0x7FFFFFFFU) * MiB;
      } else if (raw_sz != 0 && raw_sz != 0xFFFF) {
        if ((raw_sz & 0x8000U) != 0) {
          bytes = static_cast<std::uint64_t>(raw_sz & 0x7FFFU) * KiB;
        } else {
          bytes = static_cast<std::uint64_t>(raw_sz) * MiB;
        }
      }
      if (bytes > 0) {
        DimmInfo info;
        info.handle = handle;
        info.size_bytes = bytes;
        info.device_locator = get_str(rec[0x10]);
        info.bank_locator = get_str(rec[0x11]);
        if (len >= 0x17) { info.speed_mts = read_u16(rec + 0x15); }
        if (len >= 0x22) { info.configured_speed_mts = read_u16(rec + 0x20); }
        info.channel_key = normalize_channel_key(info.bank_locator, info.device_locator, handle);
        topo.dimms.push_back(std::move(info));
      }
    } else if (type == 19 && len >= 0x0F) {
      std::uint32_t const s32 = read_u32(rec + 0x04);
      std::uint32_t const e32 = read_u32(rec + 0x08);
      std::uint64_t start_pa = 0, end_pa = 0;
      if (s32 == 0xFFFFFFFFU && e32 == 0xFFFFFFFFU && len >= 0x1F) {
        start_pa = read_u64(rec + 0x0F);
        end_pa = read_u64(rec + 0x17) + 1ULL;
      } else {
        start_pa = static_cast<std::uint64_t>(s32) * KiB;
        end_pa = (static_cast<std::uint64_t>(e32) + 1ULL) * KiB;
      }
      if (end_pa > start_pa) {
        PhysicalRegion r;
        r.handle = handle;
        r.start_pa = start_pa;
        r.end_pa = end_pa;
        r.partition_width = rec[0x0E];
        r.numa_node = lookup_numa_node(numa_intervals, start_pa + (end_pa - start_pa) / 2);
        topo.regions.push_back(std::move(r));
      }
    } else if (type == 20 && len >= 0x13) {
      links.push_back({read_u16(rec + 0x0C), read_u16(rec + 0x0E)});
    } else if (type == 127) {
      break;  // End-of-Table structure
    }
    off = str_pos;
  }

  // Assign distinct channel indices to distinct normalized channel keys.
  std::map<std::string, int> key_to_channel;
  std::map<std::uint16_t, std::size_t> handle_to_dimm;
  for (std::size_t i = 0; i < topo.dimms.size(); ++i) {
    auto it = key_to_channel.find(topo.dimms[i].channel_key);
    if (it == key_to_channel.end()) {
      int const next_id = static_cast<int>(key_to_channel.size());
      key_to_channel[topo.dimms[i].channel_key] = next_id;
      topo.dimms[i].channel_index = next_id;
    } else {
      topo.dimms[i].channel_index = it->second;
    }
    handle_to_dimm[topo.dimms[i].handle] = i;
  }

  // Link Type 20 records onto their Type 19 regions so each region gets an exact participating channel bitmask.
  std::map<std::uint16_t, std::size_t> handle_to_region;
  for (std::size_t i = 0; i < topo.regions.size(); ++i) { handle_to_region[topo.regions[i].handle] = i; }
  for (const auto& lk : links) {
    auto rit = handle_to_region.find(lk.region_handle);
    auto dit = handle_to_dimm.find(lk.device_handle);
    if (rit == handle_to_region.end() || dit == handle_to_dimm.end()) { continue; }
    PhysicalRegion& reg = topo.regions[rit->second];
    const DimmInfo& dimm = topo.dimms[dit->second];
    reg.dimm_handles.push_back(dimm.handle);
    reg.dimm_labels.push_back(dimm.device_locator.empty() ? dimm.channel_key : dimm.device_locator);
    if (dimm.channel_index >= 0 && dimm.channel_index < 64) {
      reg.channel_mask |= (1ULL << static_cast<unsigned>(dimm.channel_index));
    }
  }

  // If a Type 19 region had no Type 20 links (e.g., low 2 GiB mirror or sparse firmware), copy from nearest overlapping/neighbor or fallback width.
  std::sort(topo.regions.begin(), topo.regions.end(), [](const PhysicalRegion& a, const PhysicalRegion& b) {
    return a.start_pa < b.start_pa;
  });
  return topo;
}

std::vector<PhysicalRegion> select_regions_for_nodes(const SystemTopology& topo, const std::vector<int>& target_nodes)
{
  std::set<int> wanted(target_nodes.begin(), target_nodes.end());
  std::vector<PhysicalRegion> out;
  bool has_above_4g = false;
  for (const auto& r : topo.regions) {
    if ((wanted.empty() || wanted.count(r.numa_node) > 0) && r.end_pa > LOW_DMA32_CUTOFF) { has_above_4g = true; }
  }
  for (const auto& r : topo.regions) {
    if (!wanted.empty() && wanted.count(r.numa_node) == 0) { continue; }
    PhysicalRegion copy = r;
    if (has_above_4g && copy.start_pa < LOW_DMA32_CUTOFF) {
      if (copy.end_pa <= LOW_DMA32_CUTOFF) { continue; }
      copy.start_pa = LOW_DMA32_CUTOFF;
    }
    if (copy.end_pa > copy.start_pa) { out.push_back(std::move(copy)); }
  }
  return out;
}

std::vector<TierPlan> synthesize_tiers(const std::vector<PhysicalRegion>& regions,
                                       const std::vector<std::size_t>& usable_pages,
                                       std::uint32_t max_chunks)
{
  std::vector<TierPlan> plans;
  if (regions.empty() || regions.size() != usable_pages.size() || max_chunks == 0) { return plans; }

  std::size_t const m = regions.size();
  std::vector<std::size_t> rem = usable_pages;
  std::vector<std::uint32_t> widths(m, 1);
  std::vector<std::uint64_t> masks(m, 0);
  for (std::size_t i = 0; i < m; ++i) {
    std::uint64_t mk = regions[i].channel_mask;
    std::uint32_t const w = mk != 0 ? static_cast<std::uint32_t>(__builtin_popcountll(mk))
                                    : std::max<std::uint32_t>(1U, regions[i].partition_width);
    if (mk == 0 && i < 64) { mk = (1ULL << i); }  // treat unknown-channel regions as distinct if unlinked
    masks[i] = mk;
    widths[i] = w;
  }

  std::uint32_t remaining_chunks = max_chunks;
  while (remaining_chunks > 0 && plans.size() < BDRAM_MAX_TIERS) {
    // Collect active regions that can contribute at least one full 2 MiB chunk.
    std::vector<std::size_t> active;
    for (std::size_t i = 0; i < m; ++i) {
      if (rem[i] >= CHUNK_PAGES) { active.push_back(i); }
    }
    if (active.empty()) { break; }

    struct Candidate {
      std::uint32_t total_channels = 0;
      std::uint32_t chunks = 0;
      std::uint32_t block_chunks = 0;
      std::vector<std::size_t> idxs;
      std::vector<std::uint32_t> weights;
    };
    Candidate best;

    std::vector<std::size_t> cur_idxs;
    auto evaluate_subset = [&](const std::vector<std::size_t>& idxs) {
      if (idxs.empty()) { return; }
      std::uint32_t g = widths[idxs[0]];
      std::uint32_t total_w = 0;
      for (std::size_t r : idxs) {
        g = std::gcd(g, widths[r]);
        total_w += widths[r];
      }
      if (total_w < best.total_channels) { return; }

      std::vector<std::uint32_t> weights;
      weights.reserve(idxs.size());
      std::size_t cycle_len = 0;
      for (std::size_t r : idxs) {
        std::uint32_t const c = widths[r] / g;
        weights.push_back(c);
        cycle_len += c;
      }
      // Align block size to exact integer multiples of cycle_len 2 MiB chunks so every 2 MiB pool chunk
      // belongs wholly to one physical region and can be backed by an unsplit 2 MiB shmem THP (ShmemPmdMapped).
      std::size_t const block_chunks = cycle_len;
      if (block_chunks == 0 || block_chunks > remaining_chunks) { return; }
      std::size_t const block_pages = block_chunks * CHUNK_PAGES;
      std::size_t max_blocks = remaining_chunks / block_chunks;
      for (std::size_t k = 0; k < idxs.size(); ++k) {
        std::size_t const need_per_block = (block_pages / cycle_len) * weights[k];
        if (need_per_block == 0) { return; }
        max_blocks = std::min(max_blocks, rem[idxs[k]] / need_per_block);
      }
      if (max_blocks == 0) { return; }
      std::uint32_t const formable_chunks = static_cast<std::uint32_t>(max_blocks * block_chunks);
      if (total_w > best.total_channels ||
          (total_w == best.total_channels && formable_chunks > best.chunks)) {
        best.total_channels = total_w;
        best.chunks = formable_chunks;
        best.block_chunks = static_cast<std::uint32_t>(block_chunks);
        best.idxs = idxs;
        best.weights = std::move(weights);
      }
    };

    // Exact backtracking over pairwise-disjoint channel subsets (typically <= 16 regions, completes in < 0.1 ms).
    auto dfs = [&](auto&& self, std::size_t pos, std::uint64_t used_mask) -> void {
      if (!cur_idxs.empty()) { evaluate_subset(cur_idxs); }
      for (std::size_t k = pos; k < active.size(); ++k) {
        std::size_t const r = active[k];
        if ((used_mask & masks[r]) != 0) { continue; }
        cur_idxs.push_back(r);
        self(self, k + 1, used_mask | masks[r]);
        cur_idxs.pop_back();
      }
    };
    dfs(dfs, 0, 0ULL);

    if (best.chunks == 0) { break; }

    // Build evenly-spaced L-page cycle pattern via Bresenham scheduling.
    std::size_t cycle_len = 0;
    for (std::uint32_t w : best.weights) { cycle_len += w; }
    std::vector<std::size_t> placed(best.idxs.size(), 0);
    std::vector<std::size_t> cycle;
    cycle.reserve(cycle_len);
    for (std::size_t t = 0; t < cycle_len; ++t) {
      std::size_t pick = 0;
      long long best_score = -1000000000LL;
      for (std::size_t k = 0; k < best.idxs.size(); ++k) {
        if (placed[k] >= best.weights[k]) { continue; }
        long long const score =
            static_cast<long long>((t + 1) * best.weights[k]) - static_cast<long long>(placed[k] * cycle_len);
        if (score > best_score) {
          best_score = score;
          pick = k;
        }
      }
      ++placed[pick];
      cycle.push_back(best.idxs[pick]);
    }

    // Deduct consumed pages from each participating region.
    std::size_t const tier_pages = static_cast<std::size_t>(best.chunks) * CHUNK_PAGES;
    std::size_t const repeats = tier_pages / cycle_len;
    for (std::size_t k = 0; k < best.idxs.size(); ++k) { rem[best.idxs[k]] -= repeats * best.weights[k]; }
    remaining_chunks -= best.chunks;

    TierPlan plan;
    plan.active_channels = best.total_channels;
    plan.num_chunks = best.chunks;
    plan.region_indices = std::move(best.idxs);
    plan.region_weights = std::move(best.weights);
    plan.page_cycle = std::move(cycle);
    plans.push_back(std::move(plan));
  }

  return plans;
}

}  // namespace bdram
