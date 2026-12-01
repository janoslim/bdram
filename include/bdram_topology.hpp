/* Universal Linux memory-channel topology discovery (SMBIOS Types 17/19/20 + sysfs NUMA)
 * and exact disjoint-channel multi-tier stripe synthesis for balanced_dram_bw_mmap_hook.
 */
#ifndef BDRAM_TOPOLOGY_HPP
#define BDRAM_TOPOLOGY_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace bdram {

constexpr std::uint64_t KiB = 1024ULL;
constexpr std::uint64_t MiB = 1024ULL * KiB;
constexpr std::uint64_t GiB = 1024ULL * MiB;
constexpr std::uint64_t PAGE_BYTES = 4096ULL;
constexpr std::uint64_t LOW_DMA32_CUTOFF = 0x100000000ULL;  // 4 GiB

struct DimmInfo {
  std::uint16_t handle = 0;
  std::uint64_t size_bytes = 0;
  std::uint32_t speed_mts = 0;
  std::uint32_t configured_speed_mts = 0;
  std::string device_locator;
  std::string bank_locator;
  std::string channel_key;
  int channel_index = -1;  // globally assigned distinct channel index across discovered DIMMs
};

struct PhysicalRegion {
  std::uint16_t handle = 0;
  std::uint64_t start_pa = 0;
  std::uint64_t end_pa = 0;  // exclusive
  int numa_node = -1;
  std::uint32_t partition_width = 0;
  std::uint64_t channel_mask = 0;  // bitmask of participating distinct channels (up to 64 channels)
  std::vector<std::uint16_t> dimm_handles;
  std::vector<std::string> dimm_labels;
};

struct SystemTopology {
  std::vector<DimmInfo> dimms;
  std::vector<PhysicalRegion> regions;  // sorted by start_pa ascending
  bool smbios_available = false;
  std::string source_note;
};

struct TierPlan {
  std::uint32_t active_channels = 0;
  std::uint32_t num_chunks = 0;
  std::vector<std::size_t> region_indices;  // indices into input regions vector
  std::vector<std::uint32_t> region_weights;
  std::vector<std::size_t> page_cycle;  // length L: region index for each page offset mod L
};

// Discover DIMMs, Type-19/20 physical regions, and Linux NUMA ownership on the current host.
// If `dmi_path` is empty, reads `/sys/firmware/dmi/tables/DMI`.
SystemTopology discover_topology(const std::string& dmi_path = "");

// Filter regions belonging to `target_nodes`, clamping out low <4 GiB DMA32 memory when upper RAM exists.
std::vector<PhysicalRegion> select_regions_for_nodes(const SystemTopology& topo, const std::vector<int>& target_nodes);

// Given `regions` and the number of currently usable 4 KiB pages per region (`usable_pages`),
// synthesize an optimal descending-bandwidth sequence of disjoint-channel tiers up to `max_chunks` (2 MiB each).
std::vector<TierPlan> synthesize_tiers(const std::vector<PhysicalRegion>& regions,
                                       const std::vector<std::size_t>& usable_pages,
                                       std::uint32_t max_chunks);

// Helpers for NUMA node CPU lists and MemFree.
std::vector<int> list_online_numa_nodes();
std::vector<int> list_cpus_for_node(int node);
std::uint64_t read_node_memfree_bytes(int node);
std::uint64_t read_node_memtotal_bytes(int node);
std::string normalize_channel_key(const std::string& bank_locator, const std::string& device_locator,
                                  std::uint16_t handle);

}  // namespace bdram

#endif  // BDRAM_TOPOLOGY_HPP
