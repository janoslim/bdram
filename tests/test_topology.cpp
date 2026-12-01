/* Unit tests for universal channel normalization and disjoint-channel tier synthesis.
 * Runs completely without root privileges using synthetic topologies.
 */
#include "bdram_meta.h"
#include "bdram_topology.hpp"

#include <cassert>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

using namespace bdram;

namespace {

PhysicalRegion make_region(std::uint64_t start_gib, std::uint64_t size_gib, std::uint64_t mask)
{
  PhysicalRegion r;
  r.start_pa = start_gib * GiB;
  r.end_pa = (start_gib + size_gib) * GiB;
  r.numa_node = 0;
  r.channel_mask = mask;
  r.partition_width = static_cast<std::uint32_t>(__builtin_popcountll(mask));
  return r;
}

void test_channel_key_normalization()
{
  // Bank locator with explicit Node/Channel/Dimm fields
  std::string const bank_a1 = normalize_channel_key("P0_Node0_Channel0_Dimm0", "CPU0_DIMM_A1", 0x10);
  std::string const bank_a2 = normalize_channel_key("P0_Node0_Channel0_Dimm1", "CPU0_DIMM_A2", 0x11);
  std::string const bank_b1 = normalize_channel_key("P0_Node0_Channel1_Dimm0", "CPU0_DIMM_B1", 0x12);
  assert(bank_a1 == bank_a2);
  assert(bank_a1 != bank_b1);

  // Unspecified bank locator: fall back to device locator channel letter + prefix
  std::string const dev_a1 = normalize_channel_key("Not Specified", "CPU0-DIMMA1", 0x20);
  std::string const dev_a2 = normalize_channel_key("Not Specified", "CPU0-DIMMA2", 0x21);
  std::string const dev_d1 = normalize_channel_key("Not Specified", "CPU0-DIMMD1", 0x22);
  assert(dev_a1 == dev_a2);
  assert(dev_a1 != dev_d1);

  // Short slot-letter naming (A1 / A2 vs B1)
  std::string const short_a1 = normalize_channel_key("", "A1", 0x30);
  std::string const short_a2 = normalize_channel_key("", "A2", 0x31);
  std::string const short_b1 = normalize_channel_key("", "B1", 0x32);
  assert(short_a1 == short_a2);
  assert(short_a1 != short_b1);

  std::printf("[PASS] test_channel_key_normalization\n");
}

void test_uniform_8ch()
{
  std::vector<PhysicalRegion> regs = {make_region(4, 256, 0xFFULL)};
  std::vector<std::size_t> pages = {static_cast<std::size_t>((256ULL * GiB) / PAGE_BYTES)};
  auto tiers = synthesize_tiers(regs, pages, 4096);
  assert(tiers.size() == 1);
  assert(tiers[0].active_channels == 8);
  assert(tiers[0].num_chunks == 4096);
  assert(tiers[0].page_cycle.size() == 1);
  std::printf("[PASS] test_uniform_8ch\n");
}

void test_dual_hemisphere_4ch_plus_4ch()
{
  // Two disjoint 4-channel hemispheres (channels 0..3 and 4..7): must synthesize 8-channel 1:1 striping.
  std::vector<PhysicalRegion> regs = {
      make_region(4, 128, 0x0FULL),
      make_region(132, 128, 0xF0ULL),
  };
  std::vector<std::size_t> pages = {
      static_cast<std::size_t>((128ULL * GiB) / PAGE_BYTES),
      static_cast<std::size_t>((128ULL * GiB) / PAGE_BYTES),
  };
  auto tiers = synthesize_tiers(regs, pages, BDRAM_MAX_POOL_CHUNKS);
  assert(tiers.size() == 1);
  assert(tiers[0].active_channels == 8);
  assert(tiers[0].page_cycle.size() == 2);
  assert(tiers[0].num_chunks == static_cast<std::uint32_t>((256ULL * GiB) / BDRAM_CHUNK_BYTES));
  std::printf("[PASS] test_dual_hemisphere_4ch_plus_4ch\n");
}

void test_asymmetric_multi_tier_staircase()
{
  // Synthetic asymmetric 8-channel layout with weighted region mixing:
  //   R0: 32 GiB 4-ch (channels 0..3 = 0x0F)
  //   R1: 32 GiB 4-ch (channels 4..7 = 0xF0)
  //   R2: 16 GiB 2-ch (channels 0..1 = 0x03)
  //   R3:  8 GiB 1-ch (channel 4     = 0x10)
  //   R4:  8 GiB 1-ch (channel 5     = 0x20)
  // Expected:
  //   Tier 1 = 8-ch (64 GiB from R0+R1, cycle=2 pages: 1:1)
  //   Tier 2 = 4-ch (32 GiB from R2+R3+R4, cycle=4 pages: 2:1:1)
  std::vector<PhysicalRegion> regs = {
      make_region(4, 32, 0x0FULL),
      make_region(36, 32, 0xF0ULL),
      make_region(68, 16, 0x03ULL),
      make_region(84, 8, 0x10ULL),
      make_region(92, 8, 0x20ULL),
  };
  std::vector<std::size_t> pages;
  for (const auto& r : regs) { pages.push_back((r.end_pa - r.start_pa) / PAGE_BYTES); }

  auto tiers = synthesize_tiers(regs, pages, BDRAM_MAX_POOL_CHUNKS);
  assert(tiers.size() == 2);
  assert(tiers[0].active_channels == 8);
  assert(tiers[0].num_chunks == static_cast<std::uint32_t>((64ULL * GiB) / BDRAM_CHUNK_BYTES));
  assert(tiers[1].active_channels == 4);
  assert(tiers[1].page_cycle.size() == 4);
  assert(tiers[1].num_chunks == static_cast<std::uint32_t>((32ULL * GiB) / BDRAM_CHUNK_BYTES));

  // Verify every page in Tier 2's cycle matches channel weights (2, 1, 1).
  std::vector<int> counts(regs.size(), 0);
  for (std::size_t ri : tiers[1].page_cycle) { ++counts[ri]; }
  assert(counts[2] == 2 && counts[3] == 1 && counts[4] == 1);

  std::printf("[PASS] test_asymmetric_multi_tier_staircase (Tier1=8ch 64GiB, Tier2=4ch 32GiB)\n");
}

}  // namespace

int main()
{
  test_channel_key_normalization();
  test_uniform_8ch();
  test_dual_hemisphere_4ch_plus_4ch();
  test_asymmetric_multi_tier_staircase();
  return 0;
}
