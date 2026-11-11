// The Z-820 O4 tier ceiling (vram_tier.hpp decode_tile_peak_bytes): pure arithmetic on the device's total memory, so the whole table
// is judged here on the CPU. The 24 GB standing line governs every card whose tier fraction sits above it; a lower tier's ceiling is
// its fraction of its own total; a device that reports nothing keeps the standing line (the CPU mocks and the door check).
#include "zt_test.hpp"

#include "zethus/core/vram_tier.hpp"

namespace {
constexpr std::uint64_t mib = 1024ull * 1024ull;
constexpr std::uint64_t standing = (20876ull - 1024ull) * mib;  // the line the tiers min against
}  // namespace

using zethus::ltx25::decode_tile_peak_bytes;

ZT_TEST(vram_tier, a_device_that_reports_nothing_keeps_the_standing_line) {
  ZT_CHECK_EQ(decode_tile_peak_bytes(0), standing);
}

ZT_TEST(vram_tier, the_24_gb_card_keeps_every_choice_it_ever_made) {
  ZT_CHECK_EQ(decode_tile_peak_bytes(24576ull * mib), standing);
  ZT_CHECK_EQ(decode_tile_peak_bytes(23ull * 1024ull * mib), standing);  // 0.85 of 23 GiB sits above the standing line
}

ZT_TEST(vram_tier, the_16_gb_tier_tiles_at_eighty_two_hundredths_of_its_own_total) {
  ZT_CHECK_EQ(decode_tile_peak_bytes(16ull * 1024ull * mib), static_cast<std::uint64_t>(16ull * 1024ull * mib * 0.82));
}

ZT_TEST(vram_tier, the_12_gb_tier_tiles_at_eight_tenths_of_its_own_total) {
  ZT_CHECK_EQ(decode_tile_peak_bytes(12ull * 1024ull * mib), static_cast<std::uint64_t>(12ull * 1024ull * mib * 0.80));
}

ZT_TEST(vram_tier, the_8_gb_tier_tiles_at_three_quarters_of_its_own_total) {
  ZT_CHECK_EQ(decode_tile_peak_bytes(8ull * 1024ull * mib), static_cast<std::uint64_t>(8ull * 1024ull * mib * 0.75));
}