// Z-820 O4 (Ruling 922): the tiled decode's ceiling follows the device instead of the 24 GB standing line. A card of 8, 12 or 16 GB
// tiles its decode at its own tier's fraction of its own total as soon as the whole decode cannot fit; a 24 GB card keeps every choice
// it ever made (its fraction sits above the standing line, so the min is the standing line); a device that reports nothing (the CPU
// mocks, the door check_decode_fits) keeps the standing line. Pure arithmetic so the whole table is judged on the CPU
// (native/tests/core/vram_tier_test.cpp); the pipeline applies it where the device is queried (ltx25_pipeline.cpp).
#pragma once

#include <algorithm>
#include <cstdint>

namespace zethus::ltx25 {

inline constexpr std::uint64_t kDecodeTilePeakStandingBytes = (20876ull - 1024ull) * 1024ull * 1024ull;

inline std::uint64_t decode_tile_peak_bytes(std::uint64_t total_memory_bytes) {
  constexpr std::uint64_t mib = 1024ull * 1024ull;
  if (total_memory_bytes == 0) return kDecodeTilePeakStandingBytes;
  double frac = 0.85;  // 22 GB and above: the standing line governs (the min below)
  if (total_memory_bytes < 11ull * 1024ull * mib) {
    frac = 0.75;  // the 8 GB tier
  } else if (total_memory_bytes < 15ull * 1024ull * mib) {
    frac = 0.80;  // the 12 GB tier
  } else if (total_memory_bytes < 22ull * 1024ull * mib) {
    frac = 0.82;  // the 16 GB tier
  }
  return std::min(kDecodeTilePeakStandingBytes, static_cast<std::uint64_t>(static_cast<double>(total_memory_bytes) * frac));
}

}  // namespace zethus::ltx25