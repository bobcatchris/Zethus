// The layouts and the score patterns the VSA_SELECT tests share (vsa_select_test on the host reference, hip_vsa_select_test on the card): what a table of
// regions looks like for the corner cases of the definition in backend.h, and the scores that give a selection trouble (ties, equal scores, NaNs of both
// signs, infinities, zeros of both signs, monotone rows).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "zethus/abi/backend.h"

namespace vsa_select_cases {

// xorshift64*: the same numbers on every platform and compiler.
class Rng {
 public:
  explicit Rng(std::uint64_t seed) : state_(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
  std::uint64_t next() {
    state_ ^= state_ >> 12;
    state_ ^= state_ << 25;
    state_ ^= state_ >> 27;
    return state_ * 0x2545F4914F6CDD1Dull;
  }
  // A standard normal (Box-Muller).
  float normal() {
    const double u1 = (static_cast<double>(next() >> 11) + 1.0) / 9007199254740993.0;
    const double u2 = static_cast<double>(next() >> 11) / 9007199254740992.0;
    return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
  }

 private:
  std::uint64_t state_;
};

inline float float_from_bits(std::uint32_t bits) {
  float value;
  std::memcpy(&value, &bits, sizeof value);
  return value;
}

constexpr std::int32_t kUntouched = 0x5a5a5a5a;  // what a test fills the selection table with before the call

struct Region {
  std::int32_t start{0}, stop{0}, keep{0};
};

// The region table as the operation takes it: eight (start, stop, keep) triples, the ones the caller did not give left as zeros.
inline std::vector<std::int32_t> region_table(const std::vector<Region>& regions) {
  std::vector<std::int32_t> table(3 * ZETHUS_VSA_SELECT_MAX_REGIONS, 0);
  for (std::size_t r = 0; r < regions.size() && r < ZETHUS_VSA_SELECT_MAX_REGIONS; ++r) {
    table[3 * r] = regions[r].start;
    table[3 * r + 1] = regions[r].stop;
    table[3 * r + 2] = regions[r].keep;
  }
  return table;
}

struct Shape {
  std::int64_t heads{1}, tiles{8}, video{8};
  std::vector<Region> regions;
};

inline Shape shape(std::int64_t heads, std::int64_t tiles, std::int64_t video, std::vector<Region> regions) {
  Shape s;
  s.heads = heads;
  s.tiles = tiles;
  s.video = video;
  s.regions = std::move(regions);
  return s;
}

inline std::string label(const Shape& s) {
  std::string text = "heads=" + std::to_string(s.heads) + " tiles=" + std::to_string(s.tiles) + " video=" + std::to_string(s.video) + " regions";
  for (const Region& r : s.regions) text += " [" + std::to_string(r.start) + "," + std::to_string(r.stop) + ")x" + std::to_string(r.keep);
  return text;
}

// ---------------------------------------------------------------------------------------------------- the scores

enum class Pattern { Normal, Ties, Equal, Nans, Infinities, Zeros, Ascending, Descending };

inline const Pattern kPatterns[] = {Pattern::Normal, Pattern::Ties,   Pattern::Equal,     Pattern::Nans,
                                    Pattern::Infinities, Pattern::Zeros, Pattern::Ascending, Pattern::Descending};

inline const char* pattern_name(Pattern pattern) {
  switch (pattern) {
    case Pattern::Normal: return "normal";
    case Pattern::Ties: return "ties";
    case Pattern::Equal: return "equal";
    case Pattern::Nans: return "nans";
    case Pattern::Infinities: return "infinities";
    case Pattern::Zeros: return "zeros";
    case Pattern::Ascending: return "ascending";
    case Pattern::Descending: return "descending";
  }
  return "?";
}

inline std::vector<float> make_scores(const Shape& s, Pattern pattern, std::uint64_t seed) {
  Rng rng(seed);
  const std::size_t tiles = static_cast<std::size_t>(s.tiles);
  std::vector<float> scores(static_cast<std::size_t>(s.heads) * tiles * tiles);
  for (std::size_t i = 0; i < scores.size(); ++i) {
    const std::size_t key = i % tiles;  // the key tile of the entry
    switch (pattern) {
      case Pattern::Normal: scores[i] = rng.normal(); break;
      case Pattern::Ties: scores[i] = static_cast<float>(rng.next() % 4); break;  // four values: most tiles of a row tie with another
      case Pattern::Equal: scores[i] = 1.5f; break;
      case Pattern::Nans: {
        const std::uint64_t pick = rng.next() % 5;
        // a quiet NaN of either sign, a NaN with a payload, or a number
        scores[i] = pick == 0   ? float_from_bits(0x7fc00000u)
                    : pick == 1 ? float_from_bits(0xffc00001u)
                    : pick == 2 ? float_from_bits(0x7fa5a5a5u)
                                : rng.normal();
        break;
      }
      case Pattern::Infinities: {
        const std::uint64_t pick = rng.next() % 6;
        scores[i] = pick == 0 ? std::numeric_limits<float>::infinity() : pick == 1 ? -std::numeric_limits<float>::infinity() : rng.normal();
        break;
      }
      case Pattern::Zeros: {
        const float values[4] = {0.0f, -0.0f, 1e-30f, -1e-30f};  // a zero of either sign is one score; a tiny number is not zero
        scores[i] = values[rng.next() % 4];
        break;
      }
      case Pattern::Ascending: scores[i] = static_cast<float>(key); break;
      case Pattern::Descending: scores[i] = -static_cast<float>(key); break;
    }
  }
  return scores;
}

// The layouts the tests run: the corner cases of the definition first, then the shapes of a FastH3 job.
inline std::vector<Shape> layouts() {
  return {
      shape(2, 12, 9, {{3, 12, 4}}),                       // one region over the video, a prefix of three tiles
      shape(1, 8, 8, {{0, 8, 3}}),                         // no prefix tiles: the table starts at entry 0
      shape(1, 1, 1, {{0, 1, 1}}),                         // a single tile
      shape(3, 40, 33, {{7, 20, 5}, {20, 40, 3}}),         // two regions
      shape(2, 64, 60,                                     // eight regions, one keeping exactly its tiles and one keeping more than it has
            {{4, 12, 2}, {12, 20, 1}, {20, 28, 8}, {28, 36, 3}, {36, 44, 2}, {44, 52, 4}, {52, 60, 12}, {60, 64, 2}}),
      shape(1, 30, 30, {{0, 30, 30}}),                     // keeps every tile
      shape(2, 30, 25, {{5, 30, 100}}),                    // keeps more than the region has
      shape(1, 20, 15, {{5, 20, 1}}),                      // keeps one tile
      shape(2, 24, 20, {{4, 24, 15}, {4, 24, 15}}),        // a table that keeps more tiles than the video has: cut at the end of the row
      shape(1, 24, 20, {{4, 14, 3}, {10, 24, 4}}),         // regions that overlap: each is taken on its own
      shape(2, 24, 20,                                     // entries that are not regions, among the valid ones and after them
            {{0, 0, 0}, {2, 10, 3}, {4, 30, 3}, {10, 12, 0}, {12, 12, 2}, {14, 10, 3}, {6, 12, 2}}),
      shape(2, 24, 20, {}),                                // no region at all: nothing is written
      shape(1, 300, 290, {{10, 300, 20}}),                 // more tiles than a block's 256 threads
      shape(2, 214, 193, {{21, 214, 21}}),                 // FastH3's tile count and keep
      shape(2, 214, 193, {{21, 100, 8}, {100, 214, 13}}),  // the same in two regions
  };
}

}  // namespace vsa_select_cases
