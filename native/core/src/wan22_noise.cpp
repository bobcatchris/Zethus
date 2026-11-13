#include "zethus/core/wan22_noise.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace zethus::wan22 {
namespace {

constexpr std::uint32_t kPhiloxM0 = 0xD2511F53u, kPhiloxM1 = 0xCD9E8D57u;
constexpr std::uint32_t kPhiloxW0 = 0x9E3779B9u, kPhiloxW1 = 0xBB67AE85u;

// curand_init(seed, subsequence, 0): key = the seed's two halves, counter = the subsequence in
// the high 64 bits; each curand4() output bumps the low 64 bits by one.
struct PhiloxState {
  std::uint32_t counter[4];
  std::uint32_t key[2];

  void next(std::uint32_t out[4]) {
    std::uint32_t c0 = counter[0], c1 = counter[1], c2 = counter[2], c3 = counter[3];
    std::uint32_t k0 = key[0], k1 = key[1];
    for (int round = 0; round < 10; ++round) {
      if (round != 0) {
        k0 += kPhiloxW0;
        k1 += kPhiloxW1;
      }
      const std::uint64_t p0 = std::uint64_t{kPhiloxM0} * c0;
      const std::uint64_t p1 = std::uint64_t{kPhiloxM1} * c2;
      const std::uint32_t hi0 = static_cast<std::uint32_t>(p0 >> 32), lo0 = static_cast<std::uint32_t>(p0);
      const std::uint32_t hi1 = static_cast<std::uint32_t>(p1 >> 32), lo1 = static_cast<std::uint32_t>(p1);
      c0 = hi1 ^ c1 ^ k0;
      c1 = lo1;
      c2 = hi0 ^ c3 ^ k1;
      c3 = lo0;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
    if (++counter[0] == 0) ++counter[1];
  }
};

// curand's _box_muller, float throughout; a is sin(v)*s, b is cos(v)*s.
void box_muller(std::uint32_t x, std::uint32_t y, float& a, float& b) {
  const float inv = static_cast<float>(0x1p-32);
  const float inv2pi = static_cast<float>(6.283185307179586 * 0x1p-32);
  const float u = static_cast<float>(x) * inv + inv / 2.0f;
  const float v = static_cast<float>(y) * inv2pi + inv2pi / 2.0f;
  const float s = std::sqrt(-2.0f * std::log(u));
  a = std::sin(v) * s;
  b = std::cos(v) * s;
}

}  // namespace

void fill_initial_noise(std::uint64_t seed, std::span<float> out) {
  const std::uint64_t numel = out.size();
  if (numel == 0) return;
  constexpr std::uint64_t kBlock = 256, kMaxBlocks = 384, kUnroll = 4;
  const std::uint64_t blocks = std::min((numel + kBlock - 1) / kBlock, kMaxBlocks);
  const std::uint64_t threads = blocks * kBlock;
  const std::uint64_t stride = threads * kUnroll;
  const std::uint64_t rounded = ((numel - 1) / stride + 1) * stride;

  for (std::uint64_t t = 0; t < threads; ++t) {
    PhiloxState state{{0, 0, static_cast<std::uint32_t>(t), static_cast<std::uint32_t>(t >> 32)},
                      {static_cast<std::uint32_t>(seed), static_cast<std::uint32_t>(seed >> 32)}};
    for (std::uint64_t li = t; li < rounded; li += stride) {
      std::uint32_t r[4];
      state.next(r);
      float f[4];
      box_muller(r[0], r[1], f[0], f[1]);
      box_muller(r[2], r[3], f[2], f[3]);
      for (int ii = 0; ii < 4; ++ii) {
        const std::uint64_t element = li + threads * ii;
        if (element < numel) out[static_cast<std::size_t>(element)] = f[ii];
      }
    }
  }
}

}  // namespace zethus::wan22
