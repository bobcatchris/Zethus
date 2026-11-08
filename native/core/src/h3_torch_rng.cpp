#include "zethus/core/h3_torch_rng.hpp"

#include <cmath>
#include <random>

#include "zethus/runtime/strutil.hpp"

namespace zethus::h3 {
namespace {

// Step 1: a uniform in [0, 1) from 24 bits of the generator, as torch's uniform_real_distribution<float>.
float uniform24(std::mt19937& generator) noexcept {
  return static_cast<float>(generator() & 0xFFFFFFu) * (1.0F / 16777216.0F);
}

// Step 2: sixteen uniforms to sixteen normals, in place (torch's normal_fill_16 with mean 0 and std 1).
void box_muller16(float* v) noexcept {
  constexpr float kTwoPi = static_cast<float>(2.0 * 3.14159265358979323846);
  for (int j = 0; j < 8; ++j) {
    const float u1 = 1.0F - v[j];
    const float u2 = v[j + 8];
    const float radius = std::sqrt(-2.0F * std::log(u1));
    const float theta = kTwoPi * u2;
    v[j] = radius * std::cos(theta);
    v[j + 8] = radius * std::sin(theta);
  }
}

}  // namespace

Result<std::vector<float>> torch_randn_f32(std::uint64_t seed, std::uint64_t count) {
  if (count < 16U) {
    return make_error(Errc::Unsupported, strf("torch_randn_f32: %llu values is under 16, where torch draws one double-precision normal at a time; no H3 draw is that short",
                                              static_cast<unsigned long long>(count)));
  }
  constexpr std::uint64_t kLargest = std::uint64_t{1} << 32;
  if (count > kLargest) return make_error(Errc::InvalidArgument, strf("torch_randn_f32: %llu values is more than this generator is used for", static_cast<unsigned long long>(count)));
  std::mt19937 generator(static_cast<std::uint32_t>(seed & 0xFFFFFFFFu));
  std::vector<float> values(static_cast<std::size_t>(count));
  for (float& v : values) v = uniform24(generator);
  for (std::size_t i = 0; i + 16U <= values.size(); i += 16U) box_muller16(values.data() + i);
  if (values.size() % 16U != 0U) {
    float* tail = values.data() + values.size() - 16U;
    for (int i = 0; i < 16; ++i) tail[i] = uniform24(generator);
    box_muller16(tail);
  }
  return values;
}

}  // namespace zethus::h3
