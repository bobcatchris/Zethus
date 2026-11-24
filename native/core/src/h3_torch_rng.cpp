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

TorchGenerator::TorchGenerator(std::uint64_t seed) : engine_(static_cast<std::uint32_t>(seed & 0xFFFFFFFFu)) {}

Result<std::vector<float>> TorchGenerator::randn(std::uint64_t count) {
  if (count < 16U) {
    return make_error(Errc::Unsupported, strf("torch randn: %llu values is under 16, where torch draws one double-precision normal at a time; no H3 draw is that short",
                                              static_cast<unsigned long long>(count)));
  }
  constexpr std::uint64_t kLargest = std::uint64_t{1} << 32;
  if (count > kLargest) return make_error(Errc::InvalidArgument, strf("torch randn: %llu values is more than this generator is used for", static_cast<unsigned long long>(count)));
  std::vector<float> values(static_cast<std::size_t>(count));
  for (float& v : values) v = uniform24(engine_);
  for (std::size_t i = 0; i + 16U <= values.size(); i += 16U) box_muller16(values.data() + i);
  if (values.size() % 16U != 0U) {
    float* tail = values.data() + values.size() - 16U;
    for (int i = 0; i < 16; ++i) tail[i] = uniform24(engine_);
    box_muller16(tail);
  }
  return values;
}

Result<std::vector<float>> torch_randn_f32(std::uint64_t seed, std::uint64_t count) { return TorchGenerator(seed).randn(count); }

Result<NoiseTape> draw_noise_tape_grids(std::uint64_t seed, std::uint32_t latent_t, std::uint32_t latent_h, std::uint32_t latent_w, std::uint32_t audio_t,
                                          std::span<const std::pair<std::uint32_t, std::uint32_t>> condition_grids) {
  if (latent_t == 0U || latent_h == 0U || latent_w == 0U || audio_t == 0U) {
    return make_error(Errc::InvalidArgument, strf("noise tape: a grid of %u x %u x %u latents and %u audio frames has nothing to draw", latent_t, latent_h, latent_w, audio_t));
  }
  if (condition_grids.size() > 11U) return make_error(Errc::InvalidArgument, strf("noise tape: %zu conditioning pictures (at most two clip pictures and nine references)", condition_grids.size()));
  TorchGenerator generator(seed);
  NoiseTape tape;
  const std::uint64_t cell_count = static_cast<std::uint64_t>(latent_h) * latent_w;
  for (const auto& [h, w] : condition_grids) {
    if (h == 0 || w == 0) return make_error(Errc::InvalidArgument, "noise tape: a conditioning picture has an empty latent grid");
    Result<std::vector<float>> draw = generator.randn(kVideoNoiseChannels * std::uint64_t{h} * w);
    if (!draw) return std::move(draw).take_error();
    tape.conditions.push_back(std::move(draw).value());
  }
  Result<std::vector<float>> video = generator.randn(kVideoNoiseChannels * static_cast<std::uint64_t>(latent_t) * cell_count);
  if (!video) return std::move(video).take_error();
  tape.video = std::move(video).value();
  // the packed draw (audio_t * 2, 32) -> [32][2][audio_t]: stereo plane s, frame t, channel c of the packed rows is element (s * audio_t + t) * 32 + c
  Result<std::vector<float>> packed = generator.randn(static_cast<std::uint64_t>(audio_t) * 2U * kAudioNoiseChannels);
  if (!packed) return std::move(packed).take_error();
  tape.audio.resize(packed.value().size());
  for (std::uint32_t c = 0; c < kAudioNoiseChannels; ++c) {
    for (std::uint32_t s = 0; s < 2U; ++s) {
      for (std::uint32_t t = 0; t < audio_t; ++t) {
        tape.audio[(static_cast<std::size_t>(c) * 2U + s) * audio_t + t] = packed.value()[(static_cast<std::size_t>(s) * audio_t + t) * kAudioNoiseChannels + c];
      }
    }
  }
  return tape;
}

Result<NoiseTape> draw_noise_tape(std::uint64_t seed, std::uint32_t latent_t, std::uint32_t latent_h, std::uint32_t latent_w, std::uint32_t audio_t,
                                  std::uint32_t condition_count) {
  std::vector<std::pair<std::uint32_t, std::uint32_t>> grids(condition_count, {latent_h, latent_w});
  return draw_noise_tape_grids(seed, latent_t, latent_h, latent_w, audio_t, grids);
}

}  // namespace zethus::h3
