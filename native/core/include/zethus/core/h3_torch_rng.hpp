// PyTorch's CPU normal generator, for the numbers the H3 pipeline draws under a fixed seed: a picture's posterior sample (video_vae.py `encode_condition`:
// `torch.randn(mean.shape, generator=torch.Generator().manual_seed(42), dtype=torch.float32, device="cpu")`) and the job's noise tape (h3_hybrid.py
// `draw_initial_noise`: the conditioning pictures' noises, the video noise and the audio noise, one after the other from ONE generator seeded with the job's seed).
// The core draws them itself so that a job needs no Python process for them: the stream is the engine's own, value for value, up to the last digits of a float32
// `log`, `sin` and `cos`.
//
// What torch does for a contiguous float32 tensor of 16 values or more (ATen/native/cpu/DistributionTemplates.h `normal_fill`):
//   1. every element is first a uniform value: `(mt19937() & 0xFFFFFF) * 2^-24`, in element order (the generator is the standard 32-bit Mersenne twister
//      seeded with `seed & 0xFFFFFFFF`, the same stream as std::mt19937);
//   2. each run of sixteen is turned into normals in place by Box-Muller: for j in [0, 8), u1 = 1 - v[j], u2 = v[j + 8], radius = sqrt(-2 log u1),
//      theta = 2 pi u2, v[j] = radius cos(theta), v[j + 8] = radius sin(theta);
//   3. when the count is not a multiple of sixteen the LAST sixteen elements are drawn again from the generator (sixteen fresh uniforms, in element order,
//      continuing where step 1 stopped) and turned into normals the same way, so the final run overwrites the tail of the previous one.
// A draw therefore takes `count` values from the stream, and sixteen more when the count is not a multiple of sixteen: what follows a draw depends on its length,
// which is why the tape is drawn in the engine's order and with the engine's lengths.
// Torch's AVX2 build computes step 2 with its own vectorized `log` and `sincos` (avx_mathfun.h), which differ from the C library's in the last bits of a
// float32; that is the only difference, and the golden test says how far (native/tests/models/h3_video_vae_encoder_test.cpp: measured 2.4e-7).
//
// A tensor of fewer than 16 values takes torch's scalar path (a double-precision normal per element, with a cached second sample); no H3 draw is that short
// (a picture's grid is 24 channels of at least 2 x 2 cells, an audio draw is 32 channels of at least 2 frames), so it is refused here and not guessed at.
#pragma once

#include <cstdint>
#include <random>
#include <span>
#include <vector>

#include "zethus/runtime/result.hpp"

namespace zethus::h3 {

// `torch.Generator().manual_seed(seed)` on the CPU.
class TorchGenerator {
 public:
  explicit TorchGenerator(std::uint64_t seed);

  // The next `count` values of `torch.randn((count,), generator=g, dtype=torch.float32)`, which continue the generator where the last draw left it; `count` >= 16.
  Result<std::vector<float>> randn(std::uint64_t count);

 private:
  std::mt19937 engine_;
};

// The first `count` values of `torch.randn((count,), generator=Generator().manual_seed(seed), dtype=float32)` on the CPU; `count` >= 16.
Result<std::vector<float>> torch_randn_f32(std::uint64_t seed, std::uint64_t count);

// The job's initial noise as `draw_initial_noise(seed, geometry, condition_shapes)` makes it, with the layouts of the engine's own tensors and the leading axis of 1
// left out: the conditioning pictures' noises first (each `torch.randn((1, 24, 1, latent_h, latent_w))`), in presentation order (the first frame's, then the last
// frame's), then the video noise `(1, 24, latent_t, latent_h, latent_w)`, then the audio noise, drawn packed as `(audio_t * 2, 32)` and unpacked to
// `(1, 32, 2, audio_t)` (the engine's `unpack_audio_rows`).
struct NoiseTape {
  std::vector<std::vector<float>> conditions;  // each [24][1][latent_h][latent_w]
  std::vector<float> video;                    // [24][latent_t][latent_h][latent_w]
  std::vector<float> audio;                    // [32][2][audio_t]
};
inline constexpr std::uint32_t kVideoNoiseChannels = 24;
inline constexpr std::uint32_t kAudioNoiseChannels = 32;
Result<NoiseTape> draw_noise_tape(std::uint64_t seed, std::uint32_t latent_t, std::uint32_t latent_h, std::uint32_t latent_w, std::uint32_t audio_t,
                                  std::uint32_t condition_count);
// IPC 1.9: each conditioning picture's own latent grid, in presentation order (first, last, then the
// FastH3 references). The generator draws one normal tensor per picture, then the video and the audio
// from the same stream - so the reference draws lead the tape exactly as the engine's do.
Result<NoiseTape> draw_noise_tape_grids(std::uint64_t seed, std::uint32_t latent_t, std::uint32_t latent_h, std::uint32_t latent_w, std::uint32_t audio_t,
                                          std::span<const std::pair<std::uint32_t, std::uint32_t>> condition_grids);

}  // namespace zethus::h3
