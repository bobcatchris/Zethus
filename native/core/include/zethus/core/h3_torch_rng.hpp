// PyTorch's CPU normal generator, for the numbers the H3 pipeline draws under a fixed seed (the picture's posterior sample, video_vae.py `encode_condition`:
// `torch.randn(mean.shape, generator=torch.Generator().manual_seed(42), dtype=torch.float32, device="cpu")`). The core draws them itself so that a picture's
// latent needs no Python process: the stream is the engine's own, value for value, up to the last digits of a float32 `log`, `sin` and `cos`.
//
// What torch does for a contiguous float32 tensor of 16 values or more (ATen/native/cpu/DistributionTemplates.h `normal_fill`):
//   1. every element is first a uniform value: `(mt19937() & 0xFFFFFF) * 2^-24`, in element order (the generator is the standard 32-bit Mersenne twister
//      seeded with `seed & 0xFFFFFFFF`, the same stream as std::mt19937);
//   2. each run of sixteen is turned into normals in place by Box-Muller: for j in [0, 8), u1 = 1 - v[j], u2 = v[j + 8], radius = sqrt(-2 log u1),
//      theta = 2 pi u2, v[j] = radius cos(theta), v[j + 8] = radius sin(theta);
//   3. when the count is not a multiple of sixteen the LAST sixteen elements are drawn again from the generator (sixteen fresh uniforms, in element order,
//      continuing where step 1 stopped) and turned into normals the same way, so the final run overwrites the tail of the previous one.
// Torch's AVX2 build computes step 2 with its own vectorized `log` and `sincos` (avx_mathfun.h), which differ from the C library's in the last bits of a
// float32; that is the only difference, and the golden test says how far (native/tests/models/h3_video_vae_encoder_test.cpp: 1e-5 absolute).
//
// A tensor of fewer than 16 values takes torch's scalar path (a double-precision normal per element, with a cached second sample); no H3 draw is that short
// (a picture's grid is 24 channels of at least 2 x 2 cells), so it is refused here and not guessed at.
#pragma once

#include <cstdint>
#include <vector>

#include "zethus/runtime/result.hpp"

namespace zethus::h3 {

// The first `count` values of `torch.randn((count,), generator=Generator().manual_seed(seed), dtype=float32)` on the CPU; `count` >= 16.
Result<std::vector<float>> torch_randn_f32(std::uint64_t seed, std::uint64_t count);

}  // namespace zethus::h3
