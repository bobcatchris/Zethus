#pragma once

#include <cstdint>
#include <span>

namespace zethus::wan22 {

// The initial latent noise as the legacy engine's stream, not merely a seeded Gaussian of our own.
//
// The legacy pipeline draws exactly one torch.randn(numel, float32, device=cuda,
// generator=torch.Generator(device=cuda).manual_seed(seed)) (backend/engine/models/wan/
// any2video.cpp:1711) and consumes it as x_T, so the family's golden gate (final latents within
// 1e-4 of legacy) is unreachable unless the native noise is the same stream. This is a host port
// of that stream: Philox4_32-10 through curand's normal4 (two Box-Muller pairs per round), laid
// out the way the generator's kernel writes it - 256-thread blocks, one block per 256 elements
// capped at 384 blocks (96 CUs x 4 blocks on the RX 7900 XTX), thread t's round r supplying
// elements t + threads*(4r + ii).
//
// The layout and stream were fixed empirically against native/tests/data/wan22_noise_golden.json,
// captured from the production wheel (torch 2.12.0a0+rocm7.13) under the GPU lease: every pinned
// element agrees, with the residual - a float ulp here and there - being the device's fast
// sin/cos, which a host cannot reproduce bit for bit. The replay test states the measured bound.
void fill_initial_noise(std::uint64_t seed, std::span<float> out);

}  // namespace zethus::wan22
