// What the CUDA plugin's cuBLAS GEMM runner delivers on the card, by element type and shape: a measurement, printed, not a gate. The numbers
// are this machine's (one RTX 5070 Ti, shared with the desktop, driver and toolkit in the receipt) and say nothing about another part of the
// 5000 series; they are what a block's linear layers cost on the plugin's own path, so a kernel written next to them (the convolution, the
// attention) can be set against what the library reaches on the same silicon.
//
// The shapes are the ones the distilled LTX 2.5 route runs (the video stream is 4096 wide: a stage-1 step carries about 936 tokens at 832x480x65
// frames, a stage-2 step about 3744; the feed-forward is 4x), the batched product of composed attention (one head's scores), and large squares
// for the peak. Each case is timed as the best of three trials of back-to-back runs followed by one synchronize.
//
// Skipped (exit 77) unless the lease-gated runner exports ZETHUS_GPU_LEASE_HELD=1. The only check is that a supported product runs and the
// rate is a number (a lower bound of 1 TFLOPS, which catches a runner that fell onto a reference path).
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <vector>

#include "zethus/abi/backend.h"
#include "zethus/core/backend_host.hpp"
#include "zt_test.hpp"

using namespace zethus;

namespace {

using Clock = std::chrono::steady_clock;

struct Device {
  host::Plugin plugin;
  host::Context ctx;
  static host::Plugin load() {
    Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "cuda"));
    if (!plugin) ZT_SKIP("no CUDA plugin in " + std::string(ZETHUS_BIN_DIR) + ": " + plugin.error().message);
    return std::move(plugin).value();
  }
  static host::Context make(const host::Plugin& plugin) {
    Result<host::Context> created = plugin.create_context(0);
    if (!created) ZT_SKIP("the CUDA plugin made no context: " + created.error().message);
    return std::move(created).value();
  }
  Device() : plugin(load()), ctx(make(plugin)) {}
};

std::size_t element_bytes(zethus_dtype t) {
  switch (t) {
    case ZETHUS_DTYPE_F32:
    case ZETHUS_DTYPE_I32:
      return 4;
    case ZETHUS_DTYPE_F16:
    case ZETHUS_DTYPE_BF16:
      return 2;
    default:
      return 1;
  }
}

// float -> binary16 for the normal range only (the values below are in [0.25, 1.25), far from the subnormals and the top).
std::uint16_t to_half(float v) {
  std::uint32_t bits;
  std::memcpy(&bits, &v, 4);
  const std::uint32_t sign = (bits >> 16) & 0x8000u;
  const std::int32_t exponent = static_cast<std::int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  const std::uint32_t mantissa = (bits >> 13) & 0x3FFu;
  return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exponent) << 10) | mantissa);
}

// Random values of the type, finite and of ordinary magnitude (all-equal or all-zero data would let the card clock higher than it does on
// real tensors, which overstates every rate).
std::vector<std::uint8_t> synthetic_values(zethus_dtype type, std::size_t count, std::uint64_t seed) {
  std::vector<std::uint8_t> out(count * element_bytes(type));
  std::uint64_t state = seed * 0x9E3779B97F4A7C15ull + 1;
  const auto next = [&]() {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return state * 0x2545F4914F6CDD1Dull;
  };
  for (std::size_t i = 0; i < count; ++i) {
    const std::uint64_t r = next();
    const float v = 0.25f + static_cast<float>(r >> 40) / static_cast<float>(1ull << 24);  // [0.25, 1.25)
    switch (type) {
      case ZETHUS_DTYPE_F32: {
        std::memcpy(&out[i * 4], &v, 4);
        break;
      }
      case ZETHUS_DTYPE_BF16: {
        std::uint32_t bits;
        std::memcpy(&bits, &v, 4);
        const std::uint16_t half = static_cast<std::uint16_t>(bits >> 16);
        std::memcpy(&out[i * 2], &half, 2);
        break;
      }
      case ZETHUS_DTYPE_F16: {
        const std::uint16_t half = to_half(v);
        std::memcpy(&out[i * 2], &half, 2);
        break;
      }
      default:
        out[i] = static_cast<std::uint8_t>(r >> 56);
        break;
    }
  }
  return out;
}

struct Case {
  const char* label;
  zethus_dtype a, b, c, compute;
  std::int64_t m, n, k, batch;
};

// A[m, k] x W[n, k]^T -> C[m, n], per batch entry: the layout of a linear layer's weights.
zethus_gemm_desc describe(const Case& c) {
  zethus_gemm_desc d = host::make_gemm_desc();
  d.m = c.m;
  d.n = c.n;
  d.k = c.k;
  d.batch = c.batch;
  d.trans_b = ZETHUS_TRANS_TRANSPOSE;
  d.a_type = c.a;
  d.b_type = c.b;
  d.c_type = c.c;
  d.compute_type = c.compute;
  d.lda = c.k;
  d.ldb = c.k;
  d.ldc = c.n;
  d.stride_a = c.m * c.k;
  d.stride_b = c.n * c.k;
  d.stride_c = c.m * c.n;
  d.alpha = 1.0;
  d.beta = 0.0;
  d.implementation = "cublas_gemm_ex";
  return d;
}

}  // namespace

ZT_TEST(cuda_gemm_bench, what_the_runner_reaches_by_type_and_shape) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  Device dev;
  const auto info = dev.ctx.info();
  ZT_REQUIRE_OK(info);
  std::printf("  device: %s (%s)\n", info.value().device_name.c_str(), info.value().architecture.c_str());

  constexpr zethus_dtype BF = ZETHUS_DTYPE_BF16, F16 = ZETHUS_DTYPE_F16, F32 = ZETHUS_DTYPE_F32, I8 = ZETHUS_DTYPE_I8, I32 = ZETHUS_DTYPE_I32;
  const Case cases[] = {
      {"bf16 linear, stage-1 step (936 tokens, 4096 -> 4096)", BF, BF, BF, F32, 936, 4096, 4096, 1},
      {"bf16 linear, stage-2 step (3744 tokens, 4096 -> 4096)", BF, BF, BF, F32, 3744, 4096, 4096, 1},
      {"bf16 feed-forward up (3744 tokens, 4096 -> 16384)", BF, BF, BF, F32, 3744, 16384, 4096, 1},
      {"bf16 feed-forward down (3744 tokens, 16384 -> 4096)", BF, BF, BF, F32, 3744, 4096, 16384, 1},
      {"bf16 attention scores (32 heads, 3744 x 3744, head 128)", BF, BF, BF, F32, 3744, 3744, 128, 32},
      {"bf16 attention values (32 heads, 3744 x 128, over 3744)", BF, BF, BF, F32, 3744, 128, 3744, 32},
      {"bf16 square 8192", BF, BF, BF, F32, 8192, 8192, 8192, 1},
      {"f16 square 8192 (f32 accumulate)", F16, F16, F16, F32, 8192, 8192, 8192, 1},
      {"int8 square 8192 (int32 out)", I8, I8, I32, I32, 8192, 8192, 8192, 1},
      {"int8 linear (3744 tokens, 4096 -> 4096)", I8, I8, I32, I32, 3744, 4096, 4096, 1},
      // The same layers as the W8A8 path of the LTX stages runs them (the int8 product into int32 sums, which DEQUANT_ACC then scales): whole, and in the
      // chunks of rows that ZETHUS_LTX_INT8_CHUNK_ROWS cuts a product into (1024 by default), so that what the chunk costs in rate is on the page.
      {"int8 linear, stage-1 step (936 tokens, 4096 -> 4096)", I8, I8, I32, I32, 936, 4096, 4096, 1},
      {"int8 feed-forward up (3744 tokens, 4096 -> 16384)", I8, I8, I32, I32, 3744, 16384, 4096, 1},
      {"int8 feed-forward down (3744 tokens, 16384 -> 4096)", I8, I8, I32, I32, 3744, 4096, 16384, 1},
      {"int8 feed-forward up, 1024-row chunk (1024 tokens, 4096 -> 16384)", I8, I8, I32, I32, 1024, 16384, 4096, 1},
      {"int8 feed-forward up, 512-row chunk (512 tokens, 4096 -> 16384)", I8, I8, I32, I32, 512, 16384, 4096, 1},
      {"int8 feed-forward down, 1024-row chunk (1024 tokens, 16384 -> 4096)", I8, I8, I32, I32, 1024, 4096, 16384, 1},
      {"int8 feed-forward up (6656 tokens, 4096 -> 16384)", I8, I8, I32, I32, 6656, 16384, 4096, 1},
      {"bf16 feed-forward up (6656 tokens, 4096 -> 16384)", BF, BF, BF, F32, 6656, 16384, 4096, 1},
      {"bf16 feed-forward down (6656 tokens, 16384 -> 4096)", BF, BF, BF, F32, 6656, 4096, 16384, 1},
      {"int8 feed-forward down (6656 tokens, 16384 -> 4096)", I8, I8, I32, I32, 6656, 4096, 16384, 1},
      {"f32 square 4096", F32, F32, F32, F32, 4096, 4096, 4096, 1},
  };

  for (const Case& c : cases) {
    const zethus_gemm_desc desc = describe(c);
    if (!dev.plugin.gemm_check(desc).ok()) {
      std::printf("  %-62s not supported by the runner\n", c.label);
      continue;
    }
    const std::size_t a_n = static_cast<std::size_t>(c.m * c.k * c.batch), b_n = static_cast<std::size_t>(c.n * c.k * c.batch);
    const std::size_t c_n = static_cast<std::size_t>(c.m * c.n * c.batch);
    const std::vector<std::uint8_t> a_data = synthetic_values(c.a, a_n, 11), b_data = synthetic_values(c.b, b_n, 12);
    Result<host::Buffer> a = dev.ctx.allocate(a_data.size()), b = dev.ctx.allocate(b_data.size()),
                         out = dev.ctx.allocate(c_n * element_bytes(c.c));
    ZT_REQUIRE_OK(a);
    ZT_REQUIRE_OK(b);
    ZT_REQUIRE_OK(out);
    ZT_REQUIRE_OK(dev.ctx.upload(a.value(), 0, std::as_bytes(std::span<const std::uint8_t>(a_data))));
    ZT_REQUIRE_OK(dev.ctx.upload(b.value(), 0, std::as_bytes(std::span<const std::uint8_t>(b_data))));
    const double flops = 2.0 * static_cast<double>(c.m) * static_cast<double>(c.n) * static_cast<double>(c.k) * static_cast<double>(c.batch);
    const auto run = [&]() {
      Result<host::GemmRunReport> r = dev.ctx.gemm(desc, {&a.value(), 0}, {&b.value(), 0}, {&out.value(), 0});
      ZT_REQUIRE_OK(r);
    };
    for (int i = 0; i < 3; ++i) run();  // library handle, heuristics, the first launches
    ZT_REQUIRE_OK(dev.ctx.synchronize());
    // About 0.4 s per trial, however big the product.
    int iters = 1;
    {
      const auto began = Clock::now();
      run();
      ZT_REQUIRE_OK(dev.ctx.synchronize());
      const double one = std::chrono::duration<double>(Clock::now() - began).count();
      iters = std::max(3, std::min(2000, static_cast<int>(0.4 / std::max(one, 1e-5))));
    }
    double best = 1e30;
    for (int trial = 0; trial < 3; ++trial) {
      const auto began = Clock::now();
      for (int i = 0; i < iters; ++i) run();
      ZT_REQUIRE_OK(dev.ctx.synchronize());
      best = std::min(best, std::chrono::duration<double>(Clock::now() - began).count() / iters);
    }
    const double tflops = flops / best / 1e12;
    std::printf("  %-62s %8.3f ms  %7.1f %s\n", c.label, best * 1e3, tflops, (c.a == I8) ? "TOPS" : "TFLOPS");
    ZT_CHECK(tflops > 1.0);
  }
}
