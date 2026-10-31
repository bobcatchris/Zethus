// What the card's bf16 GEMM does at the shapes an LTX 2.5 block runs, and what a block's weights
// cost to move: the numbers the GGUF design's performance model stands on (the Q6_K blocks cross
// PCIe once per forward unless resident, DEQUANT_Q6_K expands them on the device, and every linear
// is then the same rocBLAS bf16 product the int8 route runs).
//
// A benchmark, not a conformance test: it asserts nothing about speed, it prints a table. The
// shapes are the 22B block's: attention and output layers [4096, 4096], the feed-forward
// [16384, 4096] and [4096, 16384], at the two token counts of a two-stage 832x512 17-frame job
// (312 tokens in stage 1, 1,248 in stage 2). The copy is one block of Q6_K transformer weights
// (317 MB), the unit the stream-ahead path uploads.
//
// Skipped without a GPU lease. ZETHUS_BENCH_SECONDS (how long each case runs, default 1.5) and
// ZETHUS_BENCH_DATA=none (leave the operands as allocated; the default fills them, because a card
// at its power limit clocks down on data that does not toggle) tune it.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zt_test.hpp"

namespace {

namespace fs = std::filesystem;
using zethus::host::BufferRef;

fs::path plugin_dir() {
  const char* env = std::getenv("ZETHUS_PLUGIN_DIR");
  if (env != nullptr && *env != '\0') return fs::path(env);
  return fs::path(ZETHUS_BIN_DIR);
}

void fill_random(zethus::host::Context& ctx, const zethus::host::Buffer& buffer, std::uint64_t bytes, std::uint64_t seed) {
  constexpr std::uint64_t kChunk = 64ull << 20;
  std::vector<std::byte> chunk(static_cast<std::size_t>(std::min<std::uint64_t>(kChunk, bytes)));
  std::uint64_t state = seed * 0x9E3779B97F4A7C15ull + 0x1234567ull;
  auto next = [&state]() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
  };
  for (std::uint64_t at = 0; at < bytes; at += chunk.size()) {
    const std::uint64_t n = std::min<std::uint64_t>(chunk.size(), bytes - at);
    for (std::uint64_t i = 0; i + 1 < n; i += 2) {
      const std::uint64_t r = next();
      const std::uint16_t bits = static_cast<std::uint16_t>(((r & 1u) << 15) | ((126u + ((r >> 1) & 7u)) << 7) | ((r >> 8) & 0x7Fu));
      chunk[static_cast<std::size_t>(i)] = static_cast<std::byte>(bits & 0xFFu);
      chunk[static_cast<std::size_t>(i + 1)] = static_cast<std::byte>(bits >> 8);
    }
    ZT_REQUIRE_OK(ctx.upload(buffer, at, std::span<const std::byte>(chunk.data(), static_cast<std::size_t>(n))));
  }
}

}  // namespace

ZT_TEST(hip_ltx_gemm_bench, the_bf16_gemm_at_ltx_block_shapes_and_the_block_upload) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  zethus::Result<zethus::host::Plugin> loaded = zethus::host::Plugin::load(zethus::host::plugin_path(plugin_dir(), "hip"));
  if (!loaded) ZT_SKIP("no HIP plugin in " + plugin_dir().string());
  zethus::Result<zethus::host::Context> created = loaded.value().create_context(0);
  ZT_REQUIRE_OK(created);
  zethus::host::Context ctx = std::move(created).value();

  const char* seconds_env = std::getenv("ZETHUS_BENCH_SECONDS");
  const double run_seconds = seconds_env != nullptr && *seconds_env != '\0' ? std::atof(seconds_env) : 1.5;
  const char* data_env = std::getenv("ZETHUS_BENCH_DATA");
  const bool random_data = data_env == nullptr || std::string(data_env) != "none";

  struct Shape {
    const char* name;
    std::int64_t n, k;  // the weight is [n, k], handed over transposed as the checkpoint holds it
  };
  const Shape shapes[] = {{"attn/out  n=4096  k=4096", 4096, 4096},
                          {"ff up     n=16384 k=4096", 16384, 4096},
                          {"ff down   n=4096  k=16384", 4096, 16384}};
  const std::int64_t token_counts[] = {312, 1248};

  for (const std::int64_t m : token_counts) {
    double forward_seconds = 0.0;  // one block of the 48, video stream only, GEMMs alone
    for (const Shape& s : shapes) {
      zethus::Result<zethus::host::Buffer> a = ctx.allocate(static_cast<std::uint64_t>(m * s.k) * 2);
      zethus::Result<zethus::host::Buffer> b = ctx.allocate(static_cast<std::uint64_t>(s.n * s.k) * 2);
      zethus::Result<zethus::host::Buffer> c = ctx.allocate(static_cast<std::uint64_t>(m * s.n) * 2);
      ZT_REQUIRE_OK(a);
      ZT_REQUIRE_OK(b);
      ZT_REQUIRE_OK(c);
      if (random_data) {
        fill_random(ctx, a.value(), static_cast<std::uint64_t>(m * s.k) * 2, 1);
        fill_random(ctx, b.value(), static_cast<std::uint64_t>(s.n * s.k) * 2, 7);
      }
      zethus_gemm_desc d = zethus::host::make_gemm_desc();
      d.m = m;
      d.n = s.n;
      d.k = s.k;
      d.batch = 1;
      d.trans_b = ZETHUS_TRANS_TRANSPOSE;
      d.a_type = ZETHUS_DTYPE_BF16;
      d.b_type = ZETHUS_DTYPE_BF16;
      d.c_type = ZETHUS_DTYPE_BF16;
      d.compute_type = ZETHUS_DTYPE_F32;
      d.lda = s.k;
      d.ldb = s.k;
      d.ldc = s.n;
      d.alpha = 1.0;
      d.beta = 0.0;
      const BufferRef ra{&a.value(), 0}, rb{&b.value(), 0}, rc{&c.value(), 0};
      ZT_REQUIRE_OK(ctx.gemm(d, ra, rb, rc));
      ZT_REQUIRE_OK(ctx.synchronize());
      const auto t0 = std::chrono::steady_clock::now();
      int iterations = 0;
      do {
        for (int i = 0; i < 4; ++i) ZT_REQUIRE_OK(ctx.gemm(d, ra, rb, rc));
        iterations += 4;
        ZT_REQUIRE_OK(ctx.synchronize());
      } while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < run_seconds);
      const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iterations;
      const double tflops = 2.0 * static_cast<double>(m) * static_cast<double>(s.n) * static_cast<double>(s.k) / seconds / 1e12;
      std::printf("    m=%-5lld %-26s %8.3f ms %7.1f TFLOP/s\n", static_cast<long long>(m), s.name, seconds * 1e3, tflops);
      // a block runs 8 of the first (q,k,v,out of two attentions), one of each feed-forward shape
      if (s.n == 4096 && s.k == 4096) forward_seconds += 8 * seconds;
      if (s.n == 16384) forward_seconds += seconds;
      if (s.n == 4096 && s.k == 16384) forward_seconds += seconds;
    }
    std::printf("    m=%-5lld one video block's linears alone: %.2f ms (48 blocks: %.2f s of one forward)\n",
                static_cast<long long>(m), forward_seconds * 1e3, forward_seconds * 48.0);
  }

  // The upload ceiling the stream-ahead design lives under: one block of Q6_K weights, 317 MB.
  {
    constexpr std::uint64_t kBlockBytes = 317ull << 20;
    zethus::Result<zethus::host::Buffer> dst = ctx.allocate(kBlockBytes);
    ZT_REQUIRE_OK(dst);
    std::vector<std::byte> host_bytes(static_cast<std::size_t>(kBlockBytes), std::byte{0x5A});
    ZT_REQUIRE_OK(ctx.upload(dst.value(), 0, std::span<const std::byte>(host_bytes)));
    ZT_REQUIRE_OK(ctx.synchronize());
    const auto t0 = std::chrono::steady_clock::now();
    int iterations = 0;
    do {
      ZT_REQUIRE_OK(ctx.upload(dst.value(), 0, std::span<const std::byte>(host_bytes)));
      ++iterations;
      ZT_REQUIRE_OK(ctx.synchronize());
    } while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < run_seconds);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iterations;
    std::printf("    host->device, one Q6_K block (317 MiB): %.1f ms (%.2f GB/s)\n", seconds * 1e3,
                static_cast<double>(kBlockBytes) / seconds / 1e9);
  }
}
