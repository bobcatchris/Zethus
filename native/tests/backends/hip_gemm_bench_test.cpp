// What the card's GEMM implementations do at the shapes FastH3 Omni runs (Z-148), measured through the C ABI as the pipeline calls them.
//
// A benchmark, not a conformance test: it asserts nothing about speed, it prints a table. It exists because the step time of the native FastH3 is
// GEMM-bound (886 TFLOP a step), and the legacy engine's own int8 path (int8 activations and weights on WMMA) is the number to beat; the question
// it answers is what each implementation reaches on the 7900 XTX for bfloat16, for int8 into int32, and for the bfloat16 product that keeps a float32
// accumulator (what an int8-exact emulation would need).
//
// Skipped without a GPU lease. ZETHUS_BENCH_IMPLS (comma separated implementation names; default "rocblas_gemm_ex,hipblas_gemm_ex") and
// ZETHUS_BENCH_ROWS (default 20904, the baseline job's packed rows) tune it; ZETHUS_BENCH_ONLY (a variant-name fragment such as "int8"),
// ZETHUS_BENCH_SECONDS (how long each case runs, default 1.5), ZETHUS_BENCH_DATA=none (leave the operands as allocated; the default fills them with
// random values, because a card at its power limit clocks down on data that toggles and a GEMM on zeros flatters it) and ZETHUS_BENCH_LAYOUT=nn
// (the weight handed over as [k, n] instead of the checkpoint's [n, k]) are the rest.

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

zethus::host::Plugin load_plugin(const char* name) {
  zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(plugin_dir(), name));
  if (!plugin) {
    if (plugin.error().code == zethus::Errc::Version) {
      ZT_SKIP(std::string("the ") + name + " plugin in " + plugin_dir().string() + " was built for another ABI revision (" + plugin.error().message + ")");
    }
    zt::fatal(__FILE__, __LINE__, std::string("loading the ") + name + " plugin failed: " + zt::error_text(plugin));
  }
  return std::move(plugin).value();
}

std::vector<std::string> split(const std::string& text) {
  std::vector<std::string> out;
  std::size_t begin = 0;
  while (begin <= text.size()) {
    const std::size_t end = text.find(',', begin);
    out.push_back(text.substr(begin, end == std::string::npos ? std::string::npos : end - begin));
    if (end == std::string::npos) break;
    begin = end + 1;
  }
  return out;
}

struct Variant {
  const char* name;
  zethus_dtype a, b, c, compute;
  std::uint64_t a_bytes, b_bytes, c_bytes;  // element sizes
};

struct Shape {
  const char* name;
  std::int64_t n, k;
};

// Operand contents. A card clocks down under the power limit in proportion to how much its multipliers toggle, so a GEMM on zeros (what a fresh
// allocation often holds) runs faster than the same GEMM on real data; the table is only worth reading on values that look like the job's.
// int8 gets uniform bytes in [-127, 127]; bf16 gets finite values of magnitude 0.5 to 8 with random signs and mantissas.
void fill_random(zethus::host::Context& ctx, const zethus::host::Buffer& buffer, std::uint64_t bytes, bool is_int8, std::uint64_t seed) {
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
    if (is_int8) {
      for (std::uint64_t i = 0; i < n; ++i) chunk[static_cast<std::size_t>(i)] = static_cast<std::byte>(static_cast<std::int8_t>(static_cast<int>(next() % 255) - 127));
    } else {
      for (std::uint64_t i = 0; i + 1 < n; i += 2) {
        const std::uint64_t r = next();
        const std::uint16_t bits = static_cast<std::uint16_t>(((r & 1u) << 15) | ((126u + ((r >> 1) & 7u)) << 7) | ((r >> 8) & 0x7Fu));
        chunk[static_cast<std::size_t>(i)] = static_cast<std::byte>(bits & 0xFFu);
        chunk[static_cast<std::size_t>(i + 1)] = static_cast<std::byte>(bits >> 8);
      }
    }
    ZT_REQUIRE_OK(ctx.upload(buffer, at, std::span<const std::byte>(chunk.data(), static_cast<std::size_t>(n))));
  }
}

}  // namespace

ZT_TEST(hip_gemm_bench, the_gemm_implementations_at_the_shapes_fasth3_runs) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  zethus::host::Plugin plugin = load_plugin("hip");
  zethus::Result<zethus::host::Context> created = plugin.create_context(0);
  ZT_REQUIRE_OK(created);
  zethus::host::Context ctx = std::move(created).value();

  const char* rows_env = std::getenv("ZETHUS_BENCH_ROWS");
  const std::int64_t m = rows_env != nullptr && *rows_env != '\0' ? std::atoll(rows_env) : 20904;
  const char* impls_env = std::getenv("ZETHUS_BENCH_IMPLS");
  const std::vector<std::string> impls = split(impls_env != nullptr && *impls_env != '\0' ? impls_env : "rocblas_gemm_ex,hipblas_gemm_ex");
  // ZETHUS_BENCH_ONLY: only the variants whose name contains this text (the float32-output bf16 product is slow and is not what any pipeline runs);
  // ZETHUS_BENCH_DATA=none leaves the operands as allocated; ZETHUS_BENCH_SECONDS is how long each case runs (the power limit shows over time, not in
  // four calls); ZETHUS_BENCH_LAYOUT=nn passes the weight as [k, n] instead of the checkpoint's [n, k].
  const char* only_env = std::getenv("ZETHUS_BENCH_ONLY");
  const std::string only = only_env != nullptr ? only_env : "";
  const char* data_env = std::getenv("ZETHUS_BENCH_DATA");
  const bool random_data = data_env == nullptr || std::string(data_env) != "none";
  const char* seconds_env = std::getenv("ZETHUS_BENCH_SECONDS");
  const double run_seconds = seconds_env != nullptr && *seconds_env != '\0' ? std::atof(seconds_env) : 1.5;
  const char* layout_env = std::getenv("ZETHUS_BENCH_LAYOUT");
  const bool weight_as_is = layout_env != nullptr && std::string(layout_env) == "nn";

  const Variant variants[] = {
      {"bf16 -> bf16 (f32 accumulate)", ZETHUS_DTYPE_BF16, ZETHUS_DTYPE_BF16, ZETHUS_DTYPE_BF16, ZETHUS_DTYPE_F32, 2, 2, 2},
      {"bf16 -> f32  (f32 accumulate)", ZETHUS_DTYPE_BF16, ZETHUS_DTYPE_BF16, ZETHUS_DTYPE_F32, ZETHUS_DTYPE_F32, 2, 2, 4},
      {"int8 -> int32", ZETHUS_DTYPE_I8, ZETHUS_DTYPE_I8, ZETHUS_DTYPE_I32, ZETHUS_DTYPE_I32, 1, 1, 4},
  };
  // How many of each a FastH3 block runs: qkv (3) and the gate (1) are n = 7168, fc1 (2) is n = 14336, out (1) and fc2 (1) end at the hidden width.
  const Shape shapes[] = {{"qkv+gate  n=7168  k=5376", 7168, 5376},
                          {"fc1 half  n=14336 k=5376", 14336, 5376},
                          {"out       n=5376  k=7168", 5376, 7168},
                          {"fc2       n=5376  k=14336", 5376, 14336}};
  const double per_step_calls[] = {200, 100, 50, 50};

  std::printf("    rows m = %lld\n", static_cast<long long>(m));
  for (const std::string& impl : impls) {
    for (const Variant& v : variants) {
      if (!only.empty() && std::string(v.name).find(only) == std::string::npos) continue;
      double step_seconds = 0.0;
      bool all_ok = true;
      for (std::size_t si = 0; si < 4; ++si) {
        const Shape& s = shapes[si];
        zethus::Result<zethus::host::Buffer> a = ctx.allocate(static_cast<std::uint64_t>(m * s.k) * v.a_bytes);
        zethus::Result<zethus::host::Buffer> b = ctx.allocate(static_cast<std::uint64_t>(s.n * s.k) * v.b_bytes);
        zethus::Result<zethus::host::Buffer> c = ctx.allocate(static_cast<std::uint64_t>(m * s.n) * v.c_bytes);
        ZT_REQUIRE_OK(a);
        ZT_REQUIRE_OK(b);
        ZT_REQUIRE_OK(c);
        if (random_data) {
          const bool is_int8 = v.a == ZETHUS_DTYPE_I8;
          fill_random(ctx, a.value(), static_cast<std::uint64_t>(m * s.k) * v.a_bytes, is_int8, 1 + si);
          fill_random(ctx, b.value(), static_cast<std::uint64_t>(s.n * s.k) * v.b_bytes, is_int8, 101 + si);
        }
        zethus_gemm_desc d = zethus::host::make_gemm_desc();
        d.m = m;
        d.n = s.n;
        d.k = s.k;
        d.batch = 1;
        d.trans_b = weight_as_is ? ZETHUS_TRANS_NONE : ZETHUS_TRANS_TRANSPOSE;
        d.a_type = v.a;
        d.b_type = v.b;
        d.c_type = v.c;
        d.compute_type = v.compute;
        d.lda = s.k;
        d.ldb = weight_as_is ? s.n : s.k;
        d.ldc = s.n;
        d.alpha = 1.0;
        d.beta = 0.0;
        d.implementation = impl.c_str();
        const BufferRef ra{&a.value(), 0}, rb{&b.value(), 0}, rc{&c.value(), 0};
        auto first = ctx.gemm(d, ra, rb, rc);
        if (!first) {
          std::printf("    %-18s %-30s %-26s unsupported: %s\n", impl.c_str(), v.name, s.name, first.error().message.c_str());
          all_ok = false;
          continue;
        }
        ZT_REQUIRE_OK(ctx.synchronize());
        // Back to back for run_seconds (at least four calls), queued in batches of four so the host keeps the card fed without a wait per call.
        const auto t0 = std::chrono::steady_clock::now();
        int iterations = 0;
        do {
          for (int i = 0; i < 4; ++i) {
            auto r = ctx.gemm(d, ra, rb, rc);
            ZT_REQUIRE_OK(r);
          }
          iterations += 4;
          ZT_REQUIRE_OK(ctx.synchronize());
        } while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < run_seconds);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iterations;
        const double tops = 2.0 * static_cast<double>(m) * static_cast<double>(s.n) * static_cast<double>(s.k) / seconds / 1e12;
        std::printf("    %-18s %-30s %-26s %8.2f ms %7.1f T\n", impl.c_str(), v.name, s.name, seconds * 1e3, tops);
        step_seconds += seconds * per_step_calls[si];
      }
      if (all_ok) std::printf("    %-18s %-30s %-26s %8.2f s per FastH3 step\n", impl.c_str(), v.name, "(sum over a step)", step_seconds);
    }
  }
}
