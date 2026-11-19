// What one linear layer costs in the two 4-bit weight formats, on the card that runs this, measured through the C ABI as the engine calls it.
//
// A benchmark, not a conformance test: it asserts nothing about speed, it prints a table. It exists to answer one question: on a card with no FP4
// matrix unit (the RX 9070 XT) is a W4A8 layer faster than an NVFP4 one, and by how much, at the layer sizes of the real checkpoints? The same
// table on the RTX 5070 Ti shows what the FP4 matrix unit is worth against the W4A8 route.
//
// The three routes, each timed as the engine runs it once a layer's bytes are on the card (what crosses the bus is the same 0.53 to 0.56 bytes a
// weight in both formats, so the upload is not in the table):
//   * NVFP4 decoded:  DEQUANT_NVFP4 forms the bf16 weight, then the bf16 GEMM (what a card without FP4 units does with an NVFP4 layer);
//   * NVFP4 native:   QUANT_NVFP4 rounds the activation, GEMM_NVFP4 is the 4-bit product (cards with FP4 units; skipped where the backend declines);
//   * W4A8:           DEQUANT_W4A8 forms the int8 rows, ROTATE_QUANT_INT8 rotates and quantizes the activation, the int8 GEMM, DEQUANT_ACC.
// Each is also timed in pieces, and the "product only" line of the two decoded routes is a layer whose weight stays decoded on the card (the
// resident case), where the format's decode costs nothing per use.
//
// Skipped without a GPU lease. ZETHUS_BENCH_BACKEND (cuda or hip; default the plugin the build has), ZETHUS_BENCH_ROWS (comma separated activation rows; default
// 2814, 8192: the frozen 22-frame H3 clip's tokens, and a longer one), ZETHUS_BENCH_SECONDS (how long each case runs; default 1.0) and
// ZETHUS_BENCH_ONLY (a fragment of a shape's name) tune it.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "zethus/abi/backend.h"
#include "zethus/core/backend_host.hpp"
#include "zethus/formats/nvfp4.hpp"
#include "zt_test.hpp"

using namespace zethus;
using zethus::host::BufferRef;

namespace {

namespace fs = std::filesystem;

fs::path plugin_dir() {
  const char* env = std::getenv("ZETHUS_PLUGIN_DIR");
  if (env != nullptr && *env != '\0') return fs::path(env);
  return fs::path(ZETHUS_BIN_DIR);
}

host::Plugin load_plugin(const std::string& name) {
  Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(plugin_dir(), name.c_str()));
  if (!plugin) {
    if (plugin.error().code == Errc::Version) {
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

// Random bytes (a card at its power limit clocks down on data that toggles, and a product on zeros flatters it). `kind`: 0 any byte, 1 int8 in
// [-127, 127], 2 bf16 of magnitude 0.5 to 8, 3 an E4M3 scale byte near 1 (exponent 5 to 9, so no NaN and no overflow), 4 a float32 in [0.01, 1] (scales).
void fill(host::Context& ctx, const host::Buffer& buffer, std::uint64_t bytes, int kind, std::uint64_t seed) {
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
    for (std::uint64_t i = 0; i < n;) {
      const std::uint64_t r = next();
      if (kind == 2 && i + 1 < n) {
        const std::uint16_t bits = static_cast<std::uint16_t>(((r & 1u) << 15) | ((126u + ((r >> 1) & 7u)) << 7) | ((r >> 8) & 0x7Fu));
        chunk[static_cast<std::size_t>(i)] = static_cast<std::byte>(bits & 0xFFu);
        chunk[static_cast<std::size_t>(i + 1)] = static_cast<std::byte>(bits >> 8);
        i += 2;
      } else if (kind == 4 && i + 3 < n) {
        const float v = 0.01f + static_cast<float>(r % 1000u) / 1000.0f;
        std::memcpy(&chunk[static_cast<std::size_t>(i)], &v, 4);
        i += 4;
      } else {
        std::uint8_t b = static_cast<std::uint8_t>(r >> 8);
        if (kind == 1) b = static_cast<std::uint8_t>(static_cast<std::int8_t>(static_cast<int>((r >> 8) % 255) - 127));
        if (kind == 3) b = static_cast<std::uint8_t>(((r & 1u) << 7) | ((5u + ((r >> 1) % 5u)) << 3) | ((r >> 8) & 7u));
        chunk[static_cast<std::size_t>(i)] = static_cast<std::byte>(b);
        i += 1;
      }
    }
    ZT_REQUIRE_OK(ctx.upload(buffer, at, std::span<const std::byte>(chunk.data(), static_cast<std::size_t>(n))));
  }
}

host::Buffer make(host::Context& ctx, std::uint64_t bytes, int kind = -1, std::uint64_t seed = 1) {
  Result<host::Buffer> b = ctx.allocate(std::max<std::uint64_t>(bytes, 16));
  ZT_REQUIRE_OK(b);
  if (kind >= 0) fill(ctx, b.value(), bytes, kind, seed);
  return std::move(b).value();
}

// Seconds per call of `body` (one call is a whole route: all its operations), back to back for `run_seconds`, at least four calls, queued four at a
// time so the host keeps the card fed, with the first call a warm-up. A negative result: the first call was refused (its message is printed).
double time_it(host::Context& ctx, double run_seconds, const std::function<Status()>& body, std::string* why) {
  const Status first = body();
  if (!first.ok()) {
    if (why != nullptr) *why = first.error().message;
    return -1.0;
  }
  ZT_REQUIRE_OK(ctx.synchronize());
  const auto t0 = std::chrono::steady_clock::now();
  int iterations = 0;
  do {
    for (int i = 0; i < 4; ++i) ZT_REQUIRE_OK(body());
    iterations += 4;
    ZT_REQUIRE_OK(ctx.synchronize());
  } while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < run_seconds);
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iterations;
}

struct Shape {
  const char* name;
  std::int64_t n, k;
};

zethus_gemm_desc gemm_desc(std::int64_t m, std::int64_t n, std::int64_t k, zethus_dtype a, zethus_dtype c, zethus_dtype compute, const std::string& impl) {
  zethus_gemm_desc d = host::make_gemm_desc();
  d.m = m;
  d.n = n;
  d.k = k;
  d.batch = 1;
  d.trans_b = ZETHUS_TRANS_TRANSPOSE;
  d.a_type = a;
  d.b_type = a;
  d.c_type = c;
  d.compute_type = compute;
  d.lda = k;
  d.ldb = k;
  d.ldc = n;
  d.alpha = 1.0;
  d.beta = 0.0;
  d.implementation = impl.empty() ? nullptr : impl.c_str();
  return d;
}

Status gemm_status(host::Context& ctx, const zethus_gemm_desc& d, const host::Buffer& a, const host::Buffer& b, const host::Buffer& c) {
  auto r = ctx.gemm(d, {&a, 0}, {&b, 0}, {&c, 0});
  if (!r) return Status(Error(r.error()));
  return Status();
}

zethus_op_desc op(zethus_op_kind kind, zethus_dtype type, std::int64_t rows, std::int64_t cols) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = kind;
  d.dtype = type;
  d.rows = rows;
  d.cols = cols;
  return d;
}

void row(const char* route, const char* piece, double seconds, double flops) {
  if (seconds < 0) {
    std::printf("      %-16s %-26s declined\n", route, piece);
  } else if (flops > 0) {
    std::printf("      %-16s %-26s %9.3f ms %8.1f T\n", route, piece, seconds * 1e3, flops / seconds / 1e12);
  } else {
    std::printf("      %-16s %-26s %9.3f ms\n", route, piece, seconds * 1e3);
  }
}

}  // namespace

ZT_TEST(quant_layer_bench, what_a_layer_costs_in_nvfp4_and_w4a8) {
  if (!zt::gpu_lease_held()) ZT_SKIP("no GPU lease is held (ZETHUS_GPU_LEASE_HELD != 1)");
  // The plugin this build has (a build carries one card's backend): ZETHUS_BENCH_BACKEND names it when there are two.
  const char* backend_env = std::getenv("ZETHUS_BENCH_BACKEND");
  std::string backend = backend_env != nullptr && *backend_env != '\0' ? backend_env : "";
  if (backend.empty()) {
    backend = "cuda";
    if (!fs::exists(host::plugin_path(plugin_dir(), "cuda")) && fs::exists(host::plugin_path(plugin_dir(), "hip"))) backend = "hip";
  }
  host::Plugin plugin = load_plugin(backend);
  Result<host::Context> created = plugin.create_context(0);
  ZT_REQUIRE_OK(created);
  host::Context ctx = std::move(created).value();
  const char* rows_env = std::getenv("ZETHUS_BENCH_ROWS");
  const char* seconds_env = std::getenv("ZETHUS_BENCH_SECONDS");
  const char* only_env = std::getenv("ZETHUS_BENCH_ONLY");
  const double run_seconds = seconds_env != nullptr && *seconds_env != '\0' ? std::atof(seconds_env) : 1.0;
  const std::string only = only_env != nullptr ? only_env : "";
  std::vector<std::int64_t> row_counts;
  for (const std::string& piece : split(rows_env != nullptr && *rows_env != '\0' ? rows_env : "2814,8192")) row_counts.push_back(std::atoll(piece.c_str()));

  // The layers of the Ref2VA checkpoint (hidden 5376): the qkv projection, the feed-forward in, and the feed-forward out.
  const Shape shapes[] = {{"qkv   n=21504 k=5376", 21504, 5376}, {"fc1   n=28672 k=5376", 28672, 5376}, {"fc2   n=5376  k=14336", 5376, 14336}};
  std::printf("    backend %s\n", backend.c_str());

  // Which GEMM implementation takes each product: the first of the engine's own candidates that runs.
  const std::vector<std::string> candidates = backend == "hip" ? std::vector<std::string>{"hipblas_gemm_ex", "rocblas_gemm_ex", ""} : std::vector<std::string>{""};
  std::string bf16_impl, int8_impl;
  bool have_bf16 = false, have_int8 = false;
  {
    host::Buffer a = make(ctx, 64 * 256 * 2), b = make(ctx, 64 * 256 * 2), c = make(ctx, 64 * 64 * 4);
    for (const std::string& name : candidates) {
      if (!have_bf16 && gemm_status(ctx, gemm_desc(64, 64, 256, ZETHUS_DTYPE_BF16, ZETHUS_DTYPE_BF16, ZETHUS_DTYPE_F32, name), a, b, c).ok()) {
        bf16_impl = name;
        have_bf16 = true;
      }
      if (!have_int8 && gemm_status(ctx, gemm_desc(64, 64, 256, ZETHUS_DTYPE_I8, ZETHUS_DTYPE_I32, ZETHUS_DTYPE_I32, name), a, b, c).ok()) {
        int8_impl = name;
        have_int8 = true;
      }
    }
    ZT_REQUIRE_OK(ctx.synchronize());
  }
  std::printf("    bf16 GEMM: %s; int8 GEMM: %s\n", have_bf16 ? (bf16_impl.empty() ? "(default)" : bf16_impl.c_str()) : "none", have_int8 ? (int8_impl.empty() ? "(default)" : int8_impl.c_str()) : "none");
  ZT_REQUIRE(have_bf16 && have_int8);

  for (const std::int64_t m : row_counts) {
    for (const Shape& s : shapes) {
      if (!only.empty() && std::string(s.name).find(only) == std::string::npos) continue;
      const std::int64_t n = s.n, k = s.k;
      const double flops = 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
      std::printf("\n    rows m = %lld, layer %s\n", static_cast<long long>(m), s.name);

      const std::uint64_t nv_scale_bytes = nvfp4::scale_storage_bytes(static_cast<std::uint32_t>(n), static_cast<std::uint32_t>(k));
      host::Buffer x = make(ctx, static_cast<std::uint64_t>(m * k) * 2, 2, 11);  // the activation, bf16
      host::Buffer y = make(ctx, static_cast<std::uint64_t>(m * n) * 2);         // the result, bf16

      // ---- NVFP4 decoded: DEQUANT_NVFP4 + the bf16 GEMM
      {
        host::Buffer codes = make(ctx, static_cast<std::uint64_t>(n * k / 2), 0, 21);
        host::Buffer scales = make(ctx, nv_scale_bytes, 3, 22);
        host::Buffer w = make(ctx, static_cast<std::uint64_t>(n * k) * 2);
        zethus_op_desc dec = op(ZETHUS_OP_DEQUANT_NVFP4, ZETHUS_DTYPE_BF16, n, k);
        dec.scalar = 0.01;
        const zethus_gemm_desc prod = gemm_desc(m, n, k, ZETHUS_DTYPE_BF16, ZETHUS_DTYPE_BF16, ZETHUS_DTYPE_F32, bf16_impl);
        const auto decode = [&]() { return ctx.op(dec, std::vector<BufferRef>{{&codes, 0}, {&scales, 0}, {&w, 0}}); };
        const auto product = [&]() { return gemm_status(ctx, prod, x, w, y); };
        std::string why;
        const double t_dec = time_it(ctx, run_seconds, decode, &why);
        if (t_dec < 0) std::printf("      NVFP4 decoded: DEQUANT_NVFP4 declined: %s\n", why.c_str());
        row("NVFP4 decoded", "decode to bf16", t_dec, 0);
        const double t_prod = time_it(ctx, run_seconds, product, &why);
        row("NVFP4 decoded", "bf16 product", t_prod, flops);
        const double t_all = t_dec < 0 ? -1.0 : time_it(ctx, run_seconds, [&]() {
          Status a = decode();
          if (!a.ok()) return a;
          return product();
        }, &why);
        row("NVFP4 decoded", "decode + product", t_all, flops);
      }

      // ---- NVFP4 native: QUANT_NVFP4 + GEMM_NVFP4 (cards with FP4 units)
      {
        host::Buffer codes = make(ctx, static_cast<std::uint64_t>(n * k / 2), 0, 31);
        host::Buffer scales = make(ctx, nv_scale_bytes, 3, 32);
        host::Buffer xq = make(ctx, static_cast<std::uint64_t>(m * k / 2));
        host::Buffer xs = make(ctx, nvfp4::scale_storage_bytes(static_cast<std::uint32_t>(m), static_cast<std::uint32_t>(k)));
        host::Buffer alpha = make(ctx, 16);
        zethus_op_desc quant = op(ZETHUS_OP_QUANT_NVFP4, ZETHUS_DTYPE_BF16, m, k);
        quant.scalar = 1.0;
        zethus_op_desc prod = op(ZETHUS_OP_GEMM_NVFP4, ZETHUS_DTYPE_BF16, m, k);
        prod.heads = static_cast<std::uint32_t>(n);
        const auto q = [&]() { return ctx.op(quant, std::vector<BufferRef>{{&x, 0}, {&xq, 0}, {&xs, 0}, {&alpha, 0}}); };
        const auto p = [&]() { return ctx.op(prod, std::vector<BufferRef>{{&xq, 0}, {&xs, 0}, {&codes, 0}, {&scales, 0}, {&alpha, 0}, {&y, 0}}); };
        std::string why;
        const double t_q = time_it(ctx, run_seconds, q, &why);
        if (t_q < 0) {
          std::printf("      NVFP4 native: declined by this backend (%s)\n", why.substr(0, 90).c_str());
        } else {
          row("NVFP4 native", "round the activation", t_q, 0);
          const double t_p = time_it(ctx, run_seconds, p, &why);
          row("NVFP4 native", "4-bit product", t_p, flops);
          const double t_all = t_p < 0 ? -1.0 : time_it(ctx, run_seconds, [&]() {
            Status a = q();
            if (!a.ok()) return a;
            return p();
          }, &why);
          row("NVFP4 native", "round + product", t_all, flops);
        }
      }

      // ---- W4A8: DEQUANT_W4A8, ROTATE_QUANT_INT8, the int8 GEMM, DEQUANT_ACC
      {
        host::Buffer packed = make(ctx, static_cast<std::uint64_t>(n * k / 2), 0, 41);
        host::Buffer gscales = make(ctx, static_cast<std::uint64_t>(n * k / 16), 3, 42);
        host::Buffer book = make(ctx, 64, 4, 43);
        host::Buffer w8 = make(ctx, static_cast<std::uint64_t>(n * k));
        host::Buffer wscale = make(ctx, static_cast<std::uint64_t>(n) * 4, 4, 44);
        host::Buffer qact = make(ctx, static_cast<std::uint64_t>(m * k));
        host::Buffer qscale = make(ctx, static_cast<std::uint64_t>(m) * 4);
        host::Buffer acc = make(ctx, static_cast<std::uint64_t>(m * n) * 4);
        zethus_op_desc dec = op(ZETHUS_OP_DEQUANT_W4A8, ZETHUS_DTYPE_I8, n, k);
        dec.aux_dtype = ZETHUS_DTYPE_F32;
        zethus_op_desc rot = op(ZETHUS_OP_ROTATE_QUANT_INT8, ZETHUS_DTYPE_BF16, m, k);
        rot.aux_dtype = ZETHUS_DTYPE_F32;
        rot.scalar = 256.0;
        zethus_op_desc back = op(ZETHUS_OP_DEQUANT_ACC, ZETHUS_DTYPE_BF16, m, n);
        back.aux_dtype = ZETHUS_DTYPE_F32;
        const zethus_gemm_desc prod = gemm_desc(m, n, k, ZETHUS_DTYPE_I8, ZETHUS_DTYPE_I32, ZETHUS_DTYPE_I32, int8_impl);
        const auto decode = [&]() { return ctx.op(dec, std::vector<BufferRef>{{&packed, 0}, {&gscales, 0}, {&book, 0}, {&w8, 0}}); };
        const auto rotate = [&]() { return ctx.op(rot, std::vector<BufferRef>{{&x, 0}, {&qact, 0}, {&qscale, 0}}); };
        const auto sums = [&]() { return gemm_status(ctx, prod, qact, w8, acc); };
        const auto dequant = [&]() { return ctx.op(back, std::vector<BufferRef>{{&acc, 0}, {&qscale, 0}, {&wscale, 0}, {&y, 0}}); };
        std::string why;
        const double t_dec = time_it(ctx, run_seconds, decode, &why);
        if (t_dec < 0) std::printf("      W4A8: DEQUANT_W4A8 declined: %s\n", why.c_str());
        row("W4A8", "decode to int8", t_dec, 0);
        const double t_rot = time_it(ctx, run_seconds, rotate, &why);
        row("W4A8", "rotate + quantize act", t_rot, 0);
        const double t_sum = time_it(ctx, run_seconds, sums, &why);
        row("W4A8", "int8 product", t_sum, flops);
        const double t_deq = time_it(ctx, run_seconds, dequant, &why);
        row("W4A8", "scale back to bf16", t_deq, 0);
        const double t_prod_only = (t_rot < 0 || t_sum < 0 || t_deq < 0) ? -1.0 : time_it(ctx, run_seconds, [&]() {
          for (const auto& step : {std::function<Status()>(rotate), std::function<Status()>(sums), std::function<Status()>(dequant)}) {
            Status a = step();
            if (!a.ok()) return a;
          }
          return Status();
        }, &why);
        row("W4A8", "rotate+product+scale", t_prod_only, flops);
        const double t_all = (t_dec < 0 || t_prod_only < 0) ? -1.0 : time_it(ctx, run_seconds, [&]() {
          for (const auto& step : {std::function<Status()>(decode), std::function<Status()>(rotate), std::function<Status()>(sums), std::function<Status()>(dequant)}) {
            Status a = step();
            if (!a.ok()) return a;
          }
          return Status();
        }, &why);
        row("W4A8", "decode + all of it", t_all, flops);
      }
      ZT_REQUIRE_OK(ctx.synchronize());
    }
  }
}
