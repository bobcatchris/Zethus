// How the card's bfloat16 GEMM rounds its result (card M1-041 follow-up: the H3 text encoder's bfloat16 run is noisier against its own float32 run on the RX 9070 XT
// than on the RTX 5070 Ti, 1.7e-2 against 1.3e-2, and a rounding that truncates instead of rounding to nearest even is the first thing that would do it).
//
// A bfloat16 product with float32 accumulation is checked against the exact value (the sum of the products in double: bfloat16 values and their products are exact in
// double, so only the order of the sum is in question). For each implementation the plugin lists, every output is compared with the bfloat16 the exact value rounds to
// by nearest even and by truncation, and the signed relative error is averaged: a pipeline that rounds to nearest even agrees with the first on all but the few
// elements that sit next to a rounding boundary (float32 accumulation over 5,120 terms is about 1e-6 off; a bfloat16 step is 4e-3), has an average error near zero,
// and a truncating one agrees with the second on half the elements and carries an average error of about -2e-3 (half a step, always downward in magnitude).
//
// Needs the GPU lease; without it (ZETHUS_GPU_LEASE_HELD != 1) it exits 77 and CTest reports it skipped, never passed.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;

std::uint16_t bf16_nearest_even(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof bits);
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<std::uint16_t>((bits >> 16) | 0x0040u);  // NaN stays a NaN
  const std::uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7FFFu + lsb;
  return static_cast<std::uint16_t>(bits >> 16);
}

std::uint16_t bf16_truncate(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof bits);
  return static_cast<std::uint16_t>(bits >> 16);
}

float bf16_to_float(std::uint16_t bits) {
  const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
  float value;
  std::memcpy(&value, &wide, sizeof value);
  return value;
}

const host::Plugin& hip_plugin() {
  static const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "hip"));
  ZT_REQUIRE_OK(plugin);
  return plugin.value();
}

host::Context hip_context() {
  Result<host::Context> ctx = hip_plugin().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

std::span<const std::byte> bytes_of(const std::vector<std::uint16_t>& values) {
  return std::span<const std::byte>(reinterpret_cast<const std::byte*>(values.data()), values.size() * sizeof(std::uint16_t));
}

struct Verdict {
  double fraction_nearest_even{0.0};
  double fraction_truncated_only{0.0};  // equal to the truncation and not to the nearest even
  double mean_signed_relative_error{0.0};
  double rms_relative_error{0.0};
};

// One product, the activations [m][k] against weights [n][k] (the way a linear layer holds them: B transposed), through the implementation `name` ("" = the first that
// takes it), and the verdict against the exact value.
Verdict measure(host::Context& ctx, const std::string& name, std::int64_t m, std::int64_t n, std::int64_t k, float activation_scale, float weight_scale, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  std::vector<std::uint16_t> a(static_cast<std::size_t>(m * k)), b(static_cast<std::size_t>(n * k));
  for (std::uint16_t& v : a) v = bf16_nearest_even(normal(rng) * activation_scale);
  for (std::uint16_t& v : b) v = bf16_nearest_even(normal(rng) * weight_scale);

  auto a_buf = ctx.allocate(a.size() * 2);
  ZT_REQUIRE_OK(a_buf);
  auto b_buf = ctx.allocate(b.size() * 2);
  ZT_REQUIRE_OK(b_buf);
  auto c_buf = ctx.allocate(static_cast<std::uint64_t>(m * n) * 2);
  ZT_REQUIRE_OK(c_buf);
  ZT_REQUIRE_OK(ctx.upload(a_buf.value(), 0, bytes_of(a)));
  ZT_REQUIRE_OK(ctx.upload(b_buf.value(), 0, bytes_of(b)));

  zethus_gemm_desc desc = host::make_gemm_desc();
  desc.m = m;
  desc.n = n;
  desc.k = k;
  desc.batch = 1;
  desc.trans_a = 0;
  desc.trans_b = 1;
  desc.a_type = ZETHUS_DTYPE_BF16;
  desc.b_type = ZETHUS_DTYPE_BF16;
  desc.c_type = ZETHUS_DTYPE_BF16;
  desc.compute_type = ZETHUS_DTYPE_F32;
  desc.lda = k;
  desc.ldb = k;
  desc.ldc = n;
  desc.alpha = 1.0;
  desc.beta = 0.0;
  desc.implementation = name.empty() ? nullptr : name.c_str();
  ZT_REQUIRE_OK(ctx.gemm(desc, {&a_buf.value(), 0}, {&b_buf.value(), 0}, {&c_buf.value(), 0}));
  ZT_REQUIRE_OK(ctx.synchronize());
  std::vector<std::uint16_t> c(static_cast<std::size_t>(m * n));
  ZT_REQUIRE_OK(ctx.download(c_buf.value(), 0, std::span<std::byte>(reinterpret_cast<std::byte*>(c.data()), c.size() * 2)));

  std::vector<double> af(a.size()), bf(b.size());
  for (std::size_t i = 0; i < a.size(); ++i) af[i] = bf16_to_float(a[i]);
  for (std::size_t i = 0; i < b.size(); ++i) bf[i] = bf16_to_float(b[i]);

  std::uint64_t even = 0, truncated_only = 0, counted = 0;
  double signed_error = 0.0, squared_error = 0.0;
  for (std::int64_t i = 0; i < m; ++i) {
    for (std::int64_t j = 0; j < n; ++j) {
      double exact = 0.0;
      const double* ar = &af[static_cast<std::size_t>(i * k)];
      const double* br = &bf[static_cast<std::size_t>(j * k)];
      for (std::int64_t t = 0; t < k; ++t) exact += ar[t] * br[t];
      if (exact == 0.0 || !std::isfinite(exact)) continue;
      const float exact_f = static_cast<float>(exact);
      const std::uint16_t want_even = bf16_nearest_even(exact_f), want_trunc = bf16_truncate(exact_f);
      const std::uint16_t got = c[static_cast<std::size_t>(i * n + j)];
      ++counted;
      if (got == want_even) {
        ++even;
      } else if (got == want_trunc) {
        ++truncated_only;
      }
      const double rel = (static_cast<double>(bf16_to_float(got)) - exact) / std::fabs(exact);
      signed_error += rel * (exact < 0.0 ? -1.0 : 1.0);  // positive: the result is larger in magnitude than the exact value
      squared_error += rel * rel;
    }
  }
  Verdict v;
  v.fraction_nearest_even = counted ? static_cast<double>(even) / static_cast<double>(counted) : 0.0;
  v.fraction_truncated_only = counted ? static_cast<double>(truncated_only) / static_cast<double>(counted) : 0.0;
  v.mean_signed_relative_error = counted ? signed_error / static_cast<double>(counted) : 0.0;
  v.rms_relative_error = counted ? std::sqrt(squared_error / static_cast<double>(counted)) : 0.0;
  return v;
}

}  // namespace

ZT_TEST(hip_bf16_rounding, the_cards_bfloat16_products_round_to_nearest_even_like_the_exact_value) {
  zt::require_gpu_lease();
  host::Context ctx = hip_context();
  const Result<std::vector<host::GemmImplementation>> impls = hip_plugin().gemm_implementations();
  ZT_REQUIRE_OK(impls);
  zethus_gemm_desc probe = host::make_gemm_desc();
  probe.m = 64;
  probe.n = 64;
  probe.k = 64;
  probe.batch = 1;
  probe.trans_b = 1;
  probe.a_type = probe.b_type = probe.c_type = ZETHUS_DTYPE_BF16;
  probe.compute_type = ZETHUS_DTYPE_F32;
  probe.lda = probe.ldb = 64;
  probe.ldc = 64;
  probe.alpha = 1.0;
  int measured = 0;
  for (const host::GemmImplementation& impl : impls.value()) {
    zethus_gemm_desc one = probe;
    one.implementation = impl.name.c_str();
    if (!hip_plugin().gemm_check(one).ok()) continue;
    ++measured;
    // the text encoder's shapes: 20 tokens against a 5,120-wide model (the layers' weights are [out][in]) and, for a reading at the transformer's scale, 2,048 rows
    for (const std::int64_t rows : {std::int64_t{20}, std::int64_t{2048}}) {
      const std::int64_t n = rows == 20 ? 512 : 256;  // enough outputs to read a rate off, few enough for the host's double sums
      const Verdict v = measure(ctx, impl.name, rows, n, 5120, 3.0F, 0.02F, 1234 + static_cast<std::uint32_t>(rows));
      std::printf("  %-28s m=%-5lld n=%-4lld k=5120: equal to nearest even on %.4f of the outputs, equal to the truncation only on %.4f, mean signed relative error %+.3e (RMS %.3e)\n",
                  impl.name.c_str(), static_cast<long long>(rows), static_cast<long long>(n), v.fraction_nearest_even, v.fraction_truncated_only, v.mean_signed_relative_error,
                  v.rms_relative_error);
      // float32 accumulation puts at most a few in a thousand outputs on the other side of a rounding boundary; truncation would put half of them there
      ZT_CHECK(v.fraction_nearest_even > 0.99);
      ZT_CHECK(std::fabs(v.mean_signed_relative_error) < 2e-4);
    }
  }
  ZT_CHECK(measured > 0);
}
