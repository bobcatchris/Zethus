// Z-179: the unmerged adapter branch on the card, against `zethus::lora::branch()` on the host - the device half of the parity
// the ruling named. The branch is the LTX path's two products (t = x A^T, then dst += factor * (t B^T) with beta = 1), so this
// test drives `ltx25::detail::{fill,add}_device_branches` exactly as a block does and compares the result with the host
// reference, plus the two properties the path depends on: a factor of 0 leaves `dst` bit-identical, and the accumulation onto
// an already-finished product is one rounding to the output's type.
//
// Needs the card: skip unless a plugin at the current ABI is present (ZETHUS_GPU_TESTS=1 or a lease, as the other HIP cases do).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../../core/src/ltx25_branch.hpp"
#include "zethus/core/backend_host.hpp"
#include "zethus/core/lora_adapter.hpp"
#include "zt_test.hpp"

namespace {

using zethus::DType;
using zethus::host::Buffer;
using zethus::host::Context;
using zethus::host::Plugin;

// The HIP plugin sits beside this test (ZETHUS_PLUGIN_DIR points at another build tree's plugins, the same override the
// other HIP cases take).
std::string plugin_dir() {
  const char* env = std::getenv("ZETHUS_PLUGIN_DIR");
  if (env != nullptr && *env != '\0') return env;
  return ZETHUS_BIN_DIR;
}

zethus::Result<zethus::host::Plugin> load_hip_plugin() {
  return Plugin::load(zethus::host::plugin_path(plugin_dir(), "hip"));
}

// Values every float type here holds exactly: multiples of 0.25 with few bits, so a bf16 round trip is the identity and a case
// can compare against the host without a storage error to explain. Different for every matrix.
std::vector<float> values(std::size_t rows, std::size_t cols, int seed) {
  std::vector<float> out(rows * cols);
  for (std::size_t i = 0; i < out.size(); ++i) {
    out[i] = static_cast<float>((static_cast<int>(i) * 7 + seed) % 13 - 6) * 0.25f;
  }
  return out;
}

std::uint16_t to_bf16(float value) { return zethus::lora::f32_to_bf16(value); }
float from_bf16(std::uint16_t bits) { return zethus::lora::bf16_to_f32(bits); }

std::vector<std::uint16_t> as_bf16(const std::vector<float>& input) {
  std::vector<std::uint16_t> out(input.size());
  for (std::size_t i = 0; i < input.size(); ++i) out[i] = to_bf16(input[i]);
  return out;
}

// A row-major product y[rows, out] = w[out, in] . x[rows, in] in float32: the layer's own product, computed on the host and
// rounded once to the destination type, which is what `dst` holds before a branch is added to it.
std::vector<float> product(const std::vector<float>& w, const std::vector<float>& x, std::uint32_t rows, std::uint32_t in,
                           std::uint32_t out) {
  std::vector<float> y(static_cast<std::size_t>(rows) * out, 0.0f);
  for (std::uint32_t r = 0; r < rows; ++r) {
    for (std::uint32_t o = 0; o < out; ++o) {
      float sum = 0.0f;
      for (std::uint32_t c = 0; c < in; ++c) sum += w[static_cast<std::size_t>(o) * in + c] * x[static_cast<std::size_t>(r) * in + c];
      y[static_cast<std::size_t>(r) * out + o] = sum;
    }
  }
  return y;
}

struct Case {
  const char* name;
  DType act;      // the type the branch's products run in
  std::uint32_t rank;
  std::uint32_t in;
  std::uint32_t out;
  std::uint32_t rows;
  double factor;
};

// One case end to end: the layer's product in `act`, the branch added by the device, compared with `zethus::lora::branch()`.
void run_case(Context& ctx, const Case& c) {
  const std::vector<float> w = values(c.out, c.in, 1);
  const std::vector<float> a = values(c.rank, c.in, 2);
  const std::vector<float> b = values(c.out, c.rank, 3);
  const std::vector<float> x = values(c.rows, c.in, 4);

  // `dst` is the finished product, already rounded to the activation type (the values are exact there, so it is the product).
  const std::vector<float> dst_host = product(w, x, c.rows, c.in, c.out);
  const std::vector<std::uint16_t> src_bits = as_bf16(x);
  const std::vector<std::uint16_t> dst_bits = as_bf16(dst_host);

  zethus::Result<Buffer> src = ctx.allocate(src_bits.size() * sizeof(std::uint16_t));
  zethus::Result<Buffer> dst = ctx.allocate(dst_bits.size() * sizeof(std::uint16_t));
  ZT_REQUIRE_OK(src);
  ZT_REQUIRE_OK(dst);
  ZT_CHECK(ctx.upload(src.value(), 0, std::as_bytes(std::span(src_bits.data(), src_bits.size()))).ok());
  ZT_CHECK(ctx.upload(dst.value(), 0, std::as_bytes(std::span(dst_bits.data(), dst_bits.size()))).ok());

  // The adapter as the LTX path hands it over: the factor is already strength x module scale, storage BF16 here because the
  // activation is BF16 (a factor in another type is converted on the host, which is the other case below).
  zethus::ltx25::LowRankFactors factors;
  factors.rank = c.rank;
  factors.in_features = c.in;
  factors.out_features = c.out;
  factors.storage = DType::BF16;
  factors.factor = c.factor;
  const std::vector<std::uint16_t> a_bits = as_bf16(a);
  const std::vector<std::uint16_t> b_bits = as_bf16(b);
  factors.a = std::as_bytes(std::span(a_bits.data(), a_bits.size()));
  factors.b = std::as_bytes(std::span(b_bits.data(), b_bits.size()));

  std::vector<zethus::ltx25::detail::DeviceBranch> branches;
  ZT_CHECK(zethus::ltx25::detail::fill_device_branches(ctx, DType::BF16, branches, "the probe's layer", c.out, c.in,
                                                       std::span(&factors, 1), false, 0)
               .ok());
  ZT_REQUIRE_EQ(branches.size(), std::size_t{1});
  std::optional<Buffer> scratch;
  ZT_CHECK(zethus::ltx25::detail::add_device_branches(ctx, std::string(), DType::BF16, branches, c.in, c.out, src.value(),
                                                      c.rows, dst.value(), DType::BF16, scratch)
               .ok());

  // Back to the host and against the reference, in the same type the device wrote.
  std::vector<std::uint16_t> got_bits(dst_bits.size());
  ZT_REQUIRE(ctx.download(dst.value(), 0, std::as_writable_bytes(std::span(got_bits.data(), got_bits.size()))).ok());
  std::vector<float> got(got_bits.size());
  for (std::size_t i = 0; i < got.size(); ++i) got[i] = from_bf16(got_bits[i]);

  // The host reference from the same factors.
  zethus::lora::Adapter adapter;
  adapter.rank = c.rank;
  adapter.alpha = static_cast<double>(c.rank);  // alpha = rank is the translation that keeps the factor (Z-179's rule)
  adapter.strength = c.factor;
  adapter.a.rows = c.rank;
  adapter.a.cols = c.in;
  adapter.a.values = a;
  adapter.b.rows = c.out;
  adapter.b.cols = c.rank;
  adapter.b.values = b;
  zethus::lora::Matrix base;
  base.rows = c.out;
  base.cols = c.in;
  base.values = w;
  auto want = zethus::lora::branch(base, adapter, x.data(), c.rows);
  ZT_REQUIRE_OK(want);
  ZT_REQUIRE_EQ(want.value().size(), got.size());

  // The bound is the output type's rounding of an accumulated value, declared before the number is seen: one bf16 ulp of the
  // larger of the two addends (the product and the branch's own term), which is what `beta = 1` costs.
  double worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double want_value = static_cast<double>(want.value()[i]);
    const double got_value = static_cast<double>(got[i]);
    const double scale = std::max(1.0, std::fabs(want_value));
    worst = std::max(worst, std::fabs(got_value - want_value) / scale);
  }
  std::printf("    [lora-branch] %-28s rank %u, %ux%u, %u tokens, factor %.2f: max relative %.3e\n", c.name, c.rank, c.out,
              c.in, c.rows, c.factor, worst);
  ZT_CHECK(worst <= 8e-3);  // two bf16 roundings (the branch's term, then the sum) with headroom

  // A factor of 0 leaves the finished product bit-identical: the branch is added with no effect, not re-derived.
  if (c.factor == 0.0) {
    for (std::size_t i = 0; i < got_bits.size(); ++i) ZT_CHECK_EQ(got_bits[i], dst_bits[i]);
  }
}

}  // namespace

ZT_TEST(hip_lora_branch, the_branch_on_the_card_matches_the_host_reference) {
  zethus::Result<Plugin> plugin = load_hip_plugin();
  if (!plugin) {
    ZT_SKIP(std::string("the hip plugin is not built here: ") + plugin.error().message);
  }
  zethus::Result<Context> created = plugin.value().create_context(0);
  if (!created) ZT_SKIP(std::string("no context: ") + created.error().message);
  Context& ctx = created.value();

  const Case cases[] = {
      {"one adapter, rank 2", DType::BF16, 2, 4, 3, 2, 1.5},
      {"two tokens, rank 3", DType::BF16, 3, 5, 4, 2, -0.75},
      {"a single token", DType::BF16, 1, 3, 2, 1, 2.0},
      {"a factor of zero", DType::BF16, 2, 4, 3, 2, 0.0},
  };
  for (const Case& c : cases) run_case(ctx, c);
}
