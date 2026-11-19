// CUDA port of hip_lora_branch_test.cpp: the same shapes, the same bounds, against the CUDA plugin. The test drives the plugin through
// `ltx25::detail::{fill,add}_device_branches` (the LTX path's own code) and so through the C ABI only: what changed from the HIP file is the
// plugin it loads and the names. Nothing was loosened; the bounds below are the ones the HIP lane stated before its first run. A failure
// here is the CUDA GEMM (the beta = 1 accumulate into a bf16 or f32 destination), not the case.
//
// Z-179 / Z-243: the unmerged adapter branch on the card, against `zethus::lora::branch()` on the host - the device half of
// the parity the ruling named, and the price of the bf16 accumulate, told apart from the price of the factors' storage.
//
// The branch is the LTX path's two products (t = x A^T, then dst += factor * (t B^T) with beta = 1), so this test drives
// `ltx25::detail::{fill,add}_device_branches` exactly as a block does. Z-243 runs every shape **twice**: once with a bf16
// destination, where the second rounding happens in the accumulate, and once with an f32 destination, where it does not. The
// gap between the two is what the bf16 accumulate costs on top of what the factors' own storage already costs - the figure
// the adapter-session receipts and Agent-Perf's cost model can quote, instead of the single "within two roundings" bound
// that `c0d2664` reported.
//
// Needs the card: skipped (exit 77) unless the lease-gated runner exports ZETHUS_GPU_LEASE_HELD=1, and skipped when no plugin at the
// current ABI is present.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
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

// The CUDA plugin sits beside this test (ZETHUS_PLUGIN_DIR points at another build tree's plugins, the same override the
// other device cases take).
std::string plugin_dir() {
  const char* env = std::getenv("ZETHUS_PLUGIN_DIR");
  if (env != nullptr && *env != '\0') return env;
  return ZETHUS_BIN_DIR;
}

zethus::Result<Plugin> load_cuda_plugin() { return Plugin::load(zethus::host::plugin_path(plugin_dir(), "cuda")); }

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

// A row-major product y[rows, out] = w[out, in] . x[rows, in] in float32: the layer's own product.
std::vector<float> product(const std::vector<float>& w, const std::vector<float>& x, std::uint32_t rows, std::uint32_t in,
                           std::uint32_t out) {
  std::vector<float> y(static_cast<std::size_t>(rows) * out, 0.0f);
  for (std::uint32_t r = 0; r < rows; ++r) {
    for (std::uint32_t o = 0; o < out; ++o) {
      float sum = 0.0f;
      for (std::uint32_t c = 0; c < in; ++c) {
        sum += w[static_cast<std::size_t>(o) * in + c] * x[static_cast<std::size_t>(r) * in + c];
      }
      y[static_cast<std::size_t>(r) * out + o] = sum;
    }
  }
  return y;
}

std::size_t dst_element_bytes(DType type) { return type == DType::F32 ? sizeof(float) : sizeof(std::uint16_t); }

// The destination as the device holds it: F32 verbatim, BF16 by one round-to-nearest-even.
std::vector<std::byte> encode_dst(const std::vector<float>& input, DType type) {
  std::vector<std::byte> out(input.size() * dst_element_bytes(type));
  if (type == DType::F32) {
    std::memcpy(out.data(), input.data(), out.size());
  } else {
    for (std::size_t i = 0; i < input.size(); ++i) {
      const std::uint16_t bits = to_bf16(input[i]);
      std::memcpy(out.data() + i * sizeof(std::uint16_t), &bits, sizeof bits);
    }
  }
  return out;
}

std::vector<float> decode_dst(const std::vector<std::byte>& bytes, DType type) {
  const std::size_t elements = bytes.size() / dst_element_bytes(type);
  std::vector<float> out(elements);
  if (type == DType::F32) {
    std::memcpy(out.data(), bytes.data(), bytes.size());
  } else {
    for (std::size_t i = 0; i < elements; ++i) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, bytes.data() + i * sizeof(std::uint16_t), sizeof bits);
      out[i] = from_bf16(bits);
    }
  }
  return out;
}

struct Case {
  const char* name;
  std::uint32_t rank;
  std::uint32_t in;
  std::uint32_t out;
  std::uint32_t rows;
  double factor;
};

struct Measured {
  double relative{0.0};  // worst |got - want| / max(1, |want|)
  double absolute{0.0};  // worst |got - want|
};

// One run of one shape into one destination type: the product computed on the host and rounded once to the destination type
// (what `dst` holds before a branch is added), uploaded; the device adds the branch; the result comes back and is compared
// with `zethus::lora::branch()` over the same factors. `bit_identical`, when asked for, reports whether `dst` came back
// byte for byte as it went up (the factor-0 property).
Measured run_case(Context& ctx, const Case& c, DType dst_type, bool* bit_identical) {
  const std::vector<float> w = values(c.out, c.in, 1);
  const std::vector<float> a = values(c.rank, c.in, 2);
  const std::vector<float> b = values(c.out, c.rank, 3);
  const std::vector<float> x = values(c.rows, c.in, 4);

  const std::vector<std::byte> dst_bytes = encode_dst(product(w, x, c.rows, c.in, c.out), dst_type);
  const std::vector<std::uint16_t> src_bits = as_bf16(x);

  zethus::Result<Buffer> src = ctx.allocate(src_bits.size() * sizeof(std::uint16_t));
  zethus::Result<Buffer> dst = ctx.allocate(dst_bytes.size());
  ZT_REQUIRE_OK(src);
  ZT_REQUIRE_OK(dst);
  ZT_CHECK(ctx.upload(src.value(), 0, std::as_bytes(std::span(src_bits.data(), src_bits.size()))).ok());
  ZT_CHECK(ctx.upload(dst.value(), 0, std::span(dst_bytes.data(), dst_bytes.size())).ok());

  // The adapter as the LTX path hands it over: the factor is already strength x module scale, the factors are BF16 (the
  // activation type).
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
                                                      c.rows, dst.value(), dst_type, scratch)
               .ok());

  std::vector<std::byte> got_bytes(dst_bytes.size());
  ZT_REQUIRE(ctx.download(dst.value(), 0, std::span(got_bytes.data(), got_bytes.size())).ok());
  const std::vector<float> got = decode_dst(got_bytes, dst_type);

  // The host reference from the same factors, in float32 throughout.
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

  Measured measured;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double want_value = static_cast<double>(want.value()[i]);
    const double got_value = static_cast<double>(got[i]);
    measured.absolute = std::max(measured.absolute, std::fabs(got_value - want_value));
    measured.relative =
        std::max(measured.relative, std::fabs(got_value - want_value) / std::max(1.0, std::fabs(want_value)));
  }
  if (bit_identical != nullptr) {
    *bit_identical = std::memcmp(got_bytes.data(), dst_bytes.data(), got_bytes.size()) == 0;
  }
  return measured;
}

}  // namespace

ZT_TEST(cuda_lora_branch, the_branch_on_the_card_matches_the_host_reference_in_both_destination_types) {
  zethus::Result<Plugin> plugin = load_cuda_plugin();
  if (!plugin) ZT_SKIP(std::string("the cuda plugin is not built here: ") + plugin.error().message);
  zethus::Result<Context> created = plugin.value().create_context(0);
  if (!created) ZT_SKIP(std::string("no context: ") + created.error().message);
  Context& ctx = created.value();

  // The bf16 bound is the one `c0d2664` declared before its first run (two roundings); the f32 destination removes the
  // second rounding, so its bound is tighter and is stated here before it is measured.
  constexpr double kBf16Bound = 8e-3;
  constexpr double kF32Bound = 2e-3;

  const Case cases[] = {
      {"one adapter, rank 2", 2, 4, 3, 2, 1.5},
      {"two tokens, rank 3", 3, 5, 4, 2, -0.75},
      {"a single token", 1, 3, 2, 1, 2.0},
      {"a factor of zero", 2, 4, 3, 2, 0.0},
  };
  for (const Case& c : cases) {
    bool bf16_bit_identical = false;
    const Measured bf16 = run_case(ctx, c, DType::BF16, &bf16_bit_identical);
    const Measured f32 = run_case(ctx, c, DType::F32, nullptr);
    std::printf("    [lora-branch] %-22s rank %u, %ux%u, %u tok, factor %+.2f: bf16 dst rel %.3e abs %.3e | f32 dst rel "
                "%.3e abs %.3e | accumulate adds %.3e\n",
                c.name, c.rank, c.out, c.in, c.rows, c.factor, bf16.relative, bf16.absolute, f32.relative, f32.absolute,
                bf16.relative - f32.relative);
    ZT_CHECK(bf16.relative <= kBf16Bound);
    ZT_CHECK(f32.relative <= kF32Bound);
    // An f32 destination is never worse than a bf16 one: if it ever were, one of the two runs is measuring something other
    // than the accumulate.
    ZT_CHECK(f32.relative <= bf16.relative + 1e-12);
    if (c.factor == 0.0) {
      ZT_CHECK(bf16_bit_identical);  // no branch at all: the destination comes back exactly as it went up
      ZT_CHECK_EQ(bf16.absolute, 0.0);
      ZT_CHECK_EQ(f32.absolute, 0.0);
    }
  }
}
