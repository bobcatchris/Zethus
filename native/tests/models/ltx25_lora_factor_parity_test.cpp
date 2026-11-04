// Z-179: the two representations of one adapter, held to each other. The LTX path hands a layer `LowRankFactors` (bytes in
// F32/BF16/F16, one `factor` per module, already strength x the module scale), while `zethus::lora` takes an `Adapter`
// (float32 factors, `alpha` and `strength`, factor = strength * alpha / rank). Those two describe the same branch, and the
// translation between them is where a real bug lived: an adapter file with no `.alpha` has module scale 1.0, so its
// `LowRankFactors::factor` is the strength, and building the `Adapter` for it with `alpha = 1.0` (the literal reading of
// "default alpha 1.0") gives 1/rank of the strength. A 384-rank LoRA applied at 1/384 is invisible.
//
// Host only, public headers only: the LTX representation on one side, `zethus::lora::{peft_factor, apply, branch}` on the
// other, and a double reference computed from the raw factors as the referee.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#include "zethus/core/ltx25_weights.hpp"
#include "zethus/core/lora_adapter.hpp"
#include "zethus/formats/dtype.hpp"
#include "zt_test.hpp"

namespace {

using zethus::DType;
using zethus::lora::Adapter;
using zethus::lora::Matrix;

// Exactly representable in F32, BF16 and F16 (a multiple of 0.25 with few mantissa bits), so a case can assert equality
// rather than a tolerance when the storage type widens.
std::vector<float> values(std::size_t rows, std::size_t cols, int seed) {
  std::vector<float> out(rows * cols);
  for (std::size_t i = 0; i < out.size(); ++i) {
    out[i] = static_cast<float>((static_cast<int>(i) * 7 + seed) % 13 - 6) * 0.25f;
  }
  return out;
}

[[maybe_unused]] std::vector<std::byte> as_f32(const std::vector<float>& input) {
  std::vector<std::byte> bytes(input.size() * sizeof(float));
  std::memcpy(bytes.data(), input.data(), bytes.size());
  return bytes;
}

std::vector<std::byte> as_bf16(const std::vector<float>& input) {
  std::vector<std::byte> bytes(input.size() * sizeof(std::uint16_t));
  for (std::size_t i = 0; i < input.size(); ++i) {
    const std::uint16_t bits = zethus::lora::f32_to_bf16(input[i]);
    std::memcpy(&bytes[i * 2], &bits, sizeof bits);
  }
  return bytes;
}

// The float32 form of a stored factor, the way a consumer reads it: F32 verbatim, BF16 by widening (exact), F16 refused
// here because this test has no F16 case (a consumer would decode it with its own table).
std::vector<float> decode_factors(const std::span<const std::byte>& bytes, DType storage) {
  if (storage == DType::F32) {
    std::vector<float> out(bytes.size() / sizeof(float));
    std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
  }
  if (storage == DType::BF16) {
    std::vector<float> out(bytes.size() / sizeof(std::uint16_t));
    for (std::size_t i = 0; i < out.size(); ++i) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, bytes.data() + i * 2, sizeof bits);
      out[i] = zethus::lora::bf16_to_f32(bits);
    }
    return out;
  }
  zt::fatal(__FILE__, __LINE__, "this test decodes F32 and BF16 factors only");
  return {};
}

// The adapter as the LTX path hands it, plus the float32 base it is applied to.
struct Fixture {
  std::vector<float> w;  // [out, in], the layer's weight
  std::vector<float> a;  // [rank, in]
  std::vector<float> b;  // [out, rank]
  std::uint32_t rank{0};
  std::uint32_t in{0};
  std::uint32_t out{0};
  double factor{0.0};
};

Matrix base_matrix(const Fixture& f) {
  Matrix m;
  m.rows = f.out;
  m.cols = f.in;
  m.values = f.w;
  return m;
}

// The Adapter a consumer builds from `LowRankFactors`: `factor` is strength x module scale, so with alpha = rank the
// strength is the factor and `peft_factor` gives it back exactly. Returning the Adapter (and its factor) lets a case show
// both the right translation and what the wrong one costs.
Adapter to_adapter(const Fixture& f, double alpha, double strength) {
  Adapter adapter;
  adapter.rank = f.rank;
  adapter.alpha = alpha;
  adapter.strength = strength;
  adapter.a.rows = f.rank;
  adapter.a.cols = f.in;
  adapter.a.values = f.a;
  adapter.b.rows = f.out;
  adapter.b.cols = f.rank;
  adapter.b.values = f.b;
  return adapter;
}

Fixture make_fixture(std::uint32_t rank, std::uint32_t in, std::uint32_t out, double factor) {
  Fixture f;
  f.rank = rank;
  f.in = in;
  f.out = out;
  f.factor = factor;
  f.w = values(out, in, 1);
  f.a = values(rank, in, 2);
  f.b = values(out, rank, 3);
  return f;
}

// y = W x + factor * B (A x), in double, from the raw factors - the referee both representations have to match.
std::vector<double> reference(const Fixture& f, const std::vector<float>& x, std::size_t tokens) {
  std::vector<double> down(static_cast<std::size_t>(f.rank), 0.0);
  std::vector<double> out(static_cast<std::size_t>(tokens * f.out), 0.0);
  for (std::size_t token = 0; token < tokens; ++token) {
    for (std::uint32_t r = 0; r < f.rank; ++r) {
      double sum = 0.0;
      for (std::uint32_t c = 0; c < f.in; ++c) {
        sum += static_cast<double>(f.a[static_cast<std::size_t>(r) * f.in + c]) * x[token * f.in + c];
      }
      down[r] = sum;
    }
    for (std::uint32_t o = 0; o < f.out; ++o) {
      double base_sum = 0.0;
      for (std::uint32_t c = 0; c < f.in; ++c) {
        base_sum += static_cast<double>(f.w[static_cast<std::size_t>(o) * f.in + c]) * x[token * f.in + c];
      }
      double branch_sum = 0.0;
      for (std::uint32_t r = 0; r < f.rank; ++r) {
        branch_sum += static_cast<double>(f.b[static_cast<std::size_t>(o) * f.rank + r]) * down[r];
      }
      out[token * f.out + o] = base_sum + f.factor * branch_sum;
    }
  }
  return out;
}

double worst_relative(const std::vector<float>& got, const std::vector<double>& want) {
  double worst = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    worst = std::max(worst, std::fabs(static_cast<double>(got[i]) - want[i]) / std::max(1.0, std::fabs(want[i])));
  }
  return worst;
}

// -------------------------------------------------------------------------------------------------------- the translation

ZT_TEST(ltx25_lora_factor, the_factor_the_ltx_path_hands_over_survives_the_translation) {
  // factor 1.5, as a file with no `.alpha` and a strength of 1.5 hands it over: alpha = rank is the translation that
  // preserves it, and alpha = 1.0 is the one that quietly divides by the rank.
  Fixture f = make_fixture(3, 5, 4, 1.5);
  Adapter right = to_adapter(f, static_cast<double>(f.rank), f.factor);
  auto right_factor = zethus::lora::peft_factor(right);
  ZT_REQUIRE_OK(right_factor);
  ZT_CHECK_EQ(right_factor.value(), f.factor);

  Adapter wrong = to_adapter(f, 1.0, f.factor);
  auto wrong_factor = zethus::lora::peft_factor(wrong);
  ZT_REQUIRE_OK(wrong_factor);
  ZT_CHECK_EQ(wrong_factor.value(), f.factor / static_cast<double>(f.rank));  // 1/rank of the strength: invisible
  std::printf("    [ltx-lora] a factor of %.3f read with alpha = 1 would be applied at %.6f (1/%u)\n", f.factor,
              wrong_factor.value(), f.rank);
}

ZT_TEST(ltx25_lora_factor, a_real_rank_shows_why_the_translation_matters) {
  // The official distilled LoRA is rank 384 with no alpha in its header: read with alpha = 1, its factor becomes 1/384.
  // The assertion above is the runtime one (`peft_factor` on a built Adapter); this line only prints the rank's own number.
  double rank_the_file_states = 384.0;
  std::printf("    [ltx-lora] at rank %.0f a factor read with alpha = 1 would be %.6f\n", rank_the_file_states,
              1.0 / rank_the_file_states);
}

ZT_TEST(ltx25_lora_factor, the_two_representations_produce_the_same_branch_in_float32) {
  Fixture f = make_fixture(3, 5, 4, 1.75);
  std::vector<float> x(static_cast<std::size_t>(2 * f.in));
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(static_cast<int>(i) - 3) * 0.5f;

  Adapter adapter = to_adapter(f, static_cast<double>(f.rank), f.factor);
  auto y = zethus::lora::branch(base_matrix(f), adapter, x.data(), 2);
  ZT_REQUIRE_OK(y);
  const std::vector<double> want = reference(f, x, 2);
  ZT_REQUIRE_EQ(y.value().size(), want.size());
  const double error = worst_relative(y.value(), want);
  std::printf("    [ltx-lora] f32 factors: branch against the double referee, max relative error %.3e\n", error);
  ZT_CHECK(error <= 1e-6);
}

ZT_TEST(ltx25_lora_factor, bf16_factors_widen_exactly_and_keep_the_same_branch) {
  // Every value here is a multiple of 0.25, so BF16 holds it exactly and the widened factors are the F32 ones.
  Fixture f = make_fixture(2, 4, 3, 0.5);
  const std::vector<std::byte> a_bf16 = as_bf16(f.a);
  const std::vector<std::byte> b_bf16 = as_bf16(f.b);
  const std::vector<float> a_wide = decode_factors(a_bf16, DType::BF16);
  const std::vector<float> b_wide = decode_factors(b_bf16, DType::BF16);
  ZT_REQUIRE_EQ(a_wide.size(), f.a.size());
  for (std::size_t i = 0; i < f.a.size(); ++i) ZT_CHECK_EQ(a_wide[i], f.a[i]);
  for (std::size_t i = 0; i < f.b.size(); ++i) ZT_CHECK_EQ(b_wide[i], f.b[i]);

  std::vector<float> x(static_cast<std::size_t>(f.in));
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(static_cast<int>(i) - 1) * 0.5f;
  Adapter adapter = to_adapter(f, static_cast<double>(f.rank), f.factor);
  adapter.a.values = a_wide;
  adapter.b.values = b_wide;
  auto y = zethus::lora::branch(base_matrix(f), adapter, x.data(), 1);
  ZT_REQUIRE_OK(y);
  const std::vector<double> want = reference(f, x, 1);
  ZT_CHECK(worst_relative(y.value(), want) <= 1e-6);
}

ZT_TEST(ltx25_lora_factor, a_one_hot_through_the_branch_is_the_merged_weight_column) {
  // The identity that ties the branch to `apply`: one-hot x through the branch equals the merged weight's column, computed
  // from the LTX factors on one side and from `apply` on the other.
  Fixture f = make_fixture(3, 4, 5, 2.0);
  Adapter adapter = to_adapter(f, static_cast<double>(f.rank), f.factor);
  auto merged = zethus::lora::apply(base_matrix(f), adapter);
  ZT_REQUIRE_OK(merged);
  for (std::uint32_t column = 0; column < f.in; ++column) {
    std::vector<float> one_hot(static_cast<std::size_t>(f.in), 0.0f);
    one_hot[column] = 1.0f;
    auto y = zethus::lora::branch(base_matrix(f), adapter, one_hot.data(), 1);
    ZT_REQUIRE_OK(y);
    for (std::uint32_t row = 0; row < f.out; ++row) {
      ZT_CHECK_EQ(y.value()[row], merged.value().values[static_cast<std::size_t>(row) * f.in + column]);
    }
  }
}

}  // namespace
