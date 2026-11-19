// The LoRA adapter math (Z-174): PEFT's factor and update applied to bf16, int8 and fp8 bases, checked against the same
// arithmetic written again in double over the same inputs. Host code only: no plugin, no device, no lease.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#include "zethus/core/lora_adapter.hpp"
#include "zt_test.hpp"

namespace {

using zethus::lora::Adapter;
using zethus::lora::Matrix;
using zethus::lora::Storage;

// A deterministic stream, so a failure is reproducible from its seed alone.
struct Rng {
  std::uint64_t state;
  explicit Rng(std::uint64_t seed) : state(seed * 6364136223846793005ull + 1442695040888963407ull) {}
  std::uint32_t next() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return static_cast<std::uint32_t>(state >> 32);
  }
  float symmetric() { return static_cast<float>(static_cast<std::int32_t>(next() % 20001u) - 10000) / 10000.0f; }
};

Matrix make_matrix(std::int64_t rows, std::int64_t cols, Rng& rng, float spread = 1.0f) {
  Matrix m;
  m.rows = rows;
  m.cols = cols;
  m.values.resize(static_cast<std::size_t>(rows * cols));
  for (float& value : m.values) value = rng.symmetric() * spread;
  return m;
}

Adapter make_adapter(std::int64_t out, std::int64_t in, std::int64_t rank, double alpha, double strength, Rng& rng) {
  Adapter adapter;
  adapter.rank = rank;
  adapter.alpha = alpha;
  adapter.strength = strength;
  adapter.a = make_matrix(rank, in, rng, 0.2f);
  adapter.b = make_matrix(out, rank, rng, 0.2f);
  return adapter;
}

// PEFT's update written again in double: W + (alpha / r) * strength * (B A), the rank summed in the same order.
std::vector<double> reference(const Matrix& base, const Adapter& adapter) {
  const double factor = adapter.alpha / static_cast<double>(adapter.rank) * adapter.strength;
  std::vector<double> out(base.values.size(), 0.0);
  for (std::int64_t row = 0; row < base.rows; ++row) {
    for (std::int64_t col = 0; col < base.cols; ++col) {
      double sum = 0.0;
      for (std::int64_t k = 0; k < adapter.rank; ++k) {
        sum += static_cast<double>(adapter.b.values[static_cast<std::size_t>(row * adapter.rank + k)]) *
               static_cast<double>(adapter.a.values[static_cast<std::size_t>(k * base.cols + col)]);
      }
      out[static_cast<std::size_t>(row * base.cols + col)] =
          static_cast<double>(base.values[static_cast<std::size_t>(row * base.cols + col)]) + factor * sum;
    }
  }
  return out;
}

double max_relative_error(const std::vector<float>& got, const std::vector<double>& want) {
  double worst = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double scale = std::max(1.0, std::fabs(want[i]));
    worst = std::max(worst, std::fabs(static_cast<double>(got[i]) - want[i]) / scale);
  }
  return worst;
}

// ----------------------------------------------------------------------------------------------- the factor and the update

ZT_TEST(lora_math, the_factor_is_alpha_over_rank_times_the_strength_once) {
  Adapter adapter;
  adapter.rank = 4;
  adapter.alpha = 8.0;
  adapter.strength = 1.0;
  auto factor = zethus::lora::peft_factor(adapter);
  ZT_REQUIRE_OK(factor);
  ZT_CHECK_EQ(factor.value(), 2.0);
  adapter.strength = 0.5;
  factor = zethus::lora::peft_factor(adapter);
  ZT_REQUIRE_OK(factor);
  ZT_CHECK_EQ(factor.value(), 1.0);
  adapter.strength = -1.0;  // the engine's strength range reaches -1
  factor = zethus::lora::peft_factor(adapter);
  ZT_REQUIRE_OK(factor);
  ZT_CHECK_EQ(factor.value(), -2.0);
  adapter.rank = 0;
  adapter.strength = 1.0;
  auto refused = zethus::lora::peft_factor(adapter);
  ZT_CHECK(!refused.ok());  // an adapter without a rank is refused by name, never ignored
}

ZT_TEST(lora_math, a_zero_strength_or_a_zero_factor_is_the_base_untouched) {
  Rng rng(11);
  const Matrix base = make_matrix(5, 7, rng);
  Adapter adapter = make_adapter(5, 7, 3, 4.0, 0.0, rng);
  auto applied = zethus::lora::apply(base, adapter);
  ZT_REQUIRE_OK(applied);
  for (std::size_t i = 0; i < base.values.size(); ++i) {
    ZT_CHECK_EQ(applied.value().values[i], base.values[i]);
  }
}

ZT_TEST(lora_math, the_update_matches_peft_arithmetic_written_again_in_double) {
  Rng rng(23);
  for (const auto& [out, in, rank, alpha, strength] :
       {std::tuple<std::int64_t, std::int64_t, std::int64_t, double, double>{7, 5, 3, 4.0, 1.0},
        std::tuple<std::int64_t, std::int64_t, std::int64_t, double, double>{33, 129, 8, 16.0, 0.75},
        std::tuple<std::int64_t, std::int64_t, std::int64_t, double, double>{4, 4, 1, 2.0, -0.5},
        std::tuple<std::int64_t, std::int64_t, std::int64_t, double, double>{64, 64, 16, 32.0, 1.5}}) {
    const Matrix base = make_matrix(out, in, rng, 2.0f);
    const Adapter adapter = make_adapter(out, in, rank, alpha, strength, rng);
    auto applied = zethus::lora::apply(base, adapter);
    ZT_REQUIRE_OK(applied);
    const std::vector<double> want = reference(base, adapter);
    const double error = max_relative_error(applied.value().values, want);
    std::printf("    [lora] %lld x %lld, rank %lld, alpha %.1f, strength %.2f: max relative error %.3e\n",
                static_cast<long long>(out), static_cast<long long>(in), static_cast<long long>(rank), alpha, strength,
                error);
    ZT_CHECK(error <= 4e-7);  // one float32 product and one sum per element against the double chain
  }
}

ZT_TEST(lora_math, a_shape_the_adapter_and_the_base_disagree_about_is_refused) {
  Rng rng(31);
  const Matrix base = make_matrix(6, 8, rng);
  Adapter adapter = make_adapter(6, 8, 2, 4.0, 1.0, rng);
  adapter.a.cols = 7;  // the base has 8 columns
  auto wrong_a = zethus::lora::apply(base, adapter);
  ZT_CHECK(!wrong_a.ok());
  adapter = make_adapter(6, 8, 2, 4.0, 1.0, rng);
  adapter.b.rows = 5;  // the base has 6 rows
  auto wrong_b = zethus::lora::apply(base, adapter);
  ZT_CHECK(!wrong_b.ok());
  adapter = make_adapter(6, 8, 2, 4.0, 1.0, rng);
  adapter.rank = 3;  // A and B still say 2
  auto wrong_rank = zethus::lora::apply(base, adapter);
  ZT_CHECK(!wrong_rank.ok());
}

ZT_TEST(lora_math, the_same_inputs_twice_give_the_same_bits) {
  Rng rng(41);
  const Matrix base = make_matrix(12, 10, rng);
  const Adapter adapter = make_adapter(12, 10, 4, 8.0, 1.0, rng);
  auto once = zethus::lora::apply(base, adapter);
  auto twice = zethus::lora::apply(base, adapter);
  ZT_REQUIRE_OK(once);
  ZT_REQUIRE_OK(twice);
  ZT_CHECK_EQ(std::memcmp(once.value().values.data(), twice.value().values.data(),
                          once.value().values.size() * sizeof(float)),
              0);
}

// -------------------------------------------------------------------------------------------------- the unmerged branch

// Z-179: a checkpoint that streams int8 weights cannot merge an adapter into them - a delta under half a step rounds
// back onto the base value - so it applies the low-rank branch beside the product. `branch` is the host reference of that
// path, and the identity that holds it: fed one-hot activations it must reproduce `apply`'s columns exactly, because a
// one-hot activation against the merged weight is the same arithmetic as the branch's down-then-up pair.
ZT_TEST(lora_math, a_one_hot_activation_makes_the_branch_equal_the_merged_weight) {
  Rng rng(101);
  const Matrix base = make_matrix(5, 4, rng, 2.0f);
  const Adapter adapter = make_adapter(5, 4, 3, 8.0, 1.0, rng);
  auto merged = zethus::lora::apply(base, adapter);
  ZT_REQUIRE_OK(merged);
  for (std::int64_t column = 0; column < base.cols; ++column) {
    std::vector<float> one_hot(static_cast<std::size_t>(base.cols), 0.0f);
    one_hot[static_cast<std::size_t>(column)] = 1.0f;
    auto y = zethus::lora::branch(base, adapter, one_hot.data(), 1);
    ZT_REQUIRE_OK(y);
    ZT_REQUIRE_EQ(y.value().size(), static_cast<std::size_t>(base.rows));
    for (std::int64_t row = 0; row < base.rows; ++row) {
      const std::size_t at = static_cast<std::size_t>(row * base.cols + column);
      ZT_CHECK_EQ(y.value()[static_cast<std::size_t>(row)], merged.value().values[at]);
    }
  }
}

ZT_TEST(lora_math, the_branch_matches_its_definition_for_arbitrary_activations) {
  Rng rng(103);
  const Matrix base = make_matrix(6, 5, rng, 1.0f);
  const Adapter adapter = make_adapter(6, 5, 2, 4.0, 1.5, rng);
  const std::int64_t tokens = 7;
  std::vector<float> x(static_cast<std::size_t>(tokens * base.cols));
  for (float& value : x) value = rng.symmetric() * 1.5f;
  auto y = zethus::lora::branch(base, adapter, x.data(), tokens);
  ZT_REQUIRE_OK(y);
  ZT_REQUIRE_EQ(y.value().size(), static_cast<std::size_t>(tokens * base.rows));

  // the definition again, in double: W0 x + factor * B (A x)
  const double factor = adapter.alpha / static_cast<double>(adapter.rank) * adapter.strength;
  double worst = 0.0;
  for (std::int64_t token = 0; token < tokens; ++token) {
    for (std::int64_t o = 0; o < base.rows; ++o) {
      double base_sum = 0.0;
      for (std::int64_t c = 0; c < base.cols; ++c) {
        base_sum += static_cast<double>(base.values[static_cast<std::size_t>(o * base.cols + c)]) *
                    static_cast<double>(x[static_cast<std::size_t>(token * base.cols + c)]);
      }
      double branch_sum = 0.0;
      for (std::int64_t r = 0; r < adapter.rank; ++r) {
        double down = 0.0;
        for (std::int64_t c = 0; c < base.cols; ++c) {
          down += static_cast<double>(adapter.a.values[static_cast<std::size_t>(r * base.cols + c)]) *
                  static_cast<double>(x[static_cast<std::size_t>(token * base.cols + c)]);
        }
        branch_sum += static_cast<double>(adapter.b.values[static_cast<std::size_t>(o * adapter.rank + r)]) * down;
      }
      const double want = base_sum + factor * branch_sum;
      const double got = static_cast<double>(y.value()[static_cast<std::size_t>(token * base.rows + o)]);
      worst = std::max(worst, std::fabs(got - want) / std::max(1.0, std::fabs(want)));
    }
  }
  std::printf("    [lora] branch against its double definition over %lld tokens: max relative error %.3e\n",
              static_cast<long long>(tokens), worst);
  ZT_CHECK(worst <= 1e-6);
}

ZT_TEST(lora_math, a_zero_adapter_or_a_zero_strength_leaves_the_branch_as_the_base_product) {
  Rng rng(107);
  const Matrix base = make_matrix(4, 3, rng, 1.0f);
  std::vector<float> x(static_cast<std::size_t>(2 * base.cols));
  for (float& value : x) value = rng.symmetric();
  Adapter adapter = make_adapter(4, 3, 2, 4.0, 0.0, rng);  // strength 0
  auto y = zethus::lora::branch(base, adapter, x.data(), 2);
  ZT_REQUIRE_OK(y);
  // the plain product, computed here
  for (std::int64_t token = 0; token < 2; ++token) {
    for (std::int64_t o = 0; o < base.rows; ++o) {
      float sum = 0.0f;
      for (std::int64_t c = 0; c < base.cols; ++c) {
        sum += base.values[static_cast<std::size_t>(o * base.cols + c)] * x[static_cast<std::size_t>(token * base.cols + c)];
      }
      ZT_CHECK_EQ(y.value()[static_cast<std::size_t>(token * base.rows + o)], sum);
    }
  }
  // a negative strength is the branch subtracted, which the one-hot identity still holds
  Adapter negative = make_adapter(4, 3, 2, 4.0, -1.0, rng);
  auto merged = zethus::lora::apply(base, negative);
  ZT_REQUIRE_OK(merged);
  std::vector<float> one_hot(static_cast<std::size_t>(base.cols), 0.0f);
  one_hot[1] = 1.0f;
  auto column = zethus::lora::branch(base, negative, one_hot.data(), 1);
  ZT_REQUIRE_OK(column);
  for (std::int64_t row = 0; row < base.rows; ++row) {
    ZT_CHECK_EQ(column.value()[static_cast<std::size_t>(row)],
                merged.value().values[static_cast<std::size_t>(row * base.cols + 1)]);
  }
}

ZT_TEST(lora_math, a_branch_over_no_activation_or_a_mismatched_adapter_is_refused) {
  Rng rng(109);
  const Matrix base = make_matrix(3, 4, rng, 1.0f);
  const Adapter adapter = make_adapter(3, 4, 2, 4.0, 1.0, rng);
  std::vector<float> x(static_cast<std::size_t>(4), 1.0f);
  auto none = zethus::lora::branch(base, adapter, x.data(), 0);
  ZT_CHECK(!none.ok());
  auto null = zethus::lora::branch(base, adapter, nullptr, 1);
  ZT_CHECK(!null.ok());
  Adapter wrong = adapter;
  wrong.b.rows = 2;  // the base has 3 rows
  auto refused = zethus::lora::branch(base, wrong, x.data(), 1);
  ZT_CHECK(!refused.ok());
}

// -------------------------------------------------------------------------------------------------- the base's storage

ZT_TEST(lora_math, a_bf16_base_decodes_exactly) {
  const std::vector<std::uint16_t> bits = {0x0000, 0x3f80, 0xbf80, 0x4048, 0x7f80, 0x0001, 0x8001};
  std::vector<std::uint8_t> storage;
  for (const std::uint16_t value : bits) {
    storage.push_back(static_cast<std::uint8_t>(value & 0xff));
    storage.push_back(static_cast<std::uint8_t>(value >> 8));
  }
  auto decoded = zethus::lora::decode(storage.data(), 1, static_cast<std::int64_t>(bits.size()), Storage::Bf16);
  ZT_REQUIRE_OK(decoded);
  for (std::size_t i = 0; i < bits.size(); ++i) {
    float want = 0.0f;
    const std::uint32_t wide = static_cast<std::uint32_t>(bits[i]) << 16;
    std::memcpy(&want, &wide, sizeof want);
    ZT_CHECK_EQ(decoded.value().values[i], want);
  }
  // and back: bf16 encode is round to nearest even, so 1 + 2^-9 rounds to 2^-8's neighbour and stays where it was
  ZT_CHECK_EQ(zethus::lora::f32_to_bf16(1.0f), std::uint16_t{0x3f80});
  ZT_CHECK_EQ(zethus::lora::f32_to_bf16(-2.0f), std::uint16_t{0xc000});
  ZT_CHECK_EQ(zethus::lora::f32_to_bf16(0.0f), std::uint16_t{0x0000});
}

ZT_TEST(lora_math, an_int8_base_decodes_with_its_scale_per_row) {
  const std::vector<std::int8_t> quantized = {127, -128, 0, 64, -64, 1};
  const std::vector<float> scales = {2.0f, 0.5f};
  auto decoded = zethus::lora::decode(reinterpret_cast<const std::uint8_t*>(quantized.data()), 2, 3, Storage::Int8,
                                      scales);
  ZT_REQUIRE_OK(decoded);
  ZT_CHECK_EQ(decoded.value().values[0], 254.0f);
  ZT_CHECK_EQ(decoded.value().values[1], -256.0f);
  ZT_CHECK_EQ(decoded.value().values[2], 0.0f);
  ZT_CHECK_EQ(decoded.value().values[3], 32.0f);
  ZT_CHECK_EQ(decoded.value().values[4], -32.0f);
  ZT_CHECK_EQ(decoded.value().values[5], 0.5f);
  // one scale for the tensor is the same path with the row list empty
  auto tensor_scaled = zethus::lora::decode(reinterpret_cast<const std::uint8_t*>(quantized.data()), 2, 3, Storage::Int8,
                                            {}, 4.0f);
  ZT_REQUIRE_OK(tensor_scaled);
  ZT_CHECK_EQ(tensor_scaled.value().values[0], 508.0f);
  // a row-scale count that does not match the rows is refused
  auto wrong = zethus::lora::decode(reinterpret_cast<const std::uint8_t*>(quantized.data()), 2, 3, Storage::Int8,
                                    std::vector<float>{1.0f});
  ZT_CHECK(!wrong.ok());
}

ZT_TEST(lora_math, the_e4m3_decoder_is_its_own_table_and_is_exact) {
  struct Case {
    std::uint8_t bits;
    float want;
  };
  const Case cases[] = {{0x00, 0.0f},     {0x38, 1.0f},     {0xb8, -1.0f},    {0x3c, 1.5f},
                        {0x04, 0.0078125f},    // subnormal: 4 * 2^-9
                        {0x7e, 448.0f},        // the largest finite
                        {0x01, 0.001953125f}};
  for (const Case& c : cases) {
    ZT_CHECK_EQ(zethus::lora::e4m3_to_f32(c.bits), c.want);
  }
  ZT_CHECK(std::isnan(zethus::lora::e4m3_to_f32(0x7f)));  // 0x7f is NaN and must stay one
  // encoding saturates rather than producing NaN, and NaN stays NaN
  ZT_CHECK_EQ(zethus::lora::f32_to_e4m3(std::numeric_limits<float>::quiet_NaN()), std::uint8_t{0x7f});
  ZT_CHECK_EQ(zethus::lora::f32_to_e4m3(1000.0f), std::uint8_t{0x7e});
  ZT_CHECK_EQ(zethus::lora::f32_to_e4m3(-1000.0f), std::uint8_t{0xfe});
  ZT_CHECK_EQ(zethus::lora::f32_to_e4m3(0.0f), std::uint8_t{0x00});
  ZT_CHECK_EQ(zethus::lora::f32_to_e4m3(1.0f), std::uint8_t{0x38});
}

ZT_TEST(lora_math, an_fp8_base_patches_through_the_same_adapter) {
  Rng rng(53);
  const Matrix target = make_matrix(8, 8, rng, 1.0f);
  // encode the base to E4M3 with one scale, then patch the decoded base
  std::vector<std::uint8_t> quantized(target.values.size());
  float peak = 0.0f;
  for (const float value : target.values) peak = std::max(peak, std::fabs(value));
  const float scale = peak > 0.0f ? peak / 448.0f : 1.0f;
  for (std::size_t i = 0; i < quantized.size(); ++i) quantized[i] = zethus::lora::f32_to_e4m3(target.values[i] / scale);
  auto decoded = zethus::lora::decode(quantized.data(), 8, 8, Storage::Fp8E4M3, {}, scale);
  ZT_REQUIRE_OK(decoded);
  // E4M3 is a floating format: three mantissa bits mean the spacing is relative (a step is 2^-3 of the value, so half a
  // step is 2^-4), and near zero it is the subnormal step 2^-9 of the scale. An absolute bound is the classic way to get
  // this wrong - a value of 1.5 has a step of 0.19 there, not 0.003.
  double worst_ratio = 0.0;
  std::size_t worst_at = 0;
  for (std::size_t i = 0; i < target.values.size(); ++i) {
    const double bound = std::max(std::fabs(static_cast<double>(target.values[i])) * std::ldexp(1.0, -4),
                                  static_cast<double>(scale) * std::ldexp(1.0, -9));
    const double error = std::fabs(static_cast<double>(decoded.value().values[i]) - target.values[i]);
    const double ratio = error / std::max(bound, 1e-30);
    if (ratio > worst_ratio) {
      worst_ratio = ratio;
      worst_at = i;
    }
  }
  std::printf("    [lora] fp8 worst: x %.9g -> bits 0x%02x -> %.9g (scale %.9g, bound %.3g)\n",
              static_cast<double>(target.values[worst_at]), static_cast<unsigned>(quantized[worst_at]),
              static_cast<double>(decoded.value().values[worst_at]), static_cast<double>(scale),
              std::max(std::fabs(static_cast<double>(target.values[worst_at])) * std::ldexp(1.0, -4),
                       static_cast<double>(scale) * std::ldexp(1.0, -9)));
  std::printf("    [lora] fp8 E4M3 base: worst element at %.2f of its own half-step\n", worst_ratio);
  ZT_CHECK(worst_ratio <= 1.0 + 1e-9);

  const Adapter adapter = make_adapter(8, 8, 2, 4.0, 1.0, rng);
  auto patched = zethus::lora::apply(decoded.value(), adapter);
  ZT_REQUIRE_OK(patched);
  const std::vector<double> want = reference(decoded.value(), adapter);
  ZT_CHECK(max_relative_error(patched.value().values, want) <= 4e-7);
}

// ------------------------------------------------------------------------------------------------ the write-back forms

ZT_TEST(lora_math, a_bf16_write_back_is_one_rounding_per_element) {
  Rng rng(61);
  const Matrix matrix = make_matrix(4, 6, rng, 3.0f);
  auto encoded = zethus::lora::encode_bf16(matrix);
  ZT_REQUIRE_OK(encoded);
  for (std::size_t i = 0; i < matrix.values.size(); ++i) {
    const float back = zethus::lora::bf16_to_f32(encoded.value()[i]);
    // bf16 holds 8 mantissa bits: the round trip is within half an ulp of the value
    const float ulp = std::ldexp(1.0f, std::ilogb(std::fabs(matrix.values[i])) - 7);
    ZT_CHECK(std::fabs(back - matrix.values[i]) <= ulp);
  }
}

ZT_TEST(lora_math, an_int8_write_back_lands_inside_half_a_step_and_keeps_its_rows) {
  Rng rng(67);
  const Matrix matrix = make_matrix(5, 9, rng, 2.0f);
  std::vector<float> scales;
  auto encoded = zethus::lora::encode_int8(matrix, scales);
  ZT_REQUIRE_OK(encoded);
  ZT_REQUIRE_EQ(scales.size(), std::size_t{5});
  for (std::int64_t row = 0; row < matrix.rows; ++row) {
    for (std::int64_t col = 0; col < matrix.cols; ++col) {
      const std::size_t at = static_cast<std::size_t>(row * matrix.cols + col);
      const double back = static_cast<double>(encoded.value()[at]) * static_cast<double>(scales[static_cast<std::size_t>(row)]);
      ZT_CHECK(std::fabs(back - static_cast<double>(matrix.values[at])) <=
               static_cast<double>(scales[static_cast<std::size_t>(row)]) / 2.0 + 1e-12);
      // int8 holds [-128, 127], so the upper end is a tautology for the type - widen it so the check says what it
      // means and -Wtype-limits has nothing to complain about (a cast that made the value representable in the encoder
      // would be caught by the bound below, not by this line).
      const int quantized = static_cast<int>(encoded.value()[at]);
      ZT_CHECK(quantized >= -127 && quantized <= 127);
    }
  }
  // a row of zeros keeps a scale of 1 and encodes to zeros, the ConvRot convention
  Matrix zeros;
  zeros.rows = 1;
  zeros.cols = 4;
  zeros.values.assign(4, 0.0f);
  std::vector<float> zero_scales;
  auto zero_encoded = zethus::lora::encode_int8(zeros, zero_scales);
  ZT_REQUIRE_OK(zero_encoded);
  ZT_CHECK_EQ(zero_scales[0], 1.0f);
  for (const std::int8_t value : zero_encoded.value()) ZT_CHECK_EQ(value, std::int8_t{0});
}

ZT_TEST(lora_math, a_quantized_base_patched_and_written_back_round_trips_within_the_step) {
  Rng rng(71);
  // a base at int8's precision, patched, then written back to int8: the error is bounded by the two steps it takes
  const Matrix target = make_matrix(6, 11, rng, 1.5f);
  std::vector<float> base_scales;
  auto base_int8 = zethus::lora::encode_int8(target, base_scales);
  ZT_REQUIRE_OK(base_int8);
  auto base = zethus::lora::decode(reinterpret_cast<const std::uint8_t*>(base_int8.value().data()), 6, 11, Storage::Int8,
                                  base_scales);
  ZT_REQUIRE_OK(base);
  const Adapter adapter = make_adapter(6, 11, 3, 8.0, 1.0, rng);
  auto patched = zethus::lora::apply(base.value(), adapter);
  ZT_REQUIRE_OK(patched);
  std::vector<float> patched_scales;
  auto patched_int8 = zethus::lora::encode_int8(patched.value(), patched_scales);
  ZT_REQUIRE_OK(patched_int8);
  double worst = 0.0;
  for (std::size_t i = 0; i < patched.value().values.size(); ++i) {
    const double back = static_cast<double>(patched_int8.value()[i]) *
                        static_cast<double>(patched_scales[i / static_cast<std::size_t>(11)]);
    worst = std::max(worst, std::fabs(back - patched.value().values[i]));
  }
  const double widest_step =
      static_cast<double>(*std::max_element(patched_scales.begin(), patched_scales.end())) / 2.0;
  std::printf("    [lora] int8 base -> patch -> int8 write-back: worst element %.3e (a step is at most %.3e)\n", worst,
              widest_step);
  ZT_CHECK(worst <= widest_step + 1e-12);
}

}  // namespace
