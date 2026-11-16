#include "zt_test.hpp"

#include <cmath>
#include <vector>

#include "zethus/core/qwen_vl.hpp"

using namespace zethus;
using namespace zethus::core::qwen_vl;

ZT_TEST(qwen_vl, config_variants_geometry) {
  const auto c4b = Qwen3VLConfig::for_variant(Qwen3VLVariant::Qwen3VL_4B);
  ZT_CHECK_EQ(c4b.hidden_size, 2560u);
  ZT_CHECK_EQ(c4b.intermediate_size, 9728u);
  ZT_CHECK_EQ(c4b.num_layers, 36u);
  ZT_CHECK_EQ(c4b.num_heads, 32u);
  ZT_CHECK_EQ(c4b.num_kv_heads, 8u);
  ZT_CHECK_EQ(c4b.head_dim, 128u);

  const auto c8b = Qwen3VLConfig::for_variant(Qwen3VLVariant::Qwen3VL_8B);
  ZT_CHECK_EQ(c8b.hidden_size, 4096u);
  ZT_CHECK_EQ(c8b.intermediate_size, 12288u);
  ZT_CHECK_EQ(c8b.num_layers, 36u);
  ZT_CHECK_EQ(c8b.num_heads, 32u);
  ZT_CHECK_EQ(c8b.num_kv_heads, 8u);

  const auto c32b = Qwen3VLConfig::for_variant(Qwen3VLVariant::Qwen3VL_32B);
  ZT_CHECK_EQ(c32b.hidden_size, 5120u);
  ZT_CHECK_EQ(c32b.intermediate_size, 25600u);
  ZT_CHECK_EQ(c32b.num_layers, 50u);
  ZT_CHECK_EQ(c32b.num_heads, 64u);
  ZT_CHECK_EQ(c32b.num_kv_heads, 8u);
}

ZT_TEST(qwen_vl, mrope_cos_sin_orthonormality_and_sections) {
  const std::vector<std::uint32_t> sections{24, 20, 20};
  const std::uint32_t head_dim = 128;
  const std::uint32_t half_dim = 64;

  std::vector<float> cos_vals(half_dim);
  std::vector<float> sin_vals(half_dim);

  compute_mrope_cos_sin(0, 0, 0, sections, head_dim, 5000000.0, cos_vals, sin_vals);
  for (std::uint32_t i = 0; i < half_dim; ++i) {
    ZT_CHECK(std::fabs(cos_vals[i] - 1.0f) < 1e-6f);
    ZT_CHECK(std::fabs(sin_vals[i] - 0.0f) < 1e-6f);
  }

  // Vary pos_t, pos_h, pos_w
  compute_mrope_cos_sin(10, 20, 30, sections, head_dim, 5000000.0, cos_vals, sin_vals);
  for (std::uint32_t i = 0; i < half_dim; ++i) {
    const float norm = cos_vals[i] * cos_vals[i] + sin_vals[i] * sin_vals[i];
    ZT_CHECK(std::fabs(norm - 1.0f) < 1e-5f);
  }

  // Check section separation: when pos_t changes, only indices 0..23 change
  std::vector<float> cos_t2(half_dim), sin_t2(half_dim);
  compute_mrope_cos_sin(99, 20, 30, sections, head_dim, 5000000.0, cos_t2, sin_t2);
  for (std::uint32_t i = 0; i < 24; ++i) {
    ZT_CHECK(cos_vals[i] != cos_t2[i]);
  }
  for (std::uint32_t i = 24; i < half_dim; ++i) {
    ZT_CHECK_EQ(cos_vals[i], cos_t2[i]);
    ZT_CHECK_EQ(sin_vals[i], sin_t2[i]);
  }
}

ZT_TEST(qwen_vl, load_refuses_when_absent) {
  Result<std::unique_ptr<Qwen3VLRunner>> runner =
      Qwen3VLRunner::load(*reinterpret_cast<host::Context*>(0x10), "outputs/no_such_qwen3vl_checkpoint.safetensors");
  ZT_CHECK_ERR(runner, Errc::NotFound);
}

ZT_TEST(qwen_vl, load_honors_cancellation) {
  Result<std::unique_ptr<Qwen3VLRunner>> runner =
      Qwen3VLRunner::load(*reinterpret_cast<host::Context*>(0x10), "outputs/no_such_checkpoint.safetensors", {},
                          [] { return true; });
  ZT_CHECK_ERR(runner, Errc::Cancelled);
}
