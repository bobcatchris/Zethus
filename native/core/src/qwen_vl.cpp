// Qwen3-VL helpers shared by the native pipelines. The scalar host-side runner that used to live
// here was removed (Z-843): see the note in zethus/core/qwen_vl.hpp - every native Qwen3-VL text
// encode runs on the device through zethus/core/h3_text.hpp.

#include "zethus/core/qwen_vl.hpp"

#include <cmath>

namespace zethus::core::qwen_vl {

void compute_mrope_cos_sin(
    std::uint32_t pos_t,
    std::uint32_t pos_h,
    std::uint32_t pos_w,
    const std::vector<std::uint32_t>& mrope_sections,
    std::uint32_t head_dim,
    double rope_theta,
    std::span<float> out_cos,
    std::span<float> out_sin) {
  const std::uint32_t half_dim = head_dim / 2;
  const std::uint32_t s0 = !mrope_sections.empty() ? mrope_sections[0] : 24;
  const std::uint32_t s1 = mrope_sections.size() > 1 ? mrope_sections[1] : 20;

  for (std::uint32_t i = 0; i < half_dim; ++i) {
    const std::uint32_t pos = (i < s0) ? pos_t : (i < s0 + s1) ? pos_h : pos_w;
    const double inv_freq = 1.0 / std::pow(rope_theta, (2.0 * i) / static_cast<double>(head_dim));
    const double angle = static_cast<double>(pos) * inv_freq;
    out_cos[i] = static_cast<float>(std::cos(angle));
    out_sin[i] = static_cast<float>(std::sin(angle));
  }
}

}  // namespace zethus::core::qwen_vl
