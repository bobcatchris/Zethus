#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "zethus/models/wan22.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::models::wan22 {

struct SamplerConfig {
  std::uint32_t steps{16};
  double shift{5.0};
  std::int64_t switch_threshold{900};
  float high_guidance{3.5f};
  float low_guidance{3.5f};
};

struct SamplerStep {
  std::uint32_t index{0};
  std::int64_t timestep{0};
  float sigma{0};
  float sigma_next{0};
  Component expert{Component::High};
  float guidance{3.5f};
};

Result<std::vector<SamplerStep>> sampler_schedule(const SamplerConfig& config = {});

using DenoiseFn = std::function<Status(const SamplerStep&, bool negative, std::span<const float>, std::span<float>)>;

struct SamplerCallbacks {
  DenoiseFn denoise;
  std::function<bool()> cancel;
  std::function<void(const SamplerStep&, std::span<const float>)> progress;
};

// FlowUniPCMultistepScheduler: predict_x0, bh2, order 2, lower_order_final, no thresholding.
Result<std::vector<float>> sample_unipc(const SamplerConfig& config, std::span<const float> initial,
                                       const SamplerCallbacks& callbacks);

}  // namespace zethus::models::wan22
