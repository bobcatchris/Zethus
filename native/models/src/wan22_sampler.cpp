#include "zethus/models/wan22_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace zethus::models::wan22 {
namespace {

bool finite(std::span<const float> values) {
  return std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); });
}

float log_snr(float sigma) {
  return std::log(1.0f - sigma) - std::log(sigma);
}

struct Update {
  float ratio;
  float weight;
  float h;
  float phi;
};

Update update(float from, float to) {
  const float h = log_snr(to) - log_snr(from);
  const float phi = std::expm1(-h);
  return {to / from, -(1.0f - to) * phi, h, phi};
}

}  // namespace

Result<std::vector<SamplerStep>> sampler_schedule(const SamplerConfig& config) {
  if (config.steps == 0 || config.steps > 1000 || !std::isfinite(config.shift) || config.shift <= 0 ||
      config.switch_threshold < 0 || config.switch_threshold > 1000 ||
      !std::isfinite(config.high_guidance) || config.high_guidance <= 0 ||
      !std::isfinite(config.low_guidance) || config.low_guidance <= 0) {
    return make_error(Errc::InvalidArgument, "wan22 sampler: invalid steps, shift, switch threshold or guidance");
  }
  std::vector<SamplerStep> steps(config.steps);
  // The vendored scheduler derives sigma_max in float32 before numpy.linspace and shifting in float64.
  const double maximum = static_cast<double>(1.0f - 0.001f);
  for (std::uint32_t i = 0; i < config.steps; ++i) {
    const double raw = maximum + (0.0 - maximum) * (static_cast<double>(i) / config.steps);
    const double shifted = config.shift * raw / (1.0 + (config.shift - 1.0) * raw);
    const float sigma = static_cast<float>(shifted);
    if (!(sigma > 0.0f && sigma < 1.0f) || (i > 0 && !(sigma < steps[i - 1].sigma))) {
      return make_error(Errc::InvalidArgument, "wan22 sampler: shift produces a degenerate sigma grid");
    }
    const auto timestep = static_cast<std::int64_t>(shifted * 1000.0);
    const bool low = timestep <= config.switch_threshold;
    steps[i] = {i, timestep, sigma, 0.0f, low ? Component::Low : Component::High,
                low ? config.low_guidance : config.high_guidance};
    if (i > 0) steps[i - 1].sigma_next = sigma;
  }
  return steps;
}

Result<std::vector<float>> sample_unipc(const SamplerConfig& config, std::span<const float> initial,
                                       const SamplerCallbacks& callbacks) {
  auto schedule = sampler_schedule(config);
  if (!schedule) return std::move(schedule).take_error();
  if (initial.empty() || !finite(initial) || !callbacks.denoise) {
    return make_error(Errc::InvalidArgument, "wan22 sampler: finite nonempty latent and denoiser required");
  }
  const auto cancelled = [&]() { return callbacks.cancel && callbacks.cancel(); };
  const std::size_t n = initial.size();
  std::vector<float> x(initial.begin(), initial.end());
  std::vector<float> positive(n), negative(n), current(n), previous(n), older(n), last_sample(n), next(n);
  std::uint32_t last_order = 1;
  for (const SamplerStep& step : *schedule) {
    if (cancelled()) return make_error(Errc::Cancelled, "wan22 sampler: cancelled before denoise");
    auto status = callbacks.denoise(step, false, x, positive);
    if (!status) return std::move(status).take_error();
    if (cancelled()) return make_error(Errc::Cancelled, "wan22 sampler: cancelled after positive denoise");
    if (!finite(positive)) return make_error(Errc::Corrupt, "wan22 sampler: non-finite positive velocity");
    if (step.guidance != 1.0f) {
      status = callbacks.denoise(step, true, x, negative);
      if (!status) return std::move(status).take_error();
      if (cancelled()) return make_error(Errc::Cancelled, "wan22 sampler: cancelled after negative denoise");
      if (!finite(negative)) return make_error(Errc::Corrupt, "wan22 sampler: non-finite negative velocity");
      for (std::size_t j = 0; j < n; ++j) positive[j] = negative[j] + step.guidance * (positive[j] - negative[j]);
    }
    for (std::size_t j = 0; j < n; ++j) current[j] = x[j] - step.sigma * positive[j];

    if (step.index > 0) {
      const float from = (*schedule)[step.index - 1].sigma;
      const Update c = update(from, step.sigma);
      float rho_old = 0.0f, rho_current = 0.5f, rk = 1.0f;
      if (last_order == 2) {
        rk = (log_snr((*schedule)[step.index - 2].sigma) - log_snr(from)) / c.h;
        const float hh = -c.h;
        const float phi2 = c.phi / hh - 1.0f;
        const float b1 = phi2 / c.phi;
        const float b2 = 2.0f * (phi2 / hh - 0.5f) / c.phi;
        rho_old = (b2 - b1) / (rk - 1.0f);
        rho_current = b1 - rho_old;
      }
      for (std::size_t j = 0; j < n; ++j) {
        const float delta = last_order == 2 ? (older[j] - previous[j]) / rk : 0.0f;
        x[j] = c.ratio * last_sample[j] + c.weight * previous[j] +
               c.weight * (rho_old * delta + rho_current * (current[j] - previous[j]));
      }
    }

    older.swap(previous);
    previous.swap(current);
    last_sample = x;
    last_order = std::min({2u, step.index + 1, config.steps - step.index});
    if (step.sigma_next == 0.0f) {
      next = previous;
    } else {
      const Update p = update(step.sigma, step.sigma_next);
      float rk = 1.0f;
      if (last_order == 2) rk = (log_snr((*schedule)[step.index - 1].sigma) - log_snr(step.sigma)) / p.h;
      for (std::size_t j = 0; j < n; ++j) {
        const float delta = last_order == 2 ? 0.5f * ((older[j] - previous[j]) / rk) : 0.0f;
        next[j] = p.ratio * x[j] + p.weight * previous[j] + p.weight * delta;
      }
    }
    if (!finite(next)) return make_error(Errc::Corrupt, "wan22 sampler: non-finite UniPC result");
    x.swap(next);
    if (cancelled()) return make_error(Errc::Cancelled, "wan22 sampler: cancelled after update");
    if (callbacks.progress) callbacks.progress(step, x);
  }
  return x;
}

}  // namespace zethus::models::wan22
