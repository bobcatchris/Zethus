#include "zethus/core/h3_pdd.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "zethus/runtime/strutil.hpp"

// The engine's plans are float64 products and quotients of float64 grid nodes; a fused multiply-add would round differently. Nothing here
// may be contracted.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

namespace zethus::h3 {
namespace {

// torch.linspace(1.0, 0.0, steps, dtype=float64)[i]: PyTorch's own formulation, the first half counted up from the start and the second
// half down from the end, so that the two ends are exact whatever the step.
double linspace_one_to_zero(std::uint32_t i, std::uint32_t steps) noexcept {
  const double step = (0.0 - 1.0) / static_cast<double>(steps - 1);
  const std::uint32_t halfway = steps / 2;
  return i < halfway ? 1.0 + step * static_cast<double>(i) : 0.0 - step * static_cast<double>(steps - i - 1);
}

}  // namespace

double shifted_sigma(double shift, double sigma) noexcept { return shift * sigma / (1.0 + (shift - 1.0) * sigma); }

std::vector<double> pdd_time_grid(double shift, std::uint32_t num_steps, double max_t) {
  std::vector<double> grid(static_cast<std::size_t>(num_steps) + 1);
  if (num_steps == 0) {
    grid[0] = 1.0 - max_t * shifted_sigma(shift, 1.0);
    return grid;
  }
  for (std::uint32_t i = 0; i <= num_steps; ++i) grid[i] = 1.0 - max_t * shifted_sigma(shift, linspace_one_to_zero(i, num_steps + 1));
  return grid;
}

Result<std::vector<std::vector<double>>> pdd_sampling_plans_for_sigmas(std::span<const float> sigmas, double shift, std::uint32_t num_steps,
                                                                      double max_t) {
  if (num_steps == 0) return make_error(Errc::InvalidArgument, "MiniMax H3 PDD needs at least one fine interval");
  if (sigmas.size() < 2) return make_error(Errc::InvalidArgument, "MiniMax H3 PDD needs at least two sigma boundaries (one interval)");
  const std::vector<double> fine = pdd_time_grid(shift, num_steps, max_t);

  std::vector<std::vector<double>> plans;
  plans.reserve(sigmas.size() - 1);
  for (std::size_t k = 0; k + 1 < sigmas.size(); ++k) {
    const double start = 1.0 - static_cast<double>(sigmas[k]);
    const double end = 1.0 - static_cast<double>(sigmas[k + 1]);
    const double span = end - start;
    if (!(span > 0.0)) {
      return make_error(Errc::InvalidArgument, "MiniMax H3 PDD requires strictly descending sigma boundaries");
    }
    std::vector<double> plan(num_steps);
    double total = 0.0;
    for (std::uint32_t j = 0; j < num_steps; ++j) {
      double overlap = std::min(fine[j + 1], end) - std::max(fine[j], start);
      if (overlap < 0.0) overlap = 0.0;
      plan[j] = overlap;
      total += overlap;
    }
    // torch.isclose(overlap.sum(), span, rtol=1e-6, atol=1e-8)
    if (!(std::fabs(total - span) <= 1e-8 + 1e-6 * std::fabs(span))) {
      return make_error(Errc::InvalidArgument, strf("MiniMax H3 PDD sigma interval [%.6f, %.6f] is outside its trained grid", 1.0 - start, 1.0 - end));
    }
    for (double& share : plan) share /= span;
    plans.push_back(std::move(plan));
  }
  return plans;
}

Result<PddHead> make_pdd_head(std::span<const float> stacked_weight, std::span<const float> stacked_bias, std::uint32_t num_steps,
                              std::uint32_t out_features, std::uint32_t in_features, bool relative_heads) {
  if (num_steps < 2 || out_features == 0 || in_features == 0) {
    return make_error(Errc::InvalidArgument, strf("PDD head: %u heads of %u x %u is not a head stack", num_steps, out_features, in_features));
  }
  const std::size_t per_head = static_cast<std::size_t>(out_features) * in_features;
  if (stacked_weight.size() != per_head * num_steps || stacked_bias.size() != static_cast<std::size_t>(out_features) * num_steps) {
    return make_error(Errc::InvalidArgument, strf("PDD head: %u heads of %u x %u need %zu weights and %zu biases, got %zu and %zu", num_steps,
                                                  out_features, in_features, per_head * num_steps,
                                                  static_cast<std::size_t>(out_features) * num_steps, stacked_weight.size(), stacked_bias.size()));
  }
  PddHead head;
  head.num_steps = num_steps;
  head.out_features = out_features;
  head.in_features = in_features;
  head.base_weight.assign(stacked_weight.begin(), stacked_weight.begin() + static_cast<std::ptrdiff_t>(per_head));
  head.base_bias.assign(stacked_bias.begin(), stacked_bias.begin() + out_features);
  head.delta_weight.resize(per_head * (num_steps - 1));
  head.delta_bias.resize(static_cast<std::size_t>(out_features) * (num_steps - 1));
  for (std::uint32_t n = 1; n < num_steps; ++n) {
    const float* src = stacked_weight.data() + static_cast<std::size_t>(n) * per_head;
    float* dst = head.delta_weight.data() + static_cast<std::size_t>(n - 1) * per_head;
    // relative_heads: the stack already holds deltas against head 0 (ComfyUI exports add them to the base at
    // inference); otherwise the stack holds absolute heads (Zethus) and the delta is head n minus head 0.
    for (std::size_t i = 0; i < per_head; ++i) dst[i] = relative_heads ? src[i] : src[i] - head.base_weight[i];
    const float* bsrc = stacked_bias.data() + static_cast<std::size_t>(n) * out_features;
    float* bdst = head.delta_bias.data() + static_cast<std::size_t>(n - 1) * out_features;
    for (std::uint32_t o = 0; o < out_features; ++o) bdst[o] = relative_heads ? bsrc[o] : bsrc[o] - head.base_bias[o];
  }
  return head;
}

Result<PddFused> fuse_pdd_head(const PddHead& head, std::span<const double> plan) {
  if (plan.size() != head.num_steps) {
    return make_error(Errc::InvalidArgument, strf("PDD head: a plan has %u weights, this one has %zu", head.num_steps, plan.size()));
  }
  const std::size_t per_head = static_cast<std::size_t>(head.out_features) * head.in_features;
  PddFused fused;
  fused.weight.assign(per_head, 0.0F);
  fused.bias.assign(head.out_features, 0.0F);
  for (std::uint32_t n = 1; n < head.num_steps; ++n) {
    const float share = static_cast<float>(plan[n]);  // the engine's plan, as float32 (the heads' dtype)
    const float* delta = head.delta_weight.data() + static_cast<std::size_t>(n - 1) * per_head;
    float* weight = fused.weight.data();
    for (std::size_t i = 0; i < per_head; ++i) weight[i] += share * delta[i];
    const float* bias_delta = head.delta_bias.data() + static_cast<std::size_t>(n - 1) * head.out_features;
    for (std::uint32_t o = 0; o < head.out_features; ++o) fused.bias[o] += share * bias_delta[o];
  }
  return fused;
}

}  // namespace zethus::h3
