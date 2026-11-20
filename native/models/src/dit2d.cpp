#include "zethus/models/dit2d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

#include "zethus/runtime/strutil.hpp"

namespace zethus::models::dit2d {

namespace {

// The Qwen Image 2.1 Turbo ladder, from the worker's models/qwen21/schedulers.py
// (QwenImage21TurboScheduler.sample_sigmas): the eight shipped sigmas, then the terminal
// 0 the flow-match step appends (the step pairs the ladder with its own tail).
constexpr double kTurboLadder[] = {1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0};
}  // namespace

std::span<const double> qwen21_turbo_sigmas() noexcept { return std::span<const double>(kTurboLadder); }

std::vector<double> flowmatch_ladder(std::uint32_t steps) noexcept {
  // The diffusers FlowMatchEulerDiscreteScheduler ladder the Qwen21 base/noctq run:
  // `timesteps = linspace(sigma_to_t(sigma_max), sigma_to_t(sigma_min), steps)` with the
  // default sigma_max = 1.0 / sigma_min = 0.0 and shift 1.0, i.e. linspace(1, 0, steps),
  // plus the terminal sigma the step appends (torch.cat([sigmas, torch.zeros(1)])).
  std::vector<double> out(static_cast<std::size_t>(steps) + 1);
  const double span = steps > 1 ? static_cast<double>(steps - 1) : 1.0;
  for (std::uint32_t i = 0; i < steps; ++i) out[i] = 1.0 - static_cast<double>(i) / span;
  out[steps] = 0.0;
  return out;
}

std::vector<double> krea2_ladder(std::uint32_t seq_len, std::uint32_t steps, std::uint32_t x1, std::uint32_t x2,
                                 double y1, double y2, double sigma) noexcept {
  // The worker's _timesteps (krea2_main.py): ts = linspace(1, 0, steps + 1), bent by the
  // piecewise line mu = slope * seq_len + (y1 - slope * x1) into ts = exp(mu)/(exp(mu) +
  // (1/ts - 1)^sigma). x1 = (256 // align)^2 and x2 = (1280 // align)^2 are the worker's
  // pipeline values (the pipeline calls _timesteps(x.shape[1], steps, x1, x2, ...) with
  // align = compression(8) * patch(2)).
  std::vector<double> ts(static_cast<std::size_t>(steps) + 1);
  for (std::uint32_t i = 0; i <= steps; ++i) ts[i] = 1.0 - static_cast<double>(i) / static_cast<double>(steps);
  const double slope = (y2 - y1) / static_cast<double>(x2 - x1);
  const double mu = slope * static_cast<double>(seq_len) + (y1 - slope * static_cast<double>(x1));
  for (std::uint32_t i = 0; i <= steps; ++i) {
    ts[i] = std::exp(mu) / (std::exp(mu) + std::pow(1.0 / ts[i] - 1.0, sigma));
  }
  return ts;
}

void euler_update(std::span<float> x, std::span<const float> velocity, double sigma, double sigma_next) noexcept {
  // The worker's denoise loop (krea2_main.py): img = img + (tprev - tcurr) * v — the
  // FlowMatchEulerDiscreteScheduler step: prev_sample = sample + dt * model_output, dt =
  // sigma_next - sigma.
  const double dt = sigma_next - sigma;
  for (std::size_t i = 0; i < x.size(); ++i) {
    x[i] += static_cast<float>(dt * static_cast<double>(velocity[i]));
  }
}

namespace {

// engine_bridge.py FAMILY_SPECS, in its own order: qwen21_base 40 steps, qwen21_turbo 8, qwen21_noctq 25,
// krea_noct 8, krea2_turbo 8, krea2_raw 52 (the undistilled vendor checkpoint). Every one is kind "image" and
// every one is served on the same 32-pixel grid.
constexpr std::array<FamilySpec, 6> kFamilies{{
    {Family::Qwen21Base, "qwen21_base", 40, 32},
    {Family::Qwen21Turbo, "qwen21_turbo", 8, 32},
    {Family::Qwen21NoctQ, "qwen21_noctq", 25, 32},
    {Family::KreaNoct, "krea_noct", 8, 32},
    {Family::Krea2Turbo, "krea2_turbo", 8, 32},
    {Family::Krea2Raw, "krea2_raw", 52, 32},
}};

}  // namespace

std::span<const FamilySpec> families() noexcept { return kFamilies; }

const FamilySpec* find_family(std::string_view id) noexcept {
  for (const FamilySpec& spec : kFamilies) {
    if (spec.id == id) return &spec;
  }
  return nullptr;
}

Result<StillPlan> plan(std::string_view id, const StillRequest& request) {
  const FamilySpec* spec = find_family(id);
  if (spec == nullptr) {
    return make_error(Errc::Unsupported,
                      strf("dit2d: '%s' is not a still-image family this lane carries", std::string(id).c_str()));
  }
  if (request.width == 0 || request.height == 0) {
    return make_error(Errc::InvalidArgument,
                      strf("dit2d: a still image needs both sides above zero (%ux%u asked)", request.width, request.height));
  }
  // The engine's own rounding, down to the grid with the grid as the floor, so the picture is the one the
  // request would have rendered on the worker route.
  const auto snap = [spec](std::uint32_t side) {
    return std::max<std::uint32_t>(spec->size_snap, (side / spec->size_snap) * spec->size_snap);
  };
  StillPlan out;
  out.width = snap(request.width);
  out.height = snap(request.height);
  out.steps = request.steps == 0 ? spec->steps : request.steps;
  return out;
}

}  // namespace zethus::models::dit2d
