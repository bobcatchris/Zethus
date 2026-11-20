// The still-image families of the native 2D DiT lane (Z-833): Qwen Image 2.1 (base, turbo, noct-Q) and Krea 2
// (noct, turbo, raw). They are one transformer shape behind two checkpoint lineages, so the native side carries
// one table for all six: the family key the gateway routes on, the schedule the family is distilled for, and the
// size grid the engine serves it at.
//
// The ids, the step counts and the grid below are the ones backend/app/engine/engine_bridge.py lists in
// FAMILY_SPECS for these six keys, and a native test fails if the two ever drift apart. Nothing here is a
// qualification: a family in this table is one the native lane can name, not one it has proven.
#pragma once

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "zethus/runtime/result.hpp"

namespace zethus::models::dit2d {

enum class Family : unsigned char {
  Qwen21Base,
  Qwen21Turbo,
  Qwen21NoctQ,
  KreaNoct,
  Krea2Turbo,
  Krea2Raw,
};

struct FamilySpec {
  Family family;
  std::string_view id;      // the FAMILY_SPECS key the gateway routes on
  std::uint32_t steps;      // the schedule the family ships (8 distilled, 40 base, 52 raw)
  std::uint32_t size_snap;  // the engine's size grid for this family, in pixels
};

std::span<const FamilySpec> families() noexcept;
const FamilySpec* find_family(std::string_view id) noexcept;

// What a still request asks for. `steps` of 0 means "the family's own schedule", which is how a turbo request
// reaches the 8-step path without naming the number.
struct StillRequest {
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  std::uint32_t steps = 0;
};

struct StillPlan {
  std::uint32_t width = 0;   // snapped to the family's grid
  std::uint32_t height = 0;
  std::uint32_t steps = 0;   // the request's, or the family's when the request named none
};

// The plan a still request resolves to, or the refusal. The engine serves a side rounded DOWN to the family's
// grid with the grid itself as the floor (engine_bridge.py `_snap`: `max(minimum, (value // multiple) * multiple)`),
// so a native plan that rounds up would render a different picture for the same request.
//
// Refused: a family this table does not carry (Errc::Unsupported), and a side of zero (Errc::InvalidArgument).
Result<StillPlan> plan(std::string_view id, const StillRequest& request);

// ----------------------------------------------------------------------------------------------- the flow-match ladders (B3)

// The Qwen Image 2.1 Turbo ladder: the eight sigmas the worker ships
// (models/qwen21/schedulers.py QwenImage21TurboScheduler), plus the trailing 0 the flow-match
// Euler update steps down to. Entry 0 is 1; the last is 0.
std::span<const double> qwen21_turbo_sigmas() noexcept;

// The ladder the diffusers FlowMatchEulerDiscreteScheduler ships for the Qwen21 base/noctq
// schedules: sigmas of linspace(1, 1/steps, steps), with shift 1.0 (the base has no dynamic
// shift) plus the trailing 0.
std::vector<double> flowmatch_ladder(std::uint32_t steps) noexcept;

// The ladder the Krea 2 worker ships (_timesteps, krea2_main.py): linspace(1, 0, steps + 1)
// bent by the piecewise line mu = slope * seq_len + (y1 - slope * x1) into
// ts = exp(mu) / (exp(mu) + (1/ts - 1)^sigma). `x1`/`x2` are the worker's
// (256 // align)^2 / (1280 // align)^2 with align = 8 * patch (see the pipeline's `_prepare`
// call: x1 = (256 // align)^2, x2 = (1280 // align)^2). Entry 0 is 1; the last is 0.
std::vector<double> krea2_ladder(std::uint32_t seq_len, std::uint32_t steps, std::uint32_t x1, std::uint32_t x2,
                                 double y1 = 0.5, double y2 = 1.15, double sigma = 1.0) noexcept;

// One flow-match Euler step: x += (sigma_next - sigma) * velocity (the worker's denoise loop).
void euler_update(std::span<float> x, std::span<const float> velocity, double sigma, double sigma_next) noexcept;

}  // namespace zethus::models::dit2d
