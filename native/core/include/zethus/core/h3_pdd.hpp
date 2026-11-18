// The parallel-decoding distillation (PDD) of FastH3: the fine time grid its heads were trained on, the plan that fuses the heads for one
// sampler step, and the flow schedule of a student that runs on that grid. Ported from the engine's models/minimax_h3/pdd.py
// (pdd_time_grid, pdd_sampling_plans_for_sigmas, MiniMaxH3ParallelHead.forward) and the grid_max_t lines of pipeline.py.
//
// What a PDD head is: the final layer's output Linear has one set of weights for every interval of a fine grid (32 of them), and a sampler
// step that spans several of those intervals uses the head that is their time-weighted blend. The checkpoint stores the 32 heads whole; the
// engine turns them into the first head (the base Linear) and 31 deltas against it, and a step's plan -- 32 weights, each the share of the
// step an interval covers -- gives  base + sum_n plan[n] * delta_n  (the first weight does not appear: the plan sums to one, so the base's
// share is what the deltas leave of it). `fuse_pdd_head` builds that weight and bias for one step.
//
// The grid is the shifted flow schedule cut into num_steps equal base intervals and scaled to [0, max_t]: times are 1 - max_t * shifted(1 -
// i / num_steps), shifted(shift, s) = shift * s / (1 + (shift - 1) * s). FastH3 Omni runs max_t = 0.999, so the sampler's own sigmas (and the
// initial noise) are scaled by 0.999 too, and a step's sigma boundaries land on grid nodes up to float32 rounding, which is why the plan is
// computed from the overlaps and not looked up.
//
// Pure host code; every figure that the engine computes in float64 is a float64 here, with floating-point contraction off. The grids and
// plans are the engine's to the last bit for every interval count that is a power of two (FastH3's 32 and the others the test tries: the
// base nodes 1 - i/n are exact there). Another count can differ by an ulp in a node: torch.linspace forms the nodes of a vector of outputs
// as base + step * lane, so the nodes depend on the CPU's vector width, and this port uses the scalar formula of the same function.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "zethus/runtime/result.hpp"

namespace zethus::h3 {

// The fine grid's interval count (the checkpoint's pdd_steps).
inline constexpr std::uint32_t kPddNumSteps = 32;

// shift * sigma / (1 + (shift - 1) * sigma), in float64.
double shifted_sigma(double shift, double sigma) noexcept;

// Times of the fine grid's nodes, num_steps + 1 of them, increasing from 1 - max_t (the noisiest node) to 1.
std::vector<double> pdd_time_grid(double shift, std::uint32_t num_steps = kPddNumSteps, double max_t = 1.0);

// One plan per interval between consecutive `sigmas` (descending, on the grid scaled to max_t; float32 as the sampler holds them): the
// share of the interval that each of the num_steps fine intervals covers, as [intervals][num_steps] float64. Refused, as the engine's
// ValueError: a boundary that does not descend, and an interval that reaches outside the grid (its overlaps with the fine intervals do not
// add up to its length within rtol 1e-6, atol 1e-8).
Result<std::vector<std::vector<double>>> pdd_sampling_plans_for_sigmas(std::span<const float> sigmas, double shift,
                                                                      std::uint32_t num_steps = kPddNumSteps, double max_t = 1.0);

// The heads of one output layer, as the final layer holds them: the base Linear and the deltas of the other num_steps - 1 heads against it.
// Built from the checkpoint's stacked heads [num_steps, out, in] (weights) and [num_steps, out] (biases), all float32.
struct PddHead {
  std::uint32_t num_steps{0};
  std::uint32_t out_features{0};
  std::uint32_t in_features{0};
  std::vector<float> base_weight;   // [out, in]: head 0
  std::vector<float> base_bias;     // [out]
  std::vector<float> delta_weight;  // [num_steps - 1, out, in]: head n - head 0, float32
  std::vector<float> delta_bias;    // [num_steps - 1, out]
};

// Splits the stacked heads (Errc::InvalidArgument for sizes that do not match).
Result<PddHead> make_pdd_head(std::span<const float> stacked_weight, std::span<const float> stacked_bias, std::uint32_t num_steps,
                              std::uint32_t out_features, std::uint32_t in_features, bool relative_heads = false);

// The delta of a step: weight [out, in] and bias [out] float32, sum over n >= 1 of float32(plan[n]) * delta_n, as the engine's einsum over the
// plan's float32 copy. `plan` has num_steps entries (its first is not used). Errc::InvalidArgument for a plan of another length.
struct PddFused {
  std::vector<float> weight;
  std::vector<float> bias;
};
Result<PddFused> fuse_pdd_head(const PddHead& head, std::span<const double> plan);

}  // namespace zethus::h3
