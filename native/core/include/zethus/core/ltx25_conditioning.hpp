// The parts of the LTX 2.5 forward that are formulas of a few numbers rather than layers: the sinusoidal timestep embedding and
// the split RoPE tables.
//
// Both are formed in float32, in the order the engine forms them, and that is deliberate. The angles of the RoPE tables reach
// about 1.6e4 radians, so rounding the angle to float32 moves cos and sin by up to 1e-3; the timestep's sinusoid has arguments
// up to about 1e3. A float64 evaluation would be closer to the mathematical value and further from the model the checkpoint
// was trained with. What is done in float64 is what the engine does in float64: the frequency grid of the RoPE tables.
#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include "zethus/runtime/result.hpp"

namespace zethus::ltx25 {

// The sinusoidal embedding of one timestep, `width` values (even): the cosines of timestep * f_i for i below width / 2, then
// the sines, with f_i = exp(-ln(10000) * i / (width / 2)). This is the engine's get_timestep_embedding with the sine and
// cosine halves flipped, no frequency shift and no scale, every product and the exponential in float32.
Result<std::vector<float>> timestep_sinusoid(float timestep, std::uint32_t width);

struct RopeSpec {
  std::uint32_t dim{4096};  // width of the stream; the tables hold dim / 2 entries per token, split over the heads
  std::uint32_t heads{32};
  double theta{10000.0};
  std::array<std::uint32_t, 3> max_pos{20, 2048, 2048};  // the extent of each position axis (time, height, width); the first `axes` count
  bool middle_grid{true};                                // a token sits at the middle of its patch's bounds, not at the lower bound
  std::uint32_t axes{3};                                 // position axes: 3 for the video stream (time, height, width), 1 for the audio stream (time)
};

// The split RoPE tables, each [heads, tokens, dim / 2 / heads], float32.
struct RopeTables {
  std::vector<float> cos;
  std::vector<float> sin;
};

// `positions` is [axes, tokens, 2] (spec.axes: 3 for the video stream, 1 for the audio stream): for each position axis and
// token the patch's lower and upper bound. The frequency grid is theta^linspace(0, 1, dim / (2 * axes)) * pi / 2 in float64
// rounded once to float32; a token's angle for frequency j and axis a is grid[j] * (2 * (position[a] / max_pos[a]) - 1) in
// float32; the entries are laid out frequency-major, axis-minor, after (dim / 2 - axes * (dim / (2 * axes))) leading entries
// that rotate nothing (cos 1, sin 0), then grouped per head. With one axis nothing is left over: every entry rotates.
Result<RopeTables> split_rope_tables(const RopeSpec& spec, std::span<const float> positions, std::uint32_t tokens);

}  // namespace zethus::ltx25
