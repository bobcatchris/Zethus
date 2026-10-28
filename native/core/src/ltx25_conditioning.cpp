#include "zethus/core/ltx25_conditioning.hpp"

#include <cmath>
#include <numbers>

#include "zethus/runtime/strutil.hpp"

namespace zethus::ltx25 {

Result<std::vector<float>> timestep_sinusoid(float timestep, std::uint32_t width) {
  if (width == 0 || width % 2 != 0) {
    return make_error(Errc::InvalidArgument, strf("timestep sinusoid: the width must be even and not zero (got %u)", width));
  }
  if (!std::isfinite(timestep)) return make_error(Errc::InvalidArgument, "timestep sinusoid: the timestep must be finite");
  const std::uint32_t half = width / 2;
  // The engine multiplies a float32 range by the Python double -ln(10000); the tensor library rounds that scalar to float32
  // first, so the product and the division below are float32 operations on float32 values.
  const float negative_log = static_cast<float>(-std::log(10000.0));
  const float denominator = static_cast<float>(half);
  std::vector<float> out(width);
  for (std::uint32_t i = 0; i < half; ++i) {
    const float exponent = negative_log * static_cast<float>(i);
    const float scaled = exponent / denominator;
    const float frequency = std::exp(scaled);
    const float argument = timestep * frequency;
    out[i] = std::cos(argument);
    out[half + i] = std::sin(argument);
  }
  return out;
}

Result<RopeTables> split_rope_tables(const RopeSpec& spec, std::span<const float> positions, std::uint32_t tokens) {
  if (spec.axes == 0 || spec.axes > spec.max_pos.size()) {
    return make_error(Errc::InvalidArgument, strf("split RoPE: %u position axes (the tables take 1 to %zu)", spec.axes, spec.max_pos.size()));
  }
  const std::uint32_t axes = spec.axes;
  if (tokens == 0) return make_error(Errc::InvalidArgument, "split RoPE: at least one token is needed");
  if (spec.heads == 0 || spec.dim == 0 || spec.dim % 2 != 0) {
    return make_error(Errc::InvalidArgument, strf("split RoPE: dim %u must be even and heads %u not zero", spec.dim, spec.heads));
  }
  const std::uint32_t total = spec.dim / 2;
  if (total % spec.heads != 0) {
    return make_error(Errc::InvalidArgument, strf("split RoPE: %u table entries per token do not divide over %u heads", total, spec.heads));
  }
  const std::uint32_t per_head = total / spec.heads;
  const std::uint32_t frequencies = spec.dim / (2 * axes);
  if (frequencies == 0) return make_error(Errc::InvalidArgument, strf("split RoPE: dim %u is too small for %u position axes", spec.dim, axes));
  const std::uint32_t pad = total - frequencies * axes;
  for (std::uint32_t a = 0; a < axes; ++a) {
    if (spec.max_pos[a] == 0) return make_error(Errc::InvalidArgument, strf("split RoPE: max_pos[%u] is zero", a));
  }
  if (!(spec.theta > 1.0) || !std::isfinite(spec.theta)) return make_error(Errc::InvalidArgument, "split RoPE: theta must be finite and above 1");
  if (positions.size() != static_cast<std::size_t>(axes) * tokens * 2) {
    return make_error(Errc::InvalidArgument, strf("split RoPE: %zu position values for %u tokens, expected %llu", positions.size(), tokens,
                                                  static_cast<unsigned long long>(std::uint64_t{axes} * tokens * 2)));
  }

  // The frequency grid, as numpy forms it: theta ** linspace(0, 1, n) * pi / 2 in float64 (the linspace is index * step, with the
  // last point set to exactly 1), then rounded once to float32.
  std::vector<float> grid(frequencies);
  const double step = frequencies > 1 ? 1.0 / static_cast<double>(frequencies - 1) : 0.0;
  for (std::uint32_t j = 0; j < frequencies; ++j) {
    const double point = (frequencies > 1 && j == frequencies - 1) ? 1.0 : static_cast<double>(j) * step + 0.0;
    grid[j] = static_cast<float>(std::pow(spec.theta, point) * std::numbers::pi / 2.0);
  }

  RopeTables out;
  const std::size_t size = static_cast<std::size_t>(spec.heads) * tokens * per_head;
  out.cos.assign(size, 1.0F);
  out.sin.assign(size, 0.0F);
  std::vector<float> angle(static_cast<std::size_t>(frequencies) * axes);
  for (std::uint32_t t = 0; t < tokens; ++t) {
    for (std::uint32_t a = 0; a < axes; ++a) {
      const float low = positions[(static_cast<std::size_t>(a) * tokens + t) * 2];
      const float high = positions[(static_cast<std::size_t>(a) * tokens + t) * 2 + 1];
      const float where = spec.middle_grid ? (low + high) / 2.0F : low;
      const float fraction = where / static_cast<float>(spec.max_pos[a]);
      const float scaled = fraction * 2.0F - 1.0F;
      for (std::uint32_t j = 0; j < frequencies; ++j) angle[static_cast<std::size_t>(j) * axes + a] = grid[j] * scaled;
    }
    for (std::uint32_t p = pad; p < total; ++p) {
      const float value = angle[p - pad];
      const std::uint32_t head = p / per_head;
      const std::uint32_t within = p % per_head;
      const std::size_t at = (static_cast<std::size_t>(head) * tokens + t) * per_head + within;
      out.cos[at] = std::cos(value);
      out.sin[at] = std::sin(value);
    }
  }
  return out;
}

}  // namespace zethus::ltx25
