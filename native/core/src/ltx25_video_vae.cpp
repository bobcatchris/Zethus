#include "zethus/core/ltx25_video_vae.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <utility>

#include "ltx25_vae_kit.hpp"
#include "zethus/core/ltx25_weights.hpp"
#include "zethus/core/paced_ops.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::ltx25 {
namespace {

using detail::kVaeMaxElements;
using detail::sat_mul;
using detail::seconds_since;

constexpr std::size_t kSlots = detail::VaeKit::kSlots;
constexpr const char* kPollSite = "inside the video VAE decode";  // where the decode asks whether the job was cancelled (poll_site.hpp)
constexpr std::uint32_t kKernel = 3;  // every convolution of the decoder is 3x3x3
// Extents above this are not a latent any pipeline makes; the bound keeps every product below in 64 bits.
constexpr std::uint32_t kMaxExtent = 1u << 16;

Status check_activation(DType activation) {
  if (activation != DType::F32 && activation != DType::BF16) {
    return make_error(Errc::Unsupported,
                      strf("LTX 2.5 video decoder: activations of type %s are not supported (F32 or BF16)", dtype_name(activation)));
  }
  return {};
}

std::uint32_t prod3(const std::array<std::uint32_t, 3>& b) { return b[0] * b[1] * b[2]; }

VaeConvSpec conv3(std::string stem, std::uint32_t in_channels, std::uint32_t out_channels) {
  return VaeConvSpec{std::move(stem), in_channels, out_channels, {kKernel, kKernel, kKernel}};
}

// The decoder's own error message prefix: which step failed.
Error step_error(const VideoDecoderPlan& plan, std::size_t step, Error e) {
  const VaeStep& s = plan.steps[step];
  e.message = strf("LTX 2.5 video decoder, step %zu '%s' (%s): ", step, s.name.c_str(), vae_step_kind_name(s.kind)) + e.message;
  return e;
}

std::uint64_t step_peak(const VaeStep& s, VideoExtent in, VideoExtent out) {
  std::uint64_t peak = std::max(sat_mul(in.positions(), s.in_channels), sat_mul(out.positions(), s.out_channels));
  if (s.kind == VaeStepKind::Upsample) peak = std::max(peak, sat_mul(in.positions(), s.conv_out_channels));
  return peak;
}

Status check_extent(const char* what, VideoExtent e) {
  if (e.frames < 1 || e.height < 1 || e.width < 1) {
    return make_error(Errc::InvalidArgument, strf("LTX 2.5 video decoder: the %s extent %u x %u x %u has a zero axis", what, e.frames, e.height, e.width));
  }
  if (e.frames > kMaxExtent || e.height > kMaxExtent || e.width > kMaxExtent) {
    return make_error(Errc::LimitExceeded, strf("LTX 2.5 video decoder: the %s extent %u x %u x %u has an axis above %u", what, e.frames,
                                                e.height, e.width, kMaxExtent));
  }
  return {};
}

// ------------------------------------------------------------------------------------------------------------- tiling
// The engine's tiling (video_vae/tiling.py), in latent units: how one axis is cut into intervals, and the trapezoidal mask an
// interval blends with. An interval's ramps are the lengths, in output units, over which its mask rises and falls.

struct AxisIntervals {
  std::vector<std::uint32_t> starts, ends, left_ramps, right_ramps;
  std::size_t size() const noexcept { return starts.size(); }
};

AxisIntervals one_interval(std::uint32_t length) { return {{0}, {length}, {0}, {0}}; }

// split_in_spatial: tiles of `size`, each starting `overlap` before the one before it ended.
AxisIntervals split_spatial(std::uint32_t length, std::uint32_t size, std::uint32_t overlap) {
  if (length <= size) return one_interval(length);
  const std::uint32_t amount = (length + size - 2 * overlap - 1) / (size - overlap);
  AxisIntervals out;
  for (std::uint32_t i = 0; i < amount; ++i) {
    out.starts.push_back(i * (size - overlap));
    out.ends.push_back(out.starts.back() + size);
    out.left_ramps.push_back(i == 0 ? 0 : overlap);
    out.right_ramps.push_back(i + 1 == amount ? 0 : overlap);
  }
  out.ends.back() = length;
  return out;
}

// split_in_temporal: the spatial split, then every tile but the first starts one latent frame earlier and ramps over one more:
// the extra frame is the past its first output frames are blended from.
AxisIntervals split_temporal(std::uint32_t length, std::uint32_t size, std::uint32_t overlap) {
  AxisIntervals out = split_spatial(length, size, overlap);
  for (std::size_t i = 1; i < out.size(); ++i) {
    out.starts[i] -= 1;
    out.left_ramps[i] += 1;
  }
  return out;
}

// compute_trapezoidal_mask_1d: ones with a linear rise over the first `ramp_left` entries and a fall over the last `ramp_right`.
// A temporal tile's rise starts at 0 (its first frame is all context); a spatial one's starts at the first step inside (0, 1).
std::vector<float> trapezoidal_mask(std::uint32_t length, std::int64_t ramp_left, std::int64_t ramp_right, bool left_starts_from_0) {
  const std::int64_t len = static_cast<std::int64_t>(length);
  ramp_left = std::clamp<std::int64_t>(ramp_left, 0, len);
  ramp_right = std::clamp<std::int64_t>(ramp_right, 0, len);
  std::vector<float> mask(length, 1.0F);
  for (std::int64_t i = 0; i < ramp_left; ++i) {
    const double fade = left_starts_from_0 ? static_cast<double>(i) / static_cast<double>(ramp_left)
                                           : static_cast<double>(i + 1) / static_cast<double>(ramp_left + 1);
    mask[static_cast<std::size_t>(i)] = static_cast<float>(fade);
  }
  for (std::int64_t i = 0; i < ramp_right; ++i) {
    const double fade = static_cast<double>(ramp_right - i) / static_cast<double>(ramp_right + 1);
    mask[static_cast<std::size_t>(len - ramp_right + i)] *= static_cast<float>(fade);
  }
  return mask;
}

// Z-319: what a tile's decode is fed along one axis. The tile's own interval grown by the halo on each side that has a neighbour; a side at the edge of the latent has
// nothing to grow into, and there the whole decode pads exactly as the tile's does.
struct Fed {
  std::uint32_t begin{0}, end{0};
};

Fed fed_interval(const AxisIntervals& axis, std::size_t i, std::uint32_t length, std::uint32_t halo) {
  return {axis.starts[i] - std::min(halo, axis.starts[i]), axis.ends[i] + std::min(halo, length - axis.ends[i])};
}

// One tile as the decoder is fed it: the slice of each axis it reads.
struct FedTile {
  Fed frames, rows, cols;
  VideoExtent extent() const noexcept { return {frames.end - frames.begin, rows.end - rows.begin, cols.end - cols.begin}; }
};

FedTile fed_tile(const AxisIntervals& frames, std::size_t fi, const AxisIntervals& rows, std::size_t ri, const AxisIntervals& cols, std::size_t ci, VideoExtent latent,
                 const VideoHalo& halo) {
  return {fed_interval(frames, fi, latent.frames, halo.frames), fed_interval(rows, ri, latent.height, halo.rows), fed_interval(cols, ci, latent.width, halo.cols)};
}

}  // namespace

// ============================================================================================================================ plan

// Z-319: the tiling a latent needs, or none. The candidate order and the halving are the row's own: every pair the whole decode refuses is
// over the limit by under 1.2x, so the smallest split that works is a halving, and the width is tried first because a spatial split leaves the
// row count (the expensive axis of a row-major step tensor) alone. What a tile costs is what it is fed: its own slice and the halo the plan's
// convolutions reach (VideoDecoderPlan::halo) on every side that has a neighbour, so an axis not much longer than twice the halo gains little from
// a cut and the search goes on to the next. Nothing here touches a device or the weights.
DecodeChoice plan_tiled_decode(const VideoDecoderPlan& plan, VideoExtent latent, std::uint32_t overlap, std::uint64_t peak_limit_bytes,
                               std::optional<VideoHalo> halo_override, bool best_effort) {
  DecodeChoice choice;
  choice.whole_peak = plan.peak_elements(latent);
  const auto under = [peak_limit_bytes](std::uint64_t peak) {
    if (peak > kVaeMaxElements) return false;
    if (peak_limit_bytes == 0) return true;
    return peak <= peak_limit_bytes / 4;  // 4 bytes an element: the decoder's activations are f32 (the plan's own arithmetic)
  };
  if (under(choice.whole_peak)) return choice;  // the whole decode fits: no tiling, and every accepted pair keeps this path

  // A tiled decode reports no stages and no step times, and time composes only when one latent frame decodes to one frame.
  const bool time_tiles = plan.output_extent(VideoExtent{1, 1, 1}).frames == 1;
  const VideoHalo halo = halo_override.value_or(plan.halo());

  // `enforce` false: the worst tile's peak whatever the bound says (the best-effort search below).
  const auto worst_tile = [&](const VideoTiling& tiling, bool enforce = true) -> std::optional<std::pair<std::uint64_t, std::uint32_t>> {
    const AxisIntervals frames = tiling.tile_frames != 0 ? split_temporal(latent.frames, tiling.tile_frames, tiling.overlap_frames)
                                                         : one_interval(latent.frames);
    const AxisIntervals rows = tiling.tile_rows != 0 ? split_spatial(latent.height, tiling.tile_rows, tiling.overlap_rows)
                                                     : one_interval(latent.height);
    const AxisIntervals cols = tiling.tile_cols != 0 ? split_spatial(latent.width, tiling.tile_cols, tiling.overlap_cols)
                                                     : one_interval(latent.width);
    std::uint64_t worst = 0;
    for (std::size_t fi = 0; fi < frames.size(); ++fi) {
      for (std::size_t ri = 0; ri < rows.size(); ++ri) {
        for (std::size_t ci = 0; ci < cols.size(); ++ci) {
          const VideoExtent tile = fed_tile(frames, fi, rows, ri, cols, ci, latent, halo).extent();
          const std::uint64_t peak = plan.peak_elements(tile);
          if (enforce && !under(peak)) return std::nullopt;
          worst = std::max(worst, peak);
        }
      }
    }
    return std::pair{worst, static_cast<std::uint32_t>(frames.size() * rows.size() * cols.size())};
  };

  const auto ceil_div = [](std::uint32_t value, std::uint32_t by) { return value / by + (value % by != 0 ? 1u : 0u); };
  // The candidate of a split on an axis, or none when the axis is not worth cutting.
  const auto candidate = [&](std::uint32_t split, int axis) -> std::optional<VideoTiling> {
    const std::uint32_t length = axis == 0 ? latent.width : (axis == 1 ? latent.height : latent.frames);
    if (axis == 2 && !time_tiles) return std::nullopt;
    if (length < 2) return std::nullopt;
    const std::uint32_t size = ceil_div(length, split);
    if (size >= length) return std::nullopt;
    VideoTiling tiling;
    tiling.halo = halo_override;  // unset in the product: the decode then reads the plan's own halo, the one this search used
    const std::uint32_t seam = std::min(overlap, size - 1);
    if (axis == 0) {
      tiling.tile_cols = size;
      tiling.overlap_cols = seam;
    } else if (axis == 1) {
      tiling.tile_rows = size;
      tiling.overlap_rows = seam;
    } else {
      tiling.tile_frames = size;
      tiling.overlap_frames = seam;
    }
    return tiling;
  };
  for (std::uint32_t split = 2; split <= 8; ++split) {
    for (int axis = 0; axis < 3; ++axis) {
      const std::optional<VideoTiling> tiling = candidate(split, axis);
      if (!tiling) continue;
      if (const std::optional<std::pair<std::uint64_t, std::uint32_t>> worst = worst_tile(*tiling)) {
        choice.tiling = *tiling;
        choice.tile_peak = worst->first;
        choice.tiles = worst->second;
        return choice;
      }
    }
  }
  choice.fits = false;
  if (best_effort) {
    // nothing passes the bound: name the candidate whose worst tile is smallest (the first of equals), judged against the element limit the operations index.
    // A cut that leaves the worst tile as large as the whole decode (the halo each tile is fed is as long as the axis) saves nothing and costs the seams: not named.
    for (std::uint32_t split = 2; split <= 8; ++split) {
      for (int axis = 0; axis < 3; ++axis) {
        const std::optional<VideoTiling> tiling = candidate(split, axis);
        if (!tiling) continue;
        const std::optional<std::pair<std::uint64_t, std::uint32_t>> worst = worst_tile(*tiling, false);
        if (!worst || worst->first > kVaeMaxElements || worst->first >= choice.whole_peak) continue;
        if (!choice.tiling || worst->first < choice.tile_peak) {
          choice.tiling = *tiling;
          choice.tile_peak = worst->first;
          choice.tiles = worst->second;
        }
      }
    }
  }
  return choice;
}

const char* vae_step_kind_name(VaeStepKind kind) noexcept {
  switch (kind) {
    case VaeStepKind::ConvIn: return "conv_in";
    case VaeStepKind::ResBlocks: return "res_blocks";
    case VaeStepKind::Upsample: return "upsample";
    case VaeStepKind::NormAct: return "norm_act";
    case VaeStepKind::ConvOut: return "conv_out";
    case VaeStepKind::Unpatchify: return "unpatchify";
  }
  return "?";
}

VideoExtent VideoDecoderPlan::step_output_extent(std::size_t step, VideoExtent in) const noexcept {
  const VaeStep& s = steps[step];
  if (s.kind != VaeStepKind::Upsample && s.kind != VaeStepKind::Unpatchify) return in;
  VideoExtent out;
  out.frames = static_cast<std::uint32_t>(std::uint64_t{in.frames} * s.block[0] - (s.drop_first ? 1u : 0u));
  out.height = static_cast<std::uint32_t>(std::uint64_t{in.height} * s.block[1]);
  out.width = static_cast<std::uint32_t>(std::uint64_t{in.width} * s.block[2]);
  return out;
}

VideoExtent VideoDecoderPlan::output_extent(VideoExtent latent) const noexcept {
  VideoExtent e = latent;
  for (std::size_t i = 0; i < steps.size(); ++i) e = step_output_extent(i, e);
  return e;
}

std::uint64_t VideoDecoderPlan::peak_elements(VideoExtent latent) const noexcept {
  std::uint64_t peak = sat_mul(latent.positions(), latent_channels);
  VideoExtent e = latent;
  for (std::size_t i = 0; i < steps.size(); ++i) {
    const VideoExtent out = step_output_extent(i, e);
    peak = std::max(peak, step_peak(steps[i], e, out));
    e = out;
  }
  return peak;
}

VideoHalo VideoDecoderPlan::halo() const noexcept {
  // `edge[axis]`: how many output positions at a tile's edge may differ from the whole decode's. A convolution reads (kKernel - 1) / 2 positions either side at the
  // resolution it runs at; a pixel shuffle makes `block` positions of each, so the count grows by that factor; nothing else reads across positions.
  constexpr std::uint64_t kReach = (kKernel - 1) / 2;
  std::array<std::uint64_t, 3> edge{0, 0, 0};
  const auto convolve = [&edge](std::uint64_t layers) {
    for (std::uint64_t& e : edge) e += layers * kReach;
  };
  const auto shuffle = [&edge](const std::array<std::uint32_t, 3>& block) {
    for (std::size_t axis = 0; axis < 3; ++axis) edge[axis] *= block[axis];
  };
  for (const VaeStep& s : steps) {
    switch (s.kind) {
      case VaeStepKind::ConvIn:
      case VaeStepKind::ConvOut: convolve(1); break;
      case VaeStepKind::ResBlocks: convolve(2ULL * s.layers); break;  // two convolutions to a layer
      case VaeStepKind::Upsample: convolve(1); shuffle(s.block); break;
      case VaeStepKind::Unpatchify: shuffle(s.block); break;
      case VaeStepKind::NormAct: break;
    }
  }
  // Output positions one latent unit makes, per axis: a latent frame makes (two - one) frames, a latent row or column its block of rows or columns.
  const VideoExtent one = output_extent({1, 1, 1});
  const VideoExtent two = output_extent({2, 1, 1});
  const std::uint64_t per_frame = two.frames > one.frames ? two.frames - one.frames : 1;
  const auto ceil_over = [](std::uint64_t count, std::uint64_t per) { return static_cast<std::uint32_t>(per == 0 ? 0 : (count + per - 1) / per); };
  return VideoHalo{ceil_over(edge[0], per_frame), ceil_over(edge[1], one.height), ceil_over(edge[2], one.width)};
}

Status check_decode_geometry(const VideoDecoderPlan& plan, VideoExtent latent) {
  if (Status s = check_extent("latent", latent); !s.ok()) return s;
  const std::uint64_t peak = plan.peak_elements(latent);
  if (peak > kVaeMaxElements) {
    return make_error(Errc::LimitExceeded,
                      strf("LTX 2.5 video decoder: a latent of %u x %u x %u needs a tensor of %llu elements, more than the operations index "
                           "(%llu); decode it in tiles",
                           latent.frames, latent.height, latent.width, static_cast<unsigned long long>(peak),
                           static_cast<unsigned long long>(kVaeMaxElements)));
  }
  return {};
}

Result<VideoDecoderPlan> make_video_decoder_plan(std::uint32_t latent_channels, std::uint32_t feature_channels,
                                                 std::span<const VaeBlockSpec> blocks, std::uint32_t pixel_channels, std::uint32_t patch,
                                                 float norm_eps) {
  if (latent_channels == 0 || feature_channels == 0 || pixel_channels == 0 || patch == 0) {
    return make_error(Errc::InvalidArgument, "video decoder plan: the channel counts and the patch size must not be zero");
  }
  if (!(norm_eps >= 0.0F) || !std::isfinite(norm_eps)) {
    return make_error(Errc::InvalidArgument, "video decoder plan: the PixelNorm epsilon must be finite and not negative");
  }
  if (blocks.empty()) return make_error(Errc::InvalidArgument, "video decoder plan: a decoder needs at least one block");

  VideoDecoderPlan plan;
  plan.latent_channels = latent_channels;
  plan.pixel_channels = pixel_channels;
  plan.patch = patch;
  plan.norm_eps = norm_eps;

  std::uint32_t channels = feature_channels;
  plan.convs.push_back(conv3("conv_in", latent_channels, channels));
  {
    VaeStep s;
    s.kind = VaeStepKind::ConvIn;
    s.name = "conv_in";
    s.in_channels = latent_channels;
    s.out_channels = channels;
    s.first_conv = 0;
    plan.steps.push_back(std::move(s));
  }

  for (std::size_t i = 0; i < blocks.size(); ++i) {
    const VaeBlockSpec& b = blocks[i];
    const std::string prefix = "up_blocks." + std::to_string(i);
    VaeStep s;
    s.name = "u" + std::to_string(i);
    s.first_conv = static_cast<std::uint32_t>(plan.convs.size());
    if (b.kind == VaeBlockSpec::Kind::Res) {
      if (b.layers == 0) return make_error(Errc::InvalidArgument, strf("video decoder plan: block %zu has no residual blocks", i));
      s.kind = VaeStepKind::ResBlocks;
      s.in_channels = s.out_channels = channels;
      s.layers = b.layers;
      for (std::uint32_t l = 0; l < b.layers; ++l) {
        const std::string stem = prefix + ".res_blocks." + std::to_string(l);
        plan.convs.push_back(conv3(stem + ".conv1", channels, channels));
        plan.convs.push_back(conv3(stem + ".conv2", channels, channels));
      }
    } else {
      const std::uint32_t volume = prod3(b.stride);
      if (b.stride[0] == 0 || b.stride[1] == 0 || b.stride[2] == 0 || volume < 2) {
        return make_error(Errc::InvalidArgument,
                          strf("video decoder plan: block %zu: the shuffle block %u x %u x %u does not enlarge anything", i, b.stride[0],
                               b.stride[1], b.stride[2]));
      }
      if (b.multiplier == 0 || (std::uint64_t{volume} * channels) % b.multiplier != 0) {
        return make_error(Errc::InvalidArgument, strf("video decoder plan: block %zu: %u channels x a block of %u do not divide by the multiplier %u",
                                                      i, channels, volume, b.multiplier));
      }
      const std::uint32_t conv_out = static_cast<std::uint32_t>(std::uint64_t{volume} * channels / b.multiplier);
      if (conv_out % volume != 0) {
        return make_error(Errc::InvalidArgument, strf("video decoder plan: block %zu: %u convolution outputs do not divide into a block of %u",
                                                      i, conv_out, volume));
      }
      s.kind = VaeStepKind::Upsample;
      s.in_channels = channels;
      s.conv_out_channels = conv_out;
      s.out_channels = conv_out / volume;
      s.block = b.stride;
      s.drop_first = b.stride[0] == 2;
      plan.convs.push_back(conv3(prefix + ".conv", channels, conv_out));
      channels = s.out_channels;
    }
    plan.steps.push_back(std::move(s));
  }

  {
    VaeStep s;
    s.kind = VaeStepKind::NormAct;
    s.name = "act";
    s.in_channels = s.out_channels = channels;
    plan.steps.push_back(std::move(s));
  }
  const std::uint64_t patched = std::uint64_t{pixel_channels} * patch * patch;
  if (patched > std::numeric_limits<std::uint32_t>::max()) {
    return make_error(Errc::InvalidArgument, "video decoder plan: the patch is too large");
  }
  {
    VaeStep s;
    s.kind = VaeStepKind::ConvOut;
    s.name = "conv_out";
    s.in_channels = channels;
    s.out_channels = static_cast<std::uint32_t>(patched);
    s.first_conv = static_cast<std::uint32_t>(plan.convs.size());
    plan.convs.push_back(conv3("conv_out", channels, static_cast<std::uint32_t>(patched)));
    plan.steps.push_back(std::move(s));
  }
  {
    VaeStep s;
    s.kind = VaeStepKind::Unpatchify;
    s.name = "final";
    s.in_channels = static_cast<std::uint32_t>(patched);
    s.out_channels = pixel_channels;
    s.block = {1, patch, patch};
    s.width_first = true;  // the engine's "(c p r q)": the width offset before the height offset
    plan.steps.push_back(std::move(s));
  }
  return plan;
}

VideoDecoderPlan ltx25_video_decoder_plan() {
  using K = VaeBlockSpec::Kind;
  const std::array<VaeBlockSpec, 9> blocks{{
      {K::Res, 2, {1, 1, 1}, 1},
      {K::Upsample, 1, {2, 2, 2}, 2},
      {K::Res, 2, {1, 1, 1}, 1},
      {K::Upsample, 1, {2, 2, 2}, 1},
      {K::Res, 4, {1, 1, 1}, 1},
      {K::Upsample, 1, {2, 1, 1}, 2},
      {K::Res, 6, {1, 1, 1}, 1},
      {K::Upsample, 1, {1, 2, 2}, 2},
      {K::Res, 4, {1, 1, 1}, 1},
  }};
  Result<VideoDecoderPlan> plan = make_video_decoder_plan(128, 1024, blocks, 3, 4);
  return std::move(plan).value();  // the 22B model's shape always builds
}

// ======================================================================================================================== weights

CheckpointVideoVaeSource::CheckpointVideoVaeSource(const SafetensorsFile& file, std::string decoder_prefix, std::string statistics_prefix)
    : file_(file), decoder_prefix_(std::move(decoder_prefix)), statistics_prefix_(std::move(statistics_prefix)) {}

Result<ConvWeights> CheckpointVideoVaeSource::conv(const std::string& stem) {
  return detail::read_conv_tensors(file_, decoder_prefix_ + stem + ".conv.weight", decoder_prefix_ + stem + ".conv.bias", 3, "video decoder");
}

Result<ConvWeights> CheckpointVideoVaeSource::conv_polled(const std::string& stem, const std::function<bool()>* cancel, const char* site) {
  return detail::read_conv_tensors(file_, decoder_prefix_ + stem + ".conv.weight", decoder_prefix_ + stem + ".conv.bias", 3, "video decoder", cancel, site);
}

Result<std::optional<StoredConv>> CheckpointVideoVaeSource::stored_conv(const std::string& stem) {
  Result<StoredConv> located =
      detail::locate_conv(file_, decoder_prefix_ + stem + ".conv.weight", decoder_prefix_ + stem + ".conv.bias", 3, "video decoder");
  if (!located) return std::move(located).take_error();
  return std::optional<StoredConv>{std::move(located).value()};
}

Result<std::vector<float>> CheckpointVideoVaeSource::statistic(VaeStatistic which) {
  const char* name = which == VaeStatistic::StdOfMeans ? "std-of-means" : "mean-of-means";
  return read_vector(file_, statistics_prefix_ + name);
}

// ======================================================================================================================= decoder

struct VideoDecoder::Impl {
  detail::VaeKit kit;
  VideoDecoderPlan plan;
  std::vector<detail::ConvDevice> convs;
  std::vector<float> std_of_means;
  std::vector<float> mean_of_means;

  const host::Buffer& slot(std::size_t i) const { return kit.slot(i); }

  // --------------------------------------------------------------------------------------------------------- operations
  // 3x3x3, stride 1, zero padding of one on the two spatial axes, the first and the last frame repeated on the frame axis, with a bias.
  Status conv(const VaeConvSpec& spec, const detail::ConvDevice& w, VideoExtent e, const host::Buffer& x, const host::Buffer& y) {
    detail::ConvCall call;
    call.extent = {e.frames, e.height, e.width};
    call.in_channels = spec.in_channels;
    call.out_channels = spec.out_channels;
    call.kernel = spec.kernel;
    call.pad_before = {1, 1, 1};
    call.pad_after = {1, 1, 1};
    call.flags = ZETHUS_CONV_BIAS | ZETHUS_CONV_REPLICATE_AXIS0;
    return kit.conv(call, w, x, y);
  }

  // y = silu(x / sqrt(mean over the channels of x^2 + eps)); y may be x.
  Status norm_act(VideoExtent e, std::uint32_t channels, const host::Buffer& x, const host::Buffer& y) {
    return kit.norm_act(e.positions(), channels, plan.norm_eps, x, y);
  }

  // y = x + a; y may be x.
  Status add(VideoExtent e, std::uint32_t channels, const host::Buffer& x, const host::Buffer& a, const host::Buffer& y) {
    return kit.add(e.positions(), channels, x, a, y);
  }

  // The pixel shuffle of `s` on a tensor of extent `in` (channels s.conv_out_channels for an upsample, s.in_channels for the unpatchify).
  Status shuffle(const VaeStep& s, VideoExtent in, const host::Buffer& x, const host::Buffer& y) {
    return kit.shuffle({in.frames, in.height, in.width}, s.out_channels, s.block, s.drop_first, s.width_first, x, y);
  }

  // Runs one step on the tensor held by slot `cur` (extent `in`); the result is in slot `cur` on return, which may be another slot.
  Status execute_step(std::size_t index, VideoExtent in, std::size_t& cur) {
    const VaeStep& s = plan.steps[index];
    const std::size_t next = (cur + 1) % kSlots;
    const std::size_t other = (cur + 2) % kSlots;
    switch (s.kind) {
      case VaeStepKind::ConvIn:
      case VaeStepKind::ConvOut:
        if (Status st = conv(plan.convs[s.first_conv], convs[s.first_conv], in, slot(cur), slot(next)); !st.ok()) return st;
        cur = next;
        return {};
      case VaeStepKind::ResBlocks: {
        // n = norm(x); c = conv1(n); c = norm(c); n = conv2(c); x = x + n: three buffers, no copies
        for (std::uint32_t l = 0; l < s.layers; ++l) {
          const std::uint32_t c1 = s.first_conv + 2 * l;
          const std::uint32_t c2 = c1 + 1;
          if (Status st = norm_act(in, s.in_channels, slot(cur), slot(next)); !st.ok()) return st;
          if (Status st = conv(plan.convs[c1], convs[c1], in, slot(next), slot(other)); !st.ok()) return st;
          if (Status st = norm_act(in, s.in_channels, slot(other), slot(other)); !st.ok()) return st;
          if (Status st = conv(plan.convs[c2], convs[c2], in, slot(other), slot(next)); !st.ok()) return st;
          if (Status st = add(in, s.in_channels, slot(cur), slot(next), slot(cur)); !st.ok()) return st;
        }
        return {};
      }
      case VaeStepKind::Upsample:
        if (Status st = conv(plan.convs[s.first_conv], convs[s.first_conv], in, slot(cur), slot(next)); !st.ok()) return st;
        if (Status st = shuffle(s, in, slot(next), slot(other)); !st.ok()) return st;
        cur = other;
        return {};
      case VaeStepKind::NormAct:
        if (Status st = norm_act(in, s.in_channels, slot(cur), slot(next)); !st.ok()) return st;
        cur = next;
        return {};
      case VaeStepKind::Unpatchify:
        if (Status st = shuffle(s, in, slot(cur), slot(next)); !st.ok()) return st;
        cur = next;
        return {};
    }
    return make_error(Errc::Internal, "LTX 2.5 video decoder: a step of an unknown kind");
  }

  // ------------------------------------------------------------------------------------------------------------ the model
  Status check_latent(std::span<const float> latent, VideoExtent extent) const {
    // The geometry first: an extent no decode can hold is refused before the data is looked at.
    if (Status s = check_decode_geometry(plan, extent); !s.ok()) return s;
    const std::uint64_t want = extent.positions() * plan.latent_channels;
    if (latent.size() != want) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 video decoder: %zu latent values for an extent of %u x %u x %u x %u channels, expected %llu",
                                                    latent.size(), extent.frames, extent.height, extent.width, plan.latent_channels,
                                                    static_cast<unsigned long long>(want)));
    }
    return {};
  }

  std::vector<float> un_normalise(std::span<const float> latent) const {
    const std::size_t channels = plan.latent_channels;
    std::vector<float> out(latent.size());
    const bool narrow = kit.act() == DType::BF16;
    const auto round = [narrow](float v) { return narrow ? bf16_to_f32(f32_to_bf16(v)) : v; };
    for (std::size_t i = 0; i < latent.size(); ++i) {
      const std::size_t c = i % channels;
      const float x = round(latent[i]);
      const float scaled = round(x * std_of_means[c]);
      out[i] = round(scaled + mean_of_means[c]);
    }
    return out;
  }

  Result<VideoDecodeResult> decode(std::span<const float> latent, VideoExtent latent_extent, const VideoDecodeOptions& options) {
    const auto started = std::chrono::steady_clock::now();
    if (Status s = check_latent(latent, latent_extent); !s.ok()) return std::move(s).take_error();
    if (Status s = kit.ensure_slots(plan.peak_elements(latent_extent)); !s.ok()) return std::move(s).take_error();

    VideoDecodeResult result;
    const std::vector<float> input = un_normalise(latent);
    if (Status s = kit.upload(slot(0), input); !s.ok()) return step_error(plan, 0, std::move(s).take_error());
    if (options.capture_stages) result.stages.push_back({"unnorm", input});

    std::size_t cur = 0;
    VideoExtent extent = latent_extent;
    // The cancel is asked before every operation and the device is held to a window of queued work; a convolution longer than a window is cut by the kit.
    host::PacedOps paced(kit.context(), options.cancel, options.run_ahead_ms, kPollSite);
    for (std::size_t i = 0; i < plan.steps.size(); ++i) {
      const auto step_started = std::chrono::steady_clock::now();
      if (Status s = execute_step(i, extent, cur); !s.ok()) return step_error(plan, i, std::move(s).take_error());
      extent = plan.step_output_extent(i, extent);
      const bool last = i + 1 == plan.steps.size();
      if (options.time_steps || options.capture_stages || last) {
        if (Status s = kit.context().synchronize(); !s.ok()) return step_error(plan, i, std::move(s).take_error());
      }
      if (options.time_steps) result.step_seconds.push_back(seconds_since(step_started));
      if (options.capture_stages || last) {
        Result<std::vector<float>> values = kit.fetch(slot(cur), extent.positions() * plan.steps[i].out_channels);
        if (!values) return step_error(plan, i, std::move(values).take_error());
        if (last) {
          result.pixels = values.value();
          if (options.capture_stages) result.stages.push_back({plan.steps[i].name, std::move(values).value()});
        } else {
          result.stages.push_back({plan.steps[i].name, std::move(values).value()});
        }
      }
    }
    const host::RunAheadPacer::Stats& pass = paced.finish();  // with the last window in it
    result.run_ahead_drains = pass.drains;
    result.run_ahead_wait_seconds = pass.wait_seconds;
    result.run_ahead_longest_window_ms = pass.longest_window_ms;
    result.extent = extent;
    result.seconds = seconds_since(started);
    return result;
  }

  Result<VideoDecodeResult> decode_tiled(std::span<const float> latent, VideoExtent extent, const VideoTiling& tiling,
                                         const VideoDecodeOptions& options) {
    const auto started = std::chrono::steady_clock::now();
    if (options.capture_stages || options.time_steps) {
      return make_error(Errc::InvalidArgument, "LTX 2.5 video decoder: a tiled decode reports neither stages nor step times (they are per tile)");
    }
    const auto check_axis = [](const char* name, std::uint32_t tile, std::uint32_t overlap) -> Status {
      if (tile == 0 && overlap != 0) {
        return make_error(Errc::InvalidArgument, strf("LTX 2.5 video decoder: the %s overlap is %u but no %s tile size is set", name, overlap, name));
      }
      if (tile != 0 && overlap >= tile) {
        return make_error(Errc::InvalidArgument, strf("LTX 2.5 video decoder: the %s overlap %u is not smaller than the %s tile %u", name, overlap, name, tile));
      }
      return {};
    };
    if (Status s = check_axis("frame", tiling.tile_frames, tiling.overlap_frames); !s.ok()) return std::move(s).take_error();
    if (Status s = check_axis("row", tiling.tile_rows, tiling.overlap_rows); !s.ok()) return std::move(s).take_error();
    if (Status s = check_axis("column", tiling.tile_cols, tiling.overlap_cols); !s.ok()) return std::move(s).take_error();
    if (Status s = check_extent("latent", extent); !s.ok()) return std::move(s).take_error();

    // The output geometry of the plan: how many output frames, rows and columns one latent unit makes. Time composes only when a
    // single latent frame decodes to a single frame (the family's dropped duplicates), which the placement below relies on.
    const VideoExtent full = plan.output_extent(extent);
    const VideoExtent one = plan.output_extent({1, 1, 1});
    const VideoExtent two = plan.output_extent({2, 1, 1});
    const std::uint32_t frames_per_latent = two.frames - one.frames;
    if (tiling.tile_frames != 0 && one.frames != 1) {
      return make_error(Errc::Unsupported, strf("LTX 2.5 video decoder: one latent frame decodes to %u frames, so the decode cannot be "
                                                "tiled in time (the tiles would not compose)", one.frames));
    }
    const AxisIntervals frames = tiling.tile_frames != 0 ? split_temporal(extent.frames, tiling.tile_frames, tiling.overlap_frames)
                                                         : one_interval(extent.frames);
    const AxisIntervals rows = tiling.tile_rows != 0 ? split_spatial(extent.height, tiling.tile_rows, tiling.overlap_rows) : one_interval(extent.height);
    const AxisIntervals cols = tiling.tile_cols != 0 ? split_spatial(extent.width, tiling.tile_cols, tiling.overlap_cols) : one_interval(extent.width);

    // Every tile, as it is fed (its slice and the halo around it, VideoDecoderPlan::halo), must fit before anything runs: the tiling exists to keep the
    // largest tensor under the operations' index.
    const VideoHalo halo = tiling.halo.value_or(plan.halo());
    for (std::size_t fi = 0; fi < frames.size(); ++fi) {
      for (std::size_t ri = 0; ri < rows.size(); ++ri) {
        for (std::size_t ci = 0; ci < cols.size(); ++ci) {
          const VideoExtent tile = fed_tile(frames, fi, rows, ri, cols, ci, extent, halo).extent();
          const std::uint64_t peak = plan.peak_elements(tile);
          if (peak > kVaeMaxElements) {
            return make_error(Errc::LimitExceeded,
                              strf("LTX 2.5 video decoder: a tile of %u x %u x %u (its halo included) still needs a tensor of %llu elements, more than the operations "
                                   "index (%llu); make the tiles smaller", tile.frames, tile.height, tile.width,
                                   static_cast<unsigned long long>(peak), static_cast<unsigned long long>(kVaeMaxElements)));
          }
        }
      }
    }
    const std::uint64_t want = extent.positions() * plan.latent_channels;
    if (latent.size() != want) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 video decoder: %zu latent values for an extent of %u x %u x %u x %u channels, expected %llu",
                                                    latent.size(), extent.frames, extent.height, extent.width, plan.latent_channels,
                                                    static_cast<unsigned long long>(want)));
    }

    // Where each interval lands in the video, and the mask it lands with (the engine's map_temporal_slice / map_spatial_slice).
    struct Placed {
      std::uint32_t begin{0};
      std::vector<float> mask;
    };
    std::vector<Placed> placed_frames(frames.size()), placed_rows(rows.size()), placed_cols(cols.size());
    for (std::size_t i = 0; i < frames.size(); ++i) {
      const std::uint32_t b = frames.starts[i], e = frames.ends[i];
      placed_frames[i].begin = b * frames_per_latent;
      const std::uint32_t length = tiling.tile_frames != 0 ? frames_per_latent * (e - b - 1) + 1 : full.frames;
      const std::int64_t left = 1 + (static_cast<std::int64_t>(frames.left_ramps[i]) - 1) * static_cast<std::int64_t>(frames_per_latent);
      placed_frames[i].mask = trapezoidal_mask(length, left, static_cast<std::int64_t>(frames.right_ramps[i]) * frames_per_latent, true);
    }
    const auto place_spatial = [](const AxisIntervals& axis, std::uint32_t scale, std::vector<Placed>& placed) {
      for (std::size_t i = 0; i < axis.size(); ++i) {
        placed[i].begin = axis.starts[i] * scale;
        placed[i].mask = trapezoidal_mask((axis.ends[i] - axis.starts[i]) * scale,
                                          static_cast<std::int64_t>(axis.left_ramps[i]) * scale,
                                          static_cast<std::int64_t>(axis.right_ramps[i]) * scale, false);
      }
    };
    place_spatial(rows, one.height, placed_rows);
    place_spatial(cols, one.width, placed_cols);

    const std::uint32_t channels = plan.pixel_channels;
    std::vector<float> blended(static_cast<std::size_t>(full.positions()) * channels, 0.0F);
    std::vector<float> weights(static_cast<std::size_t>(full.positions()), 0.0F);
    std::vector<float> tile_latent;
    host::RunAheadPacer::Stats pacing;  // what the tiles' passes did, read as one
    for (std::size_t fi = 0; fi < frames.size(); ++fi) {
      for (std::size_t ri = 0; ri < rows.size(); ++ri) {
        for (std::size_t ci = 0; ci < cols.size(); ++ci) {
          // What the decoder is fed: the tile's own slice and its halo; the tile's own region is found again inside the pixels by the crop below.
          const FedTile fed = fed_tile(frames, fi, rows, ri, cols, ci, extent, halo);
          const VideoExtent tile = fed.extent();
          tile_latent.assign(static_cast<std::size_t>(tile.positions()) * plan.latent_channels, 0.0F);
          for (std::uint32_t f = 0; f < tile.frames; ++f) {
            for (std::uint32_t h = 0; h < tile.height; ++h) {
              const float* from = latent.data() + ((std::size_t{fed.frames.begin + f} * extent.height + (fed.rows.begin + h)) * extent.width +
                                                   fed.cols.begin) * plan.latent_channels;
              float* to = tile_latent.data() + (std::size_t{f} * tile.height + h) * tile.width * plan.latent_channels;
              std::copy(from, from + std::size_t{tile.width} * plan.latent_channels, to);
            }
          }
          if (host::ask_cancel(options.cancel, "between the video VAE's tiles")) {
            return make_error(Errc::Cancelled, "the job was cancelled between the video VAE's tiles");
          }
          VideoDecodeOptions tile_options;
          tile_options.cancel = options.cancel;
          tile_options.run_ahead_ms = options.run_ahead_ms;
          Result<VideoDecodeResult> part = decode(tile_latent, tile, tile_options);
          if (!part) {
            Error e = std::move(part).take_error();
            e.message = strf("LTX 2.5 video decoder, tile at latent frame %u, row %u, column %u: ", frames.starts[fi], rows.starts[ri],
                             cols.starts[ci]) + e.message;
            return e;
          }
          const VideoDecodeResult& decoded = part.value();
          pacing.add({0U, decoded.run_ahead_drains, decoded.run_ahead_wait_seconds, decoded.run_ahead_longest_window_ms});
          const Placed& pf = placed_frames[fi];
          const Placed& pr = placed_rows[ri];
          const Placed& pc = placed_cols[ci];
          // The tile's own region inside what was decoded: the fed slice began `before` latent units ahead of the tile on each axis, and a latent unit makes
          // frames_per_latent frames, one.height rows, one.width columns (a latent frame's first output is the frame the shuffle keeps, so the frame count is
          // the count the whole decode makes up to the tile's first latent frame: the same shift the placement's `begin` uses).
          const std::uint64_t crop_f = std::uint64_t{frames_per_latent} * (frames.starts[fi] - fed.frames.begin);
          const std::uint64_t crop_r = std::uint64_t{one.height} * (rows.starts[ri] - fed.rows.begin);
          const std::uint64_t crop_c = std::uint64_t{one.width} * (cols.starts[ci] - fed.cols.begin);
          const std::uint64_t own_frames = pf.mask.size(), own_rows = pr.mask.size(), own_cols = pc.mask.size();
          if (decoded.extent != plan.output_extent(tile) || crop_f + own_frames > decoded.extent.frames || crop_r + own_rows > decoded.extent.height ||
              crop_c + own_cols > decoded.extent.width || pf.begin + own_frames > full.frames || pr.begin + own_rows > full.height ||
              pc.begin + own_cols > full.width) {
            return make_error(Errc::Internal, "LTX 2.5 video decoder: a tile's output does not land where the tiling put it");
          }
          for (std::uint32_t f = 0; f < own_frames; ++f) {
            const float wf = pf.mask[f];
            for (std::uint32_t h = 0; h < own_rows; ++h) {
              const float wfh = wf * pr.mask[h];
              const std::size_t out_row = (std::size_t{pf.begin + f} * full.height + (pr.begin + h)) * full.width;
              const std::size_t in_row = ((crop_f + f) * decoded.extent.height + (crop_r + h)) * decoded.extent.width + crop_c;
              for (std::uint32_t w = 0; w < own_cols; ++w) {
                const float weight = wfh * pc.mask[w];
                const std::size_t out_pos = out_row + (pc.begin + w);
                const std::size_t in_pos = in_row + w;
                weights[out_pos] += weight;
                for (std::uint32_t c = 0; c < channels; ++c) blended[out_pos * channels + c] += decoded.pixels[in_pos * channels + c] * weight;
              }
            }
          }
        }
      }
    }
    for (std::size_t p = 0; p < weights.size(); ++p) {
      if (!(weights[p] > 0.0F)) return make_error(Errc::Internal, "LTX 2.5 video decoder: a position of the video is covered by no tile");
      const float inv = 1.0F / weights[p];
      for (std::uint32_t c = 0; c < channels; ++c) blended[p * channels + c] *= inv;
    }
    VideoDecodeResult result;
    result.extent = full;
    result.pixels = std::move(blended);
    result.run_ahead_drains = pacing.drains;
    result.run_ahead_wait_seconds = pacing.wait_seconds;
    result.run_ahead_longest_window_ms = pacing.longest_window_ms;
    result.seconds = seconds_since(started);
    return result;
  }

  Result<VideoStepResult> run_step(std::size_t index, VideoExtent in, std::span<const float> input) {
    const auto started = std::chrono::steady_clock::now();
    if (index >= plan.steps.size()) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 video decoder: step %zu does not exist, the plan has %zu", index, plan.steps.size()));
    }
    const VaeStep& s = plan.steps[index];
    if (Status st = check_extent("step input", in); !st.ok()) return std::move(st).take_error();
    const std::uint64_t want = in.positions() * s.in_channels;
    if (input.size() != want) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 video decoder: step %zu '%s' takes %llu values (%u x %u x %u x %u), got %zu", index,
                                                    s.name.c_str(), static_cast<unsigned long long>(want), in.frames, in.height, in.width,
                                                    s.in_channels, input.size()));
    }
    const VideoExtent out = plan.step_output_extent(index, in);
    const std::uint64_t peak = step_peak(s, in, out);
    if (peak > kVaeMaxElements) {
      return make_error(Errc::LimitExceeded, strf("LTX 2.5 video decoder: step %zu '%s' needs a tensor of %llu elements, more than the operations "
                                                  "index; run it in tiles", index, s.name.c_str(), static_cast<unsigned long long>(peak)));
    }
    if (Status st = kit.ensure_slots(peak); !st.ok()) return std::move(st).take_error();
    if (Status st = kit.upload(slot(0), input); !st.ok()) return step_error(plan, index, std::move(st).take_error());
    std::size_t cur = 0;
    if (Status st = execute_step(index, in, cur); !st.ok()) return step_error(plan, index, std::move(st).take_error());
    if (Status st = kit.context().synchronize(); !st.ok()) return step_error(plan, index, std::move(st).take_error());
    Result<std::vector<float>> values = kit.fetch(slot(cur), out.positions() * s.out_channels);
    if (!values) return step_error(plan, index, std::move(values).take_error());
    VideoStepResult result;
    result.extent = out;
    result.values = std::move(values).value();
    result.seconds = seconds_since(started);
    return result;
  }
};

VideoDecoder::VideoDecoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
VideoDecoder::VideoDecoder(VideoDecoder&&) noexcept = default;
VideoDecoder& VideoDecoder::operator=(VideoDecoder&&) noexcept = default;
VideoDecoder::~VideoDecoder() = default;

const VideoDecoderPlan& VideoDecoder::plan() const noexcept { return impl_->plan; }
DType VideoDecoder::activation() const noexcept { return impl_->kit.act(); }
std::uint64_t VideoDecoder::weight_bytes() const noexcept { return impl_->kit.weight_bytes(); }

Result<VideoDecoder> VideoDecoder::create(host::Context& context, const VideoDecoderPlan& plan, DType activation, VideoVaeWeightSource& weights,
                                          const std::function<bool()>* cancel) {
  if (Status s = check_activation(activation); !s.ok()) return std::move(s).take_error();
  if (plan.steps.empty() || plan.convs.empty()) {
    return make_error(Errc::InvalidArgument, "LTX 2.5 video decoder: the plan has no steps");
  }
  for (const VaeStep& s : plan.steps) {
    const bool needs_conv = s.kind == VaeStepKind::ConvIn || s.kind == VaeStepKind::ConvOut || s.kind == VaeStepKind::Upsample;
    const std::uint64_t count = s.kind == VaeStepKind::ResBlocks ? std::uint64_t{s.layers} * 2 : needs_conv ? 1 : 0;
    if (std::uint64_t{s.first_conv} + count > plan.convs.size()) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 video decoder: step '%s' names convolutions the plan does not have", s.name.c_str()));
    }
  }
  auto impl = std::make_unique<Impl>();
  impl->kit = detail::VaeKit(context, activation, "LTX 2.5 video decoder");
  impl->plan = plan;

  constexpr const char* kLoadSite = "while the video VAE's weights load";
  impl->convs.resize(plan.convs.size());
  for (std::size_t i = 0; i < plan.convs.size(); ++i) {
    const VaeConvSpec& spec = plan.convs[i];
    if (Status s = detail::ask_weights(cancel, kLoadSite); !s.ok()) return std::move(s).take_error();
    // A source that holds the convolution as a mapped file does (CheckpointVideoVaeSource): the device's weights are made from the stored bytes a block
    // of output channels at a time, with no float32 copy of the tensor in between. The same checks, the same bytes on the device.
    Result<std::optional<StoredConv>> held = weights.stored_conv(spec.stem);
    if (!held) return detail::with_context(std::move(held).take_error(), strf("LTX 2.5 video decoder, convolution '%s': ", spec.stem.c_str()));
    if (held.value().has_value()) {
      const StoredConv& c = *held.value();
      if (c.out_channels != spec.out_channels || c.in_channels != spec.in_channels || c.kernel != spec.kernel) {
        return make_error(Errc::InvalidArgument,
                          strf("LTX 2.5 video decoder, convolution '%s': the weight is [%u out, %u in, %u x %u x %u], the plan needs [%u, %u, %u x %u x %u]",
                               spec.stem.c_str(), c.out_channels, c.in_channels, c.kernel[0], c.kernel[1], c.kernel[2], spec.out_channels,
                               spec.in_channels, spec.kernel[0], spec.kernel[1], spec.kernel[2]));
      }
      if (Status s = impl->kit.upload_stored_conv(c, impl->convs[i], cancel, kLoadSite); !s.ok()) {
        return detail::with_context(std::move(s).take_error(), strf("LTX 2.5 video decoder, convolution '%s': upload: ", spec.stem.c_str()));
      }
      continue;
    }
    Result<ConvWeights> w = weights.conv_polled(spec.stem, cancel, kLoadSite);
    if (!w) return detail::with_context(std::move(w).take_error(), strf("LTX 2.5 video decoder, convolution '%s': ", spec.stem.c_str()));
    const ConvWeights& c = w.value();
    if (c.out_channels != spec.out_channels || c.in_channels != spec.in_channels || c.kernel != spec.kernel) {
      return make_error(Errc::InvalidArgument,
                        strf("LTX 2.5 video decoder, convolution '%s': the weight is [%u out, %u in, %u x %u x %u], the plan needs [%u, %u, %u x %u x %u]",
                             spec.stem.c_str(), c.out_channels, c.in_channels, c.kernel[0], c.kernel[1], c.kernel[2], spec.out_channels,
                             spec.in_channels, spec.kernel[0], spec.kernel[1], spec.kernel[2]));
    }
    const std::uint64_t weight_elements =
        std::uint64_t{spec.out_channels} * spec.kernel[0] * spec.kernel[1] * spec.kernel[2] * spec.in_channels;
    if (c.weight.size() != weight_elements || c.bias.size() != spec.out_channels) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 video decoder, convolution '%s': %zu weight values and %zu biases, expected %llu and %u",
                                                    spec.stem.c_str(), c.weight.size(), c.bias.size(), static_cast<unsigned long long>(weight_elements),
                                                    spec.out_channels));
    }
    detail::ConvDevice& d = impl->convs[i];
    Result<host::Buffer> weight = impl->kit.upload_weights(c.weight, cancel, kLoadSite);
    if (!weight) return detail::with_context(std::move(weight).take_error(), strf("LTX 2.5 video decoder, convolution '%s': upload: ", spec.stem.c_str()));
    d.weight.emplace(std::move(weight).value());
    Result<host::Buffer> bias = impl->kit.upload_weights(c.bias, cancel, kLoadSite);
    if (!bias) return detail::with_context(std::move(bias).take_error(), strf("LTX 2.5 video decoder, convolution '%s': upload: ", spec.stem.c_str()));
    d.bias.emplace(std::move(bias).value());
  }

  for (const VaeStatistic which : {VaeStatistic::StdOfMeans, VaeStatistic::MeanOfMeans}) {
    Result<std::vector<float>> values = weights.statistic(which);
    if (!values) return std::move(values).take_error();
    if (values.value().size() != plan.latent_channels) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 video decoder: the per-channel statistics have %zu values, the latent has %u channels",
                                                    values.value().size(), plan.latent_channels));
    }
    (which == VaeStatistic::StdOfMeans ? impl->std_of_means : impl->mean_of_means) = std::move(values).value();
  }
  return VideoDecoder(std::move(impl));
}

Result<std::vector<float>> VideoDecoder::un_normalise(std::span<const float> latent, VideoExtent extent) const {
  if (Status s = impl_->check_latent(latent, extent); !s.ok()) return std::move(s).take_error();
  return impl_->un_normalise(latent);
}

Result<VideoDecodeResult> VideoDecoder::decode(std::span<const float> latent, VideoExtent latent_extent, const VideoDecodeOptions& options) {
  return impl_->decode(latent, latent_extent, options);
}

Result<VideoDecodeResult> VideoDecoder::decode_tiled(std::span<const float> latent, VideoExtent latent_extent, const VideoTiling& tiling,
                                                     const VideoDecodeOptions& options) {
  return impl_->decode_tiled(latent, latent_extent, tiling, options);
}

Result<VideoStepResult> VideoDecoder::run_step(std::size_t step, VideoExtent input_extent, std::span<const float> input) {
  return impl_->run_step(step, input_extent, input);
}

}  // namespace zethus::ltx25
