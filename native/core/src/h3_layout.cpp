#include "zethus/core/h3_layout.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

#include "zethus/runtime/strutil.hpp"

// Float64 arithmetic written in the order numpy and torch do it. None of it may be contracted into fused multiply-adds: x86-64's baseline
// has none (MSVC and the default GCC and Clang builds emit none), and a build that turns them on without -ffp-contract=off would change
// the last bit of a position, which the layout golden (a SHA-256 of the engine's positions) reports at once.

namespace zethus::h3 {
namespace {

constexpr double kInterp = 32.0;                                         // components/packing.py _INTERP
constexpr std::array<std::uint32_t, 5> kFramePerToken = {1, 4, 4, 4, 4};  // _FRAME_PER_TOKEN
constexpr double kFrameRescale = 5.0 / 3.0;                              // _FRAME_RESCALE

double numpy_pairwise_sum(const double* a, std::size_t n) noexcept {
  // numpy's DOUBLE_pairwise_sum (loops_utils.h.src): under 8 values a plain loop, up to 128 eight running sums folded as a tree and the
  // remainder added in order, above that two halves split at a multiple of 8.
  if (n < 8) {
    double res = 0.0;
    for (std::size_t i = 0; i < n; ++i) res += a[i];
    return res;
  }
  if (n <= 128) {
    double r[8];
    for (std::size_t j = 0; j < 8; ++j) r[j] = a[j];
    std::size_t i = 8;
    for (; i < n - (n % 8); i += 8) {
      for (std::size_t j = 0; j < 8; ++j) r[j] += a[i + j];
    }
    double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) res += a[i];
    return res;
  }
  std::size_t n2 = n / 2;
  n2 -= n2 % 8;
  return numpy_pairwise_sum(a, n2) + numpy_pairwise_sum(a + n2, n - n2);
}

// components/packing.py _axis_from_sqrt_area: the axis's `dim / patch` positions on a canvas of area sqrt_area squared, in units of 1/32.
std::vector<double> axis_from_sqrt_area(std::uint32_t dim, std::uint32_t patch, double sqrt_area) {
  const double ratio = static_cast<double>(dim) / sqrt_area;
  const double left = (1.0 - ratio) / 2.0;
  std::vector<double> axis = linspace_open(left, left + ratio, dim / patch);
  for (double& v : axis) v *= kInterp;
  return axis;
}

// _video_t_grid: origin + [0, span0, span0 + span1, ...] for `length` frames, the spans being 5/3 * scale * (1, 4, 4, 4, 4)[i % 5] and the
// running sum torch.cumsum's (left to right).
std::vector<double> video_t_grid(std::uint32_t length, double origin, double scale) {
  std::vector<double> grid(length);
  double running = 0.0;
  for (std::uint32_t i = 0; i < length; ++i) {
    grid[i] = origin + (i == 0 ? 0.0 : running);
    const double span = kFrameRescale * scale * static_cast<double>(kFramePerToken[i % kFramePerToken.size()]);
    running = i == 0 ? span : running + span;
  }
  return grid;
}

// _keyframe_t_span: the span of a whole frame grid, float(np.ones(length) * 5/3 * scale, scaled per frame class, .sum()).
double keyframe_t_span(std::uint32_t length, double scale) {
  std::vector<double> spans(length);
  for (std::uint32_t i = 0; i < length; ++i) {
    double v = 1.0 * kFrameRescale;
    v = v * scale;
    spans[i] = v * static_cast<double>(kFramePerToken[i % kFramePerToken.size()]);
  }
  return numpy_sum(spans);
}

}  // namespace

std::vector<double> linspace_open(double start, double stop, std::uint32_t count) {
  // numpy.linspace's body for scalars and endpoint=False: y = arange(count) * step, then y += start (two roundings, not one), with the
  // denormal-step branch it keeps for a zero step.
  std::vector<double> y(count);
  if (count == 0) return y;
  const double div = static_cast<double>(count);
  const double delta = stop - start;
  const double step = delta / div;
  if (step == 0.0) {
    for (std::uint32_t i = 0; i < count; ++i) {
      double v = static_cast<double>(i);
      v /= div;
      v *= delta;
      y[i] = v + start;
    }
  } else {
    for (std::uint32_t i = 0; i < count; ++i) {
      double v = static_cast<double>(i);
      v *= step;
      y[i] = v + start;
    }
  }
  return y;
}

double numpy_sum(std::span<const double> values) noexcept { return 0.0 + numpy_pairwise_sum(values.data(), values.size()); }

// ============================================================================================================ the layout

Result<PackedLayout> build_packed_layout(const LayoutSpec& spec) {
  if (spec.latent_frames == 0 || spec.latent_height == 0 || spec.latent_width == 0) {
    return make_error(Errc::InvalidArgument, "H3 layout: the latent grid needs at least one frame, one row and one column");
  }
  if (spec.latent_height % kPatchHeight != 0 || spec.latent_width % kPatchWidth != 0) {
    return make_error(Errc::InvalidArgument, strf("H3 layout: the latent grid %ux%u is not a multiple of the %ux%u patch", spec.latent_height,
                                                  spec.latent_width, kPatchHeight, kPatchWidth));
  }
  if (!(spec.video_time_scale > 0.0) || !std::isfinite(spec.video_time_scale) || !std::isfinite(spec.audio_time_offset)) {
    return make_error(Errc::InvalidArgument, "H3 layout: the video time scale must be positive and the times finite");
  }
  for (std::size_t i = 0; i < spec.text_tags.size(); ++i) {
    if (spec.text_tags[i] >= kModalities) {
      return make_error(Errc::InvalidArgument, strf("H3 layout: text token %zu has tag %u, a modality is 0 (video), 1 (text) or 2 (audio)", i,
                                                    static_cast<unsigned>(spec.text_tags[i])));
    }
  }

  const std::uint64_t rows_per_frame =
      static_cast<std::uint64_t>(spec.latent_height / kPatchHeight) * (spec.latent_width / kPatchWidth);
  std::uint64_t condition_frames = 0;
  for (std::size_t i = 0; i < spec.keyframes.size(); ++i) {
    const Keyframe& k = spec.keyframes[i];
    if (k.latent_frames == 0) return make_error(Errc::InvalidArgument, strf("H3 layout: keyframe %zu holds no frames", i));
    if (k.anchor == Anchor::First && k.latent_frames > spec.latent_frames) {
      return make_error(Errc::InvalidArgument, strf("H3 layout: keyframe %zu anchors %u frames at the start of a %u-frame target", i,
                                                    k.latent_frames, spec.latent_frames));
    }
    if (k.anchor == Anchor::Frame && k.frame_index < 0) {
      return make_error(Errc::InvalidArgument, strf("H3 layout: keyframe %zu sits at frame %d", i, k.frame_index));
    }
    if (k.timestep && (!(*k.timestep >= 0.0) || !(*k.timestep <= 1.0))) {
      return make_error(Errc::InvalidArgument, strf("H3 layout: keyframe %zu has timestep %g, outside [0, 1]", i, *k.timestep));
    }
    condition_frames += k.latent_frames;
  }

  std::uint64_t ref_video_rows = 0;
  for (std::size_t i = 0; i < spec.image_refs.size(); ++i) {
    const ImageRef& ref = spec.image_refs[i];
    if (ref.latent_height == 0 || ref.latent_width == 0) {
      return make_error(Errc::InvalidArgument, strf("H3 layout: reference image %zu has empty latent grid", i));
    }
    if (ref.latent_height % kPatchHeight != 0 || ref.latent_width % kPatchWidth != 0) {
      return make_error(Errc::InvalidArgument, strf("H3 layout: reference image %zu grid %ux%u is not a multiple of %ux%u patch",
                                                    i, ref.latent_height, ref.latent_width, kPatchHeight, kPatchWidth));
    }
    ref_video_rows += static_cast<std::uint64_t>(ref.latent_height / kPatchHeight) * (ref.latent_width / kPatchWidth);
  }

  const std::uint64_t text_rows = spec.text_tags.size();
  const std::uint64_t keyframe_rows = condition_frames * rows_per_frame;
  const std::uint64_t condition_rows = keyframe_rows + ref_video_rows;
  const std::uint64_t audio_rows = static_cast<std::uint64_t>(spec.audio_latents) * kAudioChannels;
  const std::uint64_t video_rows = static_cast<std::uint64_t>(spec.latent_frames) * rows_per_frame;
  const std::uint64_t tokens = text_rows + condition_rows + audio_rows + video_rows;
  if (tokens > std::numeric_limits<std::int32_t>::max() / 4) {
    return make_error(Errc::LimitExceeded, strf("H3 layout: %llu tokens are more than the packed sequence supports",
                                                static_cast<unsigned long long>(tokens)));
  }

  PackedLayout out;
  out.tokens = static_cast<std::uint32_t>(tokens);
  out.text_rows = static_cast<std::uint32_t>(text_rows);
  out.condition_video_rows = static_cast<std::uint32_t>(condition_rows);
  out.audio_rows = static_cast<std::uint32_t>(audio_rows);
  out.video_rows = static_cast<std::uint32_t>(video_rows);
  out.rows_per_frame = static_cast<std::uint32_t>(rows_per_frame);
  out.condition_video_start = out.text_rows;
  out.audio_start = out.condition_video_start + out.condition_video_rows;
  out.video_start = out.audio_start + out.audio_rows;
  out.position_ids.assign(static_cast<std::size_t>(tokens) * kRopeAxes, 0.0);
  out.token_tags.assign(static_cast<std::size_t>(tokens), static_cast<std::uint8_t>(kModalityVideo));
  double* pos = out.position_ids.data();

  for (std::uint32_t i = 0; i < out.text_rows; ++i) {
    pos[static_cast<std::size_t>(i) * kRopeAxes] = static_cast<double>(i);
    out.token_tags[i] = spec.text_tags[i];
  }

  // _frame_grid: the canvas is the grid itself (no spatial context), the rows of a frame are (height, width) with the width fastest
  const double sqrt_area = std::sqrt(static_cast<double>(spec.latent_height) * static_cast<double>(spec.latent_width));
  const std::vector<double> full_height = axis_from_sqrt_area(spec.latent_height, kPatchHeight, sqrt_area);
  const std::vector<double> full_width = axis_from_sqrt_area(spec.latent_width, kPatchWidth, sqrt_area);
  const std::size_t grid_h = full_height.size(), grid_w = full_width.size();

  // Python build_ref2va_packed_sequence: time_cursor starts at text_len and advances 1.0 per reference image
  const double target_origin = static_cast<double>(out.text_rows) + static_cast<double>(spec.image_refs.size());
  const std::vector<double> target_times = video_t_grid(spec.latent_frames, target_origin, spec.video_time_scale);

  const auto write_frame_rows = [&](std::uint32_t first_row, double time) {
    std::uint32_t row = first_row;
    for (std::size_t h = 0; h < grid_h; ++h) {
      for (std::size_t w = 0; w < grid_w; ++w, ++row) {
        double* p = pos + static_cast<std::size_t>(row) * kRopeAxes;
        p[0] = time;
        p[1] = full_height[h];
        p[2] = full_width[w];
      }
    }
  };

  std::uint32_t cursor = out.condition_video_start;
  for (const Keyframe& k : spec.keyframes) {
    for (std::uint32_t f = 0; f < k.latent_frames; ++f) {
      double time = 0.0;
      switch (k.anchor) {
        case Anchor::First:
          time = target_times[f];
          break;
        case Anchor::Last:
          time = (target_origin + keyframe_t_span(spec.latent_frames, spec.video_time_scale)) - (kFrameRescale * spec.video_time_scale);
          break;
        case Anchor::Frame:
          time = target_origin + static_cast<double>(k.frame_index) * kFrameRescale * spec.video_time_scale;
          break;
      }
      write_frame_rows(cursor, time);
      cursor += out.rows_per_frame;
    }
  }

  // Multi-reference images (FastH3 Omni): time increments by 1.0 starting at text_len
  double ref_time = static_cast<double>(out.text_rows);
  for (const ImageRef& ref : spec.image_refs) {
    const double sqrt_area_ref = std::sqrt(static_cast<double>(ref.latent_height) * static_cast<double>(ref.latent_width));
    const std::vector<double> ref_h = axis_from_sqrt_area(ref.latent_height, kPatchHeight, sqrt_area_ref);
    const std::vector<double> ref_w = axis_from_sqrt_area(ref.latent_width, kPatchWidth, sqrt_area_ref);
    const std::size_t rh = ref_h.size(), rw = ref_w.size();
    std::uint32_t row = cursor;
    for (std::size_t h = 0; h < rh; ++h) {
      for (std::size_t w = 0; w < rw; ++w, ++row) {
        double* p = pos + static_cast<std::size_t>(row) * kRopeAxes;
        p[0] = ref_time;
        p[1] = ref_h[h];
        p[2] = ref_w[w];
        out.token_tags[row] = static_cast<std::uint8_t>(kModalityVideo);
      }
    }
    cursor += static_cast<std::uint32_t>(rh * rw);
    ref_time += 1.0;
  }

  // _fill_audio_positions: the target's audio latents, each channel's run in time order; the width axis is the canvas's first column for
  // the first channel and its last for the second
  const double audio_origin = target_origin + spec.audio_time_offset;
  for (std::uint32_t ch = 0; ch < kAudioChannels; ++ch) {
    for (std::uint32_t a = 0; a < spec.audio_latents; ++a) {
      const std::uint32_t row = out.audio_start + ch * spec.audio_latents + a;
      double* p = pos + static_cast<std::size_t>(row) * kRopeAxes;
      p[0] = audio_origin + static_cast<double>(a);
      p[1] = 0.0;
      p[2] = ch == 0 ? full_width.front() : full_width.back();
      out.token_tags[row] = static_cast<std::uint8_t>(kModalityAudio);
    }
  }

  for (std::uint32_t f = 0; f < spec.latent_frames; ++f) write_frame_rows(out.video_start + f * out.rows_per_frame, target_times[f]);
  return out;
}

VedaLayout build_veda_layout(const LayoutSpec& spec, const PackedLayout& layout) {
  VedaLayout out;
  out.sequence_length = layout.tokens;
  const std::uint32_t height = spec.latent_height / kPatchHeight;
  const std::uint32_t width = spec.latent_width / kPatchWidth;
  // VedaPolicy.begin_forward: one span per keyframe, (its frame count, the target's token height, the target's token width), at the
  // row where the keyframe's rows start; the keyframes' rows follow each other from the first condition row
  std::uint32_t cursor = layout.condition_video_start;
  for (const Keyframe& k : spec.keyframes) {
    out.references.push_back({cursor, k.latent_frames, height, width});
    cursor += out.references.back().rows();
  }
  for (const ImageRef& ref : spec.image_refs) {
    const std::uint32_t ref_h = ref.latent_height / kPatchHeight;
    const std::uint32_t ref_w = ref.latent_width / kPatchWidth;
    out.references.push_back({cursor, 1, ref_h, ref_w});
    cursor += out.references.back().rows();
  }
  out.target = {layout.video_start, spec.latent_frames, height, width};
  return out;
}

// ======================================================================================================== modulation rows

double condition_video_timestep(float video_timestep) noexcept { return std::max(static_cast<double>(video_timestep), kKeyframeTimestep); }

Result<RowTimesteps> build_row_timesteps(const LayoutSpec& spec, const PackedLayout& layout, float video, float audio, double condition_video) {
  if (!std::isfinite(video) || !std::isfinite(audio) || !std::isfinite(condition_video)) {
    return make_error(Errc::InvalidArgument, "H3 layout: the timesteps must be finite");
  }
  std::vector<float> per_row(layout.tokens, video);
  const float condition = static_cast<float>(condition_video);
  // the keyframe rows, then the softened ones' own levels (their spans count rows from the first keyframe row)
  for (std::uint32_t r = 0; r < layout.condition_video_rows; ++r) per_row[layout.condition_video_start + r] = condition;
  std::uint32_t offset = 0;
  for (const Keyframe& k : spec.keyframes) {
    const std::uint32_t rows = k.latent_frames * layout.rows_per_frame;
    if (k.timestep) {
      const float own = static_cast<float>(*k.timestep);
      for (std::uint32_t r = 0; r < rows; ++r) per_row[layout.condition_video_start + offset + r] = own;
    }
    offset += rows;
  }
  for (std::uint32_t r = 0; r < layout.audio_rows; ++r) per_row[layout.audio_start + r] = audio;

  RowTimesteps out;
  out.values = per_row;
  std::sort(out.values.begin(), out.values.end());
  out.values.erase(std::unique(out.values.begin(), out.values.end()), out.values.end());
  out.index.resize(per_row.size());
  for (std::size_t i = 0; i < per_row.size(); ++i) {
    const auto at = std::lower_bound(out.values.begin(), out.values.end(), per_row[i]);
    out.index[i] = static_cast<std::uint32_t>(at - out.values.begin());
  }
  return out;
}

std::vector<Segment> build_segments(const PackedLayout& layout, const RowTimesteps& timesteps) {
  std::vector<Segment> segments;
  for (std::uint32_t t = 0; t < layout.tokens; ++t) {
    const std::uint32_t row = timesteps.index[t] * kModalities + layout.token_tags[t];
    if (!segments.empty() && segments.back().row == row) {
      ++segments.back().rows;
    } else {
      segments.push_back({t, 1, row});
    }
  }
  return segments;
}

Result<RopeAngles> build_rope_angles(const PackedLayout& layout, std::span<const float> inv_freq) {
  if (inv_freq.empty()) return make_error(Errc::InvalidArgument, "H3 layout: the RoPE needs at least one frequency per axis");
  RopeAngles out;
  const std::size_t per_axis = inv_freq.size();
  out.pairs = static_cast<std::uint32_t>(kRopeAxes * per_axis);
  out.cos.resize(static_cast<std::size_t>(layout.tokens) * out.pairs);
  out.sin.resize(out.cos.size());
  for (std::uint32_t t = 0; t < layout.tokens; ++t) {
    for (std::size_t axis = 0; axis < kRopeAxes; ++axis) {
      const float position = static_cast<float>(layout.position_ids[static_cast<std::size_t>(t) * kRopeAxes + axis]);
      for (std::size_t i = 0; i < per_axis; ++i) {
        const float angle = position * inv_freq[i];
        const std::size_t at = static_cast<std::size_t>(t) * out.pairs + axis * per_axis + i;
        out.cos[at] = std::cos(angle);
        out.sin[at] = std::sin(angle);
      }
    }
  }
  return out;
}

// ============================================================================================================== patches

Result<std::vector<float>> patchify_video(std::span<const float> latent, std::uint32_t frames, std::uint32_t height, std::uint32_t width) {
  if (height % kPatchHeight != 0 || width % kPatchWidth != 0 || frames % kPatchDepth != 0) {
    return make_error(Errc::InvalidArgument, strf("H3 patchify: a %ux%ux%u latent is not a multiple of the 1x2x2 patch", frames, height, width));
  }
  const std::uint64_t voxels = static_cast<std::uint64_t>(kVideoLatentChannels) * frames * height * width;
  if (latent.size() != voxels) {
    return make_error(Errc::InvalidArgument, strf("H3 patchify: a latent of %u x %u x %u x %u holds %llu values, got %zu", kVideoLatentChannels,
                                                  frames, height, width, static_cast<unsigned long long>(voxels), latent.size()));
  }
  const std::uint32_t gh = height / kPatchHeight, gw = width / kPatchWidth;
  std::vector<float> rows(static_cast<std::size_t>(frames) * gh * gw * kVideoTokenWidth);
  std::size_t row = 0;
  for (std::uint32_t t = 0; t < frames; ++t) {
    for (std::uint32_t h = 0; h < gh; ++h) {
      for (std::uint32_t w = 0; w < gw; ++w, ++row) {
        float* dst = rows.data() + row * kVideoTokenWidth;
        for (std::uint32_t c = 0; c < kVideoLatentChannels; ++c) {
          for (std::uint32_t p = 0; p < kPatchHeight; ++p) {
            for (std::uint32_t q = 0; q < kPatchWidth; ++q) {
              const std::size_t src = ((static_cast<std::size_t>(c) * frames + t) * height + (h * kPatchHeight + p)) * width + (w * kPatchWidth + q);
              *dst++ = latent[src];
            }
          }
        }
      }
    }
  }
  return rows;
}

Result<std::vector<float>> unpatchify_video(std::span<const float> rows, std::uint32_t frames, std::uint32_t height, std::uint32_t width) {
  if (height % kPatchHeight != 0 || width % kPatchWidth != 0 || frames % kPatchDepth != 0) {
    return make_error(Errc::InvalidArgument, strf("H3 unpatchify: a %ux%ux%u latent is not a multiple of the 1x2x2 patch", frames, height, width));
  }
  const std::uint32_t gh = height / kPatchHeight, gw = width / kPatchWidth;
  const std::uint64_t want = static_cast<std::uint64_t>(frames) * gh * gw * kVideoTokenWidth;
  if (rows.size() != want) {
    return make_error(Errc::InvalidArgument, strf("H3 unpatchify: %ux%ux%u latent frames need %llu token values, got %zu", frames, height, width,
                                                  static_cast<unsigned long long>(want), rows.size()));
  }
  std::vector<float> latent(static_cast<std::size_t>(kVideoLatentChannels) * frames * height * width);
  std::size_t row = 0;
  for (std::uint32_t t = 0; t < frames; ++t) {
    for (std::uint32_t h = 0; h < gh; ++h) {
      for (std::uint32_t w = 0; w < gw; ++w, ++row) {
        const float* src = rows.data() + row * kVideoTokenWidth;
        for (std::uint32_t c = 0; c < kVideoLatentChannels; ++c) {
          for (std::uint32_t p = 0; p < kPatchHeight; ++p) {
            for (std::uint32_t q = 0; q < kPatchWidth; ++q) {
              const std::size_t dst = ((static_cast<std::size_t>(c) * frames + t) * height + (h * kPatchHeight + p)) * width + (w * kPatchWidth + q);
              latent[dst] = *src++;
            }
          }
        }
      }
    }
  }
  return latent;
}

Result<std::vector<float>> pack_audio(std::span<const float> latent, std::uint32_t latents) {
  const std::uint64_t want = static_cast<std::uint64_t>(kAudioLatentChannels) * kAudioChannels * latents;
  if (latent.size() != want) {
    return make_error(Errc::InvalidArgument, strf("H3 pack_audio: %u audio latents of %u x %u need %llu values, got %zu", latents, kAudioLatentChannels,
                                                  kAudioChannels, static_cast<unsigned long long>(want), latent.size()));
  }
  std::vector<float> rows(static_cast<std::size_t>(kAudioChannels) * latents * kAudioLatentChannels);
  for (std::uint32_t ch = 0; ch < kAudioChannels; ++ch) {
    for (std::uint32_t a = 0; a < latents; ++a) {
      float* dst = rows.data() + (static_cast<std::size_t>(ch) * latents + a) * kAudioLatentChannels;
      for (std::uint32_t f = 0; f < kAudioLatentChannels; ++f) {
        dst[f] = latent[(static_cast<std::size_t>(f) * kAudioChannels + ch) * latents + a];
      }
    }
  }
  return rows;
}

Result<std::vector<float>> unpack_audio(std::span<const float> rows, std::uint32_t latents) {
  const std::uint64_t want = static_cast<std::uint64_t>(kAudioChannels) * latents * kAudioLatentChannels;
  if (rows.size() != want) {
    return make_error(Errc::InvalidArgument, strf("H3 unpack_audio: %u audio latents need %llu token values, got %zu", latents,
                                                  static_cast<unsigned long long>(want), rows.size()));
  }
  std::vector<float> latent(rows.size());
  for (std::uint32_t ch = 0; ch < kAudioChannels; ++ch) {
    for (std::uint32_t a = 0; a < latents; ++a) {
      const float* src = rows.data() + (static_cast<std::size_t>(ch) * latents + a) * kAudioLatentChannels;
      for (std::uint32_t f = 0; f < kAudioLatentChannels; ++f) {
        latent[(static_cast<std::size_t>(f) * kAudioChannels + ch) * latents + a] = src[f];
      }
    }
  }
  return latent;
}

}  // namespace zethus::h3
