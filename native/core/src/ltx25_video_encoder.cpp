#include "zethus/core/ltx25_video_encoder.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <utility>

#include "ltx25_vae_kit.hpp"
#include "zethus/core/paced_ops.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::ltx25 {
namespace {

using detail::kVaeMaxElements;
using detail::sat_mul;
using detail::seconds_since;

constexpr std::size_t kSlots = detail::VaeKit::kSlots;
constexpr const char* kPollSite = "inside the video VAE encode";            // where the encode asks whether the job was cancelled (poll_site.hpp)
constexpr const char* kLoadSite = "while the video VAE encoder's weights load";
constexpr std::uint32_t kKernel = 3;  // every convolution of the encoder is 3x3x3
// Extents above this are not a picture or a clip any pipeline makes; the bound keeps every product below in 64 bits.
constexpr std::uint32_t kMaxExtent = 1u << 16;

Status check_activation(DType activation) {
  if (activation != DType::F32 && activation != DType::BF16) {
    return make_error(Errc::Unsupported,
                      strf("LTX 2.5 video encoder: activations of type %s are not supported (F32 or BF16)", dtype_name(activation)));
  }
  return {};
}

std::uint32_t prod3(const std::array<std::uint32_t, 3>& b) { return b[0] * b[1] * b[2]; }

VaeConvSpec conv3(std::string stem, std::uint32_t in_channels, std::uint32_t out_channels) {
  return VaeConvSpec{std::move(stem), in_channels, out_channels, {kKernel, kKernel, kKernel}};
}

// The encoder's own error message prefix: which step failed.
Error step_error(const VideoEncoderPlan& plan, std::size_t step, Error e) {
  const EncoderStep& s = plan.steps[step];
  e.message = strf("LTX 2.5 video encoder, step %zu '%s' (%s): ", step, s.name.c_str(), encoder_step_kind_name(s.kind)) + e.message;
  return e;
}

// 1 when a downsample block repeats the first frame before it halves the frames (its first stride is 2), else 0.
std::uint32_t repeats_first(const EncoderStep& s) { return s.stride[0] == 2 ? 1u : 0u; }

// The extent the convolution of a downsample block runs at: the frames, plus the repeated first one.
VideoExtent conv_extent(const EncoderStep& s, VideoExtent in) { return {in.frames + repeats_first(s), in.height, in.width}; }

std::uint64_t step_peak(const EncoderStep& s, VideoExtent in, VideoExtent out) {
  std::uint64_t peak = std::max(sat_mul(in.positions(), s.in_channels), sat_mul(out.positions(), s.out_channels));
  if (s.kind == EncoderStepKind::Downsample) peak = std::max(peak, sat_mul(conv_extent(s, in).positions(), s.conv_out_channels));
  return peak;
}

Status check_extent(const char* what, VideoExtent e) {
  if (e.frames < 1 || e.height < 1 || e.width < 1) {
    return make_error(Errc::InvalidArgument, strf("LTX 2.5 video encoder: the %s extent %u x %u x %u has a zero axis", what, e.frames, e.height, e.width));
  }
  if (e.frames > kMaxExtent || e.height > kMaxExtent || e.width > kMaxExtent) {
    return make_error(Errc::LimitExceeded, strf("LTX 2.5 video encoder: the %s extent %u x %u x %u has an axis above %u", what, e.frames,
                                                e.height, e.width, kMaxExtent));
  }
  return {};
}

}  // namespace

// ============================================================================================================================ plan

const char* encoder_step_kind_name(EncoderStepKind kind) noexcept {
  switch (kind) {
    case EncoderStepKind::Patchify: return "patchify";
    case EncoderStepKind::ConvIn: return "conv_in";
    case EncoderStepKind::ResBlocks: return "res_blocks";
    case EncoderStepKind::Downsample: return "downsample";
    case EncoderStepKind::NormAct: return "norm_act";
    case EncoderStepKind::ConvOut: return "conv_out";
    case EncoderStepKind::Normalise: return "normalise";
  }
  return "?";
}

VideoExtent VideoEncoderPlan::step_output_extent(std::size_t step, VideoExtent in) const noexcept {
  const EncoderStep& s = steps[step];
  if (s.kind != EncoderStepKind::Patchify && s.kind != EncoderStepKind::Downsample) return in;
  const VideoExtent shuffled = s.kind == EncoderStepKind::Downsample ? conv_extent(s, in) : in;
  return {shuffled.frames / s.stride[0], shuffled.height / s.stride[1], shuffled.width / s.stride[2]};
}

VideoExtent VideoEncoderPlan::output_extent(VideoExtent pixels) const noexcept {
  VideoExtent e = pixels;
  for (std::size_t i = 0; i < steps.size(); ++i) e = step_output_extent(i, e);
  return e;
}

std::uint64_t VideoEncoderPlan::peak_elements(VideoExtent pixels) const noexcept {
  std::uint64_t peak = 0;
  VideoExtent e = pixels;
  for (std::size_t i = 0; i < steps.size(); ++i) {
    const VideoExtent out = step_output_extent(i, e);
    peak = std::max(peak, step_peak(steps[i], e, out));
    e = out;
  }
  return peak;
}

std::uint32_t VideoEncoderPlan::temporal_scale() const noexcept {
  std::uint32_t scale = 1;
  for (const EncoderStep& s : steps) {
    if (s.kind == EncoderStepKind::Downsample) scale *= s.stride[0];
  }
  return scale;
}

std::array<std::uint32_t, 2> VideoEncoderPlan::spatial_scale() const noexcept {
  std::array<std::uint32_t, 2> scale{1, 1};
  for (const EncoderStep& s : steps) {
    if (s.kind == EncoderStepKind::Patchify || s.kind == EncoderStepKind::Downsample) {
      scale[0] *= s.stride[1];
      scale[1] *= s.stride[2];
    }
  }
  return scale;
}

Status check_encode_geometry(const VideoEncoderPlan& plan, VideoExtent pixels) {
  if (Status s = check_extent("pixel", pixels); !s.ok()) return s;
  const std::array<std::uint32_t, 2> scale = plan.spatial_scale();
  if (pixels.height % scale[0] != 0 || pixels.width % scale[1] != 0) {
    return make_error(Errc::InvalidArgument,
                      strf("LTX 2.5 video encoder: pixels of %u x %u cannot be encoded: the height must be a multiple of %u and the width a multiple of %u "
                           "(the patch and the downsampling blocks' shuffles)", pixels.height, pixels.width, scale[0], scale[1]));
  }
  // Every block that halves the frames repeats the first one first, and so needs an odd count: 1 + k * (the product of the halvings) is what passes them all.
  std::uint32_t frames = pixels.frames;
  for (const EncoderStep& s : plan.steps) {
    if (s.kind != EncoderStepKind::Downsample || s.stride[0] != 2) continue;
    if (frames % 2 == 0) {
      return make_error(Errc::InvalidArgument,
                        strf("LTX 2.5 video encoder: %u frames cannot be encoded: the count must be 1 + %u k (every block that halves the frames repeats the "
                             "first one and needs an odd count)", pixels.frames, plan.temporal_scale()));
    }
    frames = (frames + 1) / 2;
  }
  const std::uint64_t peak = plan.peak_elements(pixels);
  if (peak > kVaeMaxElements) {
    return make_error(Errc::LimitExceeded,
                      strf("LTX 2.5 video encoder: pixels of %u x %u x %u need a tensor of %llu elements, more than the operations index (%llu)",
                           pixels.frames, pixels.height, pixels.width, static_cast<unsigned long long>(peak),
                           static_cast<unsigned long long>(kVaeMaxElements)));
  }
  return {};
}

Result<VideoEncoderPlan> make_video_encoder_plan(std::uint32_t latent_channels, std::uint32_t feature_channels,
                                                 std::span<const EncoderBlockSpec> blocks, std::uint32_t pixel_channels, std::uint32_t patch,
                                                 float norm_eps) {
  if (latent_channels == 0 || feature_channels == 0 || pixel_channels == 0 || patch == 0) {
    return make_error(Errc::InvalidArgument, "video encoder plan: the channel counts and the patch size must not be zero");
  }
  if (!(norm_eps >= 0.0F) || !std::isfinite(norm_eps)) {
    return make_error(Errc::InvalidArgument, "video encoder plan: the PixelNorm epsilon must be finite and not negative");
  }
  if (blocks.empty()) return make_error(Errc::InvalidArgument, "video encoder plan: an encoder needs at least one block");
  const std::uint64_t patched = std::uint64_t{pixel_channels} * patch * patch;
  if (patched > std::numeric_limits<std::uint32_t>::max()) {
    return make_error(Errc::InvalidArgument, "video encoder plan: the patch is too large");
  }

  VideoEncoderPlan plan;
  plan.pixel_channels = pixel_channels;
  plan.patch = patch;
  plan.latent_channels = latent_channels;
  plan.extra_channels = 1;
  plan.norm_eps = norm_eps;

  {
    EncoderStep s;
    s.kind = EncoderStepKind::Patchify;
    s.name = "patchify";
    s.in_channels = pixel_channels;
    s.out_channels = static_cast<std::uint32_t>(patched);
    s.stride = {1, patch, patch};
    plan.steps.push_back(std::move(s));
  }
  std::uint32_t channels = feature_channels;
  plan.convs.push_back(conv3("conv_in", static_cast<std::uint32_t>(patched), channels));
  {
    EncoderStep s;
    s.kind = EncoderStepKind::ConvIn;
    s.name = "conv_in";
    s.in_channels = static_cast<std::uint32_t>(patched);
    s.out_channels = channels;
    s.first_conv = 0;
    plan.steps.push_back(std::move(s));
  }

  for (std::size_t i = 0; i < blocks.size(); ++i) {
    const EncoderBlockSpec& b = blocks[i];
    const std::string prefix = "down_blocks." + std::to_string(i);
    EncoderStep s;
    s.name = "d" + std::to_string(i);
    s.first_conv = static_cast<std::uint32_t>(plan.convs.size());
    if (b.kind == EncoderBlockSpec::Kind::Res) {
      if (b.layers == 0) return make_error(Errc::InvalidArgument, strf("video encoder plan: block %zu has no residual blocks", i));
      s.kind = EncoderStepKind::ResBlocks;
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
                          strf("video encoder plan: block %zu: the shuffle block %u x %u x %u does not reduce anything", i, b.stride[0], b.stride[1],
                               b.stride[2]));
      }
      if (b.stride[0] > 2) {
        return make_error(Errc::Unsupported, strf("video encoder plan: block %zu: a first stride of %u (the engine repeats the first frame for a stride of 2 "
                                                  "and has no rule for more)", i, b.stride[0]));
      }
      if (b.multiplier == 0 || volume % b.multiplier != 0) {
        return make_error(Errc::InvalidArgument,
                          strf("video encoder plan: block %zu: the multiplier %u does not divide the shuffle block's %u (the skip connection averages "
                               "groups of whole channels of the shuffle)", i, b.multiplier, volume));
      }
      const std::uint64_t out = std::uint64_t{channels} * b.multiplier;
      if (out > std::numeric_limits<std::uint32_t>::max() || out % volume != 0) {
        return make_error(Errc::InvalidArgument, strf("video encoder plan: block %zu: %u channels x a multiplier of %u do not divide into a shuffle block of %u",
                                                      i, channels, b.multiplier, volume));
      }
      s.kind = EncoderStepKind::Downsample;
      s.in_channels = channels;
      s.out_channels = static_cast<std::uint32_t>(out);
      s.conv_out_channels = static_cast<std::uint32_t>(out / volume);
      s.stride = b.stride;
      s.group_size = volume / b.multiplier;
      plan.convs.push_back(conv3(prefix + ".conv", channels, s.conv_out_channels));
      channels = s.out_channels;
    }
    plan.steps.push_back(std::move(s));
  }

  {
    EncoderStep s;
    s.kind = EncoderStepKind::NormAct;
    s.name = "act";
    s.in_channels = s.out_channels = channels;
    plan.steps.push_back(std::move(s));
  }
  const std::uint32_t with_extra = latent_channels + plan.extra_channels;
  {
    EncoderStep s;
    s.kind = EncoderStepKind::ConvOut;
    s.name = "conv_out";
    s.in_channels = channels;
    s.out_channels = with_extra;
    s.first_conv = static_cast<std::uint32_t>(plan.convs.size());
    plan.convs.push_back(conv3("conv_out", channels, with_extra));
    plan.steps.push_back(std::move(s));
  }
  {
    EncoderStep s;
    s.kind = EncoderStepKind::Normalise;
    s.name = "latent";
    s.in_channels = with_extra;
    s.out_channels = latent_channels;
    plan.steps.push_back(std::move(s));
  }
  return plan;
}

VideoEncoderPlan ltx25_video_encoder_plan() {
  using K = EncoderBlockSpec::Kind;
  const std::array<EncoderBlockSpec, 9> blocks{{
      {K::Res, 4, {1, 1, 1}, 1},
      {K::Downsample, 1, {1, 2, 2}, 2},
      {K::Res, 6, {1, 1, 1}, 1},
      {K::Downsample, 1, {2, 1, 1}, 2},
      {K::Res, 4, {1, 1, 1}, 1},
      {K::Downsample, 1, {2, 2, 2}, 2},
      {K::Res, 2, {1, 1, 1}, 1},
      {K::Downsample, 1, {2, 2, 2}, 1},
      {K::Res, 2, {1, 1, 1}, 1},
  }};
  Result<VideoEncoderPlan> plan = make_video_encoder_plan(128, 128, blocks, 3, 4);
  return std::move(plan).value();  // the 22B model's shape always builds
}

// ======================================================================================================================= encoder

struct VideoEncoder::Impl {
  // The weights of a downsample block that no checkpoint holds: the pixel unshuffle and the skip connection, as depthwise strided convolutions.
  struct Unshuffle {
    detail::ConvDevice shuffle;  // [out, S0, S1, S2, 1], groups = conv_out_channels: output channel (c, tap) takes the tap of channel c, one-hot
    detail::ConvDevice skip;     // [out, S0, S1, S2, 1], groups = in_channels: the mean of the group_size taps the skip connection gathers into the channel
  };

  detail::VaeKit kit;
  VideoEncoderPlan plan;
  std::vector<detail::ConvDevice> convs;
  std::vector<Unshuffle> unshuffles;  // by step index; only the Downsample steps' entries are made
  std::vector<float> std_of_means;
  std::vector<float> mean_of_means;

  const host::Buffer& slot(std::size_t i) const { return kit.slot(i); }

  float round(float v) const { return kit.act() == DType::BF16 ? bf16_to_f32(f32_to_bf16(v)) : v; }

  // ----------------------------------------------------------------------------------------------------------- operations
  // 3x3x3, stride 1, causal along the frames (the first frame repeated twice before it, nothing after the last) and zero padding of one on the two spatial axes,
  // with a bias. (The checkpoint's config says spatial_padding_mode zeros.)
  Status conv(const VaeConvSpec& spec, const detail::ConvDevice& w, VideoExtent e, const host::Buffer& x, const host::Buffer& y) {
    detail::ConvCall call;
    call.extent = {e.frames, e.height, e.width};
    call.in_channels = spec.in_channels;
    call.out_channels = spec.out_channels;
    call.kernel = spec.kernel;
    call.pad_before = {spec.kernel[0] - 1, (spec.kernel[1] - 1) / 2, (spec.kernel[2] - 1) / 2};
    call.pad_after = {0, (spec.kernel[1] - 1) / 2, (spec.kernel[2] - 1) / 2};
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

  // The pixel unshuffle of a tensor of `channels` channels at extent `e`, "b c (d p1) (h p2) (w p3) -> b (c p1 p2 p3) d h w": a depthwise convolution whose kernel
  // and stride are the block, so that every output position reads one block of one channel; with `weight` one-hot it moves values, and with the skip's weights
  // it also averages them. `pad_first` is the frames the first one is repeated for before the block (the engine's "duplicate the first frame").
  Status unshuffle_conv(const EncoderStep& s, VideoExtent e, std::uint32_t in_channels, std::uint32_t pad_first, const detail::ConvDevice& w,
                        const host::Buffer& x, const host::Buffer& y) {
    detail::ConvCall call;
    call.extent = {e.frames, e.height, e.width};
    call.in_channels = in_channels;
    call.out_channels = s.out_channels;
    call.kernel = s.stride;
    call.stride = s.stride;
    call.groups = in_channels;
    call.pad_before = {pad_first, 0, 0};
    call.flags = pad_first != 0 ? ZETHUS_CONV_REPLICATE_AXIS0 : 0;
    return kit.conv(call, w, x, y);
  }

  // Runs one device step on the tensor held by slot `cur` (extent `in`); the result is in slot `cur` on return, which may be another slot.
  Status execute_step(std::size_t index, VideoExtent in, std::size_t& cur) {
    const EncoderStep& s = plan.steps[index];
    const std::size_t next = (cur + 1) % kSlots;
    const std::size_t other = (cur + 2) % kSlots;
    switch (s.kind) {
      case EncoderStepKind::ConvIn:
      case EncoderStepKind::ConvOut:
        if (Status st = conv(plan.convs[s.first_conv], convs[s.first_conv], in, slot(cur), slot(next)); !st.ok()) return st;
        cur = next;
        return {};
      case EncoderStepKind::ResBlocks: {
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
      case EncoderStepKind::Downsample: {
        // The convolution runs on the input with its first frame repeated once more when the block halves the frames (its causal padding is 2 and the repeat makes
        // it 3), the unshuffle of its result is the main path, and the skip is the unshuffle of the input itself averaged over groups of channels.
        const VaeConvSpec& spec = plan.convs[s.first_conv];
        const std::uint32_t dup = repeats_first(s);
        const VideoExtent convolved = conv_extent(s, in);
        const Unshuffle& u = unshuffles[index];
        detail::ConvCall call;
        call.extent = {in.frames, in.height, in.width};
        call.in_channels = spec.in_channels;
        call.out_channels = spec.out_channels;
        call.kernel = spec.kernel;
        call.pad_before = {spec.kernel[0] - 1 + dup, (spec.kernel[1] - 1) / 2, (spec.kernel[2] - 1) / 2};
        call.pad_after = {0, (spec.kernel[1] - 1) / 2, (spec.kernel[2] - 1) / 2};
        call.flags = ZETHUS_CONV_BIAS | ZETHUS_CONV_REPLICATE_AXIS0;
        if (Status st = kit.conv(call, convs[s.first_conv], slot(cur), slot(next)); !st.ok()) return st;                     // u: [F + dup, H, W, conv_out]
        if (Status st = unshuffle_conv(s, convolved, s.conv_out_channels, 0, u.shuffle, slot(next), slot(other)); !st.ok()) return st;  // main: [F', H', W', out]
        if (Status st = unshuffle_conv(s, in, s.in_channels, dup, u.skip, slot(cur), slot(next)); !st.ok()) return st;      // skip: the same shape, from x
        const VideoExtent out = plan.step_output_extent(index, in);
        if (Status st = add(out, s.out_channels, slot(other), slot(next), slot(other)); !st.ok()) return st;
        cur = other;
        return {};
      }
      case EncoderStepKind::NormAct:
        if (Status st = norm_act(in, s.in_channels, slot(cur), slot(next)); !st.ok()) return st;
        cur = next;
        return {};
      case EncoderStepKind::Patchify:
      case EncoderStepKind::Normalise:
        return make_error(Errc::Internal, "LTX 2.5 video encoder: a step that runs on the host was handed to the device");
    }
    return make_error(Errc::Internal, "LTX 2.5 video encoder: a step of an unknown kind");
  }

  // ------------------------------------------------------------------------------------------------------------- the host's steps
  Status check_pixels(std::span<const float> pixels, VideoExtent extent) const {
    // The geometry first: an extent no encode can hold is refused before the data is looked at.
    if (Status s = check_encode_geometry(plan, extent); !s.ok()) return s;
    const std::uint64_t want = extent.positions() * plan.pixel_channels;
    if (pixels.size() != want) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 video encoder: %zu pixel values for an extent of %u x %u x %u x %u channels, expected %llu",
                                                    pixels.size(), extent.frames, extent.height, extent.width, plan.pixel_channels,
                                                    static_cast<unsigned long long>(want)));
    }
    return {};
  }

  // "b c (f p) (h q) (w r) -> b (c p r q) f h w" with p = 1 and q = r = patch: the channel of a pixel is (c, width offset, height offset), the width offset the
  // more significant. Input and output are channels last.
  std::vector<float> patchify(std::span<const float> pixels, VideoExtent e) const {
    const std::uint32_t patch = plan.patch;
    const std::uint32_t channels = plan.pixel_channels;
    const std::uint32_t out_channels = channels * patch * patch;
    const VideoExtent out{e.frames, e.height / patch, e.width / patch};
    std::vector<float> result(out.positions() * out_channels);
    for (std::uint32_t f = 0; f < e.frames; ++f) {
      for (std::uint32_t y = 0; y < e.height; ++y) {
        for (std::uint32_t x = 0; x < e.width; ++x) {
          const std::size_t source = ((std::size_t{f} * e.height + y) * e.width + x) * channels;
          const std::size_t target = ((std::size_t{f} * out.height + y / patch) * out.width + x / patch) * out_channels;
          const std::uint32_t within = (x % patch) * patch + y % patch;  // (r, q): the width offset before the height offset
          for (std::uint32_t c = 0; c < channels; ++c) result[target + std::size_t{c} * patch * patch + within] = round(pixels[source + c]);
        }
      }
    }
    return result;
  }

  // (means - mean-of-means) / std-of-means over the first latent_channels of every position of conv_out's result; the log-variance channels are dropped. Each
  // operation is rounded in the activation type, as the engine's tensors are.
  std::vector<float> normalise(std::span<const float> conv_out, VideoExtent e) const {
    const std::size_t with_extra = std::size_t{plan.latent_channels} + plan.extra_channels;
    const std::size_t positions = static_cast<std::size_t>(e.positions());
    std::vector<float> latent(positions * plan.latent_channels);
    for (std::size_t p = 0; p < positions; ++p) {
      for (std::size_t c = 0; c < plan.latent_channels; ++c) {
        const float x = round(conv_out[p * with_extra + c]);
        const float centred = round(x - mean_of_means[c]);
        latent[p * plan.latent_channels + c] = round(centred / std_of_means[c]);
      }
    }
    return latent;
  }

  // ----------------------------------------------------------------------------------------------------------------- the model
  Result<VideoEncodeResult> encode(std::span<const float> pixels, VideoExtent pixel_extent, const VideoEncodeOptions& options) {
    const auto started = std::chrono::steady_clock::now();
    if (Status s = check_pixels(pixels, pixel_extent); !s.ok()) return std::move(s).take_error();
    if (Status s = kit.ensure_slots(plan.peak_elements(pixel_extent)); !s.ok()) return std::move(s).take_error();

    VideoEncodeResult result;
    VideoExtent extent = plan.step_output_extent(0, pixel_extent);
    {
      const auto step_started = std::chrono::steady_clock::now();
      std::vector<float> patched = patchify(pixels, pixel_extent);
      if (Status s = kit.upload(slot(0), patched); !s.ok()) return step_error(plan, 0, std::move(s).take_error());
      if (options.time_steps) result.step_seconds.push_back(seconds_since(step_started));
      if (options.capture_stages) result.stages.push_back({plan.steps[0].name, std::move(patched)});
    }

    std::size_t cur = 0;
    std::vector<float> conv_out;  // the last device step's result, which the statistics are applied to on the host
    // The cancel is asked before every operation and the device is held to a window of queued work; a convolution longer than a window is cut by the kit.
    host::PacedOps paced(kit.context(), options.cancel, options.run_ahead_ms, kPollSite);
    const std::size_t last_device = plan.steps.size() - 2;  // the step before the statistics: conv_out
    for (std::size_t i = 1; i <= last_device; ++i) {
      const auto step_started = std::chrono::steady_clock::now();
      if (Status s = execute_step(i, extent, cur); !s.ok()) return step_error(plan, i, std::move(s).take_error());
      extent = plan.step_output_extent(i, extent);
      const bool last = i == last_device;
      if (options.time_steps || options.capture_stages || last) {
        if (Status s = kit.context().synchronize(); !s.ok()) return step_error(plan, i, std::move(s).take_error());
      }
      if (options.time_steps) result.step_seconds.push_back(seconds_since(step_started));
      if (options.capture_stages || last) {
        Result<std::vector<float>> values = kit.fetch(slot(cur), extent.positions() * plan.steps[i].out_channels);
        if (!values) return step_error(plan, i, std::move(values).take_error());
        if (last) {
          conv_out = values.value();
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

    const auto step_started = std::chrono::steady_clock::now();
    result.latent = normalise(conv_out, extent);
    if (options.time_steps) result.step_seconds.push_back(seconds_since(step_started));
    if (options.capture_stages) result.stages.push_back({plan.steps.back().name, result.latent});
    result.extent = extent;
    result.seconds = seconds_since(started);
    return result;
  }

  Result<VideoStepResult> run_step(std::size_t index, VideoExtent in, std::span<const float> input) {
    const auto started = std::chrono::steady_clock::now();
    if (index >= plan.steps.size()) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 video encoder: step %zu does not exist, the plan has %zu", index, plan.steps.size()));
    }
    const EncoderStep& s = plan.steps[index];
    if (Status st = check_extent("step input", in); !st.ok()) return std::move(st).take_error();
    const std::uint64_t want = in.positions() * s.in_channels;
    if (input.size() != want) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 video encoder: step %zu '%s' takes %llu values (%u x %u x %u x %u), got %zu", index,
                                                    s.name.c_str(), static_cast<unsigned long long>(want), in.frames, in.height, in.width,
                                                    s.in_channels, input.size()));
    }
    const VideoExtent out = plan.step_output_extent(index, in);
    if (s.kind == EncoderStepKind::Patchify || s.kind == EncoderStepKind::Normalise) {
      // Host steps. The geometry rules of the whole encode are not asked of a step on its own; a patch that does not divide the extent is.
      if (s.kind == EncoderStepKind::Patchify && (in.height % plan.patch != 0 || in.width % plan.patch != 0)) {
        return make_error(Errc::InvalidArgument, strf("LTX 2.5 video encoder: step %zu '%s': the extent %u x %u does not divide into patches of %u", index,
                                                      s.name.c_str(), in.height, in.width, plan.patch));
      }
      VideoStepResult result;
      result.extent = out;
      result.values = s.kind == EncoderStepKind::Patchify ? patchify(input, in) : normalise(input, in);
      result.seconds = seconds_since(started);
      return result;
    }
    const std::uint64_t peak = step_peak(s, in, out);
    if (peak > kVaeMaxElements) {
      return make_error(Errc::LimitExceeded, strf("LTX 2.5 video encoder: step %zu '%s' needs a tensor of %llu elements, more than the operations index",
                                                  index, s.name.c_str(), static_cast<unsigned long long>(peak)));
    }
    if (s.kind == EncoderStepKind::Downsample) {
      if (in.height % s.stride[1] != 0 || in.width % s.stride[2] != 0 || (repeats_first(s) != 0 && in.frames % 2 == 0)) {
        return make_error(Errc::InvalidArgument, strf("LTX 2.5 video encoder: step %zu '%s': the extent %u x %u x %u does not divide into blocks of %u x %u x %u "
                                                      "(an odd frame count when the block halves the frames)", index, s.name.c_str(), in.frames, in.height,
                                                      in.width, s.stride[0], s.stride[1], s.stride[2]));
      }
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

VideoEncoder::VideoEncoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
VideoEncoder::VideoEncoder(VideoEncoder&&) noexcept = default;
VideoEncoder& VideoEncoder::operator=(VideoEncoder&&) noexcept = default;
VideoEncoder::~VideoEncoder() = default;

const VideoEncoderPlan& VideoEncoder::plan() const noexcept { return impl_->plan; }
DType VideoEncoder::activation() const noexcept { return impl_->kit.act(); }
std::uint64_t VideoEncoder::weight_bytes() const noexcept { return impl_->kit.weight_bytes(); }

namespace {

// The weights of a downsample block's two depthwise convolutions, in the layout the operations take ([out, S0, S1, S2, 1], one input channel per group):
//   the unshuffle of the convolution's result puts channel c's tap t in channel c * P + t: output channel o reads tap (o mod P) of channel o / P, weight 1;
//   the skip connection takes the unshuffle of the input, and the mean over every `group_size` consecutive channels of it: output channel o is the mean of the
//   shuffled channels o * G ... o * G + G - 1, which are taps (o * G) mod P ... of the one input channel (o * G) / P (G divides P, so a group never straddles two
//   channels): weight 1 / G on those taps. G is a power of two for every encoder there is, so 1 / G is exact in bfloat16 and the product is an exact scaling.
std::vector<float> shuffle_weights(const EncoderStep& s) {
  const std::uint32_t volume = prod3(s.stride);
  std::vector<float> w(std::size_t{s.out_channels} * volume, 0.0F);
  for (std::uint32_t o = 0; o < s.out_channels; ++o) w[std::size_t{o} * volume + o % volume] = 1.0F;
  return w;
}

std::vector<float> skip_weights(const EncoderStep& s) {
  const std::uint32_t volume = prod3(s.stride);
  const std::uint32_t group = s.group_size;
  std::vector<float> w(std::size_t{s.out_channels} * volume, 0.0F);
  for (std::uint32_t o = 0; o < s.out_channels; ++o) {
    const std::uint32_t first = (o * group) % volume;
    for (std::uint32_t k = 0; k < group; ++k) w[std::size_t{o} * volume + first + k] = 1.0F / static_cast<float>(group);
  }
  return w;
}

}  // namespace

Result<VideoEncoder> VideoEncoder::create(host::Context& context, const VideoEncoderPlan& plan, DType activation, VideoVaeWeightSource& weights,
                                          const std::function<bool()>* cancel) {
  if (Status s = check_activation(activation); !s.ok()) return std::move(s).take_error();
  if (plan.steps.size() < 4 || plan.convs.empty() || plan.steps.front().kind != EncoderStepKind::Patchify ||
      plan.steps.back().kind != EncoderStepKind::Normalise || plan.steps[plan.steps.size() - 2].kind != EncoderStepKind::ConvOut) {
    return make_error(Errc::InvalidArgument, "LTX 2.5 video encoder: the plan must begin with a patchify step and end with conv_out and the statistics");
  }
  for (const EncoderStep& s : plan.steps) {
    const bool needs_conv = s.kind == EncoderStepKind::ConvIn || s.kind == EncoderStepKind::ConvOut || s.kind == EncoderStepKind::Downsample;
    const std::uint64_t count = s.kind == EncoderStepKind::ResBlocks ? std::uint64_t{s.layers} * 2 : needs_conv ? 1 : 0;
    if (std::uint64_t{s.first_conv} + count > plan.convs.size()) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 video encoder: step '%s' names convolutions the plan does not have", s.name.c_str()));
    }
    if (s.kind == EncoderStepKind::Downsample) {
      const std::uint32_t volume = prod3(s.stride);
      if (volume == 0 || s.group_size == 0 || volume % s.group_size != 0 || s.out_channels != s.conv_out_channels * volume || s.stride[0] > 2) {
        return make_error(Errc::InvalidArgument, strf("LTX 2.5 video encoder: step '%s' is not a downsample this encoder can run (shuffle block %u x %u x %u, "
                                                      "skip groups of %u, %u convolution outputs for %u channels)", s.name.c_str(), s.stride[0], s.stride[1],
                                                      s.stride[2], s.group_size, s.conv_out_channels, s.out_channels));
      }
    }
  }
  auto impl = std::make_unique<Impl>();
  impl->kit = detail::VaeKit(context, activation, "LTX 2.5 video encoder");
  impl->plan = plan;

  impl->convs.resize(plan.convs.size());
  for (std::size_t i = 0; i < plan.convs.size(); ++i) {
    const VaeConvSpec& spec = plan.convs[i];
    if (Status s = detail::ask_weights(cancel, kLoadSite); !s.ok()) return std::move(s).take_error();
    // A source that holds the convolution as a mapped file does (CheckpointVideoVaeSource): the device's weights are made from the stored bytes a block
    // of output channels at a time, with no float32 copy of the tensor in between. The same checks, the same bytes on the device.
    Result<std::optional<StoredConv>> held = weights.stored_conv(spec.stem);
    if (!held) return detail::with_context(std::move(held).take_error(), strf("LTX 2.5 video encoder, convolution '%s': ", spec.stem.c_str()));
    if (held.value().has_value()) {
      const StoredConv& c = *held.value();
      if (c.out_channels != spec.out_channels || c.in_channels != spec.in_channels || c.kernel != spec.kernel) {
        return make_error(Errc::InvalidArgument,
                          strf("LTX 2.5 video encoder, convolution '%s': the weight is [%u out, %u in, %u x %u x %u], the plan needs [%u, %u, %u x %u x %u]",
                               spec.stem.c_str(), c.out_channels, c.in_channels, c.kernel[0], c.kernel[1], c.kernel[2], spec.out_channels,
                               spec.in_channels, spec.kernel[0], spec.kernel[1], spec.kernel[2]));
      }
      if (Status s = impl->kit.upload_stored_conv(c, impl->convs[i], cancel, kLoadSite); !s.ok()) {
        return detail::with_context(std::move(s).take_error(), strf("LTX 2.5 video encoder, convolution '%s': upload: ", spec.stem.c_str()));
      }
      continue;
    }
    Result<ConvWeights> w = weights.conv_polled(spec.stem, cancel, kLoadSite);
    if (!w) return detail::with_context(std::move(w).take_error(), strf("LTX 2.5 video encoder, convolution '%s': ", spec.stem.c_str()));
    const ConvWeights& c = w.value();
    if (c.out_channels != spec.out_channels || c.in_channels != spec.in_channels || c.kernel != spec.kernel) {
      return make_error(Errc::InvalidArgument,
                        strf("LTX 2.5 video encoder, convolution '%s': the weight is [%u out, %u in, %u x %u x %u], the plan needs [%u, %u, %u x %u x %u]",
                             spec.stem.c_str(), c.out_channels, c.in_channels, c.kernel[0], c.kernel[1], c.kernel[2], spec.out_channels,
                             spec.in_channels, spec.kernel[0], spec.kernel[1], spec.kernel[2]));
    }
    const std::uint64_t weight_elements =
        std::uint64_t{spec.out_channels} * spec.kernel[0] * spec.kernel[1] * spec.kernel[2] * spec.in_channels;
    if (c.weight.size() != weight_elements || c.bias.size() != spec.out_channels) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 video encoder, convolution '%s': %zu weight values and %zu biases, expected %llu and %u",
                                                    spec.stem.c_str(), c.weight.size(), c.bias.size(), static_cast<unsigned long long>(weight_elements),
                                                    spec.out_channels));
    }
    detail::ConvDevice& d = impl->convs[i];
    Result<host::Buffer> weight = impl->kit.upload_weights(c.weight, cancel, kLoadSite);
    if (!weight) return detail::with_context(std::move(weight).take_error(), strf("LTX 2.5 video encoder, convolution '%s': upload: ", spec.stem.c_str()));
    d.weight.emplace(std::move(weight).value());
    Result<host::Buffer> bias = impl->kit.upload_weights(c.bias, cancel, kLoadSite);
    if (!bias) return detail::with_context(std::move(bias).take_error(), strf("LTX 2.5 video encoder, convolution '%s': upload: ", spec.stem.c_str()));
    d.bias.emplace(std::move(bias).value());
  }

  // The unshuffle and skip weights of every downsample block: made here, not read, and a few kilobytes each.
  impl->unshuffles.resize(plan.steps.size());
  for (std::size_t i = 0; i < plan.steps.size(); ++i) {
    const EncoderStep& s = plan.steps[i];
    if (s.kind != EncoderStepKind::Downsample) continue;
    if (Status st = detail::ask_weights(cancel, kLoadSite); !st.ok()) return std::move(st).take_error();
    Result<host::Buffer> shuffle = impl->kit.upload_weights(shuffle_weights(s), cancel, kLoadSite);
    if (!shuffle) return detail::with_context(std::move(shuffle).take_error(), strf("LTX 2.5 video encoder, step '%s': the unshuffle's weights: ", s.name.c_str()));
    impl->unshuffles[i].shuffle.weight.emplace(std::move(shuffle).value());
    Result<host::Buffer> skip = impl->kit.upload_weights(skip_weights(s), cancel, kLoadSite);
    if (!skip) return detail::with_context(std::move(skip).take_error(), strf("LTX 2.5 video encoder, step '%s': the skip connection's weights: ", s.name.c_str()));
    impl->unshuffles[i].skip.weight.emplace(std::move(skip).value());
  }

  for (const VaeStatistic which : {VaeStatistic::StdOfMeans, VaeStatistic::MeanOfMeans}) {
    Result<std::vector<float>> values = weights.statistic(which);
    if (!values) return std::move(values).take_error();
    if (values.value().size() != plan.latent_channels) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 video encoder: the per-channel statistics have %zu values, the latent has %u channels",
                                                    values.value().size(), plan.latent_channels));
    }
    (which == VaeStatistic::StdOfMeans ? impl->std_of_means : impl->mean_of_means) = std::move(values).value();
  }
  return VideoEncoder(std::move(impl));
}

Result<std::vector<float>> VideoEncoder::patchify(std::span<const float> pixels, VideoExtent extent) const {
  if (Status s = impl_->check_pixels(pixels, extent); !s.ok()) return std::move(s).take_error();
  return impl_->patchify(pixels, extent);
}

Result<VideoEncodeResult> VideoEncoder::encode(std::span<const float> pixels, VideoExtent pixel_extent, const VideoEncodeOptions& options) {
  return impl_->encode(pixels, pixel_extent, options);
}

Result<VideoStepResult> VideoEncoder::run_step(std::size_t step, VideoExtent input_extent, std::span<const float> input) {
  return impl_->run_step(step, input_extent, input);
}

}  // namespace zethus::ltx25
