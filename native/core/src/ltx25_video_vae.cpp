#include "zethus/core/ltx25_video_vae.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <optional>
#include <utility>

#include "ltx25_device.hpp"
#include "zethus/core/ltx25_weights.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::ltx25 {
namespace {

constexpr std::uint32_t kKernel = 3;  // every convolution of the decoder is 3x3x3
// The operations index their tensors with 32 bits; a decode whose largest tensor has more elements than that is refused up front, with a
// message that says what to do (decode in tiles), instead of by an operation deep inside.
constexpr std::uint64_t kMaxElements = (std::uint64_t{1} << 31) - 1;
// Extents above this are not a latent any pipeline makes; the bound keeps every product below in 64 bits.
constexpr std::uint32_t kMaxExtent = 1u << 16;
constexpr std::size_t kSlots = 3;
constexpr std::uint64_t kMaxWeightElements = std::uint64_t{1} << 31;

std::string quoted(const std::string& key) { return "'" + key + "'"; }

double seconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

Status check_activation(DType activation) {
  if (activation != DType::F32 && activation != DType::BF16) {
    return make_error(Errc::Unsupported,
                      strf("LTX 2.5 video decoder: activations of type %s are not supported (F32 or BF16)", dtype_name(activation)));
  }
  return {};
}

std::uint32_t prod3(const std::array<std::uint32_t, 3>& b) { return b[0] * b[1] * b[2]; }

// The decoder's own error message prefix: which step failed.
Error step_error(const VideoDecoderPlan& plan, std::size_t step, Error e) {
  const VaeStep& s = plan.steps[step];
  e.message = strf("LTX 2.5 video decoder, step %zu '%s' (%s): ", step, s.name.c_str(), vae_step_kind_name(s.kind)) + e.message;
  return e;
}

// The element counts of an absurd extent must not wrap around into a small number that passes a limit check.
std::uint64_t sat_mul(std::uint64_t a, std::uint64_t b) noexcept {
  if (a == 0 || b == 0) return 0;
  if (a > std::numeric_limits<std::uint64_t>::max() / b) return std::numeric_limits<std::uint64_t>::max();
  return a * b;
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

}  // namespace

// ============================================================================================================================ plan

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
  plan.convs.push_back({"conv_in", latent_channels, channels});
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
        plan.convs.push_back({stem + ".conv1", channels, channels});
        plan.convs.push_back({stem + ".conv2", channels, channels});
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
      plan.convs.push_back({prefix + ".conv", channels, conv_out});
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
    plan.convs.push_back({"conv_out", channels, static_cast<std::uint32_t>(patched)});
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

namespace {

bool is_float_type(DType t) { return t == DType::F32 || t == DType::BF16 || t == DType::F16; }

// One element of a float tensor stored as `type`, as float32.
template <DType T>
inline float load_element(const std::byte* base, std::size_t index) {
  if constexpr (T == DType::F32) {
    float v;
    std::memcpy(&v, base + index * sizeof(float), sizeof v);
    return v;
  } else {
    std::uint16_t h;
    std::memcpy(&h, base + index * sizeof(std::uint16_t), sizeof h);
    if constexpr (T == DType::BF16) return bf16_to_f32(h);
    else return f16_to_f32(h);
  }
}

// [out, in, k] to [out, k, in] (the position of the kernel tap before the input channel), converting to float32 on the way.
template <DType T>
void permute_weight(const std::byte* src, std::size_t out, std::size_t in, std::size_t taps, float* dst) {
  for (std::size_t co = 0; co < out; ++co) {
    const std::size_t from = co * in * taps;
    float* to = dst + co * taps * in;
    for (std::size_t ci = 0; ci < in; ++ci) {
      for (std::size_t k = 0; k < taps; ++k) to[k * in + ci] = load_element<T>(src, from + ci * taps + k);
    }
  }
}

template <DType T>
void convert_all(const std::byte* src, std::size_t count, float* dst) {
  for (std::size_t i = 0; i < count; ++i) dst[i] = load_element<T>(src, i);
}

}  // namespace

Result<ConvWeights> CheckpointVideoVaeSource::conv(const std::string& stem) {
  const std::string weight_key = decoder_prefix_ + stem + ".conv.weight";
  const std::string bias_key = decoder_prefix_ + stem + ".conv.bias";
  const TensorInfo* w = file_.index().find(weight_key);
  if (w == nullptr) return make_error(Errc::NotFound, strf("the checkpoint has no tensor %s", quoted(weight_key).c_str()));
  const TensorInfo* b = file_.index().find(bias_key);
  if (b == nullptr) return make_error(Errc::NotFound, strf("the checkpoint has no tensor %s", quoted(bias_key).c_str()));
  if (w->rank != 5) {
    return make_error(Errc::InvalidArgument,
                      strf("tensor %s has rank %u, expected a 5-dimensional convolution weight [out, in, k0, k1, k2]", quoted(weight_key).c_str(),
                           w->rank));
  }
  for (const TensorInfo* t : {w, b}) {
    if (!is_float_type(t->dtype)) {
      return make_error(Errc::Unsupported, strf("tensor %s is %s; the video decoder reads F32, BF16 and F16",
                                                quoted(t == w ? weight_key : bias_key).c_str(), dtype_name(t->dtype)));
    }
  }
  for (std::uint32_t i = 0; i < 5; ++i) {
    if (w->dims[i] == 0 || w->dims[i] > std::numeric_limits<std::uint32_t>::max()) {
      return make_error(Errc::InvalidArgument, strf("tensor %s has an axis of extent %llu", quoted(weight_key).c_str(),
                                                    static_cast<unsigned long long>(w->dims[i])));
    }
  }
  if (w->element_count > kMaxWeightElements) {
    return make_error(Errc::LimitExceeded, strf("tensor %s has %llu elements, more than a convolution may have", quoted(weight_key).c_str(),
                                                static_cast<unsigned long long>(w->element_count)));
  }
  if (b->rank != 1 || b->dims[0] != w->dims[0]) {
    return make_error(Errc::InvalidArgument, strf("tensor %s must be [%llu], one bias per output channel", quoted(bias_key).c_str(),
                                                  static_cast<unsigned long long>(w->dims[0])));
  }

  Result<std::span<const std::byte>> weight_bytes = file_.tensor_bytes(*w);
  if (!weight_bytes) return std::move(weight_bytes).take_error();
  Result<std::span<const std::byte>> bias_bytes = file_.tensor_bytes(*b);
  if (!bias_bytes) return std::move(bias_bytes).take_error();

  ConvWeights out;
  out.out_channels = static_cast<std::uint32_t>(w->dims[0]);
  out.in_channels = static_cast<std::uint32_t>(w->dims[1]);
  out.kernel = {static_cast<std::uint32_t>(w->dims[2]), static_cast<std::uint32_t>(w->dims[3]), static_cast<std::uint32_t>(w->dims[4])};
  const std::size_t taps = std::size_t{out.kernel[0]} * out.kernel[1] * out.kernel[2];
  out.weight.resize(static_cast<std::size_t>(w->element_count));
  switch (w->dtype) {
    case DType::F32: permute_weight<DType::F32>(weight_bytes.value().data(), out.out_channels, out.in_channels, taps, out.weight.data()); break;
    case DType::BF16: permute_weight<DType::BF16>(weight_bytes.value().data(), out.out_channels, out.in_channels, taps, out.weight.data()); break;
    default: permute_weight<DType::F16>(weight_bytes.value().data(), out.out_channels, out.in_channels, taps, out.weight.data()); break;
  }
  out.bias.resize(static_cast<std::size_t>(b->element_count));
  switch (b->dtype) {
    case DType::F32: convert_all<DType::F32>(bias_bytes.value().data(), out.bias.size(), out.bias.data()); break;
    case DType::BF16: convert_all<DType::BF16>(bias_bytes.value().data(), out.bias.size(), out.bias.data()); break;
    default: convert_all<DType::F16>(bias_bytes.value().data(), out.bias.size(), out.bias.data()); break;
  }
  return out;
}

Result<std::vector<float>> CheckpointVideoVaeSource::statistic(VaeStatistic which) {
  const char* name = which == VaeStatistic::StdOfMeans ? "std-of-means" : "mean-of-means";
  return read_vector(file_, statistics_prefix_ + name);
}

// ======================================================================================================================= decoder

struct VideoDecoder::Impl {
  struct DeviceConv {
    std::optional<host::Buffer> weight;
    std::optional<host::Buffer> bias;
  };

  host::Context* ctx{nullptr};
  DType act{DType::BF16};
  VideoDecoderPlan plan;
  std::vector<DeviceConv> convs;
  std::vector<float> std_of_means;
  std::vector<float> mean_of_means;
  std::uint64_t weight_bytes{0};

  // Three activation buffers of one size, rotated by the steps (see execute_step).
  std::array<std::optional<host::Buffer>, kSlots> slots;
  std::uint64_t slot_elements{0};

  std::uint64_t act_bytes() const noexcept { return dtype_size(act); }
  const host::Buffer& slot(std::size_t i) const { return *slots[i]; }

  Status ensure_slots(std::uint64_t elements) {
    if (slots[0] && slot_elements >= elements) return {};
    for (std::optional<host::Buffer>& s : slots) s.reset();
    slot_elements = 0;
    const std::uint64_t bytes = std::max<std::uint64_t>(elements * act_bytes(), 16);
    std::array<std::optional<host::Buffer>, kSlots> fresh;
    for (std::optional<host::Buffer>& s : fresh) {
      Result<host::Buffer> b = ctx->allocate(bytes);
      if (!b) {
        Error e = std::move(b).take_error();
        e.message = strf("LTX 2.5 video decoder: cannot allocate %llu MiB for an activation buffer (peak tensor of %llu elements): ",
                         static_cast<unsigned long long>(bytes >> 20), static_cast<unsigned long long>(elements)) + e.message;
        return e;
      }
      s.emplace(std::move(b).value());
    }
    slots = std::move(fresh);
    slot_elements = elements;
    return {};
  }

  Status upload(const host::Buffer& dst, std::span<const float> values) {
    const std::vector<std::byte> bytes = detail::encode(act, values);
    return ctx->upload(dst, 0, bytes);
  }

  Result<std::vector<float>> fetch(const host::Buffer& src, std::uint64_t elements) {
    std::vector<std::byte> bytes(static_cast<std::size_t>(elements * act_bytes()));
    if (Status s = ctx->download(src, 0, bytes); !s.ok()) return std::move(s).take_error();
    return detail::decode(act, bytes);
  }

  // --------------------------------------------------------------------------------------------------------- operations
  zethus_op_desc base_desc(zethus_op_kind kind) const {
    zethus_op_desc d = host::make_op_desc();
    d.kind = kind;
    d.dtype = detail::code(act);
    return d;
  }

  // 3x3x3, stride 1, zero padding of one on the two spatial axes, the first and the last frame repeated on the frame axis, with a bias.
  Status conv(const VaeConvSpec& spec, const DeviceConv& w, VideoExtent e, const host::Buffer& x, const host::Buffer& y) {
    zethus_op_desc d = base_desc(ZETHUS_OP_CONV);
    d.aux_dtype = detail::code(act);
    d.flags = ZETHUS_CONV_BIAS | ZETHUS_CONV_REPLICATE_AXIS0;
    d.extent[0] = e.frames;
    d.extent[1] = e.height;
    d.extent[2] = e.width;
    d.channels_in = spec.in_channels;
    d.channels_out = spec.out_channels;
    d.groups = 1;
    for (int a = 0; a < 3; ++a) {
      d.kernel[a] = kKernel;
      d.stride[a] = 1;
      d.dilation[a] = 1;
      d.pad_before[a] = 1;
      d.pad_after[a] = 1;
    }
    const host::BufferRef refs[4] = {{&x, 0}, {&y, 0}, {&*w.weight, 0}, {&*w.bias, 0}};
    return ctx->op(d, refs);
  }

  // y = silu(x / sqrt(mean over the channels of x^2 + eps)); y may be x.
  Status norm_act(VideoExtent e, std::uint32_t channels, const host::Buffer& x, const host::Buffer& y) {
    zethus_op_desc d = base_desc(ZETHUS_OP_ROW_NORM);
    d.flags = ZETHUS_ROWNORM_RMS | ZETHUS_ROWNORM_SILU;
    d.rows = static_cast<std::int64_t>(e.positions());
    d.cols = channels;
    d.eps = static_cast<double>(plan.norm_eps);
    const host::BufferRef refs[2] = {{&x, 0}, {&y, 0}};
    return ctx->op(d, refs);
  }

  // y = x + a; y may be x.
  Status add(VideoExtent e, std::uint32_t channels, const host::Buffer& x, const host::Buffer& a, const host::Buffer& y) {
    zethus_op_desc d = base_desc(ZETHUS_OP_ADD);
    d.rows = static_cast<std::int64_t>(e.positions());
    d.cols = channels;
    const host::BufferRef refs[3] = {{&x, 0}, {&a, 0}, {&y, 0}};
    return ctx->op(d, refs);
  }

  // The pixel shuffle of `s` on a tensor of extent `in` (channels s.conv_out_channels for an upsample, s.in_channels for the unpatchify).
  Status shuffle(const VaeStep& s, VideoExtent in, const host::Buffer& x, const host::Buffer& y) {
    zethus_op_desc d = base_desc(ZETHUS_OP_DEPTH_TO_SPACE);
    d.flags = 0;
    if (s.drop_first) d.flags |= ZETHUS_DEPTH_TO_SPACE_DROP_FIRST;
    if (s.width_first) d.flags |= ZETHUS_DEPTH_TO_SPACE_WIDTH_FIRST;
    d.extent[0] = in.frames;
    d.extent[1] = in.height;
    d.extent[2] = in.width;
    d.channels_out = s.out_channels;
    d.channels_in = std::int64_t{s.out_channels} * prod3(s.block);
    for (int a = 0; a < 3; ++a) d.stride[a] = s.block[static_cast<std::size_t>(a)];
    const host::BufferRef refs[2] = {{&x, 0}, {&y, 0}};
    return ctx->op(d, refs);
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
    if (Status s = check_extent("latent", extent); !s.ok()) return s;
    // The geometry first: an extent no decode can hold is refused before the data is looked at.
    const std::uint64_t peak = plan.peak_elements(extent);
    if (peak > kMaxElements) {
      return make_error(Errc::LimitExceeded,
                        strf("LTX 2.5 video decoder: a latent of %u x %u x %u needs a tensor of %llu elements, more than the operations index "
                             "(%llu); decode it in tiles",
                             extent.frames, extent.height, extent.width, static_cast<unsigned long long>(peak),
                             static_cast<unsigned long long>(kMaxElements)));
    }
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
    const bool narrow = act == DType::BF16;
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
    if (Status s = ensure_slots(plan.peak_elements(latent_extent)); !s.ok()) return std::move(s).take_error();

    VideoDecodeResult result;
    const std::vector<float> input = un_normalise(latent);
    if (Status s = upload(slot(0), input); !s.ok()) return step_error(plan, 0, std::move(s).take_error());
    if (options.capture_stages) result.stages.push_back({"unnorm", input});

    std::size_t cur = 0;
    VideoExtent extent = latent_extent;
    for (std::size_t i = 0; i < plan.steps.size(); ++i) {
      const auto step_started = std::chrono::steady_clock::now();
      if (Status s = execute_step(i, extent, cur); !s.ok()) return step_error(plan, i, std::move(s).take_error());
      extent = plan.step_output_extent(i, extent);
      const bool last = i + 1 == plan.steps.size();
      if (options.time_steps || options.capture_stages || last) {
        if (Status s = ctx->synchronize(); !s.ok()) return step_error(plan, i, std::move(s).take_error());
      }
      if (options.time_steps) result.step_seconds.push_back(seconds_since(step_started));
      if (options.capture_stages || last) {
        Result<std::vector<float>> values = fetch(slot(cur), extent.positions() * plan.steps[i].out_channels);
        if (!values) return step_error(plan, i, std::move(values).take_error());
        if (last) {
          result.pixels = values.value();
          if (options.capture_stages) result.stages.push_back({plan.steps[i].name, std::move(values).value()});
        } else {
          result.stages.push_back({plan.steps[i].name, std::move(values).value()});
        }
      }
    }
    result.extent = extent;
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
    if (peak > kMaxElements) {
      return make_error(Errc::LimitExceeded, strf("LTX 2.5 video decoder: step %zu '%s' needs a tensor of %llu elements, more than the operations "
                                                  "index; run it in tiles", index, s.name.c_str(), static_cast<unsigned long long>(peak)));
    }
    if (Status st = ensure_slots(peak); !st.ok()) return std::move(st).take_error();
    if (Status st = upload(slot(0), input); !st.ok()) return step_error(plan, index, std::move(st).take_error());
    std::size_t cur = 0;
    if (Status st = execute_step(index, in, cur); !st.ok()) return step_error(plan, index, std::move(st).take_error());
    if (Status st = ctx->synchronize(); !st.ok()) return step_error(plan, index, std::move(st).take_error());
    Result<std::vector<float>> values = fetch(slot(cur), out.positions() * s.out_channels);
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
DType VideoDecoder::activation() const noexcept { return impl_->act; }
std::uint64_t VideoDecoder::weight_bytes() const noexcept { return impl_->weight_bytes; }

Result<VideoDecoder> VideoDecoder::create(host::Context& context, const VideoDecoderPlan& plan, DType activation, VideoVaeWeightSource& weights) {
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
  impl->ctx = &context;
  impl->act = activation;
  impl->plan = plan;

  impl->convs.resize(plan.convs.size());
  for (std::size_t i = 0; i < plan.convs.size(); ++i) {
    const VaeConvSpec& spec = plan.convs[i];
    Result<ConvWeights> w = weights.conv(spec.stem);
    if (!w) {
      Error e = std::move(w).take_error();
      e.message = strf("LTX 2.5 video decoder, convolution '%s': ", spec.stem.c_str()) + e.message;
      return e;
    }
    const ConvWeights& c = w.value();
    if (c.out_channels != spec.out_channels || c.in_channels != spec.in_channels || c.kernel != std::array<std::uint32_t, 3>{kKernel, kKernel, kKernel}) {
      return make_error(Errc::InvalidArgument,
                        strf("LTX 2.5 video decoder, convolution '%s': the weight is [%u out, %u in, %u x %u x %u], the plan needs [%u, %u, 3 x 3 x 3]",
                             spec.stem.c_str(), c.out_channels, c.in_channels, c.kernel[0], c.kernel[1], c.kernel[2], spec.out_channels,
                             spec.in_channels));
    }
    const std::uint64_t weight_elements = std::uint64_t{spec.out_channels} * kKernel * kKernel * kKernel * spec.in_channels;
    if (c.weight.size() != weight_elements || c.bias.size() != spec.out_channels) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 video decoder, convolution '%s': %zu weight values and %zu biases, expected %llu and %u",
                                                    spec.stem.c_str(), c.weight.size(), c.bias.size(), static_cast<unsigned long long>(weight_elements),
                                                    spec.out_channels));
    }
    Impl::DeviceConv& d = impl->convs[i];
    const auto upload_new = [&](std::span<const float> values) -> Result<host::Buffer> {
      const std::vector<std::byte> bytes = detail::encode(activation, values);
      Result<host::Buffer> buffer = context.allocate(std::max<std::uint64_t>(bytes.size(), 16));
      if (!buffer) return std::move(buffer).take_error();
      if (Status s = context.upload(buffer.value(), 0, bytes); !s.ok()) return std::move(s).take_error();
      impl->weight_bytes += bytes.size();
      return buffer;
    };
    Result<host::Buffer> weight = upload_new(c.weight);
    if (!weight) {
      Error e = std::move(weight).take_error();
      e.message = strf("LTX 2.5 video decoder, convolution '%s': upload: ", spec.stem.c_str()) + e.message;
      return e;
    }
    d.weight.emplace(std::move(weight).value());
    Result<host::Buffer> bias = upload_new(c.bias);
    if (!bias) {
      Error e = std::move(bias).take_error();
      e.message = strf("LTX 2.5 video decoder, convolution '%s': upload: ", spec.stem.c_str()) + e.message;
      return e;
    }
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

Result<VideoStepResult> VideoDecoder::run_step(std::size_t step, VideoExtent input_extent, std::span<const float> input) {
  return impl_->run_step(step, input_extent, input);
}

}  // namespace zethus::ltx25
