#include "zethus/core/h3_video_vae_encoder.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <optional>
#include <string>
#include <utility>

#include "ltx25_device.hpp"
#include "zethus/core/h3_torch_rng.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::h3::vae {
namespace {

using ltx25::detail::code;
using ltx25::detail::op_desc;
using Clock = std::chrono::steady_clock;

constexpr std::uint32_t kGroups = 32;
constexpr double kNormEps = 1e-6;  // the engine's MiniMaxH3VideoEncoder3d(norm_eps=1e-6)
constexpr std::array<std::uint32_t, 6> kLevelChannels{128, 256, 256, 512, 512, 1024};
constexpr std::array<bool, 6> kLevelDownsamples{true, true, true, true, false, false};  // spatial_downsample_factors (2, 2, 2, 2, 1, 1)
constexpr std::uint32_t kBlocksPerLevel = 2;
constexpr std::uint32_t kMinTile = 32;  // the last level is a sixteenth of it, and a reflect pad of one needs two cells there
constexpr std::size_t kMaxReductions = 24;
constexpr const char* kLoadSite = "while the picture encoder's weights load";
constexpr const char* kRunSite = "inside the picture encoder";

double ms_since(Clock::time_point start) noexcept { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); }

Status ask(const std::function<bool()>* cancel, const char* site) {
  if (cancel != nullptr && static_cast<bool>(*cancel) && (*cancel)()) return make_error(Errc::Cancelled, strf("the job was cancelled %s", site));
  return {};
}

// ------------------------------------------------------------------------------------------------------------------------- host padding

// [h][w][c] to [h + 2][w + 2][c], reflecting on both axes (torch's F.pad(mode="reflect")): the pad row above is row 1 and the one below is row h - 2, the pad
// column on the left is column 1 and the one on the right is column w - 2, the corners reflect both ways. Needs h and w of 2 or more.
void pad_reflect_both(const float* src, std::uint32_t h, std::uint32_t w, std::uint32_t c, float* dst) {
  const std::size_t cell = c;
  const std::size_t padded_width = static_cast<std::size_t>(w) + 2U;
  for (std::uint32_t r = 0; r < h; ++r) {
    float* row = dst + (static_cast<std::size_t>(r) + 1U) * padded_width * cell;
    const float* in = src + static_cast<std::size_t>(r) * w * cell;
    std::memcpy(row + cell, in, static_cast<std::size_t>(w) * cell * sizeof(float));
    std::memcpy(row, in + cell, cell * sizeof(float));
    std::memcpy(row + (static_cast<std::size_t>(w) + 1U) * cell, in + (static_cast<std::size_t>(w) - 2U) * cell, cell * sizeof(float));
  }
  const std::size_t row_bytes = padded_width * cell * sizeof(float);
  std::memcpy(dst, dst + 2U * padded_width * cell, row_bytes);
  std::memcpy(dst + (static_cast<std::size_t>(h) + 1U) * padded_width * cell, dst + (static_cast<std::size_t>(h) - 1U) * padded_width * cell, row_bytes);
}

// [h][w][c] to [h + 1][w + 1][c]: one more row at the bottom and one more column at the right, both reflecting (the engine's downsample, which pads (0, 1, 0, 1)
// before a stride-2 convolution): the new row is row h - 2, the new column is column w - 2, and the corner is the cell at (h - 2, w - 2).
void pad_reflect_after(const float* src, std::uint32_t h, std::uint32_t w, std::uint32_t c, float* dst) {
  const std::size_t cell = c;
  const std::size_t padded_width = static_cast<std::size_t>(w) + 1U;
  for (std::uint32_t r = 0; r < h; ++r) {
    float* row = dst + static_cast<std::size_t>(r) * padded_width * cell;
    const float* in = src + static_cast<std::size_t>(r) * w * cell;
    std::memcpy(row, in, static_cast<std::size_t>(w) * cell * sizeof(float));
    std::memcpy(row + static_cast<std::size_t>(w) * cell, in + (static_cast<std::size_t>(w) - 2U) * cell, cell * sizeof(float));
  }
  std::memcpy(dst + static_cast<std::size_t>(h) * padded_width * cell, dst + (static_cast<std::size_t>(h) - 2U) * padded_width * cell, padded_width * cell * sizeof(float));
}

// ----------------------------------------------------------------------------------------------------------------------------- device

struct ConvDev {
  std::optional<host::Buffer> weight;  // [out, kh, kw, in] float32
  std::optional<host::Buffer> bias;    // [out]
};

// One 2D convolution over the (already padded) input [height][width][in_channels]; the operation's frame axis is 1.
struct ConvSpec {
  std::uint32_t height{0};
  std::uint32_t width{0};
  std::uint32_t in_channels{0};
  std::uint32_t out_channels{0};
  std::uint32_t kernel{1};  // kernel x kernel
  std::uint32_t stride{1};
  std::uint32_t groups{1};
  const ConvDev* dev{nullptr};
};

// The device side of one encoder: the context, six activation buffers of one size that the layers rotate through, and the buffers of the GroupNorm
// reductions. Float32 throughout. Not thread safe.
class Device {
 public:
  static constexpr std::size_t kSlots = 6;

  explicit Device(host::Context& context) : ctx_(&context) {}

  host::Context& context() const noexcept { return *ctx_; }

  Result<host::Buffer> upload_floats(std::span<const float> values) {
    Result<host::Buffer> b = ctx_->allocate(std::max<std::uint64_t>(values.size() * sizeof(float), 1));
    if (!b) return std::move(b).take_error();
    if (!values.empty()) {
      if (Status s = ctx_->upload(*b, 0, std::as_bytes(values)); !s.ok()) return std::move(s).take_error();
    }
    return std::move(b).value();
  }

  Status ensure_slots(std::uint64_t elements) {
    if (elements <= slot_elements_ && slots_[0].has_value()) return {};
    std::array<std::optional<host::Buffer>, kSlots> fresh;
    const std::uint64_t bytes = elements * sizeof(float);
    for (std::optional<host::Buffer>& s : fresh) {
      Result<host::Buffer> b = ctx_->allocate(bytes);
      if (!b) {
        Error e = std::move(b).take_error();
        e.message = strf("picture encoder: cannot allocate %llu MiB for an activation buffer (%llu elements): ", static_cast<unsigned long long>(bytes >> 20),
                         static_cast<unsigned long long>(elements)) +
                    e.message;
        return e;
      }
      s.emplace(std::move(b).value());
    }
    slots_ = std::move(fresh);
    slot_elements_ = elements;
    return {};
  }
  const host::Buffer& slot(std::size_t index) const { return *slots_[index]; }

  Status upload(const host::Buffer& dst, std::span<const float> values) const { return ctx_->upload(dst, 0, std::as_bytes(values)); }
  Status fetch(const host::Buffer& src, std::span<float> out) const { return ctx_->download(src, 0, std::as_writable_bytes(out)); }

  Status conv(const ConvSpec& c, const host::Buffer& x, const host::Buffer& y) const {
    zethus_op_desc d = host::make_op_desc();
    d.kind = ZETHUS_OP_CONV;
    d.dtype = code(DType::F32);
    d.aux_dtype = code(DType::F32);
    const bool has_bias = c.dev->bias.has_value();
    if (has_bias) d.flags |= ZETHUS_CONV_BIAS;
    d.channels_in = c.in_channels;
    d.channels_out = c.out_channels;
    d.groups = c.groups;
    const std::array<std::uint32_t, 3> extent{1, c.height, c.width};
    const std::array<std::uint32_t, 3> kernel{1, c.kernel, c.kernel};
    const std::array<std::uint32_t, 3> stride{1, c.stride, c.stride};
    for (std::size_t a = 0; a < 3; ++a) {
      d.extent[a] = extent[a];
      d.kernel[a] = kernel[a];
      d.stride[a] = stride[a];
      d.dilation[a] = 1;
      d.pad_before[a] = 0;
      d.pad_after[a] = 0;
    }
    const host::BufferRef refs[4] = {{&x, 0}, {&y, 0}, {&*c.dev->weight, 0}, {has_bias ? &*c.dev->bias : nullptr, 0}};
    return ctx_->op(d, std::span<const host::BufferRef>(refs, has_bias ? 4 : 3));
  }

  // y = silu(x * weight[c] + shift[c]) over [rows, cols] (the group norm's affine and the SiLU after it, as one operation). y may be x.
  Status affine_silu(std::uint64_t rows, std::uint32_t cols, const host::Buffer& weight, const host::Buffer& shift, const host::Buffer& x, const host::Buffer& y) const {
    zethus_op_desc d = op_desc(ZETHUS_OP_ROW_NORM, DType::F32, rows, cols);
    d.aux_dtype = code(DType::F32);
    d.flags = ZETHUS_ROWNORM_WEIGHT | ZETHUS_ROWNORM_SHIFT | ZETHUS_ROWNORM_SILU;
    const host::BufferRef refs[4] = {{&x, 0}, {&y, 0}, {&weight, 0}, {&shift, 0}};
    return ctx_->op(d, refs);
  }

  Status add(std::uint64_t rows, std::uint32_t channels, const host::Buffer& x, const host::Buffer& a, const host::Buffer& y) const {
    zethus_op_desc d = op_desc(ZETHUS_OP_ADD, DType::F32, rows, channels);
    const host::BufferRef refs[3] = {{&x, 0}, {&a, 0}, {&y, 0}};
    return ctx_->op(d, refs);
  }

  Status mul(std::uint64_t rows, std::uint32_t channels, const host::Buffer& x, const host::Buffer& a, const host::Buffer& y) const {
    zethus_op_desc d = op_desc(ZETHUS_OP_MUL, DType::F32, rows, channels);
    const host::BufferRef refs[3] = {{&x, 0}, {&a, 0}, {&y, 0}};
    return ctx_->op(d, refs);
  }

  // GroupNorm over kGroups channel groups of the tensor [h][w][channels] in slot `x_slot` (statistics over the group's channels and all the cells, one frame),
  // with the engine's affine (gamma, beta) and a SiLU after it, written to slot `y_slot` (it may be x_slot). `scratch_slot` holds the squares and is not kept.
  // The statistics come from a grouped convolution whose kernel covers the grid (so only the 2 x 32 sums cross to the host).
  Status group_norm_silu(std::size_t x_slot, std::size_t y_slot, std::size_t scratch_slot, std::uint32_t h, std::uint32_t w, std::uint32_t channels,
                         std::span<const float> gamma, std::span<const float> beta) {
    const std::uint64_t positions = static_cast<std::uint64_t>(h) * w;
    if (Status s = mul(positions, channels, slot(x_slot), slot(x_slot), slot(scratch_slot)); !s.ok()) return s;
    Result<Reduction*> red = reduction(h, w, channels);
    if (!red) return std::move(red).take_error();
    ConvSpec spec;  // the grid is the kernel (reduce() sets it)
    spec.height = h;
    spec.width = w;
    spec.in_channels = channels;
    spec.out_channels = kGroups;
    spec.groups = kGroups;
    spec.dev = &red.value()->dev;
    if (Status s = reduce(spec, slot(x_slot), *red.value()->mean); !s.ok()) return s;
    if (Status s = reduce(spec, slot(scratch_slot), *red.value()->square); !s.ok()) return s;
    std::array<float, kGroups> means{};
    std::array<float, kGroups> squares{};
    if (Status s = fetch(*red.value()->mean, means); !s.ok()) return s;
    if (Status s = fetch(*red.value()->square, squares); !s.ok()) return s;
    std::vector<float> scale(channels), shift(channels);
    const std::uint32_t per_group = channels / kGroups;
    for (std::uint32_t g = 0; g < kGroups; ++g) {
      const double mean = means[g];
      const double var = std::max(static_cast<double>(squares[g]) - mean * mean, 0.0);
      const double inv = 1.0 / std::sqrt(var + kNormEps);
      for (std::uint32_t k = 0; k < per_group; ++k) {
        const std::uint32_t channel = g * per_group + k;
        scale[channel] = static_cast<float>(static_cast<double>(gamma[channel]) * inv);
        shift[channel] = static_cast<float>(static_cast<double>(beta[channel]) - mean * static_cast<double>(gamma[channel]) * inv);
      }
    }
    // The two vectors live in buffers this class keeps, written again by the next norm: safe, because the host reads of the two sums above (and of every
    // padded tensor) wait for all the work queued before them, so the affine of the norm before this one is done by now.
    if (!scale_buffer_.has_value() || affine_capacity_ < channels) {
      Result<host::Buffer> sb = ctx_->allocate(static_cast<std::uint64_t>(channels) * sizeof(float));
      if (!sb) return std::move(sb).take_error();
      Result<host::Buffer> hb = ctx_->allocate(static_cast<std::uint64_t>(channels) * sizeof(float));
      if (!hb) return std::move(hb).take_error();
      scale_buffer_.emplace(std::move(sb).value());
      shift_buffer_.emplace(std::move(hb).value());
      affine_capacity_ = channels;
    }
    if (Status s = upload(*scale_buffer_, scale); !s.ok()) return s;
    if (Status s = upload(*shift_buffer_, shift); !s.ok()) return s;
    return affine_silu(positions, channels, *scale_buffer_, *shift_buffer_, slot(x_slot), slot(y_slot));
  }

 private:
  // The reduction weight of one grid and channel count (every entry 1 / (channels per group * positions)) and the two [groups] outputs.
  struct Reduction {
    ConvDev dev;
    std::optional<host::Buffer> mean;
    std::optional<host::Buffer> square;
  };

  Result<Reduction*> reduction(std::uint32_t h, std::uint32_t w, std::uint32_t channels) {
    const std::array<std::uint32_t, 3> key{h, w, channels};
    if (auto it = reductions_.find(key); it != reductions_.end()) return &it->second;
    if (reductions_.size() >= kMaxReductions) reductions_.clear();
    const std::uint64_t positions = static_cast<std::uint64_t>(h) * w;
    const double each = 1.0 / (static_cast<double>(channels / kGroups) * static_cast<double>(positions));
    std::vector<float> weight(static_cast<std::size_t>(channels) * static_cast<std::size_t>(positions), static_cast<float>(each));
    Reduction fresh;
    Result<host::Buffer> wb = upload_floats(weight);
    if (!wb) return std::move(wb).take_error();
    fresh.dev.weight.emplace(std::move(wb).value());
    Result<host::Buffer> mean = ctx_->allocate(kGroups * sizeof(float));
    if (!mean) return std::move(mean).take_error();
    fresh.mean.emplace(std::move(mean).value());
    Result<host::Buffer> square = ctx_->allocate(kGroups * sizeof(float));
    if (!square) return std::move(square).take_error();
    fresh.square.emplace(std::move(square).value());
    return &reductions_.emplace(key, std::move(fresh)).first->second;
  }

  // A convolution whose kernel is the whole grid, one output per group.
  Status reduce(ConvSpec spec, const host::Buffer& x, const host::Buffer& y) const {
    zethus_op_desc d = host::make_op_desc();
    d.kind = ZETHUS_OP_CONV;
    d.dtype = code(DType::F32);
    d.aux_dtype = code(DType::F32);
    d.channels_in = spec.in_channels;
    d.channels_out = spec.out_channels;
    d.groups = spec.groups;
    const std::array<std::uint32_t, 3> extent{1, spec.height, spec.width};
    for (std::size_t a = 0; a < 3; ++a) {
      d.extent[a] = extent[a];
      d.kernel[a] = extent[a];
      d.stride[a] = 1;
      d.dilation[a] = 1;
      d.pad_before[a] = 0;
      d.pad_after[a] = 0;
    }
    const host::BufferRef refs[3] = {{&x, 0}, {&y, 0}, {&*spec.dev->weight, 0}};
    return ctx_->op(d, refs);
  }

  host::Context* ctx_;
  std::array<std::optional<host::Buffer>, kSlots> slots_;
  std::uint64_t slot_elements_{0};
  std::map<std::array<std::uint32_t, 3>, Reduction> reductions_;
  std::optional<host::Buffer> scale_buffer_;
  std::optional<host::Buffer> shift_buffer_;
  std::uint32_t affine_capacity_{0};
};

// ------------------------------------------------------------------------------------------------------------------------------ weights

struct NormHost {
  std::vector<float> gamma;
  std::vector<float> beta;
};

struct BlockDev {
  std::uint32_t in{0};
  std::uint32_t out{0};
  NormHost norm1;
  ConvDev conv1;
  NormHost norm2;
  ConvDev conv2;
  std::optional<ConvDev> shortcut;  // 1 x 1, when the channel count changes
};

struct LevelDev {
  std::vector<BlockDev> blocks;
  std::optional<ConvDev> downsample;  // 3 x 3, stride 2
  std::uint32_t channels{0};
};

// A tensor of the checkpoint as float32 values: F16, BF16 and F32 are read; anything else is refused by name.
Result<std::vector<float>> read_floats(const SafetensorsFile& file, const std::string& key, std::span<const std::uint64_t> shape) {
  const TensorInfo* info = file.index().find(key);
  if (info == nullptr) return make_error(Errc::NotFound, strf("the video VAE checkpoint has no tensor '%s' (the picture encoder needs it)", key.c_str()));
  if (info->rank != shape.size() || !std::equal(shape.begin(), shape.end(), info->shape().begin())) {
    return make_error(Errc::Corrupt, strf("the video VAE checkpoint's '%s' has a shape the picture encoder does not expect (rank %u)", key.c_str(), info->rank));
  }
  if (info->dtype != DType::F16 && info->dtype != DType::BF16 && info->dtype != DType::F32) {
    return make_error(Errc::Unsupported, strf("the video VAE checkpoint's '%s' is %s, which the picture encoder does not read", key.c_str(), dtype_name(info->dtype)));
  }
  Result<std::span<const std::byte>> bytes = file.tensor_bytes(*info);
  if (!bytes) return std::move(bytes).take_error();
  std::vector<float> out(static_cast<std::size_t>(info->element_count));
  const std::byte* p = bytes.value().data();
  for (std::size_t i = 0; i < out.size(); ++i) {
    if (info->dtype == DType::F32) {
      std::memcpy(&out[i], p + i * sizeof(float), sizeof(float));
    } else {
      std::uint16_t half = 0;
      std::memcpy(&half, p + i * sizeof(half), sizeof(half));
      out[i] = info->dtype == DType::F16 ? f16_to_f32(half) : bf16_to_f32(half);
    }
  }
  return out;
}

// A convolution `stem`.weight [out, in, k, k, k] / `stem`.bias [out] for a single frame: only the last temporal tap of the 3-tap kernels is ever met (the causal
// pad puts two zero frames before the first), so the weight goes up as [out, kh, kw, in]; a 1 x 1 x 1 convolution is [out, in].
Result<ConvDev> load_conv(Device& dev, const SafetensorsFile& file, const std::string& stem, std::uint32_t in, std::uint32_t out, std::uint32_t k,
                          const std::function<bool()>* cancel) {
  if (Status s = ask(cancel, kLoadSite); !s.ok()) return std::move(s).take_error();
  const std::array<std::uint64_t, 5> shape{out, in, k, k, k};
  Result<std::vector<float>> raw = read_floats(file, stem + ".weight", shape);
  if (!raw) return std::move(raw).take_error();
  std::vector<float> weight;
  if (k == 3) {
    weight.resize(static_cast<std::size_t>(out) * 9U * in);
    for (std::size_t o = 0; o < out; ++o) {
      for (std::size_t i = 0; i < in; ++i) {
        for (std::size_t kh = 0; kh < 3; ++kh) {
          for (std::size_t kw = 0; kw < 3; ++kw) {
            const std::size_t from = ((((o * in + i) * 3U) + 2U) * 3U + kh) * 3U + kw;
            weight[((o * 3U + kh) * 3U + kw) * in + i] = raw.value()[from];
          }
        }
      }
    }
  } else {
    weight = std::move(raw).value();  // [out, in, 1, 1, 1] is [out, in]
  }
  ConvDev conv;
  Result<host::Buffer> wb = dev.upload_floats(weight);
  if (!wb) return std::move(wb).take_error();
  conv.weight.emplace(std::move(wb).value());
  const std::array<std::uint64_t, 1> bias_shape{out};
  Result<std::vector<float>> bias = read_floats(file, stem + ".bias", bias_shape);
  if (!bias) return std::move(bias).take_error();
  Result<host::Buffer> bb = dev.upload_floats(bias.value());
  if (!bb) return std::move(bb).take_error();
  conv.bias.emplace(std::move(bb).value());
  return conv;
}

Result<NormHost> load_norm(const SafetensorsFile& file, const std::string& stem, std::uint32_t channels) {
  const std::array<std::uint64_t, 1> shape{channels};
  Result<std::vector<float>> gamma = read_floats(file, stem + ".weight", shape);
  if (!gamma) return std::move(gamma).take_error();
  Result<std::vector<float>> beta = read_floats(file, stem + ".bias", shape);
  if (!beta) return std::move(beta).take_error();
  return NormHost{std::move(gamma).value(), std::move(beta).value()};
}

}  // namespace

// ------------------------------------------------------------------------------------------------------------------------------ encoder

struct VideoVaeEncoder::Impl {
  explicit Impl(host::Context& context) : dev(context) {}

  Device dev;
  ConvDev conv_in;
  std::vector<LevelDev> levels;
  NormHost norm_out;
  ConvDev conv_out;
  ConvDev quant;
  EncodeTimings timings;
  std::vector<float> host_in;   // a tensor come down from the device
  std::vector<float> host_pad;  // and its padded copy, on its way up

  // slot `from` ([h][w][c]) down, padded, up into slot `to`.
  Status padded(std::size_t from, std::size_t to, std::uint32_t h, std::uint32_t w, std::uint32_t c, bool both) {
    const std::size_t cells_in = static_cast<std::size_t>(h) * w * c;
    host_in.resize(cells_in);
    if (Status s = dev.fetch(dev.slot(from), host_in); !s.ok()) return s;
    const std::size_t cells_out = both ? (static_cast<std::size_t>(h) + 2U) * (static_cast<std::size_t>(w) + 2U) * c
                                       : (static_cast<std::size_t>(h) + 1U) * (static_cast<std::size_t>(w) + 1U) * c;
    host_pad.resize(cells_out);
    if (both) {
      pad_reflect_both(host_in.data(), h, w, c, host_pad.data());
    } else {
      pad_reflect_after(host_in.data(), h, w, c, host_pad.data());
    }
    return dev.upload(dev.slot(to), host_pad);
  }

  Result<Cells> encode_tile(std::span<const float> pixels, std::uint32_t height, std::uint32_t width, const std::function<bool()>* cancel);
  Result<Cells> encode_picture(std::span<const float> pixels, std::uint32_t height, std::uint32_t width, const std::function<bool()>* cancel, std::uint32_t tile,
                               std::uint32_t min_overlap);
};

Result<Cells> VideoVaeEncoder::Impl::encode_tile(std::span<const float> pixels, std::uint32_t height, std::uint32_t width, const std::function<bool()>* cancel) {
  if (height < kMinTile || width < kMinTile || height % kSpatialRatio != 0U || width % kSpatialRatio != 0U) {
    return make_error(Errc::InvalidArgument, strf("picture encoder: a tile is a multiple of 16 pixels and at least %u on each side (got %u x %u)", kMinTile, height, width));
  }
  if (pixels.size() != static_cast<std::size_t>(height) * width * kPixelChannels) {
    return make_error(Errc::InvalidArgument, strf("picture encoder: a %u x %u tile is %llu values, not %zu", height, width,
                                                  static_cast<unsigned long long>(static_cast<std::uint64_t>(height) * width * kPixelChannels), pixels.size()));
  }
  // The widest tensor is level 0's (128 channels over the whole tile), padded by one cell on each side.
  const std::uint64_t slot_elements = static_cast<std::uint64_t>(height + 2U) * (width + 2U) * kLevelChannels[0];
  if (Status s = dev.ensure_slots(slot_elements); !s.ok()) return std::move(s).take_error();

  // the roles of the six buffers; `a` is the current activation, `d` the next one, `p` the padded input of a convolution
  std::size_t a = 0, r = 1, b = 2, c = 3, d = 4;
  constexpr std::size_t p = 5;

  // conv_in
  host_pad.resize((static_cast<std::size_t>(height) + 2U) * (static_cast<std::size_t>(width) + 2U) * kPixelChannels);
  pad_reflect_both(pixels.data(), height, width, kPixelChannels, host_pad.data());
  if (Status s = dev.upload(dev.slot(p), host_pad); !s.ok()) return std::move(s).take_error();
  {
    ConvSpec spec;
    spec.height = height + 2U;
    spec.width = width + 2U;
    spec.in_channels = kPixelChannels;
    spec.out_channels = kLevelChannels[0];
    spec.kernel = 3;
    spec.dev = &conv_in;
    if (Status s = dev.conv(spec, dev.slot(p), dev.slot(a)); !s.ok()) return std::move(s).take_error();
  }

  std::uint32_t h = height, w = width;
  for (std::size_t level = 0; level < levels.size(); ++level) {
    LevelDev& lv = levels[level];
    for (BlockDev& blk : lv.blocks) {
      if (Status s = ask(cancel, kRunSite); !s.ok()) return std::move(s).take_error();
      const std::uint64_t positions = static_cast<std::uint64_t>(h) * w;
      std::size_t residual = a;
      if (blk.shortcut.has_value()) {
        ConvSpec spec;
        spec.height = h;
        spec.width = w;
        spec.in_channels = blk.in;
        spec.out_channels = blk.out;
        spec.kernel = 1;
        spec.dev = &*blk.shortcut;
        if (Status s = dev.conv(spec, dev.slot(a), dev.slot(r)); !s.ok()) return std::move(s).take_error();
        residual = r;
      }
      // norm1, SiLU, pad, conv1
      if (Status s = dev.group_norm_silu(a, b, p, h, w, blk.in, blk.norm1.gamma, blk.norm1.beta); !s.ok()) return std::move(s).take_error();
      if (Status s = padded(b, p, h, w, blk.in, true); !s.ok()) return std::move(s).take_error();
      {
        ConvSpec spec;
        spec.height = h + 2U;
        spec.width = w + 2U;
        spec.in_channels = blk.in;
        spec.out_channels = blk.out;
        spec.kernel = 3;
        spec.dev = &blk.conv1;
        if (Status s = dev.conv(spec, dev.slot(p), dev.slot(c)); !s.ok()) return std::move(s).take_error();
      }
      // norm2, SiLU, pad, conv2, the sum with the block's input
      if (Status s = dev.group_norm_silu(c, c, b, h, w, blk.out, blk.norm2.gamma, blk.norm2.beta); !s.ok()) return std::move(s).take_error();
      if (Status s = padded(c, p, h, w, blk.out, true); !s.ok()) return std::move(s).take_error();
      {
        ConvSpec spec;
        spec.height = h + 2U;
        spec.width = w + 2U;
        spec.in_channels = blk.out;
        spec.out_channels = blk.out;
        spec.kernel = 3;
        spec.dev = &blk.conv2;
        if (Status s = dev.conv(spec, dev.slot(p), dev.slot(d)); !s.ok()) return std::move(s).take_error();
      }
      if (Status s = dev.add(positions, blk.out, dev.slot(d), dev.slot(residual), dev.slot(d)); !s.ok()) return std::move(s).take_error();
      std::swap(a, d);
    }
    if (lv.downsample.has_value()) {
      if (Status s = ask(cancel, kRunSite); !s.ok()) return std::move(s).take_error();
      if (Status s = padded(a, p, h, w, lv.channels, false); !s.ok()) return std::move(s).take_error();
      ConvSpec spec;
      spec.height = h + 1U;
      spec.width = w + 1U;
      spec.in_channels = lv.channels;
      spec.out_channels = lv.channels;
      spec.kernel = 3;
      spec.stride = 2;
      spec.dev = &*lv.downsample;
      if (Status s = dev.conv(spec, dev.slot(p), dev.slot(d)); !s.ok()) return std::move(s).take_error();
      h /= 2U;
      w /= 2U;
      std::swap(a, d);
    }
  }

  // norm_out, SiLU, pad, conv_out, quant_conv
  const std::uint32_t last = kLevelChannels[kLevelChannels.size() - 1];
  if (Status s = dev.group_norm_silu(a, b, p, h, w, last, norm_out.gamma, norm_out.beta); !s.ok()) return std::move(s).take_error();
  if (Status s = padded(b, p, h, w, last, true); !s.ok()) return std::move(s).take_error();
  {
    ConvSpec spec;
    spec.height = h + 2U;
    spec.width = w + 2U;
    spec.in_channels = last;
    spec.out_channels = kMomentChannels;
    spec.kernel = 3;
    spec.dev = &conv_out;
    if (Status s = dev.conv(spec, dev.slot(p), dev.slot(c)); !s.ok()) return std::move(s).take_error();
  }
  {
    ConvSpec spec;
    spec.height = h;
    spec.width = w;
    spec.in_channels = kMomentChannels;
    spec.out_channels = kMomentChannels;
    spec.kernel = 1;
    spec.dev = &quant;
    if (Status s = dev.conv(spec, dev.slot(c), dev.slot(d)); !s.ok()) return std::move(s).take_error();
  }
  Cells moments;
  moments.rows = h;
  moments.cols = w;
  moments.channels = kMomentChannels;
  moments.data.resize(static_cast<std::size_t>(h) * w * kMomentChannels);
  if (Status s = dev.fetch(dev.slot(d), moments.data); !s.ok()) return std::move(s).take_error();
  return moments;
}

Result<Cells> VideoVaeEncoder::Impl::encode_picture(std::span<const float> pixels, std::uint32_t height, std::uint32_t width, const std::function<bool()>* cancel,
                                                   std::uint32_t tile, std::uint32_t min_overlap) {
  if (height % kSpatialRatio != 0U || width % kSpatialRatio != 0U || height == 0U || width == 0U) {
    return make_error(Errc::InvalidArgument, strf("picture encoder: a picture is a multiple of 16 pixels on each side (got %u x %u)", height, width));
  }
  if (pixels.size() != static_cast<std::size_t>(height) * width * kPixelChannels) {
    return make_error(Errc::InvalidArgument, strf("picture encoder: a %u x %u picture is %llu values, not %zu", height, width,
                                                  static_cast<unsigned long long>(static_cast<std::uint64_t>(height) * width * kPixelChannels), pixels.size()));
  }
  Result<TileSplit> rows = split_tiles(height, tile, min_overlap);
  if (!rows) return std::move(rows).take_error();
  Result<TileSplit> cols = split_tiles(width, tile, min_overlap);
  if (!cols) return std::move(cols).take_error();
  const Clock::time_point started = Clock::now();
  std::vector<Cells> tiles;
  tiles.reserve(rows.value().starts.size() * cols.value().starts.size());
  std::vector<float> region;
  for (std::size_t i = 0; i < rows.value().starts.size(); ++i) {
    for (std::size_t j = 0; j < cols.value().starts.size(); ++j) {
      const std::uint32_t y0 = rows.value().starts[i], th = rows.value().sizes[i];
      const std::uint32_t x0 = cols.value().starts[j], tw = cols.value().sizes[j];
      if (y0 + th > height || x0 + tw > width) {
        return make_error(Errc::Internal, "picture encoder: a tile runs past the picture");
      }
      region.resize(static_cast<std::size_t>(th) * tw * kPixelChannels);
      for (std::uint32_t y = 0; y < th; ++y) {
        std::memcpy(region.data() + static_cast<std::size_t>(y) * tw * kPixelChannels, pixels.data() + ((static_cast<std::size_t>(y0) + y) * width + x0) * kPixelChannels,
                    static_cast<std::size_t>(tw) * kPixelChannels * sizeof(float));
      }
      Result<Cells> moments = encode_tile(region, th, tw, cancel);
      if (!moments) return std::move(moments).take_error();
      tiles.push_back(std::move(moments).value());
      ++timings.tiles;
    }
  }
  timings.tiles_ms += ms_since(started);
  const Clock::time_point stitching = Clock::now();
  std::vector<std::uint32_t> row_overlaps, col_overlaps;
  for (std::uint32_t o : rows.value().overlaps) row_overlaps.push_back(o / kSpatialRatio);
  for (std::uint32_t o : cols.value().overlaps) col_overlaps.push_back(o / kSpatialRatio);
  Result<Cells> stitched = stitch_latent_tiles(tiles, static_cast<std::uint32_t>(rows.value().starts.size()), static_cast<std::uint32_t>(cols.value().starts.size()),
                                               row_overlaps, col_overlaps);
  timings.stitch_ms += ms_since(stitching);
  return stitched;
}

Result<VideoVaeEncoder> VideoVaeEncoder::create(host::Context& context, const SafetensorsFile& file, const std::function<bool()>* cancel) {
  const Clock::time_point started = Clock::now();
  auto impl = std::make_unique<Impl>(context);
  Device& dev = impl->dev;
  {
    Result<ConvDev> conv = load_conv(dev, file, "encoder.conv_in", kPixelChannels, kLevelChannels[0], 3, cancel);
    if (!conv) return std::move(conv).take_error();
    impl->conv_in = std::move(conv).value();
  }
  std::uint32_t in = kLevelChannels[0];
  for (std::size_t level = 0; level < kLevelChannels.size(); ++level) {
    LevelDev lv;
    lv.channels = kLevelChannels[level];
    for (std::uint32_t j = 0; j < kBlocksPerLevel; ++j) {
      const std::string stem = strf("encoder.down.%zu.block.%u", level, j);
      BlockDev blk;
      blk.in = j == 0U ? in : kLevelChannels[level];
      blk.out = kLevelChannels[level];
      Result<NormHost> n1 = load_norm(file, stem + ".norm1", blk.in);
      if (!n1) return std::move(n1).take_error();
      blk.norm1 = std::move(n1).value();
      Result<ConvDev> c1 = load_conv(dev, file, stem + ".conv1", blk.in, blk.out, 3, cancel);
      if (!c1) return std::move(c1).take_error();
      blk.conv1 = std::move(c1).value();
      Result<NormHost> n2 = load_norm(file, stem + ".norm2", blk.out);
      if (!n2) return std::move(n2).take_error();
      blk.norm2 = std::move(n2).value();
      Result<ConvDev> c2 = load_conv(dev, file, stem + ".conv2", blk.out, blk.out, 3, cancel);
      if (!c2) return std::move(c2).take_error();
      blk.conv2 = std::move(c2).value();
      if (blk.in != blk.out) {
        Result<ConvDev> sc = load_conv(dev, file, stem + ".nin_shortcut", blk.in, blk.out, 1, cancel);
        if (!sc) return std::move(sc).take_error();
        blk.shortcut = std::move(sc).value();
      }
      lv.blocks.push_back(std::move(blk));
    }
    if (kLevelDownsamples[level]) {
      Result<ConvDev> ds = load_conv(dev, file, strf("encoder.down.%zu.downsample.conv", level), lv.channels, lv.channels, 3, cancel);
      if (!ds) return std::move(ds).take_error();
      lv.downsample = std::move(ds).value();
    }
    in = kLevelChannels[level];
    impl->levels.push_back(std::move(lv));
  }
  {
    Result<NormHost> norm = load_norm(file, "encoder.norm_out", kLevelChannels[kLevelChannels.size() - 1]);
    if (!norm) return std::move(norm).take_error();
    impl->norm_out = std::move(norm).value();
    Result<ConvDev> out = load_conv(dev, file, "encoder.conv_out", kLevelChannels[kLevelChannels.size() - 1], kMomentChannels, 3, cancel);
    if (!out) return std::move(out).take_error();
    impl->conv_out = std::move(out).value();
    Result<ConvDev> quant = load_conv(dev, file, "quant_conv", kMomentChannels, kMomentChannels, 1, cancel);
    if (!quant) return std::move(quant).take_error();
    impl->quant = std::move(quant).value();
  }
  impl->timings.weights_ms = ms_since(started);
  return VideoVaeEncoder(std::move(impl));
}

VideoVaeEncoder::VideoVaeEncoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
VideoVaeEncoder::VideoVaeEncoder(VideoVaeEncoder&&) noexcept = default;
VideoVaeEncoder& VideoVaeEncoder::operator=(VideoVaeEncoder&&) noexcept = default;
VideoVaeEncoder::~VideoVaeEncoder() = default;

Result<Cells> VideoVaeEncoder::encode_tile(std::span<const float> pixels, std::uint32_t height, std::uint32_t width, const std::function<bool()>* cancel) {
  const Clock::time_point started = Clock::now();
  Result<Cells> moments = impl_->encode_tile(pixels, height, width, cancel);
  impl_->timings.tiles_ms += ms_since(started);
  if (moments) ++impl_->timings.tiles;
  return moments;
}

Result<Cells> VideoVaeEncoder::encode_picture(std::span<const float> pixels, std::uint32_t height, std::uint32_t width, const std::function<bool()>* cancel,
                                              std::uint32_t tile, std::uint32_t min_overlap) {
  return impl_->encode_picture(pixels, height, width, cancel, tile, min_overlap);
}

const EncodeTimings& VideoVaeEncoder::timings() const noexcept { return impl_->timings; }
void VideoVaeEncoder::reset_timings() noexcept {
  const double weights_ms = impl_->timings.weights_ms;
  impl_->timings = EncodeTimings{};
  impl_->timings.weights_ms = weights_ms;
}

// ------------------------------------------------------------------------------------------------------------------------------ stitching

namespace {

// The engine's _blend over one axis of two latent tiles: the last `extent` rows (columns) of `a` against the first `extent` of `b`, weight i / n for b and
// 1 - i / n for a (computed in float32, each product rounded before the sum, as the tensor operations do), then b's remaining rows (columns).
Cells blend(const Cells& a, const Cells& b, std::uint32_t extent, bool along_rows) {
  const std::uint32_t limit = along_rows ? std::min(a.rows, b.rows) : std::min(a.cols, b.cols);
  extent = std::min(extent, limit);
  Cells out = b;
  const std::uint32_t channels = b.channels;
  const float n = static_cast<float>(extent);
  for (std::uint32_t pos = 0; pos < extent; ++pos) {
    const float ratio = static_cast<float>(pos) / n;
    const float weight_b = ratio;
    const float weight_a = 1.0F - ratio;
    if (along_rows) {
      const std::uint32_t a_row = a.rows - extent + pos;
      for (std::uint32_t col = 0; col < b.cols; ++col) {
        const float* pa = a.data.data() + a.index(a_row, col);
        const float* pb = b.data.data() + b.index(pos, col);
        float* po = out.data.data() + out.index(pos, col);
        for (std::uint32_t ch = 0; ch < channels; ++ch) {
          const volatile float from_a = pa[ch] * weight_a;
          const volatile float from_b = pb[ch] * weight_b;
          po[ch] = from_a + from_b;
        }
      }
    } else {
      const std::uint32_t a_col = a.cols - extent + pos;
      for (std::uint32_t row = 0; row < b.rows; ++row) {
        const float* pa = a.data.data() + a.index(row, a_col);
        const float* pb = b.data.data() + b.index(row, pos);
        float* po = out.data.data() + out.index(row, pos);
        for (std::uint32_t ch = 0; ch < channels; ++ch) {
          const volatile float from_a = pa[ch] * weight_a;
          const volatile float from_b = pb[ch] * weight_b;
          po[ch] = from_a + from_b;
        }
      }
    }
  }
  return out;
}

}  // namespace

Result<Cells> stitch_latent_tiles(std::span<const Cells> tiles, std::uint32_t rows, std::uint32_t cols, std::span<const std::uint32_t> row_overlaps,
                                  std::span<const std::uint32_t> col_overlaps) {
  if (rows == 0U || cols == 0U || tiles.size() != static_cast<std::size_t>(rows) * cols) {
    return make_error(Errc::InvalidArgument, strf("stitch_latent_tiles: %zu tiles do not make a %u x %u layout", tiles.size(), rows, cols));
  }
  if (row_overlaps.size() != rows - 1U || col_overlaps.size() != cols - 1U) {
    return make_error(Errc::InvalidArgument, strf("stitch_latent_tiles: a %u x %u layout has %u row and %u column overlaps, got %zu and %zu", rows, cols, rows - 1U,
                                                  cols - 1U, row_overlaps.size(), col_overlaps.size()));
  }
  for (std::uint32_t o : row_overlaps) {
    if (o == 0U) return make_error(Errc::InvalidArgument, "stitch_latent_tiles: an overlap of 0 cells (the engine's crop of it would drop the whole tile)");
  }
  for (std::uint32_t o : col_overlaps) {
    if (o == 0U) return make_error(Errc::InvalidArgument, "stitch_latent_tiles: an overlap of 0 cells (the engine's crop of it would drop the whole tile)");
  }
  const std::uint32_t channels = tiles[0].channels;
  for (const Cells& t : tiles) {
    if (t.channels != channels || t.data.size() != static_cast<std::size_t>(t.rows) * t.cols * t.channels || t.rows == 0U || t.cols == 0U) {
      return make_error(Errc::InvalidArgument, "stitch_latent_tiles: the tiles do not all hold [rows][cols][channels] of the same channel count");
    }
  }
  const auto at = [&](std::uint32_t i, std::uint32_t j) -> const Cells& { return tiles[static_cast<std::size_t>(i) * cols + j]; };

  // Each tile, blended with its neighbours as they came and cut to what no later tile covers.
  std::vector<Cells> cut(tiles.size());
  for (std::uint32_t i = 0; i < rows; ++i) {
    for (std::uint32_t j = 0; j < cols; ++j) {
      Cells tile = at(i, j);
      if (i > 0U) tile = blend(at(i - 1U, j), tile, row_overlaps[i - 1U], true);
      if (j > 0U) tile = blend(at(i, j - 1U), tile, col_overlaps[j - 1U], false);
      std::uint32_t keep_rows = tile.rows, keep_cols = tile.cols;
      if (i + 1U < rows) {
        if (row_overlaps[i] >= keep_rows) return make_error(Errc::InvalidArgument, "stitch_latent_tiles: a row overlap as tall as its tile");
        keep_rows -= row_overlaps[i];
      }
      if (j + 1U < cols) {
        if (col_overlaps[j] >= keep_cols) return make_error(Errc::InvalidArgument, "stitch_latent_tiles: a column overlap as wide as its tile");
        keep_cols -= col_overlaps[j];
      }
      Cells kept;
      kept.rows = keep_rows;
      kept.cols = keep_cols;
      kept.channels = channels;
      kept.data.resize(static_cast<std::size_t>(keep_rows) * keep_cols * channels);
      for (std::uint32_t r = 0; r < keep_rows; ++r) {
        std::memcpy(kept.data.data() + kept.index(r, 0), tile.data.data() + tile.index(r, 0), static_cast<std::size_t>(keep_cols) * channels * sizeof(float));
      }
      cut[static_cast<std::size_t>(i) * cols + j] = std::move(kept);
    }
  }

  // Side by side, then one row of tiles under the next.
  std::uint32_t total_rows = 0, total_cols = 0;
  for (std::uint32_t i = 0; i < rows; ++i) total_rows += cut[static_cast<std::size_t>(i) * cols].rows;
  for (std::uint32_t j = 0; j < cols; ++j) total_cols += cut[j].cols;
  Cells out;
  out.rows = total_rows;
  out.cols = total_cols;
  out.channels = channels;
  out.data.assign(static_cast<std::size_t>(total_rows) * total_cols * channels, 0.0F);
  std::uint32_t y = 0;
  for (std::uint32_t i = 0; i < rows; ++i) {
    std::uint32_t x = 0;
    const std::uint32_t band = cut[static_cast<std::size_t>(i) * cols].rows;
    for (std::uint32_t j = 0; j < cols; ++j) {
      const Cells& t = cut[static_cast<std::size_t>(i) * cols + j];
      if (t.rows != band) return make_error(Errc::InvalidArgument, "stitch_latent_tiles: the tiles of one row are not of one height");
      for (std::uint32_t r = 0; r < t.rows; ++r) {
        std::memcpy(out.data.data() + out.index(y + r, x), t.data.data() + t.index(r, 0), static_cast<std::size_t>(t.cols) * channels * sizeof(float));
      }
      x += t.cols;
    }
    y += band;
  }
  return out;
}

// ------------------------------------------------------------------------------------------------------------------------------ pixels

Result<std::vector<float>> encoder_pixels_from_rgb8(std::span<const std::uint8_t> rgb, std::uint32_t height, std::uint32_t width) {
  if (height == 0U || width == 0U || rgb.size() != static_cast<std::size_t>(height) * width * kPixelChannels) {
    return make_error(Errc::InvalidArgument, strf("encoder pixels: a %u x %u picture is %llu bytes of RGB, not %zu", height, width,
                                                  static_cast<unsigned long long>(static_cast<std::uint64_t>(height) * width * kPixelChannels), rgb.size()));
  }
  // video_vae.py IMAGENET_MEAN / IMAGENET_STD
  constexpr std::array<float, kPixelChannels> kMean{0.485F, 0.456F, 0.406F};
  constexpr std::array<float, kPixelChannels> kStd{0.229F, 0.224F, 0.225F};
  std::vector<float> out(rgb.size());
  for (std::size_t i = 0; i < rgb.size(); ++i) {
    const std::size_t channel = i % kPixelChannels;
    const float unit = static_cast<float>(rgb[i]) / 127.5F - 1.0F;  // _image_tensor
    const float half = (unit + 1.0F) * 0.5F;                        // _pixels: add(1).mul(0.5)
    out[i] = (half - kMean[channel]) / kStd[channel];               // then sub(mean).div(std)
  }
  return out;
}

// ------------------------------------------------------------------------------------------------------------------------------ posterior

Result<LatentStats> read_latent_stats(const SafetensorsFile& file) {
  const std::array<std::uint64_t, 1> shape{kLatentChannels};
  Result<std::vector<float>> mean = read_floats(file, "latents_mean", shape);
  if (!mean) return std::move(mean).take_error();
  Result<std::vector<float>> stdev = read_floats(file, "latents_std", shape);
  if (!stdev) return std::move(stdev).take_error();
  return LatentStats{std::move(mean).value(), std::move(stdev).value()};
}

Result<Cells> posterior_latents(const Cells& moments, const LatentStats& stats, std::uint64_t seed) {
  if (moments.channels != kMomentChannels || moments.rows == 0U || moments.cols == 0U ||
      moments.data.size() != static_cast<std::size_t>(moments.rows) * moments.cols * moments.channels) {
    return make_error(Errc::InvalidArgument, "posterior_latents: the moments are not [rows][cols][48]");
  }
  if (stats.mean.size() != kLatentChannels || stats.std.size() != kLatentChannels) {
    return make_error(Errc::InvalidArgument, "posterior_latents: the statistics are not 24 means and 24 standard deviations");
  }
  const std::size_t count = static_cast<std::size_t>(kLatentChannels) * moments.rows * moments.cols;
  Result<std::vector<float>> noise = torch_randn_f32(seed, count);
  if (!noise) return std::move(noise).take_error();
  Cells out;
  out.rows = moments.rows;
  out.cols = moments.cols;
  out.channels = kLatentChannels;
  out.data.resize(count);
  for (std::uint32_t r = 0; r < moments.rows; ++r) {
    for (std::uint32_t col = 0; col < moments.cols; ++col) {
      const float* m = moments.data.data() + moments.index(r, col);
      float* o = out.data.data() + out.index(r, col);
      for (std::uint32_t ch = 0; ch < kLatentChannels; ++ch) {
        const float logvar = std::clamp(m[kLatentChannels + ch], -30.0F, 20.0F);
        const float sd = std::exp(0.5F * logvar);
        const float eps = noise.value()[(static_cast<std::size_t>(ch) * moments.rows + r) * moments.cols + col];
        const volatile float scaled = sd * eps;
        const float sample = f16_to_f32(f32_to_f16(m[ch] + scaled));
        o[ch] = (sample - stats.mean[ch]) / stats.std[ch];
      }
    }
  }
  return out;
}

}  // namespace zethus::h3::vae
