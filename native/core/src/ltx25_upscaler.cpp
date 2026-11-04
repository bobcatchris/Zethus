#include "zethus/core/ltx25_upscaler.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

#include "ltx25_device.hpp"
#include "ltx25_weight_load.hpp"
#include "zethus/core/paced_ops.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::ltx25 {
namespace {

using detail::code;
using detail::decode;
using detail::encode;

constexpr const char* kPollSite = "inside the latent upscaler";  // where the run asks whether the job was cancelled (poll_site.hpp)
constexpr const char* kLoadSite = "while the latent upscaler's weights load";  // and where the create does
constexpr std::uint64_t kMaxElements = (std::uint64_t{1} << 31) - 1;
constexpr double kGroupNormEps = 1e-5;  // torch.nn.GroupNorm's default, the engine's modules

std::uint64_t sat_mul(std::uint64_t a, std::uint64_t b) noexcept {
  if (a == 0 || b == 0) return 0;
  if (a > std::numeric_limits<std::uint64_t>::max() / b) return std::numeric_limits<std::uint64_t>::max();
  return a * b;
}

std::uint64_t grid_elements(UpscalerGrid g, std::uint32_t channels) noexcept {
  return sat_mul(sat_mul(g.frames, g.height), sat_mul(g.width, channels));
}

// ------------------------------------------------------------------------------------------------------------------ kit

// The device side of one upscaler: the context, the activation type, the activation buffers a run rotates through
// and the small buffers of the GroupNorm reduction. Not thread safe.
class Kit {
 public:
  static constexpr std::size_t kSlots = 6;

  Kit(host::Context& context, DType activation, std::string label)
      : ctx_(&context), act_(activation), label_(std::move(label)) {}

  DType act() const noexcept { return act_; }
  const std::string& label() const noexcept { return label_; }
  host::Context& context() const noexcept { return *ctx_; }

  // In blocks, asking `cancel` (null: nothing to ask) between them (ltx25_weight_load.hpp).
  Result<host::Buffer> upload_weights(std::span<const float> values, const std::function<bool()>* cancel = nullptr, const char* site = "") {
    return detail::upload_in_blocks(*ctx_, act_, values, 1, cancel, site);
  }

  Result<host::Buffer> upload_aux(std::span<const float> values) {
    Result<host::Buffer> b = ctx_->allocate(std::max<std::uint64_t>(values.size() * sizeof(float), 1));
    if (!b) return std::move(b).take_error();
    if (Status s = ctx_->upload(*b, 0, encode(DType::F32, values)); !s.ok()) return std::move(s).take_error();
    return std::move(b).value();
  }

  Status ensure_slots(std::uint64_t elements) {
    if (elements <= slot_elements_ && slots_[0]) return {};
    std::array<std::optional<host::Buffer>, kSlots> fresh;
    const std::uint64_t bytes = elements * dtype_size(act_);
    for (std::optional<host::Buffer>& s : fresh) {
      Result<host::Buffer> b = ctx_->allocate(bytes);
      if (!b) {
        Error e = std::move(b).take_error();
        e.message = strf("%s: cannot allocate %llu MiB for an activation buffer (peak tensor of %llu elements): ", label_.c_str(),
                         static_cast<unsigned long long>(bytes >> 20), static_cast<unsigned long long>(elements)) +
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

  Status upload(const host::Buffer& dst, std::span<const float> values) const {
    return ctx_->upload(dst, 0, encode(act_, values));
  }
  Result<std::vector<float>> fetch(const host::Buffer& src, std::uint64_t elements) const {
    std::vector<std::byte> bytes(static_cast<std::size_t>(elements * dtype_size(act_)));
    if (Status s = ctx_->download(src, 0, bytes); !s.ok()) return std::move(s).take_error();
    return decode(act_, bytes);
  }

  // A 3D convolution over `grid` (the tensor [frames, height, width, channels]), pad zeros.
  struct Conv {
    UpscalerGrid grid{};
    std::array<std::uint32_t, 3> kernel{1, 1, 1};
    std::array<std::uint32_t, 3> pad{0, 0, 0};
    std::uint32_t in_channels{0};
    std::uint32_t out_channels{0};
    std::uint32_t groups{1};
    const host::Buffer* weight{nullptr};
    const host::Buffer* bias{nullptr};  // null: no bias
  };

  Status conv(const Conv& c, const host::Buffer& x, const host::Buffer& y) const {
    zethus_op_desc d = host::make_op_desc();
    d.kind = ZETHUS_OP_CONV;
    d.dtype = code(act_);
    d.aux_dtype = code(act_);
    if (c.bias != nullptr) d.flags |= ZETHUS_CONV_BIAS;
    d.channels_in = c.in_channels;
    d.channels_out = c.out_channels;
    d.groups = c.groups;
    const std::array<std::uint32_t, 3> extent{c.grid.frames, c.grid.height, c.grid.width};
    for (std::size_t a = 0; a < 3; ++a) {
      d.extent[a] = extent[a];
      d.kernel[a] = c.kernel[a];
      d.stride[a] = 1;
      d.dilation[a] = 1;
      d.pad_before[a] = c.pad[a];
      d.pad_after[a] = c.pad[a];
    }
    const host::BufferRef refs[4] = {{&x, 0}, {&y, 0}, {c.weight, 0}, {c.bias, 0}};
    return ctx_->op(d, std::span<const host::BufferRef>(refs, c.bias != nullptr ? 4 : 3));
  }

  Status depth_to_space(UpscalerGrid grid, std::array<std::uint32_t, 3> block, bool drop_first, std::uint32_t in_channels,
                        std::uint32_t out_channels, const host::Buffer& x, const host::Buffer& y) const {
    zethus_op_desc d = host::make_op_desc();
    d.kind = ZETHUS_OP_DEPTH_TO_SPACE;
    d.dtype = code(act_);
    if (drop_first) d.flags |= ZETHUS_DEPTH_TO_SPACE_DROP_FIRST;
    d.channels_in = in_channels;
    d.channels_out = out_channels;
    const std::array<std::uint32_t, 3> extent{grid.frames, grid.height, grid.width};
    for (std::size_t a = 0; a < 3; ++a) {
      d.extent[a] = extent[a];
      d.stride[a] = block[a];
      d.kernel[a] = 0;
      d.dilation[a] = 0;
      d.pad_before[a] = 0;
      d.pad_after[a] = 0;
    }
    const host::BufferRef refs[2] = {{&x, 0}, {&y, 0}};
    return ctx_->op(d, refs);
  }

  // y = silu(x * weight[c] + shift[c]) over [rows, cols], the affine parts optional (a SiLU alone with
  // `affine` false). In place allowed.
  Status affine_silu(std::uint64_t rows, std::uint32_t cols, bool affine, bool silu, const host::Buffer* weight,
                     const host::Buffer* shift, const host::Buffer& x, const host::Buffer& y) const {
    zethus_op_desc d = detail::op_desc(ZETHUS_OP_ROW_NORM, act_, rows, cols);
    if (affine) d.aux_dtype = code(DType::F32);  // no tables with the call, no aux type either
    d.flags = 0;
    if (affine) d.flags |= ZETHUS_ROWNORM_WEIGHT | ZETHUS_ROWNORM_SHIFT;
    if (silu) d.flags |= ZETHUS_ROWNORM_SILU;
    const host::BufferRef refs[4] = {{&x, 0}, {&y, 0}, {weight, 0}, {shift, 0}};
    return ctx_->op(d, std::span<const host::BufferRef>(refs, affine ? 4 : 2));
  }

  Status add(std::uint64_t rows, std::uint32_t channels, const host::Buffer& x, const host::Buffer& a, const host::Buffer& y) const {
    zethus_op_desc d = detail::op_desc(ZETHUS_OP_ADD, act_, rows, channels);
    const host::BufferRef refs[3] = {{&x, 0}, {&a, 0}, {&y, 0}};
    return ctx_->op(d, refs);
  }

  Status mul(std::uint64_t rows, std::uint32_t channels, const host::Buffer& x, const host::Buffer& a, const host::Buffer& y) const {
    zethus_op_desc d = detail::op_desc(ZETHUS_OP_MUL, act_, rows, channels);
    const host::BufferRef refs[3] = {{&x, 0}, {&a, 0}, {&y, 0}};
    return ctx_->op(d, refs);
  }

  // GroupNorm over `groups` channel groups of the tensor [grid, channels] in slot `slot`, normalised in place,
  // with the engine's affine (gamma, beta) and optionally a SiLU after it. The statistics come from a grouped
  // convolution whose kernel covers the grid (see the header); only they and the per-channel affine cross to
  // the host. `sq_slot` is scratch of the same size.
  Status group_norm(std::size_t slot_index, UpscalerGrid grid, std::uint32_t channels, std::uint32_t groups,
                    std::span<const float> gamma, std::span<const float> beta, bool silu, std::size_t sq_slot) {
    const std::uint64_t positions = sat_mul(sat_mul(grid.frames, grid.height), grid.width);
    // the square, then the two reductions
    if (Status s = mul(positions, channels, slot(slot_index), slot(slot_index), slot(sq_slot)); !s.ok()) return s;
    if (Status s = ensure_reduction(grid, channels, groups); !s.ok()) return s;
    if (Status s = reduce(slot(slot_index), *red_mean_); !s.ok()) return s;
    if (Status s = reduce(slot(sq_slot), *red_square_); !s.ok()) return s;
    Result<std::vector<float>> means = fetch(*red_mean_, groups);
    if (!means) return std::move(means).take_error();
    Result<std::vector<float>> squares = fetch(*red_square_, groups);
    if (!squares) return std::move(squares).take_error();

    std::vector<float> scale(channels), shift(channels);
    const std::uint32_t per_group = channels / groups;
    for (std::uint32_t g = 0; g < groups; ++g) {
      const double mean = means.value()[g];
      const double var = std::max(static_cast<double>(squares.value()[g]) - mean * mean, 0.0);
      const double inv = 1.0 / std::sqrt(var + kGroupNormEps);
      for (std::uint32_t c = 0; c < per_group; ++c) {
        const std::uint32_t channel = g * per_group + c;
        scale[channel] = static_cast<float>(gamma[channel] * inv);
        shift[channel] = static_cast<float>(beta[channel] - mean * gamma[channel] * inv);
      }
    }
    Result<host::Buffer> scale_buffer = upload_aux(scale);
    if (!scale_buffer) return std::move(scale_buffer).take_error();
    Result<host::Buffer> shift_buffer = upload_aux(shift);
    if (!shift_buffer) return std::move(shift_buffer).take_error();
    return affine_silu(positions, channels, true, silu, &scale_buffer.value(), &shift_buffer.value(), slot(slot_index), slot(slot_index));
  }

 private:
  // The reduction weight (all entries 1 / (channels-per-group * positions)) and the two [groups] outputs,
  // rebuilt when the grid or the channel count changes.
  Status ensure_reduction(UpscalerGrid grid, std::uint32_t channels, std::uint32_t groups) {
    if (red_grid_ == grid && red_channels_ == channels && red_groups_ == groups && red_weight_) return {};
    const std::uint64_t positions = sat_mul(sat_mul(grid.frames, grid.height), grid.width);
    const double each = 1.0 / (static_cast<double>(channels / groups) * static_cast<double>(positions));
    std::vector<float> weight(static_cast<std::size_t>(sat_mul(channels, positions)), static_cast<float>(each));
    Result<host::Buffer> w = upload_weights(weight);
    if (!w) return std::move(w).take_error();
    red_weight_.emplace(std::move(w).value());
    Result<host::Buffer> mean = ctx_->allocate(std::max<std::uint64_t>(groups * dtype_size(act_), 1));
    if (!mean) return std::move(mean).take_error();
    red_mean_.emplace(std::move(mean).value());
    Result<host::Buffer> square = ctx_->allocate(std::max<std::uint64_t>(groups * dtype_size(act_), 1));
    if (!square) return std::move(square).take_error();
    red_square_.emplace(std::move(square).value());
    red_grid_ = grid;
    red_channels_ = channels;
    red_groups_ = groups;
    red_positions_ = positions;
    return {};
  }

  Status reduce(const host::Buffer& x, const host::Buffer& y) const {
    Conv c;
    c.grid = red_grid_;
    c.kernel = {red_grid_.frames, red_grid_.height, red_grid_.width};
    c.in_channels = red_channels_;
    c.out_channels = red_groups_;
    c.groups = red_groups_;
    c.weight = &*red_weight_;
    return conv(c, x, y);
  }

  host::Context* ctx_;
  DType act_;
  std::string label_;
  std::array<std::optional<host::Buffer>, kSlots> slots_;
  std::uint64_t slot_elements_{0};
  std::optional<host::Buffer> red_weight_;
  std::optional<host::Buffer> red_mean_;
  std::optional<host::Buffer> red_square_;
  UpscalerGrid red_grid_{};
  std::uint32_t red_channels_{0};
  std::uint32_t red_groups_{0};
  std::uint64_t red_positions_{0};
};

// ------------------------------------------------------------------------------------------------------------- weights

struct ConvDev {
  std::optional<host::Buffer> weight;
  std::optional<host::Buffer> bias;
};

struct NormDev {
  std::vector<float> gamma;  // host side: the runtime affine is computed from these per use
  std::vector<float> beta;
};

struct BlockDev {
  ConvDev conv1;
  NormDev norm1;
  ConvDev conv2;
  NormDev norm2;
};

class Loader {
 public:
  Loader(Kit& kit, UpscalerWeightSource& source, const std::function<bool()>* cancel) : kit_(kit), source_(source), cancel_(cancel) {}

  // A convolution stored [out, in, taps...] with a bias, uploaded as [out, taps..., in]: asked before it is read, and between the blocks of its permute
  // and of its copy to the device (the read of one tensor is the longest stretch left, 0.1 s at the biggest of the 22B model's).
  Result<ConvDev> conv(const std::string& stem, std::uint32_t in, std::uint32_t out, std::span<const std::uint64_t> shape) {
    if (Status s = detail::ask_weights(cancel_, kLoadSite); !s.ok()) return std::move(s).take_error();
    // A source that holds the tensor in memory as a file does (CheckpointUpscalerSource): the weight goes to the device from the stored bytes, a block of
    // rows at a time, with no tensor-sized copy to float32 and no tensor-sized permuted copy between them (ltx25_weight_load.hpp: upload_permuted_conv).
    Result<std::optional<UpscalerWeightSource::Stored>> held = source_.stored(stem + ".weight", shape);
    if (!held) return std::move(held).take_error();
    if (held.value().has_value()) {
      std::uint64_t held_taps = 1;
      for (std::size_t a = 2; a < shape.size(); ++a) held_taps *= shape[a];
      ConvDev dev;
      Result<host::Buffer> wb = detail::upload_permuted_conv(kit_.context(), kit_.act(), held.value()->dtype, held.value()->bytes, out, in, held_taps,
                                                             cancel_, kLoadSite, 1, detail::weight_block_elements(), &scratch_);
      if (!wb) return std::move(wb).take_error();
      dev.weight.emplace(std::move(wb).value());
      Result<std::vector<float>> bias = source_.tensor(stem + ".bias", std::array<std::uint64_t, 1>{out});
      if (!bias) return std::move(bias).take_error();
      Result<host::Buffer> bb = kit_.upload_weights(std::move(bias).value(), cancel_, kLoadSite);
      if (!bb) return std::move(bb).take_error();
      dev.bias.emplace(std::move(bb).value());
      return dev;
    }
    Result<std::vector<float>> w = source_.tensor(stem + ".weight", shape);
    if (!w) return std::move(w).take_error();
    Result<std::vector<float>> b = source_.tensor(stem + ".bias", std::array<std::uint64_t, 1>{out});
    if (!b) return std::move(b).take_error();
    std::uint64_t taps = 1;
    for (std::size_t a = 2; a < shape.size(); ++a) taps *= shape[a];
    std::vector<float> permuted(w.value().size());
    if (Status s = detail::swap_last_two_axes(w.value(), out, in, taps, permuted, cancel_, kLoadSite); !s.ok()) return std::move(s).take_error();
    ConvDev dev;
    Result<host::Buffer> wb = kit_.upload_weights(permuted, cancel_, kLoadSite);
    if (!wb) return std::move(wb).take_error();
    dev.weight.emplace(std::move(wb).value());
    Result<host::Buffer> bb = kit_.upload_weights(std::move(b).value(), cancel_, kLoadSite);
    if (!bb) return std::move(bb).take_error();
    dev.bias.emplace(std::move(bb).value());
    return dev;
  }

  Result<NormDev> norm(const std::string& stem, std::uint32_t channels) {
    Result<std::vector<float>> gamma = source_.tensor(stem + ".weight", std::array<std::uint64_t, 1>{channels});
    if (!gamma) return std::move(gamma).take_error();
    Result<std::vector<float>> beta = source_.tensor(stem + ".bias", std::array<std::uint64_t, 1>{channels});
    if (!beta) return std::move(beta).take_error();
    return NormDev{std::move(gamma).value(), std::move(beta).value()};
  }

 private:
  Kit& kit_;
  UpscalerWeightSource& source_;
  const std::function<bool()>* cancel_;
  detail::ConvScratch scratch_;  // the two blocks of a convolution's upload, kept from one convolution to the next
};

Status check_dims(const LatentUpscalerDims& d) {
  if (d.in_channels == 0 || d.mid_channels == 0) return make_error(Errc::InvalidArgument, "the upscaler's channels must be at least 1");
  if (d.norm_groups == 0 || d.mid_channels % d.norm_groups != 0) {
    return make_error(Errc::InvalidArgument, strf("the upscaler's %u mid channels do not divide into %u norm groups", d.mid_channels, d.norm_groups));
  }
  if (d.spatial == d.temporal) return make_error(Errc::InvalidArgument, "an upscaler doubles either the frames or the height and width");
  return {};
}

}  // namespace

LatentUpscalerDims ltx25_spatial_upscaler_dims() {
  LatentUpscalerDims d;
  d.mid_channels = 1024;
  d.spatial = true;
  d.temporal = false;
  return d;
}

LatentUpscalerDims ltx25_temporal_upscaler_dims() {
  LatentUpscalerDims d;
  d.mid_channels = 512;
  d.spatial = false;
  d.temporal = true;
  return d;
}

// ------------------------------------------------------------------------------------------------------------- source

namespace {

// The bytes of the checkpoint's tensor `name` when it has exactly `shape` and a type the upscaler reads; the refusals are the source's own.
Result<UpscalerWeightSource::Stored> locate(const SafetensorsFile& file, const std::string& name, std::span<const std::uint64_t> shape) {
  const TensorInfo* info = file.index().find(name);
  if (info == nullptr) return make_error(Errc::NotFound, strf("the upscaler checkpoint has no tensor '%s'", name.c_str()));
  if (info->rank != shape.size()) {
    return make_error(Errc::InvalidArgument, strf("tensor '%s' has rank %u, expected %zu", name.c_str(), info->rank, shape.size()));
  }
  for (std::size_t a = 0; a < shape.size(); ++a) {
    if (info->dims[a] != shape[a]) {
      return make_error(Errc::InvalidArgument, strf("tensor '%s' axis %zu is %llu, expected %llu", name.c_str(), a,
                                                    static_cast<unsigned long long>(info->dims[a]), static_cast<unsigned long long>(shape[a])));
    }
  }
  if (info->dtype != DType::F32 && info->dtype != DType::BF16 && info->dtype != DType::F16) {
    return make_error(Errc::Unsupported, strf("tensor '%s' is %s; the upscaler reads F32, BF16 and F16", name.c_str(), dtype_name(info->dtype)));
  }
  Result<std::span<const std::byte>> bytes = file.tensor_bytes(*info);
  if (!bytes) return std::move(bytes).take_error();
  return UpscalerWeightSource::Stored{info->dtype, bytes.value()};
}

}  // namespace

Result<std::vector<float>> CheckpointUpscalerSource::tensor(const std::string& name, std::span<const std::uint64_t> shape) {
  Result<Stored> found = locate(file_, name, shape);
  if (!found) return std::move(found).take_error();
  return detail::decode_split(found.value().dtype, found.value().bytes);
}

Result<std::optional<UpscalerWeightSource::Stored>> CheckpointUpscalerSource::stored(const std::string& name, std::span<const std::uint64_t> shape) {
  Result<Stored> found = locate(file_, name, shape);
  if (!found) return std::move(found).take_error();
  return std::optional<Stored>{found.value()};
}

// ------------------------------------------------------------------------------------------------------------- upscaler

struct LatentUpscaler::Impl {
  LatentUpscalerDims dims;
  DType activation{DType::BF16};
  Kit kit;
  ConvDev initial;
  NormDev initial_norm;
  std::vector<BlockDev> pre_blocks;
  ConvDev up;
  std::vector<BlockDev> post_blocks;
  ConvDev final;

  Impl(host::Context& context, DType act, std::string label) : activation(act), kit(context, act, std::move(label)) {}
};

LatentUpscaler::LatentUpscaler(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
LatentUpscaler::LatentUpscaler(LatentUpscaler&&) noexcept = default;
LatentUpscaler& LatentUpscaler::operator=(LatentUpscaler&&) noexcept = default;
LatentUpscaler::~LatentUpscaler() = default;

const LatentUpscalerDims& LatentUpscaler::dims() const noexcept { return impl_->dims; }
DType LatentUpscaler::activation() const noexcept { return impl_->activation; }

Result<LatentUpscaler> LatentUpscaler::create(host::Context& context, const LatentUpscalerDims& dims, DType activation, UpscalerWeightSource& weights,
                                              const std::function<bool()>* cancel) {
  if (activation != DType::F32 && activation != DType::BF16) {
    return make_error(Errc::Unsupported, strf("the LTX 2.5 upscalers run in F32 or BF16, not %s", dtype_name(activation)));
  }
  if (Status s = check_dims(dims); !s.ok()) return std::move(s).take_error();

  auto impl = std::make_unique<Impl>(context, activation, "LTX 2.5 latent upscaler");
  impl->dims = dims;
  Loader loader(impl->kit, weights, cancel);
  const std::uint32_t mid = dims.mid_channels;
  const std::uint32_t in = dims.in_channels;
  Result<ConvDev> initial = loader.conv("initial_conv", in, mid, std::array<std::uint64_t, 5>{mid, in, 3, 3, 3});
  if (!initial) return std::move(initial).take_error();
  impl->initial = std::move(initial).value();
  Result<NormDev> initial_norm = loader.norm("initial_norm", mid);
  if (!initial_norm) return std::move(initial_norm).take_error();
  impl->initial_norm = std::move(initial_norm).value();

  const auto blocks = [&](const char* prefix) -> Result<std::vector<BlockDev>> {
    std::vector<BlockDev> out;
    for (std::uint32_t i = 0; i < dims.blocks_per_stage; ++i) {
      const std::string stem = std::string(prefix) + "." + std::to_string(i);
      BlockDev block;
      Result<ConvDev> c1 = loader.conv(stem + ".conv1", mid, mid, std::array<std::uint64_t, 5>{mid, mid, 3, 3, 3});
      if (!c1) return std::move(c1).take_error();
      block.conv1 = std::move(c1).value();
      Result<NormDev> n1 = loader.norm(stem + ".norm1", mid);
      if (!n1) return std::move(n1).take_error();
      block.norm1 = std::move(n1).value();
      Result<ConvDev> c2 = loader.conv(stem + ".conv2", mid, mid, std::array<std::uint64_t, 5>{mid, mid, 3, 3, 3});
      if (!c2) return std::move(c2).take_error();
      block.conv2 = std::move(c2).value();
      Result<NormDev> n2 = loader.norm(stem + ".norm2", mid);
      if (!n2) return std::move(n2).take_error();
      block.norm2 = std::move(n2).value();
      out.push_back(std::move(block));
    }
    return out;
  };
  Result<std::vector<BlockDev>> pre = blocks("res_blocks");
  if (!pre) return std::move(pre).take_error();
  impl->pre_blocks = std::move(pre).value();

  if (dims.spatial) {
    Result<ConvDev> up = loader.conv("upsampler.0", mid, 4 * mid, std::array<std::uint64_t, 4>{4ull * mid, mid, 3, 3});
    if (!up) return std::move(up).take_error();
    impl->up = std::move(up).value();
  } else {
    Result<ConvDev> up = loader.conv("upsampler.0", mid, 2 * mid, std::array<std::uint64_t, 5>{2ull * mid, mid, 3, 3, 3});
    if (!up) return std::move(up).take_error();
    impl->up = std::move(up).value();
  }

  Result<std::vector<BlockDev>> post = blocks("post_upsample_res_blocks");
  if (!post) return std::move(post).take_error();
  impl->post_blocks = std::move(post).value();

  Result<ConvDev> final_conv = loader.conv("final_conv", mid, in, std::array<std::uint64_t, 5>{in, mid, 3, 3, 3});
  if (!final_conv) return std::move(final_conv).take_error();
  impl->final = std::move(final_conv).value();
  return LatentUpscaler(std::move(impl));
}

Result<std::vector<float>> LatentUpscaler::run(std::span<const float> latent, UpscalerGrid grid, const std::function<bool()>* cancel,
                                               double run_ahead_ms) {
  Impl& m = *impl_;
  const LatentUpscalerDims& dims = m.dims;
  if (grid.frames == 0 || grid.height == 0 || grid.width == 0) {
    return make_error(Errc::InvalidArgument, "the upscaler needs a grid of at least 1 x 1 x 1");
  }
  if (dims.temporal && grid.frames < 2) {
    return make_error(Errc::InvalidArgument, "the temporal upscaler needs at least 2 frames (the first upsampled frame is dropped)");
  }
  const std::uint64_t in_elements = grid_elements(grid, dims.in_channels);
  if (latent.size() != in_elements) {
    return make_error(Errc::InvalidArgument, strf("the latent has %zu values; a %u x %u x %u grid of %u channels is %llu", latent.size(),
                                                  grid.frames, grid.height, grid.width, dims.in_channels,
                                                  static_cast<unsigned long long>(in_elements)));
  }
  const UpscalerGrid out_grid = dims.output_grid(grid);
  std::uint64_t peak = grid_elements(grid, dims.mid_channels);
  if (dims.spatial) {
    peak = std::max(peak, grid_elements(grid, 4 * dims.mid_channels));
  } else {
    peak = std::max(peak, grid_elements(grid, 2 * dims.mid_channels));
  }
  peak = std::max(peak, grid_elements(out_grid, dims.mid_channels));
  peak = std::max(peak, grid_elements(out_grid, dims.in_channels));
  if (peak > kMaxElements) {
    return make_error(Errc::LimitExceeded, strf("%s: a peak tensor of %llu elements exceeds the operations' 32-bit indexing (%llu); "
                                                "upscale the clip in pieces",
                                                m.kit.label().c_str(), static_cast<unsigned long long>(peak),
                                                static_cast<unsigned long long>(kMaxElements)));
  }
  if (Status s = m.kit.ensure_slots(peak); !s.ok()) return std::move(s).take_error();

  Kit& kit = m.kit;
  const auto conv3 = [&](const ConvDev& w, UpscalerGrid g, std::uint32_t cin, std::uint32_t cout, std::array<std::uint32_t, 3> kernel,
                         std::array<std::uint32_t, 3> pad, std::size_t from, std::size_t to) {
    Kit::Conv c;
    c.grid = g;
    c.kernel = kernel;
    c.pad = pad;
    c.in_channels = cin;
    c.out_channels = cout;
    c.weight = &*w.weight;
    c.bias = &*w.bias;
    return kit.conv(c, kit.slot(from), kit.slot(to));
  };
  // One residual block from slot `cur`, leaving its result in the other of slots 3 and 5 (the input has to
  // survive until the residual add, so the second convolution never lands on it).
  const auto block = [&](const BlockDev& b, UpscalerGrid g, std::size_t cur) -> Result<std::size_t> {
    const std::uint64_t positions = sat_mul(sat_mul(g.frames, g.height), g.width);
    const std::size_t out = (cur == 3) ? 5 : 3;
    if (Status s = conv3(b.conv1, g, dims.mid_channels, dims.mid_channels, {3, 3, 3}, {1, 1, 1}, cur, 2); !s.ok()) {
      return std::move(s).take_error();
    }
    if (Status s = kit.group_norm(2, g, dims.mid_channels, dims.norm_groups, b.norm1.gamma, b.norm1.beta, true, 4); !s.ok()) {
      return std::move(s).take_error();
    }
    if (Status s = conv3(b.conv2, g, dims.mid_channels, dims.mid_channels, {3, 3, 3}, {1, 1, 1}, 2, out); !s.ok()) {
      return std::move(s).take_error();
    }
    if (Status s = kit.group_norm(out, g, dims.mid_channels, dims.norm_groups, b.norm2.gamma, b.norm2.beta, false, 4); !s.ok()) {
      return std::move(s).take_error();
    }
    if (Status s = kit.add(positions, dims.mid_channels, kit.slot(out), kit.slot(cur), kit.slot(out)); !s.ok()) {
      return std::move(s).take_error();
    }
    if (Status s = kit.affine_silu(positions, dims.mid_channels, false, true, nullptr, nullptr, kit.slot(out), kit.slot(out)); !s.ok()) {
      return std::move(s).take_error();
    }
    return out;
  };

  if (Status s = kit.upload(kit.slot(0), latent); !s.ok()) return std::move(s).take_error();
  // The cancel is asked before every operation and the device is held to a window of queued work.
  host::PacedOps paced(kit.context(), cancel, run_ahead_ms, kPollSite);
  if (Status s = conv3(m.initial, grid, dims.in_channels, dims.mid_channels, {3, 3, 3}, {1, 1, 1}, 0, 1); !s.ok()) {
    return std::move(s).take_error();
  }
  std::size_t cur = 1;
  if (Status s = kit.group_norm(cur, grid, dims.mid_channels, dims.norm_groups, m.initial_norm.gamma, m.initial_norm.beta, true, 4);
      !s.ok()) {
    return std::move(s).take_error();
  }
  for (const BlockDev& b : m.pre_blocks) {
    Result<std::size_t> next = block(b, grid, cur);
    if (!next) return std::move(next).take_error();
    cur = next.value();
  }
  if (dims.spatial) {
    if (Status s = conv3(m.up, grid, dims.mid_channels, 4 * dims.mid_channels, {1, 3, 3}, {0, 1, 1}, cur, 2); !s.ok()) {
      return std::move(s).take_error();
    }
    if (Status s = kit.depth_to_space(grid, {1, 2, 2}, false, 4 * dims.mid_channels, dims.mid_channels, kit.slot(2), kit.slot(3)); !s.ok()) {
      return std::move(s).take_error();
    }
  } else {
    if (Status s = conv3(m.up, grid, dims.mid_channels, 2 * dims.mid_channels, {3, 3, 3}, {1, 1, 1}, cur, 2); !s.ok()) {
      return std::move(s).take_error();
    }
    if (Status s = kit.depth_to_space(grid, {2, 1, 1}, true, 2 * dims.mid_channels, dims.mid_channels, kit.slot(2), kit.slot(3)); !s.ok()) {
      return std::move(s).take_error();
    }
  }
  cur = 3;
  for (const BlockDev& b : m.post_blocks) {
    Result<std::size_t> next = block(b, out_grid, cur);
    if (!next) return std::move(next).take_error();
    cur = next.value();
  }
  const std::size_t done = (cur == 0) ? 1 : 0;
  if (Status s = conv3(m.final, out_grid, dims.mid_channels, dims.in_channels, {3, 3, 3}, {1, 1, 1}, cur, done); !s.ok()) {
    return std::move(s).take_error();
  }
  return kit.fetch(kit.slot(done), grid_elements(out_grid, dims.in_channels));
}

}  // namespace zethus::ltx25
