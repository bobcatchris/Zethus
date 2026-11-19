#include "zethus/core/ltx25_vocoder.hpp"

#include <algorithm>
#include <chrono>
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

constexpr const char* kPollSite = "inside the vocoder";  // where the run asks whether the job was cancelled (poll_site.hpp)
constexpr const char* kLoadSite = "while the vocoder's weights load";  // and where the create does
constexpr std::uint64_t kMaxElements = (std::uint64_t{1} << 31) - 1;
constexpr float kSnakeEps = 1e-9F;  // the engine's SnakeBeta epsilon, inside the reciprocal

double seconds_since(std::chrono::steady_clock::time_point start) noexcept {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

std::uint64_t sat_mul(std::uint64_t a, std::uint64_t b) noexcept {
  if (a == 0 || b == 0) return 0;
  if (a > std::numeric_limits<std::uint64_t>::max() / b) return std::numeric_limits<std::uint64_t>::max();
  return a * b;
}

// ------------------------------------------------------------------------------------------------------------------ kit

// The device side of the vocoder: the context, the activation type, the weights uploaded so far and the activation
// buffers a generator rotates through. Modeled on the decoders' kit (ltx25_vae_kit.hpp) with the transposed
// convolution and the pointwise operations of ABI 1.3. Not thread safe.
class Kit {
 public:
  static constexpr std::size_t kSlots = 8;

  Kit(host::Context& context, DType activation, std::string label) : ctx_(&context), act_(activation), label_(std::move(label)) {}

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

  // A 1D convolution over `length` positions (the tensor [1, 1, length, channels]); y is distinct from x.
  struct Conv1d {
    std::uint32_t length{0};
    std::uint32_t in_channels{0};
    std::uint32_t out_channels{0};
    std::uint32_t kernel{1};
    std::uint32_t stride{1};
    std::uint32_t dilation{1};
    std::uint32_t pad_before{0};
    std::uint32_t pad_after{0};
    std::uint32_t groups{1};
    bool replicate{false};  // the time axis repeats its edge elements outside the input
    bool transposed{false};
    const host::Buffer* weight{nullptr};
    const host::Buffer* bias{nullptr};  // null: no bias
  };

  Status conv1d(const Conv1d& c, const host::Buffer& x, const host::Buffer& y) const {
    zethus_op_desc d = host::make_op_desc();
    d.kind = c.transposed ? ZETHUS_OP_CONV_TRANSPOSE : ZETHUS_OP_CONV;
    d.dtype = code(act_);
    d.aux_dtype = code(act_);
    d.flags = 0;
    if (c.bias != nullptr) d.flags |= c.transposed ? ZETHUS_CONV_TRANSPOSE_BIAS : ZETHUS_CONV_BIAS;
    if (c.replicate) d.flags |= c.transposed ? ZETHUS_CONV_TRANSPOSE_REPLICATE_AXIS2 : ZETHUS_CONV_REPLICATE_AXIS2;
    d.channels_in = c.in_channels;
    d.channels_out = c.out_channels;
    d.groups = c.groups;
    d.extent[0] = 1;
    d.extent[1] = 1;
    d.extent[2] = c.length;
    d.kernel[0] = 1;
    d.kernel[1] = 1;
    d.kernel[2] = c.kernel;
    d.stride[0] = 1;
    d.stride[1] = 1;
    d.stride[2] = c.stride;
    d.dilation[0] = 1;
    d.dilation[1] = 1;
    d.dilation[2] = c.dilation;
    d.pad_before[0] = 0;
    d.pad_before[1] = 0;
    d.pad_before[2] = c.pad_before;
    d.pad_after[0] = 0;
    d.pad_after[1] = 0;
    d.pad_after[2] = c.pad_after;
    const host::BufferRef refs[4] = {{&x, 0}, {&y, 0}, {c.weight, 0}, {c.bias, 0}};
    return ctx_->op(d, std::span<const host::BufferRef>(refs, c.bias != nullptr ? 4 : 3));
  }

  // A convolution whose input has `batch` independent rows along axis 0 (the two stereo channels of the STFT):
  // extent [batch, 1, length, 1], a kernel of `kernel` taps along the length, no groups.
  Status conv_rows(std::uint32_t batch, std::uint32_t length, std::uint32_t out_channels, std::uint32_t kernel, std::uint32_t stride,
                   std::uint32_t pad_before, const host::Buffer& weight, const host::Buffer& x, const host::Buffer& y) const {
    zethus_op_desc d = host::make_op_desc();
    d.kind = ZETHUS_OP_CONV;
    d.dtype = code(act_);
    d.aux_dtype = code(act_);
    d.channels_in = 1;
    d.channels_out = out_channels;
    d.groups = 1;
    d.extent[0] = batch;
    d.extent[1] = 1;
    d.extent[2] = length;
    d.kernel[0] = 1;
    d.kernel[1] = 1;
    d.kernel[2] = kernel;
    d.stride[0] = 1;
    d.stride[1] = 1;
    d.stride[2] = stride;
    d.dilation[0] = 1;
    d.dilation[1] = 1;
    d.dilation[2] = 1;
    d.pad_before[0] = 0;
    d.pad_before[1] = 0;
    d.pad_before[2] = pad_before;
    d.pad_after[0] = 0;
    d.pad_after[1] = 0;
    d.pad_after[2] = 0;
    const host::BufferRef refs[3] = {{&x, 0}, {&y, 0}, {&weight, 0}};
    return ctx_->op(d, refs);
  }

  Status snake(std::uint64_t rows, std::uint32_t channels, const host::Buffer& alpha, const host::Buffer& beta, const host::Buffer& x,
               const host::Buffer& y) const {
    zethus_op_desc d = detail::op_desc(ZETHUS_OP_SNAKE, act_, rows, channels);
    d.aux_dtype = code(DType::F32);
    const host::BufferRef refs[4] = {{&x, 0}, {&y, 0}, {&alpha, 0}, {&beta, 0}};
    return ctx_->op(d, refs);
  }

  Status clamp_op(std::uint64_t rows, std::uint32_t channels, float lo, float hi, const host::Buffer& x, const host::Buffer& y) const {
    zethus_op_desc d = detail::op_desc(ZETHUS_OP_CLAMP, act_, rows, channels);
    d.eps = static_cast<double>(lo);
    d.scalar = static_cast<double>(hi);
    const host::BufferRef refs[2] = {{&x, 0}, {&y, 0}};
    return ctx_->op(d, refs);
  }

  Status add(std::uint64_t rows, std::uint32_t channels, const host::Buffer& x, const host::Buffer& a, const host::Buffer& y) const {
    zethus_op_desc d = detail::op_desc(ZETHUS_OP_ADD, act_, rows, channels);
    const host::BufferRef refs[3] = {{&x, 0}, {&a, 0}, {&y, 0}};
    return ctx_->op(d, refs);
  }

 private:
  host::Context* ctx_;
  DType act_;
  std::string label_;
  std::array<std::optional<host::Buffer>, kSlots> slots_;
  std::uint64_t slot_elements_{0};
};

// ------------------------------------------------------------------------------------------------------------- weights

struct ConvDev {
  std::optional<host::Buffer> weight;
  std::optional<host::Buffer> bias;
};

// One anti-aliased activation: the depthwise up and down filters and the snake's two per-channel vectors, the
// factors already folded in (the upsample times its ratio, alpha exponentiated, beta inverted).
struct ActDev {
  std::optional<host::Buffer> up_weight;    // [channels * kernel], depthwise
  std::optional<host::Buffer> down_weight;  // [channels * kernel], depthwise
  std::optional<host::Buffer> alpha;        // [channels], float32
  std::optional<host::Buffer> beta;         // [channels], float32
  std::uint32_t kernel{12};
};

struct BlockDev {
  std::array<ConvDev, 3> convs1;
  std::array<ConvDev, 3> convs2;
  std::array<ActDev, 3> acts1;
  std::array<ActDev, 3> acts2;
};

struct StageDev {
  ConvDev up;
  std::vector<BlockDev> blocks;  // one per resblock kernel
  std::optional<host::Buffer> mean_scale;  // depthwise 1x1 weight, every tap 1 / blocks
};

struct GeneratorDev {
  ConvDev pre;
  std::vector<StageDev> stages;
  ActDev act_post;
  ConvDev post;
};

class Loader {
 public:
  Loader(Kit& kit, VocoderWeightSource& source, const std::function<bool()>* cancel) : kit_(kit), source_(source), cancel_(cancel) {}

  // Computed weights (the stage mean's scale) that are no checkpoint tensor.
  Result<host::Buffer> upload(std::span<const float> values) { return kit_.upload_weights(values, cancel_, kLoadSite); }

  // A convolution stored [out, in, k] with a bias, uploaded in the operation's layout: asked before it is read, and between the blocks of its permute and
  // of its copy to the device.
  Result<ConvDev> conv(const std::string& stem, std::uint32_t in, std::uint32_t out, std::uint32_t k) {
    if (Status s = detail::ask_weights(cancel_, kLoadSite); !s.ok()) return std::move(s).take_error();
    Result<std::vector<float>> w = source_.tensor(stem + ".weight", std::array<std::uint64_t, 3>{out, in, k});
    if (!w) return std::move(w).take_error();
    Result<std::vector<float>> b = source_.tensor(stem + ".bias", std::array<std::uint64_t, 1>{out});
    if (!b) return std::move(b).take_error();
    std::vector<float> weight(w.value().size());
    if (Status s = detail::swap_last_two_axes(w.value(), out, in, k, weight, cancel_, kLoadSite); !s.ok()) return std::move(s).take_error();
    std::vector<float> bias = std::move(b).value();
    ConvDev dev;
    Result<host::Buffer> wb = kit_.upload_weights(weight, cancel_, kLoadSite);
    if (!wb) return std::move(wb).take_error();
    dev.weight.emplace(std::move(wb).value());
    Result<host::Buffer> bb = kit_.upload_weights(bias, cancel_, kLoadSite);
    if (!bb) return std::move(bb).take_error();
    dev.bias.emplace(std::move(bb).value());
    return dev;
  }

  // A transposed convolution stored [in, out, k] with a bias, uploaded as [in, k, out].
  Result<ConvDev> transpose(const std::string& stem, std::uint32_t in, std::uint32_t out, std::uint32_t k) {
    if (Status s = detail::ask_weights(cancel_, kLoadSite); !s.ok()) return std::move(s).take_error();
    Result<std::vector<float>> w = source_.tensor(stem + ".weight", std::array<std::uint64_t, 3>{in, out, k});
    if (!w) return std::move(w).take_error();
    Result<std::vector<float>> b = source_.tensor(stem + ".bias", std::array<std::uint64_t, 1>{out});
    if (!b) return std::move(b).take_error();
    std::vector<float> weight(w.value().size());
    if (Status s = detail::swap_last_two_axes(w.value(), in, out, k, weight, cancel_, kLoadSite); !s.ok()) return std::move(s).take_error();
    ConvDev dev;
    Result<host::Buffer> wb = kit_.upload_weights(weight, cancel_, kLoadSite);
    if (!wb) return std::move(wb).take_error();
    dev.weight.emplace(std::move(wb).value());
    Result<host::Buffer> bb = kit_.upload_weights(std::move(b).value(), cancel_, kLoadSite);
    if (!bb) return std::move(bb).take_error();
    dev.bias.emplace(std::move(bb).value());
    return dev;
  }

  // A convolution without a bias (the final layer of a checkpoint with use_bias_at_final off).
  Result<ConvDev> conv_no_bias(const std::string& stem, std::uint32_t in, std::uint32_t out, std::uint32_t k) {
    if (Status s = detail::ask_weights(cancel_, kLoadSite); !s.ok()) return std::move(s).take_error();
    Result<std::vector<float>> w = source_.tensor(stem + ".weight", std::array<std::uint64_t, 3>{out, in, k});
    if (!w) return std::move(w).take_error();
    std::vector<float> weight(w.value().size());
    if (Status s = detail::swap_last_two_axes(w.value(), out, in, k, weight, cancel_, kLoadSite); !s.ok()) return std::move(s).take_error();
    ConvDev dev;
    Result<host::Buffer> wb = kit_.upload_weights(weight, cancel_, kLoadSite);
    if (!wb) return std::move(wb).take_error();
    dev.weight.emplace(std::move(wb).value());
    return dev;
  }

  // The anti-aliased activation at `stem` ("...acts1.0", "...act_post"): filters [1, 1, K] and the snake's
  // log-scale alpha and beta of `channels` channels.
  Result<ActDev> activation(const std::string& stem, std::uint32_t channels, std::uint32_t kernel) {
    if (Status s = detail::ask_weights(cancel_, kLoadSite); !s.ok()) return std::move(s).take_error();
    Result<std::vector<float>> up = source_.tensor(stem + ".upsample.filter", std::array<std::uint64_t, 3>{1, 1, kernel});
    if (!up) return std::move(up).take_error();
    Result<std::vector<float>> down = source_.tensor(stem + ".downsample.lowpass.filter", std::array<std::uint64_t, 3>{1, 1, kernel});
    if (!down) return std::move(down).take_error();
    Result<std::vector<float>> alpha_log = source_.tensor(stem + ".act.alpha", std::array<std::uint64_t, 1>{channels});
    if (!alpha_log) return std::move(alpha_log).take_error();
    Result<std::vector<float>> beta_log = source_.tensor(stem + ".act.beta", std::array<std::uint64_t, 1>{channels});
    if (!beta_log) return std::move(beta_log).take_error();

    ActDev dev;
    dev.kernel = kernel;
    // The engine multiplies the upsample's result by its ratio (2); the factor folds into the filter. The down
    // filter is used as stored.
    std::vector<float> up_w(static_cast<std::size_t>(channels) * kernel), down_w(static_cast<std::size_t>(channels) * kernel);
    for (std::uint32_t c = 0; c < channels; ++c) {
      for (std::uint32_t t = 0; t < kernel; ++t) {
        up_w[static_cast<std::size_t>(c) * kernel + t] = up.value()[t] * 2.0F;
        down_w[static_cast<std::size_t>(c) * kernel + t] = down.value()[t];
      }
    }
    Result<host::Buffer> ub = kit_.upload_weights(up_w);
    if (!ub) return std::move(ub).take_error();
    dev.up_weight.emplace(std::move(ub).value());
    Result<host::Buffer> db = kit_.upload_weights(down_w);
    if (!db) return std::move(db).take_error();
    dev.down_weight.emplace(std::move(db).value());
    std::vector<float> alpha(channels), beta(channels);
    for (std::uint32_t c = 0; c < channels; ++c) {
      alpha[c] = std::exp(alpha_log.value()[c]);
      beta[c] = 1.0F / (std::exp(beta_log.value()[c]) + kSnakeEps);
    }
    Result<host::Buffer> ab = kit_.upload_aux(alpha);
    if (!ab) return std::move(ab).take_error();
    dev.alpha.emplace(std::move(ab).value());
    Result<host::Buffer> bb = kit_.upload_aux(beta);
    if (!bb) return std::move(bb).take_error();
    dev.beta.emplace(std::move(bb).value());
    return dev;
  }

 private:
  Kit& kit_;
  VocoderWeightSource& source_;
  const std::function<bool()>* cancel_;
};

Status check_dims(const BigVganDims& d, const char* who) {
  if (d.in_channels == 0 || d.initial_channel == 0 || d.out_channels == 0) return make_error(Errc::InvalidArgument, strf("%s: channels must be at least 1", who));
  if (d.upsample_rates.empty() || d.upsample_rates.size() != d.upsample_kernels.size()) {
    return make_error(Errc::InvalidArgument, strf("%s: upsample rates and kernels disagree", who));
  }
  if (d.stages() >= 32 || (d.initial_channel & ((1u << d.stages()) - 1)) != 0) {
    return make_error(Errc::InvalidArgument, strf("%s: the initial channel %u does not halve exactly over %u stages", who, d.initial_channel, d.stages()));
  }
  for (std::uint32_t r : d.upsample_rates) {
    if (r == 0) return make_error(Errc::InvalidArgument, strf("%s: an upsample rate of 0", who));
  }
  if (d.resblock_kernels.empty() || d.resblock_dilations.size() != d.resblock_kernels.size()) {
    return make_error(Errc::InvalidArgument, strf("%s: resblock kernels and dilations disagree", who));
  }
  for (std::uint32_t k : d.resblock_kernels) {
    if (k == 0 || k % 2 == 0) return make_error(Errc::InvalidArgument, strf("%s: a resblock kernel of %u (odd, at least 1)", who, k));
  }
  return {};
}

Result<GeneratorDev> load_generator(Loader& loader, const std::string& prefix, const BigVganDims& d, std::uint32_t antialias_kernel) {
  GeneratorDev g;
  const std::uint32_t stages = d.stages();
  Result<ConvDev> pre = loader.conv(prefix + ".conv_pre", d.in_channels, d.initial_channel, 7);
  if (!pre) return std::move(pre).take_error();
  g.pre = std::move(pre).value();
  for (std::uint32_t i = 0; i < stages; ++i) {
    const std::uint32_t cin = d.initial_channel >> i;
    const std::uint32_t cout = d.initial_channel >> (i + 1);
    StageDev stage;
    Result<ConvDev> up = loader.transpose(prefix + ".ups." + std::to_string(i), cin, cout, d.upsample_kernels[i]);
    if (!up) return std::move(up).take_error();
    stage.up = std::move(up).value();
    for (std::size_t j = 0; j < d.resblock_kernels.size(); ++j) {
      const std::uint32_t k = d.resblock_kernels[j];
      const std::string stem = prefix + ".resblocks." + std::to_string(i * d.resblock_kernels.size() + j);
      BlockDev block;
      for (std::size_t p = 0; p < 3; ++p) {
        const std::string pair = std::to_string(p);
        Result<ConvDev> c1 = loader.conv(stem + ".convs1." + pair, cout, cout, k);
        if (!c1) return std::move(c1).take_error();
        block.convs1[p] = std::move(c1).value();
        Result<ConvDev> c2 = loader.conv(stem + ".convs2." + pair, cout, cout, k);
        if (!c2) return std::move(c2).take_error();
        block.convs2[p] = std::move(c2).value();
        Result<ActDev> a1 = loader.activation(stem + ".acts1." + pair, cout, antialias_kernel);
        if (!a1) return std::move(a1).take_error();
        block.acts1[p] = std::move(a1).value();
        Result<ActDev> a2 = loader.activation(stem + ".acts2." + pair, cout, antialias_kernel);
        if (!a2) return std::move(a2).take_error();
        block.acts2[p] = std::move(a2).value();
      }
      stage.blocks.push_back(std::move(block));
    }
    {
      const std::vector<float> scale(cout, 1.0F / static_cast<float>(d.resblock_kernels.size()));
      Result<host::Buffer> sb = loader.upload(scale);
      if (!sb) return std::move(sb).take_error();
      stage.mean_scale.emplace(std::move(sb).value());
    }
    g.stages.push_back(std::move(stage));
  }
  Result<ActDev> post_act = loader.activation(prefix + ".act_post", d.final_channel(), antialias_kernel);
  if (!post_act) return std::move(post_act).take_error();
  g.act_post = std::move(post_act).value();
  if (d.bias_at_final) {
    Result<ConvDev> post = loader.conv(prefix + ".conv_post", d.final_channel(), d.out_channels, 7);
    if (!post) return std::move(post).take_error();
    g.post = std::move(post).value();
  } else {
    Result<ConvDev> post = loader.conv_no_bias(prefix + ".conv_post", d.final_channel(), d.out_channels, 7);
    if (!post) return std::move(post).take_error();
    g.post = std::move(post).value();
  }
  return g;
}

// Runs one anti-aliased activation in place-ish: x [length, channels] in slot `in`, result in slot `out`, the
// upsampled intermediate in slot `tmp` (all three distinct). Length is preserved.
Status run_activation(Kit& kit, const ActDev& act, std::uint32_t length, std::uint32_t channels, const host::Buffer& in,
                      const host::Buffer& out, const host::Buffer& tmp) {
  Kit::Conv1d up;
  up.length = length;
  up.in_channels = channels;
  up.out_channels = channels;
  up.kernel = act.kernel;
  up.stride = 2;
  up.pad_before = 5;  // (kernel / ratio - 1) on each side, the composition the ABI's crops describe
  up.pad_after = 5;
  up.groups = channels;
  up.replicate = true;
  up.transposed = true;
  up.weight = &*act.up_weight;
  if (Status s = kit.conv1d(up, in, tmp); !s.ok()) return s;
  if (Status s = kit.snake(2ull * length, channels, *act.alpha, *act.beta, tmp, tmp); !s.ok()) return s;
  Kit::Conv1d down;
  down.length = 2u * length;
  down.in_channels = channels;
  down.out_channels = channels;
  down.kernel = act.kernel;
  down.stride = 2;
  down.pad_before = 5;  // the low-pass filter's left pad (kernel/2 - 1); the right pad is kernel/2
  down.pad_after = 6;
  down.groups = channels;
  down.replicate = true;
  down.weight = &*act.down_weight;
  return kit.conv1d(down, tmp, out);
}

// One residual block including its residual adds (the engine's per-pair x = x + xt); `out` holds the whole
// block output, ready for the stage's mean. Slots: in, out and four temporaries. The pair input has to
// survive until its residual add, so the running value lives in `in` and then t4, a buffer nothing else in
// the pair writes: t2 is each activation's intermediate and the pair's xt, t1 the activations' other side,
// t3 the first convolution's output.
Status run_block_xt(Kit& kit, const BlockDev& block, const BigVganDims& dims, std::size_t block_index, std::uint32_t length,
                    std::uint32_t channels, const host::Buffer& in, const host::Buffer& out, const host::Buffer& t1, const host::Buffer& t2,
                    const host::Buffer& t3, const host::Buffer& t4) {
  const std::uint32_t k = dims.resblock_kernels[block_index];
  const std::array<std::uint32_t, 3>& dilations = dims.resblock_dilations[block_index];
  const host::Buffer* cur = &in;
  for (std::size_t p = 0; p < 3; ++p) {
    if (Status s = run_activation(kit, block.acts1[p], length, channels, *cur, t1, t2); !s.ok()) return s;
    Kit::Conv1d c1;
    c1.length = length;
    c1.in_channels = channels;
    c1.out_channels = channels;
    c1.kernel = k;
    c1.dilation = dilations[p];
    c1.pad_before = c1.pad_after = dilations[p] * (k - 1) / 2;
    c1.weight = &*block.convs1[p].weight;
    c1.bias = &*block.convs1[p].bias;
    if (Status s = kit.conv1d(c1, t1, t3); !s.ok()) return s;
    if (Status s = run_activation(kit, block.acts2[p], length, channels, t3, t1, t2); !s.ok()) return s;
    Kit::Conv1d c2;
    c2.length = length;
    c2.in_channels = channels;
    c2.out_channels = channels;
    c2.kernel = k;
    c2.pad_before = c2.pad_after = (k - 1) / 2;
    c2.weight = &*block.convs2[p].weight;
    c2.bias = &*block.convs2[p].bias;
    if (Status s = kit.conv1d(c2, t1, t2); !s.ok()) return s;
    const host::Buffer& dst = (p == 2) ? out : t4;
    if (Status s = kit.add(length, channels, *cur, t2, dst); !s.ok()) return s;
    cur = &dst;
  }
  return {};
}

// One generator: the input [length, in_channels] sits in slot `in_slot`; the result [length * factor, 2] is left
// in the returned slot. `slots` are the kit's, already sized.
Result<std::size_t> run_generator(Kit& kit, const GeneratorDev& g, const BigVganDims& dims, std::size_t in_slot, std::uint32_t length) {
  // Slot plan: 0/1 ping-pong for the stream, 2 = stage accumulator, 3 = one block's output and then the mean,
  // 4..7 block temporaries.
  Kit::Conv1d pre;
  pre.length = length;
  pre.in_channels = dims.in_channels;
  pre.out_channels = dims.initial_channel;
  pre.kernel = 7;
  pre.pad_before = pre.pad_after = 3;
  pre.weight = &*g.pre.weight;
  pre.bias = &*g.pre.bias;
  std::size_t cur = 1 - in_slot;
  if (Status s = kit.conv1d(pre, kit.slot(in_slot), kit.slot(cur)); !s.ok()) return std::move(s).take_error();
  std::uint32_t len = length;
  std::uint32_t ch = dims.initial_channel;
  for (std::size_t i = 0; i < g.stages.size(); ++i) {
    const StageDev& stage = g.stages[i];
    const std::uint32_t out_ch = ch / 2;
    const std::uint32_t out_len = len * dims.upsample_rates[i];
    Kit::Conv1d up;
    up.length = len;
    up.in_channels = ch;
    up.out_channels = out_ch;
    up.kernel = dims.upsample_kernels[i];
    up.stride = dims.upsample_rates[i];
    up.pad_before = up.pad_after = (dims.upsample_kernels[i] - dims.upsample_rates[i]) / 2;
    up.transposed = true;
    up.weight = &*stage.up.weight;
    up.bias = &*stage.up.bias;
    const std::size_t y = (cur == 0) ? 1 : 0;  // cur is 0, 1 or the mean's slot 3
    if (Status s = kit.conv1d(up, kit.slot(cur), kit.slot(y)); !s.ok()) return std::move(s).take_error();
    // acc = block_0(y), then acc += block_j(y); the stage's result is acc scaled by 1 / blocks.
    for (std::size_t j = 0; j < stage.blocks.size(); ++j) {
      const std::size_t xt_slot = (j == 0) ? 2 : 3;
      if (Status s = run_block_xt(kit, stage.blocks[j], dims, j, out_len, out_ch, kit.slot(y), kit.slot(xt_slot), kit.slot(4), kit.slot(5),
                                  kit.slot(6), kit.slot(7));
          !s.ok()) {
        return std::move(s).take_error();
      }
      if (j > 0) {
        if (Status s = kit.add(out_len, out_ch, kit.slot(2), kit.slot(3), kit.slot(2)); !s.ok()) return std::move(s).take_error();
      }
    }
    Kit::Conv1d mean;
    mean.length = out_len;
    mean.in_channels = out_ch;
    mean.out_channels = out_ch;
    mean.kernel = 1;
    mean.groups = out_ch;
    mean.weight = &*stage.mean_scale;
    if (Status s = kit.conv1d(mean, kit.slot(2), kit.slot(3)); !s.ok()) return std::move(s).take_error();
    cur = 3;
    len = out_len;
    ch = out_ch;
  }
  const std::size_t other = (cur == 0) ? 1 : 0;
  if (Status s = run_activation(kit, g.act_post, len, ch, kit.slot(cur), kit.slot(other), kit.slot(2)); !s.ok()) {
    return std::move(s).take_error();
  }
  cur = other;
  Kit::Conv1d post;
  post.length = len;
  post.in_channels = ch;
  post.out_channels = dims.out_channels;
  post.kernel = 7;
  post.pad_before = post.pad_after = 3;
  post.weight = &*g.post.weight;
  post.bias = g.post.bias ? &*g.post.bias : nullptr;
  const std::size_t done = 1 - cur;
  if (Status s = kit.conv1d(post, kit.slot(cur), kit.slot(done)); !s.ok()) return std::move(s).take_error();
  cur = done;
  if (dims.apply_final_activation) {
    if (dims.tanh_at_final) {
      return make_error(Errc::Unsupported, strf("%s: a tanh final activation is not implemented (this family's vocoder clamps)", kit.label().c_str()));
    }
    if (Status s = kit.clamp_op(len, dims.out_channels, -1.0F, 1.0F, kit.slot(cur), kit.slot(cur)); !s.ok()) return std::move(s).take_error();
  }
  return cur;
}

// The largest activation tensor (in elements) a run of `frames` mel frames makes, anti-alias intermediates
// included, so the slots are allocated once.
std::uint64_t peak_elements(const VocoderDims& dims, std::uint32_t frames) {
  std::uint64_t peak = 0;
  const auto gen = [&](const BigVganDims& d, std::uint64_t len) {
    peak = std::max(peak, sat_mul(len, d.in_channels));
    std::uint64_t ch = d.initial_channel;
    peak = std::max(peak, sat_mul(len, ch));
    for (std::size_t i = 0; i < d.upsample_rates.size(); ++i) {
      len *= d.upsample_rates[i];
      ch /= 2;
      peak = std::max(peak, sat_mul(2, sat_mul(len, ch)));  // the anti-aliased activations double the length
    }
    peak = std::max(peak, sat_mul(len, d.out_channels));
    return len;
  };
  const std::uint64_t base_len = gen(dims.base, frames);
  const std::uint64_t padded = (base_len + dims.stft_hop - 1) / dims.stft_hop * dims.stft_hop;
  peak = std::max(peak, sat_mul(padded, 2));                                            // the resampler's input
  peak = std::max(peak, gen(dims.bwe, padded / dims.stft_hop));                         // the BWE generator
  peak = std::max(peak, sat_mul(base_len * (dims.output_sample_rate / dims.input_sample_rate), 2));
  return peak;
}

// The hann-windowed sinc filter of the engine's resampler (UpSample1d with window_type "hann"), ratio 3: the
// values torch computes at construction, in double here and rounded once to float32.
std::vector<float> hann_resample_filter(std::uint32_t ratio) {
  const double rolloff = 0.99;
  const double lowpass_width = 6.0;
  const std::uint32_t width = static_cast<std::uint32_t>(std::ceil(lowpass_width / rolloff));
  const std::uint32_t kernel = 2 * width * ratio + 1;
  std::vector<float> filter(kernel);
  for (std::uint32_t n = 0; n < kernel; ++n) {
    const double t = (static_cast<double>(n) / static_cast<double>(ratio) - static_cast<double>(width)) * rolloff;
    const double clamped = std::clamp(t, -lowpass_width, lowpass_width);
    const double window = std::pow(std::cos(clamped * 3.141592653589793 / lowpass_width / 2.0), 2.0);
    const double sinc = t == 0.0 ? 1.0 : std::sin(3.141592653589793 * t) / (3.141592653589793 * t);
    filter[n] = static_cast<float>(sinc * window * rolloff / static_cast<double>(ratio) * static_cast<double>(ratio));
  }
  return filter;
}

}  // namespace

VocoderDims ltx25_vocoder_dims() {
  VocoderDims d;
  d.base.initial_channel = 1536;
  d.base.upsample_rates = {5, 2, 2, 2, 2, 2};
  d.base.upsample_kernels = {11, 4, 4, 4, 4, 4};
  d.bwe.initial_channel = 512;
  d.bwe.upsample_rates = {6, 5, 2, 2, 2};
  d.bwe.upsample_kernels = {12, 11, 4, 4, 4};
  d.bwe.apply_final_activation = false;
  return d;
}

// ------------------------------------------------------------------------------------------------------------- source

Result<std::vector<float>> CheckpointVocoderSource::tensor(const std::string& name, std::span<const std::uint64_t> shape) {
  const std::string key = "vocoder." + name;
  const TensorInfo* info = file_.index().find(key);
  if (info == nullptr) return make_error(Errc::NotFound, strf("the vocoder checkpoint has no tensor '%s'", key.c_str()));
  if (info->rank != shape.size()) {
    return make_error(Errc::InvalidArgument, strf("tensor '%s' has rank %u, expected %zu", key.c_str(), info->rank, shape.size()));
  }
  for (std::size_t a = 0; a < shape.size(); ++a) {
    if (info->dims[a] != shape[a]) {
      return make_error(Errc::InvalidArgument, strf("tensor '%s' axis %zu is %llu, expected %llu", key.c_str(), a,
                                                    static_cast<unsigned long long>(info->dims[a]), static_cast<unsigned long long>(shape[a])));
    }
  }
  if (info->dtype != DType::F32 && info->dtype != DType::BF16 && info->dtype != DType::F16) {
    return make_error(Errc::Unsupported, strf("tensor '%s' is %s; the vocoder reads F32, BF16 and F16", key.c_str(), dtype_name(info->dtype)));
  }
  Result<std::span<const std::byte>> bytes = file_.tensor_bytes(*info);
  if (!bytes) return std::move(bytes).take_error();
  return detail::decode_split(info->dtype, bytes.value());
}

// ------------------------------------------------------------------------------------------------------------- vocoder

struct Ltx25Vocoder::Impl {
  VocoderDims dims;
  DType activation{DType::BF16};
  Kit kit;
  GeneratorDev base;
  GeneratorDev bwe;
  std::optional<host::Buffer> stft_weight;   // [freqs * 2, filter] in the CONV layout
  std::vector<float> mel_basis;              // [mel_bins, freqs], host side
  std::optional<host::Buffer> resample_weight;  // depthwise [2 * kernel]
  std::uint32_t resample_kernel{0};
  std::uint32_t resample_pad_before{0};
  std::uint32_t resample_pad_after{0};

  Impl(host::Context& context, DType act, std::string label) : activation(act), kit(context, act, std::move(label)) {}
};

Ltx25Vocoder::Ltx25Vocoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Ltx25Vocoder::Ltx25Vocoder(Ltx25Vocoder&&) noexcept = default;
Ltx25Vocoder& Ltx25Vocoder::operator=(Ltx25Vocoder&&) noexcept = default;
Ltx25Vocoder::~Ltx25Vocoder() = default;

const VocoderDims& Ltx25Vocoder::dims() const noexcept { return impl_->dims; }
DType Ltx25Vocoder::activation() const noexcept { return impl_->activation; }

Result<Ltx25Vocoder> Ltx25Vocoder::create(host::Context& context, const VocoderDims& dims, DType activation, VocoderWeightSource& weights,
                                          const std::function<bool()>* cancel) {
  if (activation != DType::F32 && activation != DType::BF16) {
    return make_error(Errc::Unsupported, strf("the LTX 2.5 vocoder runs in F32 or BF16, not %s", dtype_name(activation)));
  }
  if (dims.base.out_channels != 2 || dims.bwe.out_channels != 2) {
    return make_error(Errc::InvalidArgument, "the LTX 2.5 vocoder's generators make the two stereo channels");
  }
  if (Status s = check_dims(dims.base, "the base vocoder"); !s.ok()) return std::move(s).take_error();
  if (Status s = check_dims(dims.bwe, "the bandwidth-extension generator"); !s.ok()) return std::move(s).take_error();
  if (dims.stft_hop == 0 || dims.stft_filter == 0 || dims.mel_bins == 0) {
    return make_error(Errc::InvalidArgument, "the vocoder's STFT geometry must be at least 1");
  }
  if (dims.input_sample_rate == 0 || dims.output_sample_rate % dims.input_sample_rate != 0) {
    return make_error(Errc::InvalidArgument, "the vocoder's output sample rate must be a whole multiple of its input rate");
  }

  constexpr std::uint32_t kAntialiasKernel = 12;
  auto impl = std::make_unique<Impl>(context, activation, "LTX 2.5 vocoder");
  impl->dims = dims;
  Loader loader(impl->kit, weights, cancel);
  Result<GeneratorDev> base = load_generator(loader, "vocoder", dims.base, kAntialiasKernel);
  if (!base) return std::move(base).take_error();
  impl->base = std::move(base).value();
  Result<GeneratorDev> bwe = load_generator(loader, "bwe_generator", dims.bwe, kAntialiasKernel);
  if (!bwe) return std::move(bwe).take_error();
  impl->bwe = std::move(bwe).value();

  // The causal STFT's basis [2 * freqs, 1, filter] is one convolution's weight as stored.
  const std::uint32_t freqs = dims.stft_filter / 2 + 1;
  if (Status s = detail::ask_weights(cancel, kLoadSite); !s.ok()) return std::move(s).take_error();
  Result<std::vector<float>> basis = weights.tensor("mel_stft.stft_fn.forward_basis",
                                                    std::array<std::uint64_t, 3>{2ull * freqs, 1, dims.stft_filter});
  if (!basis) return std::move(basis).take_error();
  Result<host::Buffer> basis_buffer = impl->kit.upload_weights(basis.value(), cancel, kLoadSite);
  if (!basis_buffer) return std::move(basis_buffer).take_error();
  impl->stft_weight.emplace(std::move(basis_buffer).value());
  Result<std::vector<float>> mel_basis = weights.tensor("mel_stft.mel_basis", std::array<std::uint64_t, 2>{dims.mel_bins, freqs});
  if (!mel_basis) return std::move(mel_basis).take_error();
  impl->mel_basis = std::move(mel_basis).value();

  // The 3x resampler: its filter is computed, not stored; the depthwise weight repeats it per stereo channel.
  const std::uint32_t ratio = dims.output_sample_rate / dims.input_sample_rate;
  const std::vector<float> filter = hann_resample_filter(ratio);
  impl->resample_kernel = static_cast<std::uint32_t>(filter.size());
  const std::uint32_t width = (impl->resample_kernel - 1) / (2 * ratio);
  impl->resample_pad_before = width * ratio;
  impl->resample_pad_after = impl->resample_kernel - ratio - impl->resample_pad_before;
  std::vector<float> resample_w(2 * filter.size());
  for (std::size_t c = 0; c < 2; ++c) std::copy(filter.begin(), filter.end(), resample_w.begin() + static_cast<std::ptrdiff_t>(c * filter.size()));
  Result<host::Buffer> resample_buffer = impl->kit.upload_weights(resample_w, cancel, kLoadSite);
  if (!resample_buffer) return std::move(resample_buffer).take_error();
  impl->resample_weight.emplace(std::move(resample_buffer).value());

  return Ltx25Vocoder(std::move(impl));
}

Result<VocoderResult> Ltx25Vocoder::run(std::span<const float> mel, std::uint32_t frames, bool capture_base, const std::function<bool()>* cancel,
                                        double run_ahead_ms) {
  const auto begun = std::chrono::steady_clock::now();
  Impl& m = *impl_;
  const VocoderDims& dims = m.dims;
  if (frames == 0) return make_error(Errc::InvalidArgument, "the vocoder needs at least one mel frame");
  if (mel.size() != static_cast<std::size_t>(frames) * dims.mel_bins * 2) {
    return make_error(Errc::InvalidArgument, strf("the mel has %zu values for %u frames; %u frames of %u bins and 2 channels are %llu", mel.size(),
                                                  frames, frames, dims.mel_bins,
                                                  static_cast<unsigned long long>(static_cast<std::uint64_t>(frames) * dims.mel_bins * 2)));
  }
  const std::uint64_t peak = peak_elements(dims, frames);
  if (peak > kMaxElements) {
    return make_error(Errc::LimitExceeded, strf("%s: a peak tensor of %llu elements exceeds the operations' 32-bit indexing (%llu); "
                                                "decode the clip in pieces",
                                                m.kit.label().c_str(), static_cast<unsigned long long>(peak),
                                                static_cast<unsigned long long>(kMaxElements)));
  }
  if (Status s = m.kit.ensure_slots(peak); !s.ok()) return std::move(s).take_error();

  if (dims.base.in_channels != 2 * dims.mel_bins) {
    return make_error(Errc::InvalidArgument, strf("the base vocoder takes %u input channels; the mel of %u bins and 2 channels gives %u",
                                                  dims.base.in_channels, dims.mel_bins, 2 * dims.mel_bins));
  }
  if (dims.bwe.in_channels != 2 * dims.mel_bins) {
    return make_error(Errc::InvalidArgument, strf("the bandwidth-extension generator takes %u input channels; the mel gives %u",
                                                  dims.bwe.in_channels, 2 * dims.mel_bins));
  }

  // The mel [frames, bins, 2] becomes the generator's input [frames, 128]: channel = channel * bins + bin.
  std::vector<float> input(static_cast<std::size_t>(frames) * dims.base.in_channels);
  for (std::uint32_t t = 0; t < frames; ++t) {
    for (std::uint32_t s = 0; s < 2; ++s) {
      for (std::uint32_t b = 0; b < dims.mel_bins; ++b) {
        input[static_cast<std::size_t>(t) * dims.base.in_channels + s * dims.mel_bins + b] =
            mel[(static_cast<std::size_t>(t) * dims.mel_bins + b) * 2 + s];
      }
    }
  }
  if (Status s = m.kit.upload(m.kit.slot(0), input); !s.ok()) return std::move(s).take_error();

  // The cancel is asked before every operation and the device is held to a window of queued work (the run is two generators of hundreds of operations).
  host::PacedOps paced(m.kit.context(), cancel, run_ahead_ms, kPollSite);
  Result<std::size_t> base_slot = run_generator(m.kit, m.base, dims.base, 0, frames);
  if (!base_slot) return std::move(base_slot).take_error();
  const std::uint32_t base_len = static_cast<std::uint32_t>(static_cast<std::uint64_t>(frames) * dims.base.upsample_factor());

  Result<std::vector<float>> base = m.kit.fetch(m.kit.slot(*base_slot), static_cast<std::uint64_t>(base_len) * 2);
  if (!base) return std::move(base).take_error();

  VocoderResult result;
  result.sample_rate = dims.output_sample_rate;
  if (capture_base) result.base_waveform = base.value();

  // ---- the bandwidth extension: pad to a hop multiple, causal STFT, log-mel, the second generator
  const std::uint32_t hop = dims.stft_hop;
  const std::uint32_t padded_len = (base_len + hop - 1) / hop * hop;
  const std::uint32_t mel_frames = padded_len / hop;
  const std::uint32_t freqs = dims.stft_filter / 2 + 1;
  {
    // The two channels side by side along axis 0: [2, 1, padded_len, 1].
    std::vector<float> padded(static_cast<std::size_t>(2) * padded_len, 0.0F);
    for (std::uint32_t s = 0; s < 2; ++s) {
      for (std::uint32_t t = 0; t < base_len; ++t) padded[static_cast<std::size_t>(s) * padded_len + t] = base.value()[static_cast<std::size_t>(t) * 2 + s];
    }
    if (Status s = m.kit.upload(m.kit.slot(0), padded); !s.ok()) return std::move(s).take_error();
    if (Status s = m.kit.conv_rows(2, padded_len, 2 * freqs, dims.stft_filter, hop, dims.stft_filter - hop, *m.stft_weight, m.kit.slot(0),
                                   m.kit.slot(1));
        !s.ok()) {
      return std::move(s).take_error();
    }
  }
  Result<std::vector<float>> spec = m.kit.fetch(m.kit.slot(1), static_cast<std::uint64_t>(2) * mel_frames * 2 * freqs);
  if (!spec) return std::move(spec).take_error();

  // magnitude, mel projection and logarithm on the host (a few hundred values per frame), then the BWE input.
  std::vector<float> bwe_input(static_cast<std::size_t>(mel_frames) * dims.bwe.in_channels);
  {
    const std::vector<float>& sp = spec.value();
    std::vector<double> magnitude(static_cast<std::size_t>(2) * freqs * mel_frames);
    for (std::uint32_t s = 0; s < 2; ++s) {
      for (std::uint32_t f = 0; f < mel_frames; ++f) {
        const float* rowp = &sp[(static_cast<std::size_t>(s) * mel_frames + f) * 2 * freqs];
        for (std::uint32_t k = 0; k < freqs; ++k) {
          const double re = rowp[k], im = rowp[freqs + k];
          magnitude[static_cast<std::size_t>(s) * freqs * mel_frames + static_cast<std::size_t>(f) * freqs + k] = std::sqrt(re * re + im * im);
        }
      }
      for (std::uint32_t f = 0; f < mel_frames; ++f) {
        for (std::uint32_t bin = 0; bin < dims.mel_bins; ++bin) {
          double sum = 0.0;
          for (std::uint32_t k = 0; k < freqs; ++k) {
            sum += static_cast<double>(m.mel_basis[static_cast<std::size_t>(bin) * freqs + k]) *
                   magnitude[static_cast<std::size_t>(s) * freqs * mel_frames + static_cast<std::size_t>(f) * freqs + k];
          }
          const double log_mel = std::log(std::max(sum, 1e-5));
          bwe_input[static_cast<std::size_t>(f) * dims.bwe.in_channels + s * dims.mel_bins + bin] = static_cast<float>(log_mel);
        }
      }
    }
  }
  if (Status s = m.kit.upload(m.kit.slot(0), bwe_input); !s.ok()) return std::move(s).take_error();
  Result<std::size_t> residual_slot = run_generator(m.kit, m.bwe, dims.bwe, 0, mel_frames);
  if (!residual_slot) return std::move(residual_slot).take_error();
  const std::uint32_t out_len = static_cast<std::uint32_t>(static_cast<std::uint64_t>(mel_frames) * dims.bwe.upsample_factor());

  // The skip: the padded base waveform resampled by the rate ratio, on the interleaved layout.
  {
    std::vector<float> interleaved(static_cast<std::size_t>(padded_len) * 2);
    for (std::uint32_t t = 0; t < base_len; ++t) {
      interleaved[static_cast<std::size_t>(t) * 2] = base.value()[static_cast<std::size_t>(t) * 2];
      interleaved[static_cast<std::size_t>(t) * 2 + 1] = base.value()[static_cast<std::size_t>(t) * 2 + 1];
    }
    if (Status s = m.kit.upload(m.kit.slot(2), interleaved); !s.ok()) return std::move(s).take_error();
    Kit::Conv1d resample;
    resample.length = padded_len;
    resample.in_channels = 2;
    resample.out_channels = 2;
    resample.kernel = m.resample_kernel;
    resample.stride = dims.output_sample_rate / dims.input_sample_rate;
    resample.pad_before = m.resample_pad_before;
    resample.pad_after = m.resample_pad_after;
    resample.groups = 2;
    resample.replicate = true;
    resample.transposed = true;
    resample.weight = &*m.resample_weight;
    if (Status s = m.kit.conv1d(resample, m.kit.slot(2), m.kit.slot(3)); !s.ok()) return std::move(s).take_error();
  }
  if (Status s = m.kit.add(out_len, 2, m.kit.slot(*residual_slot), m.kit.slot(3), m.kit.slot(*residual_slot)); !s.ok()) {
    return std::move(s).take_error();
  }
  if (Status s = m.kit.clamp_op(out_len, 2, -1.0F, 1.0F, m.kit.slot(*residual_slot), m.kit.slot(*residual_slot)); !s.ok()) {
    return std::move(s).take_error();
  }
  Result<std::vector<float>> wave = m.kit.fetch(m.kit.slot(*residual_slot), static_cast<std::uint64_t>(out_len) * 2);
  if (!wave) return std::move(wave).take_error();

  const host::RunAheadPacer::Stats& pass = paced.finish();  // with the last window in it
  result.run_ahead_drains = pass.drains;
  result.run_ahead_wait_seconds = pass.wait_seconds;
  result.run_ahead_longest_window_ms = pass.longest_window_ms;
  result.samples = base_len * (dims.output_sample_rate / dims.input_sample_rate);
  result.waveform.assign(wave.value().begin(), wave.value().begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(result.samples) * 2));
  result.seconds = seconds_since(begun);
  return result;
}

// ------------------------------------------------------------------------------------------------------- one generator

struct BigVganGenerator::Impl {
  BigVganDims dims;
  std::string site;
  Kit kit;
  GeneratorDev generator;

  Impl(host::Context& context, DType act, std::string label, std::string where) : site(std::move(where)), kit(context, act, std::move(label)) {}
};

BigVganGenerator::BigVganGenerator(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
BigVganGenerator::BigVganGenerator(BigVganGenerator&&) noexcept = default;
BigVganGenerator& BigVganGenerator::operator=(BigVganGenerator&&) noexcept = default;
BigVganGenerator::~BigVganGenerator() = default;

const BigVganDims& BigVganGenerator::dims() const noexcept { return impl_->dims; }

Result<BigVganGenerator> BigVganGenerator::create(host::Context& context, const BigVganDims& dims, DType activation, VocoderWeightSource& weights,
                                                  const std::string& prefix, std::string label, std::string site, const std::function<bool()>* cancel) {
  if (activation != DType::F32 && activation != DType::BF16) {
    return make_error(Errc::Unsupported, strf("%s runs in F32 or BF16, not %s", label.c_str(), dtype_name(activation)));
  }
  if (Status s = check_dims(dims, label.c_str()); !s.ok()) return std::move(s).take_error();
  if (dims.tanh_at_final) {
    return make_error(Errc::Unsupported, strf("%s: a tanh final activation is not implemented (this stack clamps)", label.c_str()));
  }
  constexpr std::uint32_t kAntialiasKernel = 12;
  auto impl = std::make_unique<Impl>(context, activation, std::move(label), std::move(site));
  impl->dims = dims;
  Loader loader(impl->kit, weights, cancel);
  Result<GeneratorDev> made = load_generator(loader, prefix, dims, kAntialiasKernel);
  if (!made) return std::move(made).take_error();
  impl->generator = std::move(made).value();
  return BigVganGenerator(std::move(impl));
}

Result<std::vector<float>> BigVganGenerator::run(std::span<const float> input, std::uint32_t length, const std::function<bool()>* cancel, double run_ahead_ms) {
  Impl& m = *impl_;
  const BigVganDims& dims = m.dims;
  if (length == 0) return make_error(Errc::InvalidArgument, strf("%s needs at least one input frame", m.kit.label().c_str()));
  if (input.size() != static_cast<std::size_t>(length) * dims.in_channels) {
    return make_error(Errc::InvalidArgument, strf("%s: the input has %zu values; %u frames of %u channels are %llu", m.kit.label().c_str(), input.size(), length,
                                                  dims.in_channels, static_cast<unsigned long long>(static_cast<std::uint64_t>(length) * dims.in_channels)));
  }
  std::uint64_t peak = sat_mul(length, dims.in_channels);
  {
    std::uint64_t len = length;
    std::uint64_t ch = dims.initial_channel;
    peak = std::max(peak, sat_mul(len, ch));
    for (std::size_t i = 0; i < dims.upsample_rates.size(); ++i) {
      len *= dims.upsample_rates[i];
      ch /= 2;
      peak = std::max(peak, sat_mul(2, sat_mul(len, ch)));  // the anti-aliased activations double the length
    }
    peak = std::max(peak, sat_mul(len, dims.out_channels));
  }
  if (peak > kMaxElements) {
    return make_error(Errc::LimitExceeded, strf("%s: a peak tensor of %llu elements exceeds the operations' 32-bit indexing (%llu); decode in pieces",
                                                m.kit.label().c_str(), static_cast<unsigned long long>(peak), static_cast<unsigned long long>(kMaxElements)));
  }
  if (Status s = m.kit.ensure_slots(peak); !s.ok()) return std::move(s).take_error();
  if (Status s = m.kit.upload(m.kit.slot(0), input); !s.ok()) return std::move(s).take_error();
  host::PacedOps paced(m.kit.context(), cancel, run_ahead_ms, m.site.c_str());
  Result<std::size_t> slot = run_generator(m.kit, m.generator, dims, 0, length);
  if (!slot) return std::move(slot).take_error();
  const std::uint64_t samples = static_cast<std::uint64_t>(length) * dims.upsample_factor();
  Result<std::vector<float>> wave = m.kit.fetch(m.kit.slot(*slot), samples * dims.out_channels);
  if (!wave) return std::move(wave).take_error();
  paced.finish();
  return std::move(wave).value();
}

}  // namespace zethus::ltx25

