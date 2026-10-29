#include "ltx25_vae_kit.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <utility>

#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::ltx25::detail {
namespace {

constexpr std::uint64_t kMaxWeightElements = std::uint64_t{1} << 31;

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

std::uint64_t sat_mul(std::uint64_t a, std::uint64_t b) noexcept {
  if (a == 0 || b == 0) return 0;
  if (a > std::numeric_limits<std::uint64_t>::max() / b) return std::numeric_limits<std::uint64_t>::max();
  return a * b;
}

double seconds_since(std::chrono::steady_clock::time_point start) noexcept {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

std::string quote_key(const std::string& key) { return "'" + key + "'"; }

// ------------------------------------------------------------------------------------------------------------------------ reading

Result<ConvWeights> read_conv_tensors(const SafetensorsFile& file, const std::string& weight_key, const std::string& bias_key,
                                      std::uint32_t kernel_axes, const char* reader) {
  if (kernel_axes < 1 || kernel_axes > 3) {
    return make_error(Errc::InvalidArgument, strf("the %s reads convolutions of one to three kernel axes, not %u", reader, kernel_axes));
  }
  const TensorInfo* w = file.index().find(weight_key);
  if (w == nullptr) return make_error(Errc::NotFound, strf("the checkpoint has no tensor %s", quote_key(weight_key).c_str()));
  const TensorInfo* b = file.index().find(bias_key);
  if (b == nullptr) return make_error(Errc::NotFound, strf("the checkpoint has no tensor %s", quote_key(bias_key).c_str()));
  const std::uint32_t rank = 2 + kernel_axes;
  if (w->rank != rank) {
    return make_error(Errc::InvalidArgument,
                      strf("tensor %s has rank %u, expected a %u-dimensional convolution weight [out, in, %s]", quote_key(weight_key).c_str(),
                           w->rank, rank, kernel_axes == 3 ? "k0, k1, k2" : kernel_axes == 2 ? "k0, k1" : "k0"));
  }
  for (const TensorInfo* t : {w, b}) {
    if (!is_float_type(t->dtype)) {
      return make_error(Errc::Unsupported, strf("tensor %s is %s; the %s reads F32, BF16 and F16", quote_key(t == w ? weight_key : bias_key).c_str(),
                                                dtype_name(t->dtype), reader));
    }
  }
  for (std::uint32_t i = 0; i < rank; ++i) {
    if (w->dims[i] == 0 || w->dims[i] > std::numeric_limits<std::uint32_t>::max()) {
      return make_error(Errc::InvalidArgument, strf("tensor %s has an axis of extent %llu", quote_key(weight_key).c_str(),
                                                    static_cast<unsigned long long>(w->dims[i])));
    }
  }
  if (w->element_count > kMaxWeightElements) {
    return make_error(Errc::LimitExceeded, strf("tensor %s has %llu elements, more than a convolution may have", quote_key(weight_key).c_str(),
                                                static_cast<unsigned long long>(w->element_count)));
  }
  if (b->rank != 1 || b->dims[0] != w->dims[0]) {
    return make_error(Errc::InvalidArgument, strf("tensor %s must be [%llu], one bias per output channel", quote_key(bias_key).c_str(),
                                                  static_cast<unsigned long long>(w->dims[0])));
  }

  Result<std::span<const std::byte>> weight_bytes = file.tensor_bytes(*w);
  if (!weight_bytes) return std::move(weight_bytes).take_error();
  Result<std::span<const std::byte>> bias_bytes = file.tensor_bytes(*b);
  if (!bias_bytes) return std::move(bias_bytes).take_error();

  ConvWeights out;
  out.out_channels = static_cast<std::uint32_t>(w->dims[0]);
  out.in_channels = static_cast<std::uint32_t>(w->dims[1]);
  out.kernel = {1, 1, 1};
  for (std::uint32_t a = 0; a < kernel_axes; ++a) out.kernel[a] = static_cast<std::uint32_t>(w->dims[2 + a]);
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

// ---------------------------------------------------------------------------------------------------------------------- operations

VaeKit::VaeKit(host::Context& context, DType activation, std::string label) : ctx_(&context), act_(activation), label_(std::move(label)) {}

Result<host::Buffer> VaeKit::upload_weights(std::span<const float> values) {
  const std::vector<std::byte> bytes = encode(act_, values);
  Result<host::Buffer> buffer = ctx_->allocate(std::max<std::uint64_t>(bytes.size(), 16));
  if (!buffer) return std::move(buffer).take_error();
  if (Status s = ctx_->upload(buffer.value(), 0, bytes); !s.ok()) return std::move(s).take_error();
  weight_bytes_ += bytes.size();
  return buffer;
}

Status VaeKit::ensure_slots(std::uint64_t elements) {
  if (slots_[0] && slot_elements_ >= elements) return {};
  for (std::optional<host::Buffer>& s : slots_) s.reset();
  slot_elements_ = 0;
  const std::uint64_t bytes = std::max<std::uint64_t>(elements * act_bytes(), 16);
  std::array<std::optional<host::Buffer>, kSlots> fresh;
  for (std::optional<host::Buffer>& s : fresh) {
    Result<host::Buffer> b = ctx_->allocate(bytes);
    if (!b) {
      Error e = std::move(b).take_error();
      e.message = strf("%s: cannot allocate %llu MiB for an activation buffer (peak tensor of %llu elements): ", label_.c_str(),
                       static_cast<unsigned long long>(bytes >> 20), static_cast<unsigned long long>(elements)) + e.message;
      return e;
    }
    s.emplace(std::move(b).value());
  }
  slots_ = std::move(fresh);
  slot_elements_ = elements;
  return {};
}

Status VaeKit::upload(const host::Buffer& dst, std::span<const float> values) const {
  const std::vector<std::byte> bytes = encode(act_, values);
  return ctx_->upload(dst, 0, bytes);
}

Result<std::vector<float>> VaeKit::fetch(const host::Buffer& src, std::uint64_t elements) const {
  std::vector<std::byte> bytes(static_cast<std::size_t>(elements * act_bytes()));
  if (Status s = ctx_->download(src, 0, bytes); !s.ok()) return std::move(s).take_error();
  return decode(act_, bytes);
}

zethus_op_desc VaeKit::base_desc(zethus_op_kind kind) const {
  zethus_op_desc d = host::make_op_desc();
  d.kind = kind;
  d.dtype = code(act_);
  return d;
}

Status VaeKit::conv(const ConvCall& call, const ConvDevice& w, const host::Buffer& x, const host::Buffer& y) const {
  zethus_op_desc d = base_desc(ZETHUS_OP_CONV);
  d.aux_dtype = code(act_);
  d.flags = call.flags;
  d.channels_in = call.in_channels;
  d.channels_out = call.out_channels;
  d.groups = 1;
  for (std::size_t a = 0; a < 3; ++a) {
    d.extent[a] = call.extent[a];
    d.kernel[a] = call.kernel[a];
    d.stride[a] = 1;
    d.dilation[a] = 1;
    d.pad_before[a] = call.pad_before[a];
    d.pad_after[a] = call.pad_after[a];
  }
  const bool bias = (call.flags & ZETHUS_CONV_BIAS) != 0;
  if (bias && !w.bias) return make_error(Errc::Internal, strf("%s: a convolution with a bias has none uploaded", label_.c_str()));
  const host::BufferRef refs[4] = {{&x, 0}, {&y, 0}, {&*w.weight, 0}, {bias ? &*w.bias : nullptr, 0}};
  return ctx_->op(d, std::span<const host::BufferRef>(refs, bias ? 4 : 3));
}

Status VaeKit::norm_act(std::uint64_t rows, std::uint32_t channels, float eps, const host::Buffer& x, const host::Buffer& y) const {
  zethus_op_desc d = base_desc(ZETHUS_OP_ROW_NORM);
  d.flags = ZETHUS_ROWNORM_RMS | ZETHUS_ROWNORM_SILU;
  d.rows = static_cast<std::int64_t>(rows);
  d.cols = channels;
  d.eps = static_cast<double>(eps);
  const host::BufferRef refs[2] = {{&x, 0}, {&y, 0}};
  return ctx_->op(d, refs);
}

Status VaeKit::add(std::uint64_t rows, std::uint32_t channels, const host::Buffer& x, const host::Buffer& a, const host::Buffer& y) const {
  zethus_op_desc d = base_desc(ZETHUS_OP_ADD);
  d.rows = static_cast<std::int64_t>(rows);
  d.cols = channels;
  const host::BufferRef refs[3] = {{&x, 0}, {&a, 0}, {&y, 0}};
  return ctx_->op(d, refs);
}

Status VaeKit::shuffle(const std::array<std::uint32_t, 3>& extent, std::uint32_t out_channels, const std::array<std::uint32_t, 3>& block,
                       bool drop_first, bool width_first, const host::Buffer& x, const host::Buffer& y) const {
  zethus_op_desc d = base_desc(ZETHUS_OP_DEPTH_TO_SPACE);
  d.flags = 0;
  if (drop_first) d.flags |= ZETHUS_DEPTH_TO_SPACE_DROP_FIRST;
  if (width_first) d.flags |= ZETHUS_DEPTH_TO_SPACE_WIDTH_FIRST;
  d.channels_out = out_channels;
  d.channels_in = std::int64_t{out_channels} * block[0] * block[1] * block[2];
  for (std::size_t a = 0; a < 3; ++a) {
    d.extent[a] = extent[a];
    d.stride[a] = block[a];
  }
  const host::BufferRef refs[2] = {{&x, 0}, {&y, 0}};
  return ctx_->op(d, refs);
}

}  // namespace zethus::ltx25::detail
