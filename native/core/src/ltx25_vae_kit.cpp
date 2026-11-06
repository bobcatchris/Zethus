#include "ltx25_vae_kit.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::ltx25::detail {
namespace {

constexpr std::uint64_t kMaxWeightElements = std::uint64_t{1} << 31;

bool is_float_type(DType t) { return t == DType::F32 || t == DType::BF16 || t == DType::F16; }

template <DType T>
void convert_all(const std::byte* src, std::size_t count, float* dst) {
  for (std::size_t i = 0; i < count; ++i) dst[i] = load_stored_element<T>(src, i);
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

Result<StoredConv> locate_conv(const SafetensorsFile& file, const std::string& weight_key, const std::string& bias_key, std::uint32_t kernel_axes,
                               const char* reader) {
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

  StoredConv out;
  out.out_channels = static_cast<std::uint32_t>(w->dims[0]);
  out.in_channels = static_cast<std::uint32_t>(w->dims[1]);
  out.kernel = {1, 1, 1};
  for (std::uint32_t a = 0; a < kernel_axes; ++a) out.kernel[a] = static_cast<std::uint32_t>(w->dims[2 + a]);
  out.weight_type = w->dtype;
  out.weight = weight_bytes.value();
  out.bias_type = b->dtype;
  out.bias = bias_bytes.value();
  return out;
}

Result<ConvWeights> read_conv_tensors(const SafetensorsFile& file, const std::string& weight_key, const std::string& bias_key,
                                      std::uint32_t kernel_axes, const char* reader, const std::function<bool()>* cancel, const char* site,
                                      std::uint64_t block_elements) {
  Result<StoredConv> located = locate_conv(file, weight_key, bias_key, kernel_axes, reader);
  if (!located) return std::move(located).take_error();
  const StoredConv& stored = located.value();

  ConvWeights out;
  out.out_channels = stored.out_channels;
  out.in_channels = stored.in_channels;
  out.kernel = stored.kernel;
  const std::size_t taps = std::size_t{out.kernel[0]} * out.kernel[1] * out.kernel[2];
  // The weight is made a block of output channels at a time: reserved whole (an allocation of address space, nothing touched), grown by a block (the
  // block's zeros are the only memory written before the permute writes it), so that no stretch between two asks is a whole tensor's, not even the fill.
  const std::size_t row_elements = static_cast<std::size_t>(out.in_channels) * taps;
  const std::size_t step = static_cast<std::size_t>(rows_per_block(row_elements, block_elements));
  out.weight.reserve(static_cast<std::size_t>(out.out_channels) * row_elements);
  for (std::size_t first = 0; first < out.out_channels; first += step) {
    if (first != 0) {
      if (Status s = ask_weights(cancel, site); !s.ok()) return std::move(s).take_error();
    }
    const std::size_t last = std::min<std::size_t>(out.out_channels, first + step);
    out.weight.resize(last * row_elements);
    const std::byte* src = stored.weight.data();
    float* dst = out.weight.data();
    const std::uint32_t in_channels = out.in_channels;
    const DType weight_type = stored.weight_type;
    // The rows of a block are independent (ltx25_parallel.hpp): each is permuted, whole, by one thread, so the bytes do not depend on how many there are.
    parallel_ranges(last - first, worker_count(static_cast<std::uint64_t>(last - first) * row_elements), [&](std::size_t begin, std::size_t end) {
      permute_stored_rows(weight_type, src, first + begin, first + end, in_channels, taps, dst + (first + begin) * row_elements);
    });
  }
  out.bias.resize(stored.bias.size() / dtype_size(stored.bias_type));
  switch (stored.bias_type) {
    case DType::F32: convert_all<DType::F32>(stored.bias.data(), out.bias.size(), out.bias.data()); break;
    case DType::BF16: convert_all<DType::BF16>(stored.bias.data(), out.bias.size(), out.bias.data()); break;
    default: convert_all<DType::F16>(stored.bias.data(), out.bias.size(), out.bias.data()); break;
  }
  return out;
}

// ---------------------------------------------------------------------------------------------------------------------- operations

VaeKit::VaeKit(host::Context& context, DType activation, std::string label) : ctx_(&context), act_(activation), label_(std::move(label)) {}

Result<host::Buffer> VaeKit::upload_weights(std::span<const float> values, const std::function<bool()>* cancel, const char* site,
                                            std::uint64_t block_elements) {
  Result<host::Buffer> buffer = upload_in_blocks(*ctx_, act_, values, 16, cancel, site, block_elements);
  if (!buffer) return std::move(buffer).take_error();
  weight_bytes_ += values.size() * act_bytes();
  return buffer;
}

Status VaeKit::upload_stored_conv(const StoredConv& conv, ConvDevice& dev, const std::function<bool()>* cancel, const char* site,
                                  std::uint64_t block_elements) {
  const std::uint64_t taps = std::uint64_t{conv.kernel[0]} * conv.kernel[1] * conv.kernel[2];
  Result<host::Buffer> weight = upload_permuted_conv(*ctx_, act_, conv.weight_type, conv.weight, conv.out_channels, conv.in_channels, taps, cancel, site, 16,
                                                     block_elements, &scratch_);
  if (!weight) return std::move(weight).take_error();
  const std::vector<float> bias = decode_split(conv.bias_type, conv.bias);
  Result<host::Buffer> bias_buffer = upload_weights(bias, cancel, site, block_elements);
  if (!bias_buffer) return std::move(bias_buffer).take_error();  // the weight's buffer is given back with the result that holds it, and is not counted
  weight_bytes_ += std::uint64_t{conv.out_channels} * conv.in_channels * taps * act_bytes();
  dev.weight.emplace(std::move(weight).value());
  dev.bias.emplace(std::move(bias_buffer).value());
  return {};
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

std::vector<ConvSlab> cut_conv(const ConvCall& call, std::uint32_t wanted) {
  if (wanted < 2) return {};
  // The piece boundaries below are exact for a stride of 1 and one group (the decoders' convolutions); a strided or grouped call is left whole.
  if (call.groups != 1 || call.stride != std::array<std::uint32_t, 3>{1, 1, 1}) return {};
  std::array<std::int64_t, 3> out{};
  for (std::size_t a = 0; a < 3; ++a) {
    if (call.kernel[a] == 0) return {};
    out[a] = std::int64_t{call.extent[a]} + call.pad_before[a] + call.pad_after[a] - call.kernel[a] + 1;
    if (out[a] < 1) return {};  // a call the operation refuses; it says so itself
  }
  // The axis cut is the first whose output is longer than one. Along it the input and the output are contiguous only when every axis before it has
  // extent one in the input (and so one in the output: the axis is the first that is longer); anything else is left whole.
  std::uint32_t axis = 3;
  for (std::uint32_t a = 0; a < 3; ++a) {
    if (out[a] > 1) {
      axis = a;
      break;
    }
  }
  if (axis == 3) return {};
  for (std::uint32_t b = 0; b < axis; ++b) {
    if (call.extent[b] != 1) return {};
  }
  const std::uint32_t count = static_cast<std::uint32_t>(std::min<std::int64_t>(wanted, out[axis]));
  if (count < 2) return {};

  // the elements of one row of the axis, in the input and in the output: the later axes and the channels
  std::uint64_t in_row = call.in_channels;
  std::uint64_t out_row = call.out_channels;
  for (std::uint32_t b = axis + 1; b < 3; ++b) {
    in_row *= call.extent[b];
    out_row *= static_cast<std::uint64_t>(out[b]);
  }
  const std::int64_t kernel = call.kernel[axis];
  const std::int64_t pad_before = call.pad_before[axis];
  const std::int64_t extent = call.extent[axis];
  std::vector<ConvSlab> slabs;
  slabs.reserve(count);
  for (std::uint32_t i = 0; i < count; ++i) {
    const std::int64_t begin = out[axis] * i / count;
    const std::int64_t end = out[axis] * (i + 1) / count;
    const std::int64_t first = begin - pad_before;       // the first input row the taps of the piece reach (before the input: padding)
    const std::int64_t past = end - pad_before + kernel - 1;  // one past the last
    const std::int64_t low = std::max<std::int64_t>(first, 0);
    const std::int64_t high = std::min<std::int64_t>(past, extent);
    if (high <= low) return {};  // a piece that reads no real row: the call is not cut
    ConvSlab s;
    s.axis = axis;
    s.input_begin = static_cast<std::uint32_t>(low);
    s.input_end = static_cast<std::uint32_t>(high);
    s.output_begin = static_cast<std::uint32_t>(begin);
    s.output_end = static_cast<std::uint32_t>(end);
    s.pad_before = static_cast<std::uint32_t>(low - first);
    s.pad_after = static_cast<std::uint32_t>(past - high);
    s.input_elements_before = static_cast<std::uint64_t>(low) * in_row;
    s.output_elements_before = static_cast<std::uint64_t>(begin) * out_row;
    slabs.push_back(s);
  }
  return slabs;
}

zethus_op_desc VaeKit::conv_desc(const ConvCall& call) const {
  zethus_op_desc d = base_desc(ZETHUS_OP_CONV);
  d.aux_dtype = code(act_);
  d.flags = call.flags;
  d.channels_in = call.in_channels;
  d.channels_out = call.out_channels;
  d.groups = call.groups;
  for (std::size_t a = 0; a < 3; ++a) {
    d.extent[a] = call.extent[a];
    d.kernel[a] = call.kernel[a];
    d.stride[a] = call.stride[a];
    d.dilation[a] = 1;
    d.pad_before[a] = call.pad_before[a];
    d.pad_after[a] = call.pad_after[a];
  }
  return d;
}

Status VaeKit::conv(const ConvCall& call, const ConvDevice& w, const host::Buffer& x, const host::Buffer& y) const {
  const zethus_op_desc d = conv_desc(call);
  const bool bias = (call.flags & ZETHUS_CONV_BIAS) != 0;
  if (bias && !w.bias) return make_error(Errc::Internal, strf("%s: a convolution with a bias has none uploaded", label_.c_str()));
  const host::BufferRef weight{&*w.weight, 0};
  const host::BufferRef bias_ref{bias ? &*w.bias : nullptr, 0};
  // Whole, unless a gate on the context says the convolution is long enough to hold a cancel up and it can be cut. With no gate there is nobody to hold up
  // and nothing to ask: the convolution is one operation, as it was before the gate existed.
  const host::OpGate* gate = ctx_->op_gate();
  std::vector<ConvSlab> slabs;
  if (gate != nullptr) slabs = cut_conv(call, gate->slices_wanted(d));
  if (slabs.empty()) {
    const host::BufferRef refs[4] = {{&x, 0}, {&y, 0}, weight, bias_ref};
    return ctx_->op(d, std::span<const host::BufferRef>(refs, bias ? 4 : 3));
  }
  const std::uint64_t element_bytes = act_bytes();
  for (const ConvSlab& s : slabs) {
    zethus_op_desc piece = d;
    piece.extent[s.axis] = s.input_end - s.input_begin;
    piece.pad_before[s.axis] = s.pad_before;
    piece.pad_after[s.axis] = s.pad_after;
    const host::BufferRef refs[4] = {{&x, s.input_elements_before * element_bytes}, {&y, s.output_elements_before * element_bytes}, weight, bias_ref};
    if (Status st = ctx_->op(piece, std::span<const host::BufferRef>(refs, bias ? 4 : 3)); !st.ok()) return st;
  }
  return {};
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
