#include "zethus/core/wan22_vae.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::wan22 {
namespace {
namespace model = models::wan22;
using Id = std::size_t;
constexpr Id External = 0, HostInput = 1, Candidate = 2;
constexpr std::uint64_t MaxElements = 0x7fffffff;
[[noreturn]] void fail(Errc code, const char* text) {
  throw make_error(code, std::string("Wan2.1 device VAE: ") + text);
}
[[noreturn]] void fail(Errc code, const std::string& text) {
  throw make_error(code, std::string("Wan2.1 device VAE: ") + text);
}
void require(bool ok, const char* text) { if (!ok) fail(Errc::InvalidArgument, text); }
void check(Status s) { if (!s) throw std::move(s).take_error(); }
template<class T> T take(Result<T> r) { if (!r) throw std::move(r).take_error(); return std::move(r).value(); }
std::uint64_t add(std::uint64_t a, std::uint64_t b) {
  if (b > std::numeric_limits<std::uint64_t>::max() - a) fail(Errc::LimitExceeded, "size addition overflow");
  return a + b;
}
std::uint64_t mul(std::uint64_t a, std::uint64_t b) {
  if (a && b > std::numeric_limits<std::uint64_t>::max() / a) fail(Errc::LimitExceeded, "size product overflow");
  return a * b;
}
std::uint64_t elements(VaeShape s) { return mul(mul(mul(s.c, s.t), s.h), s.w); }
std::uint64_t rows(VaeShape s) { return mul(mul(s.t, s.h), s.w); }
std::uint64_t frame_elements(VaeShape s) { return mul(mul(s.h, s.w), s.c); }
void poll(const std::function<bool()>& cancel) {
  if (cancel && cancel()) fail(Errc::Cancelled, "cancelled");
}
void finite(std::span<const float> v, const std::function<bool()>& cancel = {}) {
  for (std::size_t i = 0; i < v.size(); ++i) {
    if ((i & 4095) == 0) poll(cancel);
    if (!std::isfinite(v[i])) fail(Errc::Corrupt, "nonfinite host boundary or scale");
  }
}
Error exception_error() {
  try { throw; }
  catch (const Error& e) { return e; }
  catch (const std::bad_alloc&) { return make_error(Errc::OutOfMemory, "Wan2.1 device VAE: host allocation failed"); }
  catch (const std::length_error&) { return make_error(Errc::LimitExceeded, "Wan2.1 device VAE: host allocation bound"); }
  catch (const std::exception& e) { return make_error(Errc::Internal, std::string("Wan2.1 device VAE: ") + e.what()); }
  catch (...) { return make_error(Errc::Internal, "Wan2.1 device VAE: callback/internal exception"); }
}
zethus_op_desc base(zethus_op_kind kind) {
  auto d = host::make_op_desc(); d.kind = kind; d.dtype = ZETHUS_DTYPE_F32;
  if (kind == ZETHUS_OP_CONVERT_ROWS) d.aux_dtype = ZETHUS_DTYPE_F32;
  return d;
}
zethus_op_desc row_op(zethus_op_kind kind, std::uint64_t r, std::uint64_t c) {
  auto d = base(kind); d.rows = static_cast<std::int64_t>(r); d.cols = static_cast<std::int64_t>(c); return d;
}
zethus_op_desc conv_desc(VaeShape s, const model::VaeConvWeights& w, std::size_t history = 0) {
  auto d = base(ZETHUS_OP_CONV); d.aux_dtype = ZETHUS_DTYPE_F32; d.flags = ZETHUS_CONV_BIAS;
  d.channels_in = static_cast<std::int64_t>(w.in_channels);
  d.channels_out = static_cast<std::int64_t>(w.out_channels); d.groups = 1;
  const std::array<std::size_t, 3> extent{s.t, s.h, s.w};
  for (std::size_t a = 0; a < 3; ++a) {
    d.extent[a] = static_cast<std::int64_t>(extent[a]); d.kernel[a] = static_cast<std::int64_t>(w.kernel[a]);
    d.stride[a] = d.dilation[a] = 1;
    d.pad_before[a] = static_cast<std::int64_t>(a == 0 ? w.kernel[0] - 1 - history : w.kernel[a] / 2);
    d.pad_after[a] = static_cast<std::int64_t>(a == 0 ? 0 : w.kernel[a] / 2);
  }
  return d;
}
struct Slab { zethus_op_desc desc; std::uint64_t input_offset, output_offset; };
// The same exact leading-axis halo cut as VaeKit::cut_conv. Stride/dilation 1
// only. Never zero-pad an interior edge or cut a noncontiguous spatial axis.
std::vector<Slab> slabs(const zethus_op_desc& d, std::uint32_t wanted) {
  if (d.kind != ZETHUS_OP_CONV || wanted < 2) return {};
  std::array<std::int64_t, 3> out{};
  for (std::size_t a = 0; a < 3; ++a) {
    if (d.stride[a] != 1 || d.dilation[a] != 1) return {};
    out[a] = d.extent[a] + d.pad_before[a] + d.pad_after[a] - d.kernel[a] + 1;
  }
  std::size_t axis = 0;
  while (axis < 3 && out[axis] == 1) ++axis;
  if (axis == 3 || out[axis] < 2) return {};
  for (std::size_t a = 0; a < axis; ++a) if (d.extent[a] != 1) return {};
  const auto n = std::min<std::int64_t>(wanted, out[axis]);
  std::uint64_t in_row = static_cast<std::uint64_t>(d.channels_in), out_row = static_cast<std::uint64_t>(d.channels_out);
  for (std::size_t a = axis + 1; a < 3; ++a) {
    in_row = mul(in_row, static_cast<std::uint64_t>(d.extent[a])); out_row = mul(out_row, static_cast<std::uint64_t>(out[a]));
  }
  std::vector<Slab> result;
  result.reserve(static_cast<std::size_t>(n));
  for (std::int64_t i = 0; i < n; ++i) {
    const auto begin = out[axis] * i / n, end = out[axis] * (i + 1) / n;
    const auto first = begin - d.pad_before[axis], past = end - d.pad_before[axis] + d.kernel[axis] - 1;
    const auto low = std::max<std::int64_t>(0, first), high = std::min(d.extent[axis], past);
    if (high <= low) return {};
    auto piece = d; piece.extent[axis] = high - low; piece.pad_before[axis] = low - first; piece.pad_after[axis] = past - high;
    result.push_back({piece, mul(mul(static_cast<std::uint64_t>(low), in_row), 4),
                     mul(mul(static_cast<std::uint64_t>(begin), out_row), 4)});
  }
  return result;
}
struct Ref { Id id; std::uint64_t offset{0}; }; // Offset in elements, not bytes.
struct Value { Id id; VaeShape shape; };
struct Step {
  bool gemm{false};
  zethus_op_desc op{};
  zethus_gemm_desc product{};
  std::array<Ref, 4> refs{};
  std::size_t ref_count{0};
};
struct Resource {
  enum class Kind { External, Boundary, Weight, History, Scratch } kind;
  std::uint64_t count;
  std::optional<host::Buffer> device;
  std::size_t first{std::numeric_limits<std::size_t>::max()}, last{0};
  std::uint64_t offset{0}; // Liveness arena offset in bytes.
};
struct ConvBinding { Id filter, bias, history; std::size_t valid{0}; bool skipped{false}; };
}

struct Wan22VaeDecoder::Impl {
  host::Context* ctx;
  VaeConfig config;
  VaeShape latent, output;
  VaeDeviceOptions options;
  VaeDeviceMemory memory;
  std::vector<Resource> resources;
  std::vector<Step> program;
  std::array<std::optional<host::Buffer>, 2> rgb;
  std::optional<host::Arena> scratch_arena;
  unsigned candidate_bank{0};
  bool published{false}, poisoned{false};
  bool device_ready{false};
  std::vector<float> host_input, host_rgb;

  // Construction-only references; destroyed before create returns. No checkpoint
  // tensors are kept in the decoder, and no weight uploads occur during decode.
  std::map<const model::VaeConvWeights*, ConvBinding> bindings;
  std::map<const model::VaeNormWeights*, Id> norms;
  struct Upload { Id id; const std::vector<float>* source; const model::VaeConvWeights* conv; bool phase; };
  std::vector<Upload> uploads;
  Id divisor{0}, mean{0};
  std::optional<host::Buffer> finite_flags;
  std::vector<std::int32_t> host_flags;

  Impl(host::Context& c, VaeConfig cfg, VaeShape s, VaeDeviceOptions o)
      : ctx(&c), config(cfg), latent(s), options(std::move(o)) {
    output = {3, add(mul(s.t - 1, 4), 1), mul(s.h, 8), mul(s.w, 8)};
  }
  ~Impl() { (void)ctx->synchronize(); }
  void bound(std::uint64_t n) const {
    if (!n || n > options.max_tensor_elements || n > MaxElements ||
        n > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()) / 4)
      fail(Errc::LimitExceeded, "tensor/arena exceeds configured or 32-bit bound");
  }
  Id resource(Resource::Kind k, std::uint64_t n) {
    bound(n); const Id id = resources.size(); resources.push_back({k, n, std::nullopt}); return id;
  }
  Value temporary(VaeShape s) { return {resource(Resource::Kind::Scratch, elements(s)), s}; }
  Id upload(const std::vector<float>& v) {
    const auto id = resource(Resource::Kind::Weight, v.size()); uploads.push_back({id, &v, nullptr, false}); return id;
  }
  Id norm_weight(const model::VaeNormWeights& w) {
    auto it = norms.find(&w); if (it != norms.end()) return it->second;
    const auto id = upload(w.gamma); norms.emplace(&w, id); return id;
  }
  ConvBinding& bind(const model::VaeConvWeights& w, VaeShape input, bool phase = false, bool needs_history = false) {
    auto it = bindings.find(&w); if (it != bindings.end()) return it->second;
    const auto filter = resource(Resource::Kind::Weight, w.weight.size());
    uploads.push_back({filter, &w.weight, &w, phase});
    const auto bias = resource(Resource::Kind::Weight, w.bias.size());
    uploads.push_back({bias, &w.bias, phase ? &w : nullptr, phase});
    Id history = External;
    if (w.kernel[0] == 3) {
      // A still's first frame never reads the temporal history: `valid` starts at 0 and the conv
      // pads with zeros, so the two-frame bank was allocated and written for nothing. Only the
      // temporal upsampler's Repeat (zero_repeat) and a multi-frame decode need it. At 1.5K the
      // per-conv banks were 20.8 GB of a 25 GB plan, which is what refused the decode.
      const std::uint64_t frames = (needs_history || input.t > 1) ? 2 : 0;
      if (frames > 0) history = resource(Resource::Kind::History, mul(frame_elements(input), frames));
    }
    return bindings.emplace(&w, ConvBinding{filter, bias, history, 0, false}).first->second;
  }
  void emit(zethus_op_desc d, std::initializer_list<Ref> refs) {
    Step s; s.op = d; s.ref_count = refs.size(); std::copy(refs.begin(), refs.end(), s.refs.begin()); program.push_back(s);
  }
  void copy(Ref x, Ref y, std::uint64_t r, std::uint64_t c) { emit(row_op(ZETHUS_OP_CONVERT_ROWS, r, c), {x, y}); }
  Value normalize(Value x, const model::VaeNormWeights& w, bool silu, bool inplace = false) {
    const auto y = inplace ? x : temporary(x.shape);
    auto d = row_op(ZETHUS_OP_ROW_NORM, rows(x.shape), x.shape.c);
    d.aux_dtype = ZETHUS_DTYPE_F32; d.eps = 1e-12;
    d.flags = ZETHUS_ROWNORM_L2_CLAMP | ZETHUS_ROWNORM_WEIGHT | (silu ? ZETHUS_ROWNORM_SILU : 0u);
    emit(d, {{x.id}, {y.id}, {norm_weight(w)}}); return y;
  }
  Value convolution(Value x, const model::VaeConvWeights& w, bool phase = false, bool zero_repeat = false) {
    auto& b = bind(w, x.shape, phase, zero_repeat);
    const auto valid = b.valid;
    auto source = x;
    if (w.kernel[0] == 3) {
      // Allocate just the actual concatenation, not three max-size conv slots.
      auto s = x.shape; s.t = add(s.t, valid); source = temporary(s);
      const auto f = frame_elements(s);
      if (valid) copy({b.history}, {source.id}, mul(valid, s.h * s.w), s.c);
      copy({x.id}, {source.id, mul(valid, f)}, rows(x.shape), s.c);
      if (b.history != External) {
        const auto keep = std::min<std::size_t>(2, source.shape.t);
        copy({source.id, mul(source.shape.t - keep, f)}, {b.history}, mul(keep, s.h * s.w), s.c);
        b.valid = keep;
      }
      if (zero_repeat && x.shape.t == 1) {
        // Repeat starts with no input from the skipped first latent. The next
        // history must nevertheless be exactly [zero,current], as in the oracle.
        copy({x.id}, {b.history, f}, rows(x.shape), s.c);
        auto zero = row_op(ZETHUS_OP_ROW_NORM, s.h * s.w, s.c);
        zero.aux_dtype = ZETHUS_DTYPE_F32; zero.flags = ZETHUS_ROWNORM_SCALE | ZETHUS_ROWNORM_SHIFT;
        const auto zeros_id = zero_scale(s.c);
        emit(zero, {{x.id}, {b.history}, {zeros_id}, {zeros_id}}); b.valid = 2;
      }
    }
    auto shape = x.shape; shape.c = w.out_channels;
    const auto y = temporary(shape);
    emit(conv_desc(source.shape, w, valid), {{source.id}, {y.id}, {b.filter}, {b.bias}});
    return y;
  }
  // Shared all-zero vectors used only to form the exceptional Repeat history.
  std::map<std::size_t, Id> zeros;
  Id zero_scale(std::size_t c) {
    auto it = zeros.find(c); if (it != zeros.end()) return it->second;
    const auto id = resource(Resource::Kind::Weight, c); zeros.emplace(c, id); return id;
  }
  Value residual(Value x, const model::VaeResidualWeights& w) {
    const auto h = w.shortcut.weight.empty() ? x : convolution(x, w.shortcut);
    auto y = convolution(normalize(x, w.norm1, true), w.conv1);
    y = convolution(normalize(y, w.norm2, true, true), w.conv2);
    emit(row_op(ZETHUS_OP_ADD, rows(y.shape), y.shape.c), {{y.id}, {h.id}, {y.id}}); return y;
  }
  void gemm(zethus_gemm_desc d, Ref a, Ref b, Ref c) {
    Step s; s.gemm = true; s.product = d; s.ref_count = 3; s.refs = {a, b, c, Ref{0}}; program.push_back(s);
  }
  zethus_gemm_desc product(std::uint64_t m, std::uint64_t n, std::uint64_t k) const {
    auto d = host::make_gemm_desc();
    d.m = static_cast<std::int64_t>(m); d.n = static_cast<std::int64_t>(n); d.k = static_cast<std::int64_t>(k); d.batch = 1;
    d.a_type = d.b_type = d.c_type = d.compute_type = ZETHUS_DTYPE_F32;
    d.lda = d.k; d.ldb = d.ldc = d.n; d.alpha = 1;
    d.implementation = options.gemm_implementation.empty() ? nullptr : options.gemm_implementation.c_str(); return d;
  }
  Value attention(Value x, const model::VaeAttentionWeights& w) {
    const auto qkv = convolution(normalize(x, w.norm, false), w.qkv);
    const auto y = temporary(x.shape);
    const auto area = mul(x.shape.h, x.shape.w), c = x.shape.c;
    const auto chunk = std::min<std::uint64_t>(options.attention_query_chunk, area);
    for (std::size_t t = 0; t < x.shape.t; ++t) {
      const auto frame = mul(mul(t, area), mul(c, 3));
      for (std::uint64_t start = 0; start < area; start += chunk) {
        const auto n = std::min(chunk, area - start);
        const auto scores = temporary({static_cast<std::size_t>(area), 1, 1, static_cast<std::size_t>(n)});
        auto qk = product(n, area, c); qk.trans_b = ZETHUS_TRANS_TRANSPOSE;
        qk.lda = qk.ldb = static_cast<std::int64_t>(3 * c); qk.alpha = 1.0 / std::sqrt(static_cast<double>(c));
        gemm(qk, {qkv.id, add(frame, mul(start, 3 * c))}, {qkv.id, add(frame, c)}, {scores.id});
        emit(row_op(ZETHUS_OP_SOFTMAX_ROWS, n, area), {{scores.id}, {scores.id}});
        auto pv = product(n, c, area); pv.ldb = static_cast<std::int64_t>(3 * c);
        gemm(pv, {scores.id}, {qkv.id, add(frame, 2 * c)}, {y.id, mul(add(mul(t, area), start), c)});
      }
    }
    const auto projected = convolution(y, w.projection);
    emit(row_op(ZETHUS_OP_ADD, rows(x.shape), c), {{projected.id}, {x.id}, {projected.id}}); return projected;
  }
  std::map<std::size_t, Id> unit_filters;
  Id nearest_filter(std::size_t c) {
    auto it = unit_filters.find(c); if (it != unit_filters.end()) return it->second;
    const auto id = resource(Resource::Kind::Weight, mul(c, 4)); unit_filters.emplace(c, id); return id;
  }
  Value resample(Value x, const model::VaeResampleWeights& w, bool first) {
    auto y = x;
    if (w.mode == model::VaeResampleMode::Up3d) {
      auto& b = bind(w.temporal, x.shape, true);
      if (first) b.skipped = true; // Fresh -> Repeat; no remembered first input.
      else {
        const bool repeat = b.skipped; b.skipped = false;
        const auto doubled = convolution(x, w.temporal, true, repeat);
        auto shape = x.shape; shape.t = mul(shape.t, 2); y = temporary(shape);
        auto d = base(ZETHUS_OP_DEPTH_TO_SPACE); d.channels_in = static_cast<std::int64_t>(2 * shape.c);
        d.channels_out = static_cast<std::int64_t>(shape.c);
        d.extent[0] = static_cast<std::int64_t>(x.shape.t); d.extent[1] = static_cast<std::int64_t>(shape.h);
        d.extent[2] = static_cast<std::int64_t>(shape.w); d.stride[0] = 2; d.stride[1] = d.stride[2] = 1;
        emit(d, {{doubled.id}, {y.id}});
      }
    }
    auto out_shape = y.shape; out_shape.h = mul(out_shape.h, 2); out_shape.w = mul(out_shape.w, 2); out_shape.c /= 2;
    const auto out = temporary(out_shape);
    // Nearest-exact 2x is a unit grouped transpose, ONE frame at a time. The
    // production four-frame 1170 MiB nearest intermediate is never allocated.
    auto& spatial = bind(w.spatial, y.shape);
    for (std::size_t t = 0; t < y.shape.t; ++t) {
      auto up_shape = y.shape; up_shape.t = 1; up_shape.h = out_shape.h; up_shape.w = out_shape.w;
      const auto up = temporary(up_shape);
      auto d = base(ZETHUS_OP_CONV_TRANSPOSE); d.aux_dtype = ZETHUS_DTYPE_F32;
      d.channels_in = d.channels_out = d.groups = static_cast<std::int64_t>(y.shape.c);
      d.extent[0] = 1; d.extent[1] = static_cast<std::int64_t>(y.shape.h); d.extent[2] = static_cast<std::int64_t>(y.shape.w);
      for (std::size_t a = 0; a < 3; ++a) { d.kernel[a] = d.stride[a] = a ? 2 : 1; d.dilation[a] = 1; }
      emit(d, {{y.id, mul(t, frame_elements(y.shape))}, {up.id}, {nearest_filter(y.shape.c)}});
      emit(conv_desc(up_shape, w.spatial), {{up.id}, {out.id, mul(t, frame_elements(out_shape))}, {spatial.filter}, {spatial.bias}});
    }
    return out;
  }
  void build(const VaeDecoderWeights& w, const VaeScale& scale) {
    resource(Resource::Kind::External, elements(latent));
    resource(Resource::Kind::Boundary, elements(latent));
    resource(Resource::Kind::Boundary, elements(output));
    divisor = upload(scale.inverse_std); mean = upload(scale.mean);
    std::size_t offset = 0;
    for (std::size_t t = 0; t < latent.t; ++t) {
      auto shape = latent; shape.t = 1;
      auto x = temporary(shape);
      auto divide = row_op(ZETHUS_OP_DIV_ROWS, rows(shape), shape.c);
      divide.aux_dtype = ZETHUS_DTYPE_F32;
      emit(divide, {{External, mul(t, frame_elements(shape))}, {x.id}, {divisor}});
      auto shift = row_op(ZETHUS_OP_ROW_NORM, rows(shape), shape.c);
      shift.aux_dtype = ZETHUS_DTYPE_F32; shift.flags = ZETHUS_ROWNORM_SHIFT;
      emit(shift, {{x.id}, {x.id}, {mean}});
      x = convolution(x, w.latent);
      x = convolution(x, w.input);
      x = residual(x, w.middle.first);
      x = attention(x, w.middle.attention);
      x = residual(x, w.middle.second);
      for (std::size_t stage = 0; stage < 4; ++stage) {
        for (const auto& r : w.stages[stage].residuals) x = residual(x, r);
        if (stage < 3) x = resample(x, w.stages[stage].resample, t == 0);
      }
      x = convolution(normalize(x, w.head_norm, true), w.head);
      require(x.shape.c == output.c && x.shape.h == output.h && x.shape.w == output.w &&
              x.shape.t == (t == 0 ? 1u : 4u), "internal decoder chunk geometry");
      copy({x.id}, {Candidate, mul(offset, frame_elements(output))}, rows(x.shape), output.c);
      offset += x.shape.t;
    }
    require(offset == output.t, "internal decoder frame count");
  }
  void op_support(const zethus_op_desc& d) const {
    zethus_error error{}; error.struct_size = sizeof(error);
    const auto s = ctx->api().op_check(&d, &error);
    if (s != ZETHUS_OK) throw host::abi_error("Wan VAE op_check", s, error);
  }
  void gemm_support(const zethus_gemm_desc& d) const {
    zethus_error error{}; error.struct_size = sizeof(error);
    const auto s = ctx->api().gemm_check(&d, &error);
    if (s != ZETHUS_OK) throw host::abi_error("Wan VAE gemm_check", s, error);
  }
  void operand_bound(Ref r, std::uint64_t n) const {
    if (r.id >= resources.size() || r.offset > resources[r.id].count || n > resources[r.id].count - r.offset)
      fail(Errc::Internal, "planned operand leaves its logical buffer");
  }
  void validate_step(const Step& s) const {
    if (s.gemm) {
      const auto& d = s.product;
      auto matrix = [](std::int64_t r, std::int64_t c, std::int64_t ld) {
        require(r > 0 && c > 0 && ld >= c, "planned GEMM matrix geometry");
        return add(mul(static_cast<std::uint64_t>(r - 1), static_cast<std::uint64_t>(ld)), static_cast<std::uint64_t>(c));
      };
      operand_bound(s.refs[0], matrix(d.trans_a ? d.k : d.m, d.trans_a ? d.m : d.k, d.lda));
      operand_bound(s.refs[1], matrix(d.trans_b ? d.n : d.k, d.trans_b ? d.k : d.n, d.ldb));
      operand_bound(s.refs[2], matrix(d.m, d.n, d.ldc));
      return;
    }
    const auto& d = s.op;
    if (d.kind == ZETHUS_OP_CONV || d.kind == ZETHUS_OP_CONV_TRANSPOSE || d.kind == ZETHUS_OP_DEPTH_TO_SPACE) {
      std::uint64_t input_n = static_cast<std::uint64_t>(d.channels_in), output_n = static_cast<std::uint64_t>(d.channels_out);
      std::uint64_t taps = 1;
      for (std::size_t a = 0; a < 3; ++a) {
        require(d.extent[a] > 0, "planned convolution/shuffle extent");
        input_n = mul(input_n, static_cast<std::uint64_t>(d.extent[a]));
        std::int64_t out = 0;
        if (d.kind == ZETHUS_OP_DEPTH_TO_SPACE) out = d.extent[a] * d.stride[a];
        else {
          require(d.kernel[a] > 0 && d.stride[a] > 0 && d.dilation[a] > 0, "planned convolution kernel/stride");
          taps = mul(taps, static_cast<std::uint64_t>(d.kernel[a]));
          if (d.kind == ZETHUS_OP_CONV) {
            const auto padded = d.extent[a] + d.pad_before[a] + d.pad_after[a] - d.dilation[a] * (d.kernel[a] - 1) - 1;
            require(padded >= 0, "planned convolution extent smaller than kernel");
            out = padded / d.stride[a] + 1;
          } else out = (d.extent[a] - 1) * d.stride[a] + d.dilation[a] * (d.kernel[a] - 1) + 1 - d.pad_before[a] - d.pad_after[a];
        }
        require(out > 0, "planned output extent"); output_n = mul(output_n, static_cast<std::uint64_t>(out));
      }
      bound(input_n); bound(output_n);
      operand_bound(s.refs[0], input_n); operand_bound(s.refs[1], output_n);
      if (d.kind != ZETHUS_OP_DEPTH_TO_SPACE) {
        require(d.groups > 0 && d.channels_in % d.groups == 0 && d.channels_out % d.groups == 0, "planned groups");
        operand_bound(s.refs[2], mul(mul(static_cast<std::uint64_t>(d.channels_in), static_cast<std::uint64_t>(d.channels_out / d.groups)), taps));
        if (s.ref_count == 4) operand_bound(s.refs[3], static_cast<std::uint64_t>(d.channels_out));
      }
      return;
    }
    require(d.rows > 0 && d.cols > 0, "planned row operation geometry");
    const auto n = mul(static_cast<std::uint64_t>(d.rows), static_cast<std::uint64_t>(d.cols)); bound(n);
    operand_bound(s.refs[0], n); operand_bound(s.refs[1], n);
    for (std::size_t j = 2; j < s.ref_count; ++j)
      operand_bound(s.refs[j], d.kind == ZETHUS_OP_ADD ? n : static_cast<std::uint64_t>(d.cols));
  }
  zethus_op_desc finite_desc(std::uint64_t r, std::uint64_t c) const {
    auto d = row_op(ZETHUS_OP_FINITE_ROWS, r, c);
    d.aux_dtype = ZETHUS_DTYPE_I32;
    return d;
  }
  void preflight_finite(std::uint64_t n) const {
    if (n / 4096) op_support(finite_desc(n / 4096, 4096));
    if (n % 4096) op_support(finite_desc(1, n % 4096));
  }
  void finite_device(host::BufferRef input, std::uint64_t n, const std::function<bool()>& cancel) {
    poll(cancel);
    if (n / 4096) {
      const std::array<host::BufferRef, 2> refs{input, host::BufferRef{&*finite_flags, 0}};
      check(ctx->op(finite_desc(n / 4096, 4096), refs));
    }
    if (n % 4096) {
      poll(cancel);
      const std::array<host::BufferRef, 2> refs{
          host::BufferRef{input.buffer, add(input.offset_bytes, mul(n - n % 4096, 4))},
          host::BufferRef{&*finite_flags, mul(n / 4096, sizeof(std::int32_t))}};
      check(ctx->op(finite_desc(1, n % 4096), refs));
    }
    poll(cancel);
    check(ctx->synchronize());
    const auto count = static_cast<std::size_t>((n + 4095) / 4096);
    check(ctx->download(*finite_flags, 0, std::as_writable_bytes(std::span(host_flags.data(), count))));
    for (std::size_t i = 0; i < count; ++i) {
      if ((i & 4095) == 0) poll(cancel);
      if (host_flags[i] != 1) fail(Errc::Corrupt, "nonfinite device boundary");
    }
    poll(cancel);
  }
  void preflight() const {
    preflight_finite(elements(latent)); preflight_finite(elements(output));
    // Ask about every actual descriptor, including first/repeat/history padding,
    // partial query chunks and grouped nearest. No probe allocations or uploads.
    for (const auto& s : program) {
      validate_step(s);
      if (s.gemm) gemm_support(s.product);
      else {
        op_support(s.op);
        auto wanted = options.conv_slices;
        if (auto* gate = ctx->op_gate()) wanted = std::max(wanted, gate->slices_wanted(s.op));
        for (const auto& slab : slabs(s.op, wanted)) op_support(slab.desc);
        // Unit slabs also preflight the finest cancellation bound.
        for (const auto& slab : slabs(s.op, std::numeric_limits<std::uint32_t>::max())) op_support(slab.desc);
      }
    }
  }
  void plan_memory() {
    for (std::size_t i = 0; i < program.size(); ++i) {
      for (std::size_t j = 0; j < program[i].ref_count; ++j) {
        auto& r = resources[program[i].refs[j].id]; r.first = std::min(r.first, i); r.last = i;
      }
    }
    // Interval first-fit with coalescing; resources remain at stable offsets on
    // the ordered compute stream. Only dead scratch can be overlapped.
    struct Range { std::uint64_t offset, bytes; };
    std::vector<Range> free;
    std::vector<Id> live;
    auto release = [&](Range v) {
      free.push_back(v); std::sort(free.begin(), free.end(), [](auto a, auto b) { return a.offset < b.offset; });
      std::vector<Range> merged;
      for (const auto r : free) {
        if (!merged.empty() && add(merged.back().offset, merged.back().bytes) == r.offset) merged.back().bytes = add(merged.back().bytes, r.bytes);
        else merged.push_back(r);
      }
      free.swap(merged);
    };
    auto aligned = [](std::uint64_t n) { return add(mul(n, 4), 255) / 256 * 256; };
    std::uint64_t high = 0;
    for (std::size_t i = 0; i < program.size(); ++i) {
      for (auto it = live.begin(); it != live.end();) {
        if (resources[*it].last < i) {
          const auto& r = resources[*it]; release({r.offset, aligned(r.count)}); it = live.erase(it);
        } else ++it;
      }
      for (std::size_t j = 0; j < program[i].ref_count; ++j) {
        const auto id = program[i].refs[j].id; auto& r = resources[id];
        if (r.kind != Resource::Kind::Scratch || r.first != i || std::find(live.begin(), live.end(), id) != live.end()) continue;
        const auto bytes = aligned(r.count);
        auto it = std::find_if(free.begin(), free.end(), [&](auto v) { return v.bytes >= bytes; });
        if (it == free.end()) { r.offset = high; high = add(high, bytes); }
        else {
          r.offset = it->offset; it->offset = add(it->offset, bytes); it->bytes -= bytes;
          if (!it->bytes) free.erase(it);
        }
        live.push_back(id);
      }
    }
    bound(high / 4); memory.scratch_bytes = high;
    for (const auto& r : resources) {
      const auto bytes = mul(r.count, 4);
      if (r.kind == Resource::Kind::Weight) memory.weights_bytes = add(memory.weights_bytes, bytes);
      if (r.kind == Resource::Kind::History) memory.history_bytes = add(memory.history_bytes, bytes);
    }
    const auto flag_count = (std::max(elements(latent), elements(output)) + 4095) / 4096;
    bound(flag_count); host_flags.resize(static_cast<std::size_t>(flag_count));
    memory.boundary_bytes = add(add(mul(elements(latent), 4), mul(elements(output), 8)),
                                mul(flag_count, sizeof(std::int32_t)));
    memory.total_bytes = add(add(memory.weights_bytes, memory.history_bytes), add(memory.scratch_bytes, memory.boundary_bytes));
    if (memory.total_bytes > options.max_device_bytes) {
      fail(Errc::LimitExceeded, strf("owned device memory exceeds configured budget (%llu MB planned: weights %llu, history %llu, scratch %llu, boundary %llu; cap %llu MB)",
                                     static_cast<unsigned long long>(memory.total_bytes >> 20),
                                     static_cast<unsigned long long>(memory.weights_bytes >> 20),
                                     static_cast<unsigned long long>(memory.history_bytes >> 20),
                                     static_cast<unsigned long long>(memory.scratch_bytes >> 20),
                                     static_cast<unsigned long long>(memory.boundary_bytes >> 20),
                                     static_cast<unsigned long long>(options.max_device_bytes >> 20)));
    }
    const auto info = take(ctx->info());
    if (info.free_memory_bytes && memory.total_bytes > info.free_memory_bytes) fail(Errc::OutOfMemory, "planned decoder exceeds free device memory");
  }
  void initialize() {
    if (device_ready) return;
    // All validation, planning and descriptor checks have finished before here.
    scratch_arena.emplace(take(host::Arena::create(*ctx, memory.scratch_bytes)));
    for (Id id = 1; id < resources.size(); ++id) {
      auto& r = resources[id];
      if (id == Candidate) continue;
      if (r.kind == Resource::Kind::Scratch) r.device.emplace(take(scratch_arena->carve(r.offset, mul(r.count, 4))));
      else r.device.emplace(take(ctx->allocate(mul(r.count, 4))));
    }
    for (auto& b : rgb) b.emplace(take(ctx->allocate(mul(elements(output), 4))));
    for (const auto& u : uploads) {
      const auto& src = *u.source;
      std::vector<float> permuted;
      if (u.conv) {
        const auto& w = *u.conv; permuted.resize(src.size());
        if (src.size() == w.bias.size() && u.id != bindings.at(&w).filter) {
          for (std::size_t c = 0; c < w.in_channels; ++c)
            for (std::size_t p = 0; p < 2; ++p) permuted[2 * c + p] = src[p * w.in_channels + c];
        } else {
          const auto taps = mul(mul(w.kernel[0], w.kernel[1]), w.kernel[2]);
          for (std::size_t out = 0; out < w.out_channels; ++out) {
            const auto original = u.phase ? (out % 2) * w.in_channels + out / 2 : out;
            for (std::size_t tap = 0; tap < taps; ++tap)
              for (std::size_t in = 0; in < w.in_channels; ++in)
                permuted[(out * taps + tap) * w.in_channels + in] = src[(original * w.in_channels + in) * taps + tap];
          }
        }
      }
      const std::span<const float> values = u.conv ? std::span<const float>(permuted) : std::span<const float>(src);
      check(ctx->upload(*resources[u.id].device, 0, std::as_bytes(values)));
    }
    finite_flags.emplace(take(ctx->allocate(mul(host_flags.size(), sizeof(std::int32_t)))));
    for (const auto& [c, id] : zeros) {
      const std::vector<float> v(c, 0); check(ctx->upload(*resources[id].device, 0, std::as_bytes(std::span<const float>(v))));
    }
    for (const auto& [c, id] : unit_filters) {
      const std::vector<float> v(c * 4, 1); check(ctx->upload(*resources[id].device, 0, std::as_bytes(std::span<const float>(v))));
    }
    host_input.resize(static_cast<std::size_t>(elements(latent))); host_rgb.resize(static_cast<std::size_t>(elements(output)));
    check(ctx->synchronize());
    // Pointer-bearing construction tables never survive create.
    uploads.clear(); bindings.clear(); norms.clear(); zeros.clear(); unit_filters.clear();
    device_ready = true;
  }
  host::BufferRef ref(Ref r, host::BufferRef input) const {
    if (r.id == External) return {input.buffer, add(input.offset_bytes, mul(r.offset, 4))};
    const auto* b = r.id == Candidate ? &*rgb[candidate_bank] : &*resources[r.id].device;
    return {b, mul(r.offset, 4)};
  }
  void validate_ref(host::BufferRef input) const {
    require(input.buffer && input.buffer->raw() && input.offset_bytes % 4 == 0 &&
            input.offset_bytes <= input.buffer->size_bytes() && mul(elements(latent), 4) <= input.buffer->size_bytes() - input.offset_bytes,
            "invalid device input range/alignment");
    const auto begin = add(input.buffer->base_offset(), input.offset_bytes), end = add(begin, mul(elements(latent), 4));
    auto alias = [&](const host::Buffer& b) {
      if (b.raw() == input.buffer->raw() && begin < add(b.base_offset(), b.size_bytes()) && b.base_offset() < end)
        fail(Errc::InvalidArgument, "device input aliases decoder storage");
    };
    for (const auto& b : rgb) alias(*b);
    alias(*finite_flags);
    for (Id i = 1; i < resources.size(); ++i) if (resources[i].device) alias(*resources[i].device);
  }
  void execute(host::BufferRef input, const std::function<bool()>& cancel, VaeTensor* host_output = nullptr) {
    if (poisoned) fail(Errc::Device, "a failed synchronization left this decoder unusable");
    finite_device(input, elements(latent), cancel);
    for (const auto& s : program) {
      poll(cancel);
      std::array<host::BufferRef, 4> refs{};
      for (std::size_t i = 0; i < s.ref_count; ++i) refs[i] = ref(s.refs[i], input);
      if (s.gemm) {
        // GEMMs do not go through OpGate, hence the explicit polls on both sides.
        (void)take(ctx->gemm(s.product, refs[0], refs[1], refs[2])); poll(cancel);
      } else {
        auto wanted = options.conv_slices;
        if (auto* gate = ctx->op_gate()) wanted = std::max(wanted, gate->slices_wanted(s.op));
        const auto pieces = slabs(s.op, wanted);
        if (pieces.empty()) check(ctx->op(s.op, std::span<const host::BufferRef>(refs.data(), s.ref_count)));
        else for (const auto& p : pieces) {
          poll(cancel);
          // A newly installed/dynamic gate may ask for a descriptor not used in
          // create's cuts. Never dispatch a descriptor the backend has refused.
          op_support(p.desc);
          auto part = refs; part[0].offset_bytes = add(part[0].offset_bytes, p.input_offset);
          part[1].offset_bytes = add(part[1].offset_bytes, p.output_offset);
          check(ctx->op(p.desc, std::span<const host::BufferRef>(part.data(), s.ref_count)));
        }
      }
      poll(cancel);
    }
    finite_device({&*rgb[candidate_bank], 0}, elements(output), cancel);
    if (host_output) {
      check(ctx->download(*rgb[candidate_bank], 0, std::as_writable_bytes(std::span(host_rgb))));
      finite(host_rgb, cancel);
      const auto n = static_cast<std::size_t>(rows(output));
      for (std::size_t r = 0; r < n; ++r) {
        if ((r & 4095) == 0) poll(cancel);
        for (std::size_t c = 0; c < 3; ++c) host_output->values[c * n + r] = host_rgb[r * 3 + c];
      }
    }
    poll(cancel); // Nothing can be queued or fail after this commit.
    published = true; candidate_bank ^= 1;
  }
  Error drain_error(Error original) noexcept {
    try {
      auto s = ctx->synchronize();
      if (!s) { poisoned = true; return std::move(s).take_error(); }
    } catch (...) { poisoned = true; return make_error(Errc::Device, "Wan VAE error drain threw"); }
    return original;
  }
};

Result<Wan22VaeDecoder> Wan22VaeDecoder::create(host::Context& ctx, const VaeDecoderWeights& weights,
    VaeConfig config, VaeShape shape, const VaeScale& scale, VaeDeviceOptions options,
    bool initialize_now) {
  try {
    require(shape.c && shape.t && shape.h && shape.w && shape.c == config.z_dim, "fixed latent geometry/channel mismatch");
    require(options.attention_query_chunk && options.conv_slices && options.max_tensor_elements &&
            options.max_tensor_elements <= MaxElements && options.max_device_bytes, "invalid device options");
    model::VaeOptions validation; validation.max_tensor_elements = static_cast<std::size_t>(options.max_tensor_elements);
    validation.attention_query_chunk = options.attention_query_chunk;
    check(model::vae_validate_decoder(weights, config, validation));
    require(scale.mean.size() == shape.c && scale.inverse_std.size() == shape.c, "scale channel mismatch");
    finite(scale.mean); finite(scale.inverse_std);
    for (const float v : scale.inverse_std) require(v > 0, "scale inverse_std must be positive finite");
    auto impl = std::make_unique<Impl>(ctx, config, shape, std::move(options));
    impl->bound(elements(shape)); impl->bound(elements(impl->output));
    host::trace_mark("wvae_build_begin");
    impl->build(weights, scale);
    host::trace_mark("wvae_built");
    impl->plan_memory();
    host::trace_mark("wvae_planned");
    impl->preflight();
    host::trace_mark("wvae_preflighted");
    if (initialize_now) impl->initialize();
    host::trace_mark("wvae_initialized");
    return Wan22VaeDecoder(std::move(impl));
  } catch (...) { return exception_error(); }
}
Status Wan22VaeDecoder::initialize_device() {
  if (!impl_) return make_error(Errc::InvalidHandle, "Wan VAE decoder moved from");
  try { impl_->initialize(); return {}; }
  catch (...) { return impl_->drain_error(exception_error()); }
}
Wan22VaeDecoder::Wan22VaeDecoder(std::unique_ptr<Impl> p) : impl_(std::move(p)) {}
Wan22VaeDecoder::Wan22VaeDecoder(Wan22VaeDecoder&&) noexcept = default;
Wan22VaeDecoder& Wan22VaeDecoder::operator=(Wan22VaeDecoder&&) noexcept = default;
Wan22VaeDecoder::~Wan22VaeDecoder() = default;
Status Wan22VaeDecoder::decode_device(host::BufferRef input, const std::function<bool()>& cancel) {
  if (!impl_) return make_error(Errc::InvalidHandle, "Wan VAE decoder moved from");
  if (!impl_->device_ready) return make_error(Errc::InvalidArgument, "Wan VAE decoder device buffers are not initialized");
  try { impl_->validate_ref(input); impl_->execute(input, cancel); return {}; }
  catch (...) { return impl_->drain_error(exception_error()); }
}
Result<VaeTensor> Wan22VaeDecoder::decode(const VaeTensor& input, const std::function<bool()>& cancel) {
  if (!impl_) return make_error(Errc::InvalidHandle, "Wan VAE decoder moved from");
  if (!impl_->device_ready) return make_error(Errc::InvalidArgument, "Wan VAE decoder device buffers are not initialized");
  try {
    if (impl_->poisoned) fail(Errc::Device, "a failed synchronization left this decoder unusable");
    poll(cancel); require(input.shape == impl_->latent && input.values.size() == elements(impl_->latent), "host latent shape/storage mismatch");
    finite(input.values, cancel);
    VaeTensor out{impl_->output, std::vector<float>(static_cast<std::size_t>(elements(impl_->output)))};
    const auto n = static_cast<std::size_t>(rows(input.shape));
    for (std::size_t r = 0; r < n; ++r) {
      if ((r & 4095) == 0) poll(cancel);
      for (std::size_t c = 0; c < input.shape.c; ++c) impl_->host_input[r * input.shape.c + c] = input.values[c * n + r];
    }
    check(impl_->ctx->upload(*impl_->resources[HostInput].device, 0, std::as_bytes(std::span<const float>(impl_->host_input))));
    impl_->execute({&*impl_->resources[HostInput].device, 0}, cancel, &out); return out;
  } catch (...) { return impl_->drain_error(exception_error()); }
}
host::BufferRef Wan22VaeDecoder::last_output() const noexcept {
  return impl_ && impl_->published ? host::BufferRef{&*impl_->rgb[impl_->candidate_bank ^ 1], 0} : host::BufferRef{};
}
VaeShape Wan22VaeDecoder::output_shape() const noexcept { return impl_ ? impl_->output : VaeShape{}; }
VaeDeviceMemory Wan22VaeDecoder::device_memory() const noexcept { return impl_ ? impl_->memory : VaeDeviceMemory{}; }

} // namespace zethus::wan22
