// Stage B3-B: the native Krea 2 DiT forward (the SingleStreamDiT port, krea2_mmdit.py).
//
// The DiT-level pieces run on the device, with host vectors only at the input/output/cache boundaries:
//   first       Linear(64, 6144, bias) - the patchified latent [T, 64] -> [T, 6144]
//   txtfusion   2 layerwise + 2 refiner TextFusionBlocks (prenorm, qknorm, sigmoid gate,
//               no rope, SwiGLU) and the projector Linear(12, 1) - the [L, 12, 2560] text
//               stack -> [L, 2560]; the layerwise blocks attend over the 12 layer tokens
//               of each position, the refiner blocks over the L positions
//   txtmlp      RMSNorm(2560) + Linear(2560, 6144) + GELU(tanh) + Linear(6144, 6144)
//   tmlp / tproj  Linear(256, 6144) + GELU(tanh) + Linear(6144, 6144) / Linear(6144, 36864) -
//               the time vector (prepare_timestep: t = tmlp(temb(t)), tvec = tproj(t))
//   last        RMSNorm(6144) + Linear(6144, 64) + SimpleModulation (scale, shift = t + lin)
//
// The 28 Krea 2 blocks run through the native krea2_turbo_block (B2). The worker's
// DoubleSharedModulation (out = vec + mod.lin; chunk(6)) is mapped onto the native blocks'
// no-AdaLN modulation [rows, 6, D] with the H3Block chunk order
// [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp]:
//   worker chunk 0 = prescale -> H3 chunk 1 (scale_msa)
//   worker chunk 1 = preshift -> H3 chunk 0 (shift_msa)
//   worker chunk 2 = pregate  -> H3 chunk 2 (gate_msa)
//   worker chunk 3 = postscale -> H3 chunk 4 (scale_mlp)
//   worker chunk 4 = postshift -> H3 chunk 3 (shift_mlp)
//   worker chunk 5 = postgate  -> H3 chunk 5 (gate_mlp)
//
// Not yet ported (documented as the next stages): the real interleaved 3-axis rope of the K2
// blocks (the native K2 blocks run the identity rope), and the attention mask / the pad to a
// multiple of 256 (the smoke run feeds all-valid tokens). The VAE decodes are the next stage.
#include "zethus/core/dit2d_k2_dit.hpp"

#include "ltx25_device.hpp"
#include "zethus/core/backend_host.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <list>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "zethus/core/dit2d_krea_block.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::core::dit2d {
namespace {

constexpr std::uint32_t kFeatures = 6144, kTdim = 256, kTxtdim = 2560;
constexpr std::uint32_t kTxtLayers = 12, kTxtHeads = 20, kTxtHeadDim = 128, kTxtFfn = 6912;
inline DType kBlockActivation() { return DType::BF16; }
inline std::uint32_t act_bytes(DType act) { return act == DType::F32 ? 4u : 2u; }

// One F32/BF16 tensor's values as floats.
Result<std::vector<float>> read_f32(const SafetensorsFile& file, const std::string& name) {
  const TensorInfo* t = file.index().find(name);
  if (t == nullptr || (t->dtype != DType::F32 && t->dtype != DType::BF16)) {
    return make_error(Errc::NotFound, strf("dit2d(K2): %s is not an F32/BF16 tensor", name.c_str()));
  }
  Result<std::span<const std::byte>> bytes = file.tensor_bytes(*t);
  if (!bytes) return std::move(bytes).take_error();
  std::vector<float> out(t->element_count);
  if (t->dtype == DType::F32) {
    std::memcpy(out.data(), bytes.value().data(), out.size() * 4);
  } else {
    const auto* p = reinterpret_cast<const std::uint16_t*>(bytes.value().data());
    for (std::uint64_t i = 0; i < out.size(); ++i) out[i] = bf16_to_f32(p[i]);
  }
  return out;
}

// A host float matrix from a 2-D F32/BF16 tensor: [rows, cols].
struct Mat {
  std::vector<float> v;
  std::uint32_t rows{0}, cols{0};
};

Result<Mat> read_mat(const SafetensorsFile& file, const std::string& name) {
  const TensorInfo* t = file.index().find(name);
  if (t == nullptr || t->rank != 2 || (t->dtype != DType::F32 && t->dtype != DType::BF16)) {
    return make_error(Errc::NotFound, strf("dit2d(K2): %s is not a 2-D F32/BF16 tensor", name.c_str()));
  }
  Result<std::span<const std::byte>> bytes = file.tensor_bytes(*t);
  if (!bytes) return std::move(bytes).take_error();
  Mat m;
  m.rows = static_cast<std::uint32_t>(t->dims[0]);
  m.cols = static_cast<std::uint32_t>(t->dims[1]);
  m.v.resize(static_cast<std::size_t>(m.rows) * m.cols);
  if (t->dtype == DType::F32) {
    std::memcpy(m.v.data(), bytes.value().data(), m.v.size() * 4);
  } else {
    const auto* p = reinterpret_cast<const std::uint16_t*>(bytes.value().data());
    for (std::size_t i = 0; i < m.v.size(); ++i) m.v[i] = bf16_to_f32(p[i]);
  }
  return m;
}

struct Lin {
  Mat w;
  std::vector<float> b;  // empty when the layer has no bias
  // The adapters folded into dev_w (the text-fusion linears): every device weight made for this layer takes them, at construction
  // and again whenever release_transient has let the folded one go and the base goes up afresh (ensure_dev_linear).
  const models::AdapterStack* adapters{nullptr};
  std::string module;
  mutable std::optional<host::Buffer> dev_w, dev_b;
};

// `name` is the module path ("first", "tmlp.0", "txtfusion.layerwise_blocks.1.attn.wq").
Result<Lin> read_lin(const SafetensorsFile& file, const std::string& name, bool bias) {
  Result<Mat> m = read_mat(file, name + ".weight");
  if (!m) return std::move(m).take_error();
  Lin l{std::move(m).value(), {}};
  if (bias) {
    Result<std::vector<float>> bv = read_f32(file, name + ".bias");
    if (!bv) return std::move(bv).take_error();
    if (bv.value().size() != l.w.rows) {
      return make_error(Errc::Corrupt, strf("dit2d(K2): %s.bias is %zu, want %u", name.c_str(), bv.value().size(), l.w.rows));
    }
    l.b = std::move(bv).value();
  }
  return l;
}

Result<std::vector<float>> decode_factor_f32(std::span<const std::byte> raw, DType dt, std::size_t count) {
  std::vector<float> out(count);
  if (dt == DType::F32) {
    if (raw.size() < count * 4) return make_error(Errc::Corrupt, "dit2d(K2): adapter F32 factor truncated");
    std::memcpy(out.data(), raw.data(), count * 4);
  } else if (dt == DType::BF16) {
    if (raw.size() < count * 2) return make_error(Errc::Corrupt, "dit2d(K2): adapter BF16 factor truncated");
    const auto* src = reinterpret_cast<const std::uint16_t*>(raw.data());
    for (std::size_t i = 0; i < count; ++i) out[i] = bf16_to_f32(src[i]);
  } else if (dt == DType::F16) {
    if (raw.size() < count * 2) return make_error(Errc::Corrupt, "dit2d(K2): adapter F16 factor truncated");
    const auto* src = reinterpret_cast<const std::uint16_t*>(raw.data());
    for (std::size_t i = 0; i < count; ++i) out[i] = f16_to_f32(src[i]);
  } else {
    return make_error(Errc::Unsupported, "dit2d(K2): unsupported adapter factor dtype");
  }
  return out;
}

Status ensure_dev_linear(host::Context& ctx, const Lin& l);

// Folds each adapter into the layer's device weight: dev_w += factor * (B @ A)
// as a single GEMM per adapter. The host triple loop this replaces cost ~100s+ at rank 256 (scalar
// F32 MACs over every txtfusion linear); the device merge is milliseconds of GEMM plus the uploads.
// Called by ensure_dev_linear on a device weight it has just made (never on one already folded: a
// second fold would add the adapters twice), which is at construction and after every transient release.
Status apply_device_adapters(host::Context& ctx, const Lin& dst, std::string_view module,
                             const models::AdapterStack* adapters) {
  if (adapters == nullptr) return {};
  const std::span<const models::AdapterFactors> layers = adapters->layers(module);
  if (layers.empty()) return {};
  if (!dst.dev_w) return make_error(Errc::Internal, "dit2d(K2): an adapter fold was asked before the layer's base was on the device");
  for (const models::AdapterFactors& f : layers) {
    if (f.out_features != dst.w.rows || f.in_features != dst.w.cols) {
      return make_error(Errc::InvalidArgument,
                        strf("dit2d(K2): adapter for %.*s has shape %ux%u, want %ux%u",
                             static_cast<int>(module.size()), module.data(),
                             f.out_features, f.in_features, dst.w.rows, dst.w.cols));
    }
    const std::size_t a_count = static_cast<std::size_t>(f.rank) * f.in_features;
    const std::size_t b_count = static_cast<std::size_t>(f.out_features) * f.rank;
    Result<std::vector<float>> a = decode_factor_f32(f.a, f.storage, a_count);
    if (!a) return std::move(a).take_error();
    Result<std::vector<float>> b = decode_factor_f32(f.b, f.storage, b_count);
    if (!b) return std::move(b).take_error();
    Result<host::Buffer> dev_a = ctx.allocate(a_count * sizeof(float));
    if (!dev_a) return std::move(dev_a).take_error();
    if (Status s = ctx.upload(dev_a.value(), 0, std::as_bytes(std::span<const float>(a.value()))); !s.ok()) return s;
    Result<host::Buffer> dev_b = ctx.allocate(b_count * sizeof(float));
    if (!dev_b) return std::move(dev_b).take_error();
    if (Status s = ctx.upload(dev_b.value(), 0, std::as_bytes(std::span<const float>(b.value()))); !s.ok()) return s;
    zethus::ltx25::detail::GemmShape g;
    g.m = dst.w.rows;
    g.n = dst.w.cols;
    g.k = f.rank;
    g.trans_b = false;  // A is [rank, cols] row-major: C += alpha * B @ A
    g.lda = f.rank;
    g.ldb = dst.w.cols;
    g.ldc = dst.w.cols;
    g.alpha = f.factor;
    g.beta = 1.0;
    const host::BufferRef a_ref{&dev_a.value(), 0};
    const host::BufferRef b_ref{&dev_b.value(), 0};
    const host::BufferRef c_ref{&*dst.dev_w, 0};
    if (Status s = zethus::ltx25::detail::run_gemm(ctx, "", g, b_ref, a_ref, c_ref); !s.ok()) return s;
  }
  return {};
}

inline Status run_op(host::Context& ctx, const zethus_op_desc& desc, std::initializer_list<host::BufferRef> refs) {
  return ctx.op(desc, std::span<const host::BufferRef>(refs.begin(), refs.size()));
}

Status ensure_dev_vector(host::Context& ctx, std::span<const float> values, std::optional<host::Buffer>& dev) {
  if (dev) return {};
  Result<host::Buffer> made = ctx.allocate(values.size() * sizeof(float));
  if (!made) return std::move(made).take_error();
  if (Status s = ctx.upload(made.value(), 0, std::as_bytes(values)); !s.ok()) return s;
  dev.emplace(std::move(made).value());
  return {};
}

Status ensure_dev_linear(host::Context& ctx, const Lin& l) {
  if (!l.dev_w && l.adapters != nullptr) {
    // The base goes up and the fold goes onto it, exactly once per device weight: the first time, and every time after
    // release_transient (or free_prompt_weights) let the folded weight go - the host base is the checkpoint's, without the adapters.
    if (Status s = ensure_dev_vector(ctx, l.w.v, l.dev_w); !s.ok()) return s;
    if (Status s = apply_device_adapters(ctx, l, l.module, l.adapters); !s.ok()) {
      l.dev_w.reset();  // nothing half folded stays behind for the next attempt
      return s;
    }
  } else if (Status s = ensure_dev_vector(ctx, l.w.v, l.dev_w); !s.ok()) {
    return s;
  }
  return l.b.empty() ? Status{} : ensure_dev_vector(ctx, l.b, l.dev_b);
}

// y = x @ W^T (+ b), entirely on the device. x is [n, cols], y is [n, rows].
Status device_linear(host::Context& ctx, const Lin& l, const host::BufferRef& x, std::uint32_t n,
                     const host::BufferRef& y) {
  if (Status s = ensure_dev_linear(ctx, l); !s.ok()) return s;
  zethus::ltx25::detail::GemmShape g;
  g.m = n;
  g.n = l.w.rows;
  g.k = l.w.cols;
  g.trans_b = true;
  g.lda = g.ldb = l.w.cols;
  g.ldc = l.w.rows;
  if (Status s = zethus::ltx25::detail::run_gemm(ctx, "", g, x, {&*l.dev_w, 0}, y); !s.ok()) return s;
  if (!l.dev_b) return {};
  zethus_op_desc bias = zethus::ltx25::detail::op_desc(ZETHUS_OP_BIAS_ADD, DType::F32, n, l.w.rows);
  bias.aux_dtype = ZETHUS_DTYPE_F32;
  return run_op(ctx, bias, {y, y, {&*l.dev_b, 0}});
}

// Compatibility boundary for the small host-owned time inputs (the time vector is wanted on the host too, for the
// modulation rows). Tensor math stays on the device. The two buffers are kept between calls: the HIP context has no pool, and a
// hipFree waits for the queue, so a per-step allocate/free pair stalls the GPU at every boundary.
Status matvec_cached(host::Context& ctx, const Lin& l, const float* x, std::uint32_t n, float* y,
                     std::optional<host::Buffer>& dx, std::optional<host::Buffer>& dy) {
  const std::size_t x_count = static_cast<std::size_t>(n) * l.w.cols;
  const std::size_t y_count = static_cast<std::size_t>(n) * l.w.rows;
  if (!dx || dx->size_bytes() < x_count * sizeof(float)) {
    Result<host::Buffer> made = ctx.allocate(x_count * sizeof(float));
    if (!made) return std::move(made).take_error();
    dx.emplace(std::move(made).value());
  }
  if (!dy || dy->size_bytes() < y_count * sizeof(float)) {
    Result<host::Buffer> made = ctx.allocate(y_count * sizeof(float));
    if (!made) return std::move(made).take_error();
    dy.emplace(std::move(made).value());
  }
  if (Status s = ctx.upload(*dx, 0, std::as_bytes(std::span<const float>(x, x_count))); !s.ok()) return s;
  if (Status s = device_linear(ctx, l, {&*dx, 0}, n, {&*dy, 0}); !s.ok()) return s;
  return ctx.download(*dy, 0, std::as_writable_bytes(std::span<float>(y, y_count)));
}

// rows @ W^T (+ b), [n, cols] -> n rows written into `dst` at `offset`: the rows go up, and what the projection makes of them
// stays where it is read. `staging` is the rows' buffer, kept between calls like matvec_cached's.
Status project_rows_into(host::Context& ctx, const Lin& l, std::span<const float> rows, std::uint32_t n,
                         std::optional<host::Buffer>& staging, host::Buffer& dst, std::uint64_t offset) {
  const std::size_t x_count = static_cast<std::size_t>(n) * l.w.cols;
  if (!staging || staging->size_bytes() < x_count * sizeof(float)) {
    Result<host::Buffer> made = ctx.allocate(x_count * sizeof(float));
    if (!made) return std::move(made).take_error();
    staging.emplace(std::move(made).value());
  }
  if (Status s = ctx.upload(*staging, 0, std::as_bytes(rows)); !s.ok()) return s;
  return device_linear(ctx, l, {&*staging, 0}, n, {&dst, offset});
}

Status zero_center_rms_norm(host::Context& ctx, const host::BufferRef& x, const host::BufferRef& y,
                            std::uint64_t rows, std::uint32_t cols, const host::Buffer& scale,
                            DType activation = DType::F32) {
  zethus_op_desc d = zethus::ltx25::detail::op_desc(ZETHUS_OP_ROW_NORM, activation, rows, cols);
  d.aux_dtype = ZETHUS_DTYPE_F32;
  d.flags = ZETHUS_ROWNORM_RMS | ZETHUS_ROWNORM_SCALE | ZETHUS_ROWNORM_SCALE_PLUS_ONE;
  d.eps = 1e-5F;
  return run_op(ctx, d, {x, y, {&scale, 0}});
}

// The worker's temb: out = cat(cos(t * tfactor * freqs), sin(t * tfactor * freqs)),
// freqs = exp(-log(period) * arange(half) / half).
std::vector<float> temb(double t, std::uint32_t dim, float period, float tfactor) {
  const std::uint32_t half = dim / 2;
  std::vector<float> out(dim);
  const double arg = t * tfactor;
  for (std::uint32_t i = 0; i < half; ++i) {
    const double freq = std::exp(-std::log(period) * static_cast<double>(i) / half);
    const double a = arg * freq;
    out[i] = static_cast<float>(std::cos(a));
    out[half + i] = static_cast<float>(std::sin(a));
  }
  return out;
}

float gelu_tanh(float x) {
  const float inner = 0.7978845608028654F * (x + 0.044715F * x * x * x);
  return 0.5F * x * (1.0F + std::tanh(inner));
}

// One TextFusionBlock over `n` tokens of dim 2560 (krea2_mmdit.py TextFusionBlock): prenorm ->
// attention(wq, wk, wv, qknorm, sigmoid gate, no rope) + residual; postnorm -> SwiGLU + residual.
struct TextFusionBlockW {
  Lin wq, wk, wv, wo, gate;
  Lin mlp_gate, mlp_up, mlp_down;
  std::vector<float> qnorm, knorm, prenorm, postnorm;
  mutable std::optional<host::Buffer> dev_qnorm, dev_knorm, dev_prenorm, dev_postnorm;
};

struct TextFusionScratch {
  std::uint64_t sequence_capacity{0}, scores_capacity{0};
  std::optional<host::Buffer> normed, q, k, v, gate, qh, kh, vh, scores, ctxh, attn, out, g, u;

  Status ensure(host::Context& ctx, std::uint32_t B, std::uint32_t N) {
    const std::uint64_t S = static_cast<std::uint64_t>(B) * N;
    const std::uint64_t scores_values = static_cast<std::uint64_t>(kTxtHeads) * B * N * N;
    if (normed && sequence_capacity >= S && scores_capacity >= scores_values) return {};
    if (normed) {
      if (Status s = ctx.synchronize(); !s.ok()) return s;
    }
    TextFusionScratch fresh;
    fresh.sequence_capacity = std::max(sequence_capacity, S);
    fresh.scores_capacity = std::max(scores_capacity, scores_values);
    const std::uint64_t act = fresh.sequence_capacity * kTxtdim * sizeof(float);
    const std::uint64_t ffn = fresh.sequence_capacity * kTxtFfn * sizeof(float);
    struct Item {
      std::optional<host::Buffer>* slot;
      std::uint64_t bytes;
    };
    const Item items[] = {{&fresh.normed, act}, {&fresh.q, act}, {&fresh.k, act}, {&fresh.v, act},
                          {&fresh.gate, act}, {&fresh.qh, act}, {&fresh.kh, act}, {&fresh.vh, act},
                          {&fresh.scores, fresh.scores_capacity * sizeof(float)}, {&fresh.ctxh, act},
                          {&fresh.attn, act}, {&fresh.out, act}, {&fresh.g, ffn}, {&fresh.u, ffn}};
    for (const Item& item : items) {
      Result<host::Buffer> buffer = ctx.allocate(std::max<std::uint64_t>(item.bytes, 16));
      if (!buffer) return std::move(buffer).take_error();
      item.slot->emplace(std::move(buffer).value());
    }
    *this = std::move(fresh);
    return {};
  }
};

// B independent [N,D] text sequences stay in one device graph. HEADS_SPLIT's [H,B*N,d]
// layout is exactly the [H*B,N,d] batch layout used by both attention GEMMs.
Status text_fusion_block(host::Context& ctx, const TextFusionBlockW& b, const host::BufferRef& x,
                         std::uint32_t B, std::uint32_t N, TextFusionScratch& sc) {
  constexpr std::uint32_t D = kTxtdim, H = kTxtHeads, d = kTxtHeadDim;
  static_assert(H * d == D, "the Krea 2 text fusion has no GQA");
  if (B == 0 || N == 0) return make_error(Errc::InvalidArgument, "dit2d(K2): empty text-fusion sequence");
  if (Status s = sc.ensure(ctx, B, N); !s.ok()) return s;
  if (Status s = ensure_dev_vector(ctx, b.prenorm, b.dev_prenorm); !s.ok()) return s;
  if (Status s = ensure_dev_vector(ctx, b.postnorm, b.dev_postnorm); !s.ok()) return s;
  if (Status s = ensure_dev_vector(ctx, b.qnorm, b.dev_qnorm); !s.ok()) return s;
  if (Status s = ensure_dev_vector(ctx, b.knorm, b.dev_knorm); !s.ok()) return s;
  const std::uint32_t S = B * N;

  if (Status s = zero_center_rms_norm(ctx, x, {&*sc.normed, 0}, S, D, *b.dev_prenorm); !s.ok()) return s;
  if (Status s = device_linear(ctx, b.wq, {&*sc.normed, 0}, S, {&*sc.q, 0}); !s.ok()) return s;
  if (Status s = device_linear(ctx, b.wk, {&*sc.normed, 0}, S, {&*sc.k, 0}); !s.ok()) return s;
  if (Status s = device_linear(ctx, b.wv, {&*sc.normed, 0}, S, {&*sc.v, 0}); !s.ok()) return s;
  if (Status s = device_linear(ctx, b.gate, {&*sc.normed, 0}, S, {&*sc.gate, 0}); !s.ok()) return s;
  if (Status s = zero_center_rms_norm(ctx, {&*sc.q, 0}, {&*sc.q, 0}, static_cast<std::uint64_t>(S) * H, d, *b.dev_qnorm);
      !s.ok()) {
    return s;
  }
  if (Status s = zero_center_rms_norm(ctx, {&*sc.k, 0}, {&*sc.k, 0}, static_cast<std::uint64_t>(S) * H, d, *b.dev_knorm);
      !s.ok()) {
    return s;
  }

  zethus_op_desc split = zethus::ltx25::detail::op_desc(ZETHUS_OP_HEADS_SPLIT, DType::F32, S, 0);
  split.heads = H;
  split.head_dim = d;
  if (Status s = run_op(ctx, split, {{&*sc.q, 0}, {&*sc.qh, 0}}); !s.ok()) return s;
  if (Status s = run_op(ctx, split, {{&*sc.k, 0}, {&*sc.kh, 0}}); !s.ok()) return s;
  if (Status s = run_op(ctx, split, {{&*sc.v, 0}, {&*sc.vh, 0}}); !s.ok()) return s;

  using zethus::ltx25::detail::GemmShape;
  using zethus::ltx25::detail::run_gemm;
  GemmShape score;
  score.m = score.n = N;
  score.k = d;
  score.batch = static_cast<std::uint64_t>(H) * B;
  score.trans_b = true;
  score.lda = score.ldb = d;
  score.ldc = N;
  score.stride_a = score.stride_b = static_cast<std::uint64_t>(N) * d;
  score.stride_c = static_cast<std::uint64_t>(N) * N;
  score.alpha = 1.0 / std::sqrt(static_cast<double>(d));
  if (Status s = run_gemm(ctx, "", score, {&*sc.qh, 0}, {&*sc.kh, 0}, {&*sc.scores, 0}); !s.ok()) return s;
  zethus_op_desc softmax = zethus::ltx25::detail::op_desc(
      ZETHUS_OP_SOFTMAX_ROWS, DType::F32, static_cast<std::uint64_t>(H) * B * N, N);
  if (Status s = run_op(ctx, softmax, {{&*sc.scores, 0}, {&*sc.scores, 0}}); !s.ok()) return s;

  GemmShape value;
  value.m = N;
  value.n = d;
  value.k = N;
  value.batch = score.batch;
  value.lda = N;
  value.ldb = value.ldc = d;
  value.stride_a = static_cast<std::uint64_t>(N) * N;
  value.stride_b = value.stride_c = static_cast<std::uint64_t>(N) * d;
  if (Status s = run_gemm(ctx, "", value, {&*sc.scores, 0}, {&*sc.vh, 0}, {&*sc.ctxh, 0}); !s.ok()) return s;
  zethus_op_desc merge = zethus::ltx25::detail::op_desc(ZETHUS_OP_HEADS_MERGE, DType::F32, S, 0);
  merge.heads = H;
  merge.head_dim = d;
  merge.aux_dtype = ZETHUS_DTYPE_F32;
  merge.flags = ZETHUS_HEADS_MERGE_GATE_CHANNEL;
  merge.scalar = 1.0F;
  if (Status s = run_op(ctx, merge, {{&*sc.ctxh, 0}, {&*sc.attn, 0}, {&*sc.gate, 0}}); !s.ok()) return s;

  if (Status s = device_linear(ctx, b.wo, {&*sc.attn, 0}, S, {&*sc.out, 0}); !s.ok()) return s;
  zethus_op_desc add = zethus::ltx25::detail::op_desc(ZETHUS_OP_ADD, DType::F32, S, D);
  if (Status s = run_op(ctx, add, {x, {&*sc.out, 0}, x}); !s.ok()) return s;
  if (Status s = zero_center_rms_norm(ctx, x, {&*sc.normed, 0}, S, D, *b.dev_postnorm); !s.ok()) return s;
  if (Status s = device_linear(ctx, b.mlp_gate, {&*sc.normed, 0}, S, {&*sc.g, 0}); !s.ok()) return s;
  if (Status s = device_linear(ctx, b.mlp_up, {&*sc.normed, 0}, S, {&*sc.u, 0}); !s.ok()) return s;
  zethus_op_desc silu = zethus::ltx25::detail::op_desc(ZETHUS_OP_ROW_NORM, DType::F32, S, kTxtFfn);
  silu.flags = ZETHUS_ROWNORM_SILU;
  if (Status s = run_op(ctx, silu, {{&*sc.g, 0}, {&*sc.g, 0}}); !s.ok()) return s;
  zethus_op_desc mul = zethus::ltx25::detail::op_desc(ZETHUS_OP_MUL, DType::F32, S, kTxtFfn);
  if (Status s = run_op(ctx, mul, {{&*sc.g, 0}, {&*sc.u, 0}, {&*sc.g, 0}}); !s.ok()) return s;
  if (Status s = device_linear(ctx, b.mlp_down, {&*sc.g, 0}, S, {&*sc.out, 0}); !s.ok()) return s;
  return run_op(ctx, add, {x, {&*sc.out, 0}, x});
}

Result<TextFusionBlockW> read_text_fusion_block(host::Context& ctx, const SafetensorsFile& file, const std::string& stem,
                                                const models::AdapterStack* adapters) {
  TextFusionBlockW b;
  auto lin = [&](const std::string& name) -> Result<Lin> {
    const std::string full = stem + name;
    Result<Lin> l = read_lin(file, full, false);
    if (!l) return std::move(l).take_error();
    l.value().adapters = adapters;  // the layer carries them: every device weight made for it is the base with them folded in
    l.value().module = full;
    // A module with adapters goes on the card here, folded; any other waits for its first use, as it always did.
    if (adapters != nullptr && !adapters->layers(full).empty()) {
      if (Status s = ensure_dev_linear(ctx, l.value()); !s.ok()) return std::move(s).take_error();
    }
    return l;
  };
  Result<Lin> wq = lin(".attn.wq");
  if (!wq) return std::move(wq).take_error();
  b.wq = std::move(wq).value();
  Result<Lin> wk = lin(".attn.wk");
  if (!wk) return std::move(wk).take_error();
  b.wk = std::move(wk).value();
  Result<Lin> wv = lin(".attn.wv");
  if (!wv) return std::move(wv).take_error();
  b.wv = std::move(wv).value();
  Result<Lin> wo = lin(".attn.wo");
  if (!wo) return std::move(wo).take_error();
  b.wo = std::move(wo).value();
  Result<Lin> gate = lin(".attn.gate");
  if (!gate) return std::move(gate).take_error();
  b.gate = std::move(gate).value();
  Result<Lin> mg = lin(".mlp.gate");
  if (!mg) return std::move(mg).take_error();
  b.mlp_gate = std::move(mg).value();
  Result<Lin> mu = lin(".mlp.up");
  if (!mu) return std::move(mu).take_error();
  b.mlp_up = std::move(mu).value();
  Result<Lin> md = lin(".mlp.down");
  if (!md) return std::move(md).take_error();
  b.mlp_down = std::move(md).value();
  if (b.wq.w.rows != kTxtdim || b.wq.w.cols != kTxtdim || b.mlp_gate.w.rows != kTxtFfn || b.mlp_down.w.rows != kTxtdim ||
      b.mlp_down.w.cols != kTxtFfn) {
    return make_error(Errc::Corrupt, strf("dit2d(K2): %s has the wrong text-fusion shapes", stem.c_str()));
  }
  auto vec = [&](const std::string& name) -> Result<std::vector<float>> { return read_f32(file, stem + name); };
  Result<std::vector<float>> qn = vec(".attn.qknorm.qnorm.scale");
  if (!qn) return std::move(qn).take_error();
  b.qnorm = std::move(qn).value();
  Result<std::vector<float>> kn = vec(".attn.qknorm.knorm.scale");
  if (!kn) return std::move(kn).take_error();
  b.knorm = std::move(kn).value();
  Result<std::vector<float>> pre = vec(".prenorm.scale");
  if (!pre) return std::move(pre).take_error();
  b.prenorm = std::move(pre).value();
  Result<std::vector<float>> post = vec(".postnorm.scale");
  if (!post) return std::move(post).take_error();
  b.postnorm = std::move(post).value();
  if (b.qnorm.size() != kTxtHeadDim || b.knorm.size() != kTxtHeadDim || b.prenorm.size() != kTxtdim || b.postnorm.size() != kTxtdim) {
    return make_error(Errc::Corrupt, strf("dit2d(K2): %s has the wrong text-fusion norm shapes", stem.c_str()));
  }
  return b;
}

// The worker's DoubleSharedModulation: out = vec + lin; chunk(6).
struct DoubleMod {
  std::vector<float> chunks[6];  // each [features]
};

DoubleMod double_modulation(const std::vector<float>& vec) {
  DoubleMod m;
  if (vec.size() != 6 * kFeatures) return m;
  for (std::uint32_t i = 0; i < 6; ++i) {
    m.chunks[i].assign(vec.begin() + static_cast<std::ptrdiff_t>(i * kFeatures),
                       vec.begin() + static_cast<std::ptrdiff_t>((i + 1) * kFeatures));
  }
  return m;
}

// The worker's chunks (prescale, preshift, pregate, postscale, postshift, postgate) mapped to the
// H3Block chunk order [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp].
std::vector<float> native_mod_row(const DoubleMod& m) {
  std::vector<float> row(6 * kFeatures);
  const std::uint32_t F = kFeatures;
  if (m.chunks[0].size() != F) return {};  // the caller's vector was not 6 * features
  std::memcpy(row.data() + 0 * F, m.chunks[1].data(), F * 4);  // shift_msa
  std::memcpy(row.data() + 1 * F, m.chunks[0].data(), F * 4);  // scale_msa
  std::memcpy(row.data() + 2 * F, m.chunks[2].data(), F * 4);  // gate_msa
  std::memcpy(row.data() + 3 * F, m.chunks[4].data(), F * 4);  // shift_mlp
  std::memcpy(row.data() + 4 * F, m.chunks[3].data(), F * 4);  // scale_mlp
  std::memcpy(row.data() + 5 * F, m.chunks[5].data(), F * 4);  // gate_mlp
  return row;
}

struct K2DeviceScratch {
  std::uint32_t text_tokens{0}, final_tokens{0};
  TextFusionScratch fusion;
  std::optional<host::Buffer> stack, txt, normed, hidden, encoded, projector_rows;
  std::optional<host::Buffer> last_y, last_y_f32, last_out, last_mod;

  Status ensure_text(host::Context& ctx, std::span<const float> projector, std::uint32_t L) {
    if (stack && text_tokens == L) return {};
    if (stack) {
      if (Status s = ctx.synchronize(); !s.ok()) return s;
    }
    std::optional<host::Buffer> next_stack, next_txt, next_normed, next_hidden, next_encoded, next_projector_rows;
    const std::uint64_t stack_values = static_cast<std::uint64_t>(L) * kTxtLayers * kTxtdim;
    const std::uint64_t txt_values = static_cast<std::uint64_t>(L) * kTxtdim;
    const std::uint64_t encoded_values = static_cast<std::uint64_t>(L) * kFeatures;
    struct Item {
      std::optional<host::Buffer>* slot;
      std::uint64_t values;
    };
    const Item items[] = {{&next_stack, stack_values}, {&next_txt, txt_values}, {&next_normed, txt_values},
                          {&next_hidden, encoded_values}, {&next_encoded, encoded_values},
                          {&next_projector_rows, static_cast<std::uint64_t>(L) * kTxtLayers}};
    for (const Item& item : items) {
      Result<host::Buffer> buffer = ctx.allocate(std::max<std::uint64_t>(item.values * sizeof(float), 16));
      if (!buffer) return std::move(buffer).take_error();
      item.slot->emplace(std::move(buffer).value());
    }
    std::vector<float> repeated;
    repeated.reserve(static_cast<std::size_t>(L) * projector.size());
    for (std::uint32_t l = 0; l < L; ++l) repeated.insert(repeated.end(), projector.begin(), projector.end());
    if (Status s = ctx.upload(*next_projector_rows, 0, std::as_bytes(std::span<const float>(repeated))); !s.ok()) {
      return s;
    }
    stack = std::move(next_stack);
    txt = std::move(next_txt);
    normed = std::move(next_normed);
    hidden = std::move(next_hidden);
    encoded = std::move(next_encoded);
    projector_rows = std::move(next_projector_rows);
    text_tokens = L;
    return {};
  }

  Status ensure_final(host::Context& ctx, std::uint32_t T) {
    if (!last_mod) {
      Result<host::Buffer> mod = ctx.allocate(2 * kFeatures * sizeof(float));
      if (!mod) return std::move(mod).take_error();
      last_mod.emplace(std::move(mod).value());
    }
    if (last_y && final_tokens == T) return {};
    if (last_y) {
      if (Status s = ctx.synchronize(); !s.ok()) return s;
    }
    Result<host::Buffer> y = ctx.allocate(static_cast<std::uint64_t>(T) * kFeatures * act_bytes(kBlockActivation()));
    if (!y) return std::move(y).take_error();
    Result<host::Buffer> y_f32 = ctx.allocate(static_cast<std::uint64_t>(T) * kFeatures * sizeof(float));
    if (!y_f32) return std::move(y_f32).take_error();
    Result<host::Buffer> out = ctx.allocate(static_cast<std::uint64_t>(T) * 64 * sizeof(float));
    if (!out) return std::move(out).take_error();
    last_y.emplace(std::move(y).value());
    last_y_f32.emplace(std::move(y_f32).value());
    last_out.emplace(std::move(out).value());
    final_tokens = T;
    return {};
  }
};

}  // namespace

// How the Krea 2 blocks' four norm vectors go up (BlockOptions::vector_upload) for a job with these adapters. Without any, the block
// takes the diagnostic's choice (Auto: the environment variable ZETHUS_VECTOR_PACK decides, a knob and not a setting, and the verified
// separate path is the default - no new default before a device receipt has shown the packed range is the four buffers bit for bit and one
// physical copy). With adapters, the separate path.
h3::BlockOptions::VectorUpload krea_vector_upload(const models::AdapterStack* adapters) noexcept {
  return adapters == nullptr ? h3::BlockOptions::VectorUpload::Auto : h3::BlockOptions::VectorUpload::Separate;
}

bool krea_tail_prefetch(const models::AdapterStack* adapters) noexcept {
  if (adapters != nullptr) return false;
  const char* knob = std::getenv("ZETHUS_TAIL_PREFETCH");
  return knob != nullptr && std::strcmp(knob, "1") == 0;
}

bool krea_cfg_block_major() noexcept {
  const char* knob = std::getenv("ZETHUS_CFG_BLOCK_MAJOR");
  return knob != nullptr && std::strcmp(knob, "1") == 0;
}

namespace {

// One leg of a step: the latent and the context it reads, what the text fusion made of them, and the buffers its stream lives in
// while the blocks run (kept across the steps: Impl::leg_input and Impl::leg_stream). A step without CFG has one; a CFG step has two,
// the positive and then the negative, and both are alive at once.
struct LegState {
  const std::vector<float>* img_tokens{nullptr};
  const std::vector<float>* context{nullptr};
  std::uint32_t T{0}, L{0}, total{0};  // image tokens, text tokens, and the stream's rows (text, references, image)
  const std::vector<float>* txt{nullptr};
  const h3::RopeTables* rope{nullptr};
  std::optional<host::Buffer>* input{nullptr};   // the stream's rows, F32
  std::optional<host::Buffer>* stream{nullptr};  // their narrowing, when the blocks do not read F32
  host::Buffer* rows{nullptr};                   // what the blocks read: one of the two
  std::vector<float> out;
};

}  // namespace

struct K2DiT::Impl {
  Impl(host::Context& context) : ctx(context) {}

  Lin first;                      // Linear(64, 6144, bias)
  Lin tmlp0, tmlp2;               // Linear(256, 6144, bias), Linear(6144, 6144, bias)
  Lin tproj;                      // Linear(6144, 36864, bias)
  Lin txtmlp1, txtmlp3;           // Linear(2560, 6144, bias), Linear(6144, 6144, bias)
  Lin last_linear;                // Linear(6144, 64, bias)
  std::vector<float> txtmlp_norm;   // RMSNorm(2560) scale
  std::vector<float> last_mod_lin;  // [2, 6144] - SimpleModulation
  std::vector<float> last_norm;     // RMSNorm(6144) scale
  mutable std::optional<host::Buffer> dev_txtmlp_norm, dev_last_norm;
  mutable K2DeviceScratch device;

  std::vector<TextFusionBlockW> layerwise, refiner;
  std::vector<float> projector;  // Linear(12, 1), no bias

  const SafetensorsFile* file{nullptr};
  std::uint32_t block_total{0};
  std::unique_ptr<DitBlock> block;  // holds resident weight sets on one shared scratch pool; last slot streams any tail
  std::uint32_t resident_count{1};  // number of resident weight sets in `block` (1 = streaming only)
  std::uint64_t resident_weight_bytes{0};
  mutable std::uint32_t loaded_block{0};
  const models::AdapterStack* adapters{nullptr};
  mutable std::uint64_t adapter_applications{0};  // run-loop set_adapters calls (diagnostic, see header)
  mutable std::uint32_t adapters_applied_mask{0};  // pinned slots already adapted (blocks <= 28)
  // The tail staged ahead of its run (ZETHUS_TAIL_PREFETCH, krea_tail_prefetch): the streamed block after each step's first goes up on
  // the copy stream into the block's second set while the block before it runs, as the H3 transformer streams its blocks (the mark
  // after the run that read the set being written, the fence, the exchange). Decided once at create; the second set is made by the
  // first prefetch and only from what the device has free then (tail_refused says it had no room, once).
  mutable bool tail_ahead{false};
  mutable bool tail_refused{false};
  mutable std::uint64_t standby_reader_mark{0};  // the mark after the last run that read the buffers now in the second set
  mutable std::uint64_t tail_run_mark{0};        // the mark after the run that read the working set last
  mutable std::uint64_t tail_prefetches{0};      // staged ahead and switched in
  mutable std::uint64_t tail_reloads{0};         // reloaded in place
  mutable bool tail_set_made{false};             // the second set is on the card: no headroom question after the first prefetch

  // How many blocks go through the streaming set on every step (streamed_block_count): none when all are resident, and with a bank
  // every block after its last pinned set.
  std::uint32_t streamed_block_count() const noexcept;
  // What the text fusion made of the contexts this DiT has been given: the stack it was given [L, 12, 2560] and the text
  // embedding [L, features]. One for a job without CFG; two for one with CFG, whose legs alternate every step (one slot prepared
  // each again on every step). A third context replaces the oldest.
  struct Prepared {
    std::vector<float> context_in;
    std::vector<float> txt_emb;
  };
  mutable std::list<Prepared> prepared;  // a list: each context keeps its address while a CFG step's second leg adds its own
  mutable std::uint64_t text_encodes{0};  // the text fusion's prepares (diagnostic, see header)
  mutable bool free_prompt_weights{false};  // release the prompt-only weights once the job's contexts are prepared
  std::uint32_t free_after_contexts{1};      // how many prepared contexts that is: one, or CFG's two
  std::vector<std::vector<float>> block_mod_lin;  // each blocks.N.mod.lin [6 * features]

  // Per-step device buffers kept across denoise steps. The HIP context allocates with hipMalloc and
  // frees with hipFree (no pool), and a free waits for the queue: allocating the patch projection's
  // ~100 MB scratch and the stream buffers every step serialized the GPU at each boundary. These are
  // reused while they are large enough (the sizes depend only on the token count, which is fixed for
  // a job).
  mutable std::optional<host::Buffer> step_patch_x;                // the image patches on their way to the `first` projection
  mutable std::optional<host::Buffer> step_tv_x, step_tv_y;        // the time vector's matvecs
  mutable std::optional<host::Buffer> step_cond_x;                 // the reference latents on their way to the same projection
  mutable std::uint64_t projected_row_bytes{0};                    // projected rows written into the stream (diagnostic, see header)

  // The rope tables depend only on (L, grid, cond spans) - identical at every denoise step of a job - so they are built once and
  // reused (the per-step rebuild cost ~80K transcendentals plus a full-table upload for nothing). Two slots: a CFG step's legs have
  // different lengths when its prompts do, and both tables are alive while the blocks run.
  struct RopeSlot {
    std::optional<h3::RopeTables> tables;
    std::uint32_t tokens{0}, gh{0}, gw{0};
    std::vector<CondSpan> spans;
  };
  mutable std::array<RopeSlot, 2> rope;
  // Each leg's stream [text, references, image], its rows in F32 and their narrowing, kept across the steps like the buffers above.
  // The second leg's are made the first time a CFG step runs block-major (run_pair), and they are that traversal's whole extra
  // workspace.
  mutable std::array<std::optional<host::Buffer>, 2> leg_input, leg_stream;
  mutable bool cfg_block_major{false};         // ZETHUS_CFG_BLOCK_MAJOR, read once at create (krea_cfg_block_major)
  mutable std::uint64_t block_major_steps{0};  // CFG steps run block-major (diagnostic, see header)

  // A step: each leg's context prepared (once per context), the time vector once, each leg's stream assembled, the blocks - each
  // loaded (and adapted) once and run for every leg - and each leg's final layer. One leg is `run`; two are `run_pair`.
  Status run_legs(std::span<LegState> legs, double t, std::uint32_t grid_h, std::uint32_t grid_w,
                  const std::vector<float>& cond_tokens, const std::vector<CondSpan>& cond_spans) const;

  host::Context& ctx;
};

Result<K2DiT> K2DiT::create(host::Context& context, const SafetensorsFile& file, std::uint32_t block_count,
                                const models::AdapterStack* adapters, std::uint64_t resident_budget_bytes) {
  if (block_count == 0 || block_count > 28) {
    return make_error(Errc::InvalidArgument, strf("dit2d(K2): %u blocks asked, the family has 28", block_count));
  }
  std::unique_ptr<Impl> impl(new Impl(context));
  auto read = [&](const std::string& name, Lin& dst, std::uint32_t rows, std::uint32_t cols, bool bias) -> Status {
    Result<Lin> l = read_lin(file, name, bias);
    if (!l) return std::move(l).take_error();
    if (l.value().w.rows != rows || l.value().w.cols != cols) {
      return make_error(Errc::InvalidArgument, strf("dit2d(K2): %s is %ux%u, want %ux%u", name.c_str(),
                                                    l.value().w.rows, l.value().w.cols, rows, cols));
    }
    dst = std::move(l).value();
    return {};
  };
  if (Status s = read("first", impl->first, kFeatures, 64, true); !s.ok()) return std::move(s).take_error();
  if (Status s = read("tmlp.0", impl->tmlp0, kFeatures, kTdim, true); !s.ok()) return std::move(s).take_error();
  if (Status s = read("tmlp.2", impl->tmlp2, kFeatures, kFeatures, true); !s.ok()) return std::move(s).take_error();
  if (Status s = read("tproj.1", impl->tproj, 6 * kFeatures, kFeatures, true); !s.ok()) return std::move(s).take_error();
  if (Status s = read("txtmlp.1", impl->txtmlp1, kFeatures, kTxtdim, true); !s.ok()) return std::move(s).take_error();
  if (Status s = read("txtmlp.3", impl->txtmlp3, kFeatures, kFeatures, true); !s.ok()) return std::move(s).take_error();
  if (Status s = read("last.linear", impl->last_linear, 64, kFeatures, true); !s.ok()) return std::move(s).take_error();

  Result<std::vector<float>> lm = read_f32(file, "last.modulation.lin");
  if (!lm) return std::move(lm).take_error();
  if (lm.value().size() != 2 * kFeatures) return make_error(Errc::Corrupt, "dit2d(K2): last.modulation.lin is not [2, 6144]");
  impl->last_mod_lin = std::move(lm).value();
  Result<std::vector<float>> ln = read_f32(file, "last.norm.scale");
  if (!ln) return std::move(ln).take_error();
  if (ln.value().size() != kFeatures) return make_error(Errc::Corrupt, "dit2d(K2): last.norm.scale is not [6144]");
  impl->last_norm = std::move(ln).value();
  Result<std::vector<float>> n0 = read_f32(file, "txtmlp.0.scale");
  if (!n0) return std::move(n0).take_error();
  if (n0.value().size() != kTxtdim) return make_error(Errc::Corrupt, "dit2d(K2): txtmlp.0.scale is not [2560]");
  impl->txtmlp_norm = std::move(n0).value();

  for (std::uint32_t i = 0; i < 2; ++i) {
    Result<TextFusionBlockW> b = read_text_fusion_block(context, file, strf("txtfusion.layerwise_blocks.%u", i), adapters);
    if (!b) return std::move(b).take_error();
    impl->layerwise.push_back(std::move(b).value());
    Result<TextFusionBlockW> r = read_text_fusion_block(context, file, strf("txtfusion.refiner_blocks.%u", i), adapters);
    if (!r) return std::move(r).take_error();
    impl->refiner.push_back(std::move(r).value());
  }
  Result<Mat> proj = read_mat(file, "txtfusion.projector.weight");
  if (!proj) return std::move(proj).take_error();
  if (proj.value().rows != 1 || proj.value().cols != kTxtLayers) {
    return make_error(Errc::Corrupt, "dit2d(K2): txtfusion.projector.weight is not [1, 12]");
  }
  impl->projector = std::move(proj.value().v);

  impl->file = &file;
  impl->block_total = block_count;
  impl->adapters = adapters;
  const std::uint64_t before_b0 = context.allocation_stats().live_bytes;
  // the vectors' way up: the diagnostic's choice, for a job without adapters (krea_vector_upload)
  Result<DitBlock> b = krea2_turbo_block(context, file, 0, kBlockActivation(), krea_vector_upload(adapters));
  if (!b) return std::move(b).take_error();
  if (adapters != nullptr) {
    if (Status s = b.value().set_adapters(*adapters, 0); !s.ok()) return std::move(s).take_error();
  }
  const std::uint64_t after_b0 = context.allocation_stats().live_bytes;
  const std::uint64_t per_block = after_b0 > before_b0 ? (after_b0 - before_b0) : 0;
  impl->block = std::make_unique<DitBlock>(std::move(b.value()));
  impl->loaded_block = 0;
  host::trace_mark("k2_block0", static_cast<std::uint32_t>(per_block >> 20));
  // All blocks share ONE scratch set via H3Block::make_resident, so only 1x weight size per block is needed.
  // Fit as many blocks as the VRAM budget allows (all 28 when they fit, or a partial bank + 1 streaming tail slot).
  if (block_count > 1 && resident_budget_bytes > before_b0 && per_block > 0) {
    const std::uint32_t fit = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(block_count, (resident_budget_bytes - before_b0) / per_block));
    if (fit > 1) {
      Status s = impl->block->make_resident(
          fit, [&](std::uint32_t idx) { return krea_block_source(file, kKrea2, idx); });
      host::trace_mark("k2_bank", fit, static_cast<std::uint32_t>((after_b0 - before_b0) >> 20));
      if (s.ok()) {
        impl->resident_count = fit;
        impl->loaded_block = fit - 1;
      } else if (s.error().code != Errc::OutOfMemory) {
        return std::move(s).take_error();
      }
    }
  }
  const std::uint64_t after_bank = context.allocation_stats().live_bytes;
  impl->resident_weight_bytes = after_bank > before_b0 ? after_bank - before_b0 : 0;
  // a tail of two or more blocks is what streaming ahead overlaps (the first streamed block of a step is loaded the original way, and
  // nothing is staged across a step); the block's layers have to be able to stream, and the diagnostic has to be on
  impl->tail_ahead = krea_tail_prefetch(adapters) && impl->streamed_block_count() >= 2 && impl->block->can_prefetch();
  impl->cfg_block_major = krea_cfg_block_major();
  for (std::uint32_t i = 0; i < block_count; ++i) {
    Result<std::vector<float>> ml = read_f32(file, strf("blocks.%u.mod.lin", i));
    if (!ml) return std::move(ml).take_error();
    if (ml.value().size() != 6 * kFeatures) return make_error(Errc::Corrupt, strf("dit2d(K2): blocks.%u.mod.lin is not [36864]", i));
    impl->block_mod_lin.push_back(std::move(ml).value());
  }

  return K2DiT(std::move(impl));
}

K2DiT::K2DiT(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
K2DiT::~K2DiT() = default;
K2DiT::K2DiT(K2DiT&&) noexcept = default;
K2DiT& K2DiT::operator=(K2DiT&&) noexcept = default;

std::uint32_t K2DiT::block_count() const noexcept { return impl_->block_total; }
std::uint32_t K2DiT::resident_block_count() const noexcept { return impl_->resident_count; }
std::uint64_t K2DiT::resident_weight_bytes() const noexcept { return impl_->resident_weight_bytes; }
std::uint64_t K2DiT::adapter_application_count() const noexcept { return impl_->adapter_applications; }
std::uint64_t K2DiT::text_encode_count() const noexcept { return impl_->text_encodes; }
std::uint64_t K2DiT::projected_row_bytes() const noexcept { return impl_->projected_row_bytes; }

bool K2DiT::cfg_block_major() const noexcept { return impl_->cfg_block_major; }

std::uint64_t K2DiT::block_major_step_count() const noexcept { return impl_->block_major_steps; }

std::uint32_t K2DiT::Impl::streamed_block_count() const noexcept {
  const bool all = block->resident_ready() && resident_count == block_total;
  const std::uint32_t pinned = all ? block_total : (block->resident_ready() && resident_count > 1 ? resident_count - 1 : 0);
  return block_total - pinned;
}

Residency K2DiT::residency() const noexcept {
  if (impl_->resident_count >= impl_->block_total) return Residency::Full;
  return impl_->resident_count > 1 ? Residency::Partial : Residency::Streaming;
}
std::uint32_t K2DiT::streamed_block_count() const noexcept { return impl_->streamed_block_count(); }
std::uint64_t K2DiT::tail_prefetch_count() const noexcept { return impl_->tail_prefetches; }
std::uint64_t K2DiT::tail_reload_count() const noexcept { return impl_->tail_reloads; }
bool K2DiT::has_tail_prefetch() const noexcept { return impl_->block->has_prefetched(); }
std::uint64_t K2DiT::standby_bytes() const noexcept { return impl_->block->standby_bytes(); }

h3::H3Block::VectorStats K2DiT::vector_stats() const noexcept {
  return impl_->block ? impl_->block->vector_stats() : h3::H3Block::VectorStats{};
}

Result<std::vector<float>> K2DiT::run(const std::vector<float>& img_tokens, const std::vector<float>& context, double t,
                                          std::uint32_t grid_h, std::uint32_t grid_w,
                                          const std::vector<float>& cond_tokens,
                                          const std::vector<CondSpan>& cond_spans) const {
  LegState leg;
  leg.img_tokens = &img_tokens;
  leg.context = &context;
  leg.input = &impl_->leg_input[0];
  leg.stream = &impl_->leg_stream[0];
  if (Status s = impl_->run_legs(std::span<LegState>(&leg, 1), t, grid_h, grid_w, cond_tokens, cond_spans); !s.ok()) {
    return std::move(s).take_error();
  }
  return std::move(leg.out);
}

Result<K2DiT::CfgStep> K2DiT::run_pair(const std::vector<float>& img_tokens, const std::vector<float>& positive_context,
                                       const std::vector<float>& negative_context, double t, std::uint32_t grid_h,
                                       std::uint32_t grid_w, const std::vector<float>& cond_tokens,
                                       const std::vector<CondSpan>& cond_spans) const {
  LegState legs[2];
  for (LegState& leg : legs) {
    leg.img_tokens = &img_tokens;  // both legs denoise the same latent under the same references
    leg.input = &impl_->leg_input[static_cast<std::size_t>(&leg - legs)];
    leg.stream = &impl_->leg_stream[static_cast<std::size_t>(&leg - legs)];
  }
  legs[0].context = &positive_context;
  legs[1].context = &negative_context;
  if (Status s = impl_->run_legs(legs, t, grid_h, grid_w, cond_tokens, cond_spans); !s.ok()) {
    return std::move(s).take_error();
  }
  ++impl_->block_major_steps;
  return CfgStep{std::move(legs[0].out), std::move(legs[1].out)};
}

// The K2 DiT forward for the legs of one step (krea2_mmdit.py SingleStreamDiT.forward + encode_prompt), in the order the reference
// takes for each: the context prepared, the stream assembled, the blocks, the final layer. What is shared is taken once: the time
// vector (it depends on the step's time alone) and, inside the block loop, each block's loading, its adapters and its modulation row.
Status K2DiT::Impl::run_legs(std::span<LegState> legs, double t, std::uint32_t grid_h, std::uint32_t grid_w,
                             const std::vector<float>& cond_tokens, const std::vector<CondSpan>& cond_spans) const {
  const Impl& im = *this;
  const auto run_begun = std::chrono::steady_clock::now();
  const auto host_seconds = [](const char* key, std::chrono::steady_clock::time_point from) {
    host::op_profile_add(key, std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count());
  };
  // 4. The stream [ctx, cond..., img], assembled below where the blocks read it: the conditioning latents ride through the
  // same `first` projection and sit between the text and the image tokens, exactly the reference's
  // torch.cat(reference_tokens + [latents]) (krea2_main.py).
  std::uint32_t cond_count = 0;
  for (const CondSpan& s : cond_spans) cond_count += s.grid_h * s.grid_w;
  if (!cond_tokens.empty() || !cond_spans.empty()) {
    if (cond_tokens.size() != static_cast<std::size_t>(cond_count) * 64) {
      return make_error(Errc::InvalidArgument, "dit2d(K2): the conditioning tokens do not match the spans");
    }
    if (grid_h == 0 || grid_w == 0) {
      return make_error(Errc::InvalidArgument, "dit2d(K2): conditioning needs the target grid for its rope");
    }
  }
  for (LegState& leg : legs) {
    if (leg.img_tokens->size() % 64 != 0 || leg.img_tokens->empty()) {
      return make_error(Errc::InvalidArgument, "dit2d(K2): the patchified latent is not a multiple of 64 values");
    }
    if (leg.context->size() % (kTxtLayers * kTxtdim) != 0 || leg.context->empty()) {
      return make_error(Errc::InvalidArgument, "dit2d(K2): the text stack is not [L, 12, 2560]");
    }
    leg.T = static_cast<std::uint32_t>(leg.img_tokens->size() / 64);
    leg.L = static_cast<std::uint32_t>(leg.context->size() / (kTxtLayers * kTxtdim));
    leg.total = leg.L + cond_count + leg.T;
  }

  // 1-2. txtfusion + txtmlp: constant across denoise steps for the same prompt context, so a context is prepared once. Each leg's
  // own; with CFG the prompt-only weights may go once the second's is (free_prompt_weights).
  for (LegState& leg : legs) {
    const std::vector<float>& context = *leg.context;
    const std::uint32_t L = leg.L;
    auto prepared_at = im.prepared.end();
    for (auto p = im.prepared.begin(); p != im.prepared.end(); ++p) {
      if (p->context_in == context) prepared_at = p;
    }
    if (prepared_at == im.prepared.end()) {
      if (Status s = im.device.ensure_text(im.ctx, im.projector, L); !s.ok()) return std::move(s).take_error();
      if (Status s = im.ctx.upload(*im.device.stack, 0, std::as_bytes(std::span<const float>(context))); !s.ok()) {
        return std::move(s).take_error();
      }
      // Bound layerwise activations independently of prompt length. Chunks only enqueue GPU work;
      // they do not introduce a download or host-side tensor computation.
      constexpr std::uint32_t kLayerwiseBatch = 8;
      for (const TextFusionBlockW& b : im.layerwise) {
        for (std::uint32_t row0 = 0; row0 < L; row0 += kLayerwiseBatch) {
          const std::uint32_t B = std::min(kLayerwiseBatch, L - row0);
          const std::uint64_t offset = static_cast<std::uint64_t>(row0) * kTxtLayers * kTxtdim * sizeof(float);
          if (Status s = text_fusion_block(im.ctx, b, {&*im.device.stack, offset}, B, kTxtLayers, im.device.fusion); !s.ok()) {
            return std::move(s).take_error();
          }
        }
      }
      zethus::ltx25::detail::GemmShape project;
      project.m = 1;
      project.n = kTxtdim;
      project.k = kTxtLayers;
      project.batch = L;
      project.lda = kTxtLayers;
      project.ldb = project.ldc = kTxtdim;
      project.stride_a = kTxtLayers;
      project.stride_b = kTxtLayers * kTxtdim;
      project.stride_c = kTxtdim;
      if (Status s = zethus::ltx25::detail::run_gemm(im.ctx, "", project, {&*im.device.projector_rows, 0},
                                                    {&*im.device.stack, 0}, {&*im.device.txt, 0});
          !s.ok()) {
        return std::move(s).take_error();
      }
      // The refiner is one L-token sequence; its smaller tensors use prefixes of the layerwise scratch
      // whenever the layerwise sequence/scores capacities cover them.
      for (const TextFusionBlockW& b : im.refiner) {
        if (Status s = text_fusion_block(im.ctx, b, {&*im.device.txt, 0}, 1, L, im.device.fusion); !s.ok()) {
          return std::move(s).take_error();
        }
      }
      if (Status s = ensure_dev_vector(im.ctx, im.txtmlp_norm, im.dev_txtmlp_norm); !s.ok()) return std::move(s).take_error();
      if (Status s = zero_center_rms_norm(im.ctx, {&*im.device.txt, 0}, {&*im.device.normed, 0}, L, kTxtdim,
                                          *im.dev_txtmlp_norm);
          !s.ok()) {
        return std::move(s).take_error();
      }
      if (Status s = device_linear(im.ctx, im.txtmlp1, {&*im.device.normed, 0}, L, {&*im.device.hidden, 0}); !s.ok()) {
        return std::move(s).take_error();
      }
      zethus_op_desc gelu = zethus::ltx25::detail::op_desc(ZETHUS_OP_GELU_TANH, DType::F32, L, kFeatures);
      if (Status s = run_op(im.ctx, gelu, {{&*im.device.hidden, 0}, {&*im.device.hidden, 0}}); !s.ok()) {
        return std::move(s).take_error();
      }
      if (Status s = device_linear(im.ctx, im.txtmlp3, {&*im.device.hidden, 0}, L, {&*im.device.encoded, 0}); !s.ok()) {
        return std::move(s).take_error();
      }
      std::vector<float> encoded(static_cast<std::size_t>(L) * kFeatures);
      if (Status s = im.ctx.download(*im.device.encoded, 0, std::as_writable_bytes(std::span<float>(encoded))); !s.ok()) {
        return std::move(s).take_error();
      }
      if (im.prepared.size() == 2) im.prepared.pop_front();  // a third context: the oldest goes
      im.prepared.push_back({context, std::move(encoded)});
      prepared_at = std::prev(im.prepared.end());
      ++im.text_encodes;
      if (im.free_prompt_weights && im.prepared.size() >= im.free_after_contexts) {
        // The prompt-only weights and text scratch did their precompute for every context the job brings; free them before the
        // block loop goes on (with CFG that is after the second leg's first preparation, the first still needing them).
        const auto release_lin = [](const Lin& l) { l.dev_w.reset(); l.dev_b.reset(); };
        const auto release_fusion = [&](const TextFusionBlockW& b) {
          release_lin(b.wq); release_lin(b.wk); release_lin(b.wv); release_lin(b.wo); release_lin(b.gate);
          release_lin(b.mlp_gate); release_lin(b.mlp_up); release_lin(b.mlp_down);
          b.dev_qnorm.reset(); b.dev_knorm.reset(); b.dev_prenorm.reset(); b.dev_postnorm.reset();
        };
        for (const TextFusionBlockW& b : im.layerwise) release_fusion(b);
        for (const TextFusionBlockW& b : im.refiner) release_fusion(b);
        release_lin(im.txtmlp1);
        release_lin(im.txtmlp3);
        im.device.stack.reset();
        im.device.txt.reset();
        im.device.normed.reset();
        im.device.hidden.reset();
        im.device.encoded.reset();
        im.device.projector_rows.reset();
        im.device.fusion = TextFusionScratch{};
      }
    }
    leg.txt = &prepared_at->txt_emb;  // the list keeps its elements where they are while a later leg's context is added
  }

  // 3. Time vector: t = tmlp(temb(t)); tvec = tproj(t). Once: every leg of the step is at the same time.
  const std::vector<float> tv = temb(t, kTdim, 1e4F, 1e3F);
  std::vector<float> tm(kFeatures), tvec(6 * kFeatures);
  if (Status s = matvec_cached(im.ctx, im.tmlp0, tv.data(), 1, tm.data(), im.step_tv_x, im.step_tv_y); !s.ok()) {
    return std::move(s).take_error();
  }
  for (float& v : tm) v = gelu_tanh(v);
  if (Status s = matvec_cached(im.ctx, im.tmlp2, tm.data(), 1, tm.data(), im.step_tv_x, im.step_tv_y); !s.ok()) {
    return std::move(s).take_error();
  }
  std::vector<float> tm_proj(kFeatures);
  for (std::uint32_t j = 0; j < kFeatures; ++j) tm_proj[j] = krea2_tproj_activation(tm[j]);
  if (Status s = matvec_cached(im.ctx, im.tproj, tm_proj.data(), 1, tvec.data(), im.step_tv_x, im.step_tv_y); !s.ok()) {
    return std::move(s).take_error();
  }

  // 5. The native K2 blocks with the worker's DoubleSharedModulation (out = tvec + blocks.N.mod.lin).
  // BF16 residual storage selects H3Block's W8A8 path, preserving the checkpoint's INT8 weights
  // instead of expanding every block to F32. Conversion is a device operation, not a host repack.
  //
  // The stream is assembled in the F32 buffer where the blocks' narrowing reads it: the text rows go up to its head, and the `first`
  // projection writes the reference latents and then the image patches straight into their own rows behind them, [text, ordered
  // references, image]. Only the tokens cross (a sixty-fourth of the rows they become): the projected rows used to come down to the
  // host, be packed, and go up again - at 1024 squared the image rows alone were 96 MiB down and as much again up, every step.
  const DType act = kBlockActivation();
  const std::uint64_t row_bytes = kFeatures * sizeof(float);
  std::array<std::size_t, 2> rope_taken{2, 2};  // the rope slot each leg of this step holds (2: none)
  std::size_t leg_index = 0;
  for (LegState& leg : legs) {
    const std::uint32_t T = leg.T, L = leg.L, T_total = leg.total;
    // The real interleaved 3-axis rope, built once and shared by the blocks. Without a grid the
    // host smoke test keeps the identity rope it always used. The tables depend only on
    // (L, grid, cond spans), so they are cached across denoise steps of a job.
    leg.rope = nullptr;
    if (grid_h != 0 && grid_w != 0) {
      if (static_cast<std::uint64_t>(grid_h) * grid_w != T) {
        return make_error(Errc::InvalidArgument, "dit2d(K2): the image grid is not the latent's token count");
      }
      const auto key_is = [&](const RopeSlot& slot) {
        const bool spans_match = slot.spans.size() == cond_spans.size() &&
            std::equal(slot.spans.begin(), slot.spans.end(), cond_spans.begin(),
                       [](const CondSpan& a, const CondSpan& b) { return a.grid_h == b.grid_h && a.grid_w == b.grid_w; });
        return slot.tables.has_value() && slot.tokens == T_total && slot.gh == grid_h && slot.gw == grid_w && spans_match;
      };
      std::size_t at = 2;
      for (std::size_t k = 0; k < im.rope.size(); ++k) {
        if (key_is(im.rope[k])) {
          at = k;
          break;
        }
      }
      if (at == 2) {
        // an empty slot first; with both taken, the one no leg of this step holds (the other is a leg's table right now)
        at = !im.rope[0].tables ? 0 : (!im.rope[1].tables ? 1 : (rope_taken[0] == 0 ? 1 : 0));
        Result<std::vector<float>> freqs = krea2_rope_table(L, grid_h, grid_w, cond_spans);
        if (!freqs) return std::move(freqs).take_error();
        constexpr std::uint32_t kPairs = 64;
        std::vector<float> cos(static_cast<std::size_t>(T_total) * kPairs), sin(cos.size());
        for (std::uint32_t i = 0; i < T_total * kPairs; ++i) {
          cos[i] = freqs.value()[static_cast<std::size_t>(i) * 2];
          sin[i] = freqs.value()[static_cast<std::size_t>(i) * 2 + 1];
        }
        h3::BlockDims rd;
        rd.hidden = kFeatures;
        rd.heads = 48;
        rd.head_dim = 128;
        rd.ffn = kTxtFfn;
        rd.rope_pairs = kPairs;
        Result<h3::RopeTables> made =
            h3::RopeTables::create(im.ctx, rd, kBlockActivation(), T_total, cos, sin, h3::RopeMode::Interleaved);
        if (!made) return std::move(made).take_error();
        im.rope[at] = RopeSlot{std::move(made).value(), T_total, grid_h, grid_w, cond_spans};
      }
      leg.rope = &*im.rope[at].tables;
      rope_taken[leg_index] = at;
    }
    const std::size_t stream_values = static_cast<std::size_t>(T_total) * kFeatures;
    if (!*leg.input || leg.input->value().size_bytes() < stream_values * sizeof(float)) {
      Result<host::Buffer> made = im.ctx.allocate(stream_values * sizeof(float));
      if (!made) return std::move(made).take_error();
      leg.input->emplace(std::move(made).value());
    }
    host::Buffer& dev_input = **leg.input;
    if (Status s = im.ctx.upload(dev_input, 0, std::as_bytes(std::span<const float>(*leg.txt))); !s.ok()) {
      return std::move(s).take_error();
    }
    if (cond_count > 0) {
      if (Status s = project_rows_into(im.ctx, im.first, cond_tokens, cond_count, im.step_cond_x, dev_input,
                                       static_cast<std::uint64_t>(L) * row_bytes);
          !s.ok()) {
        return std::move(s).take_error();
      }
    }
    if (Status s = project_rows_into(im.ctx, im.first, *leg.img_tokens, T, im.step_patch_x, dev_input,
                                     static_cast<std::uint64_t>(L + cond_count) * row_bytes);
        !s.ok()) {
      return std::move(s).take_error();
    }
    im.projected_row_bytes += static_cast<std::uint64_t>(T + cond_count) * row_bytes;
    if (act != DType::F32 && (!*leg.stream || leg.stream->value().size_bytes() < stream_values * act_bytes(act))) {
      Result<host::Buffer> made = im.ctx.allocate(stream_values * act_bytes(act));
      if (!made) return std::move(made).take_error();
      leg.stream->emplace(std::move(made).value());
    }
    leg.rows = &dev_input;  // nothing to narrow reads the rows as they are
    if (act != DType::F32) {
      leg.rows = &**leg.stream;
      zethus_op_desc narrow = zethus::ltx25::detail::op_desc(ZETHUS_OP_CONVERT_ROWS, DType::BF16, T_total, kFeatures);
      narrow.aux_dtype = ZETHUS_DTYPE_F32;
      if (Status s = run_op(im.ctx, narrow, {{&dev_input, 0}, {leg.rows, 0}}); !s.ok()) {
        return std::move(s).take_error();
      }
    }
    ++leg_index;
  }
  host_seconds("host: run setup", run_begun);
  const auto loop_begun = std::chrono::steady_clock::now();
  const bool resident_active = im.block->resident_ready();
  const bool all_resident = resident_active && im.resident_count == im.block_total;
  const std::uint32_t pinned_count =
      all_resident ? im.block_total : (resident_active && im.resident_count > 1 ? im.resident_count - 1 : 0);
  // A step that ends early with a streamed block staged leaves nothing behind: the copy in flight is waited for and the staged set
  // forgotten, so no later step switches to a set that is half a block. A step that returns normally has none staged (the last streamed
  // block of a step stages no next one).
  struct Staged {
    const Impl& im;
    explicit Staged(const Impl& owner) : im(owner) {}
    ~Staged() {
      if (im.block->has_prefetched()) {
        (void)im.ctx.synchronize();
        im.block->discard_prefetched();
      }
    }
  } staged{im};
  for (std::size_t i = 0; i < im.block_total; ++i) {
    const std::uint32_t idx = static_cast<std::uint32_t>(i);
    if (idx < pinned_count) {
      if (Status s = im.block->use_resident(idx); !s.ok()) return std::move(s).take_error();
      // A pinned block's weights never change between steps, so its adapters are folded in once
      // for this object's lifetime; re-applying every step re-uploads every factor per step.
      if (im.adapters != nullptr && !(im.adapters_applied_mask & (1u << idx))) {
        ++im.adapter_applications;
        if (Status s = im.block->set_adapters(*im.adapters, idx); !s.ok()) return std::move(s).take_error();
        im.adapters_applied_mask |= (1u << idx);  // said once the block holds them: a fold that failed is tried again, never remembered as done
      }
    } else {
      if (resident_active && im.resident_count > 1) {
        if (Status s = im.block->use_resident(im.resident_count - 1); !s.ok()) return std::move(s).take_error();
      }
      if (idx != im.loaded_block) {
        if (im.tail_ahead && im.block->has_prefetched()) {
          // staged while the block before ran: the compute stream waits for the copy here (the host does not), and the two sets swap
          if (Status s = im.block->activate_prefetched(); !s.ok()) return std::move(s).take_error();
          im.standby_reader_mark = im.tail_run_mark;  // the set that just ran is the second set now
        } else {
          if (Status s = krea2_reload_block(*im.block, *im.file, idx); !s.ok()) return std::move(s).take_error();
          ++im.tail_reloads;
          if (im.adapters != nullptr) {
            ++im.adapter_applications;
            if (Status s = im.block->set_adapters(*im.adapters, idx); !s.ok()) return std::move(s).take_error();
          }
        }
        im.loaded_block = idx;
      }
    }
    std::vector<float> mod(tvec.size());
    for (std::size_t j = 0; j < mod.size(); ++j) mod[j] = tvec[j] + im.block_mod_lin[i][j];
    const std::vector<float> row = native_mod_row(double_modulation(mod));
    if (row.empty()) return make_error(Errc::Corrupt, "dit2d(K2): a modulation row is not 6 * features");
    // The block is loaded (and adapted) once, and every leg runs through it on its own stream, length and rope; leg-major would
    // load it once a leg (handoff Section 4, item 5). Each leg is the arithmetic it always was, in the order it always ran.
    for (const LegState& leg : legs) {
      DitBlockIO io;
      io.hidden = leg.rows;
      io.tokens = leg.total;
      io.modulation_row = &row;
      io.rope = leg.rope;
      Result<DitBlockResult> r = im.block->run(io);
      if (!r) return std::move(r).take_error();
    }
    // The next block is one the streaming slot has to hold - every block after the last pinned one - and is not the one already in it
    // (a bank's last set holds the step's first streamed block on the first step). A pinned block is on the card already and is never
    // staged: the first form of this asked only whether the next block was the one in the slot, and staged every pinned block too (431
    // staged blocks for an eight-step guided job on the card whose tail was three, 2026-12-21, each a block's weights copied for nothing,
    // and 41% more time a step). Its weights go up now, into the set the block before this one
    // (read, behind the mark after that run (standby_reader_mark; the set was never read before the first prefetch), so the copy runs
    // while nothing reads it and the device is still on this block). The second set is one block more on the card, and it is made
    // only from what the device has free when it is first needed: without a whole set free, the original sequence from here on.
    if (im.tail_ahead && idx + 1 >= pinned_count && idx + 1 < im.block_total && idx + 1 != im.loaded_block) {
      if (!im.tail_set_made) {
        std::uint64_t free_bytes = 0;
        if (Result<host::DeviceInfo> info = im.ctx.info(); info) free_bytes = info.value().free_memory_bytes;
        if (free_bytes < im.block->standby_bytes()) {
          im.tail_refused = true;
          im.tail_ahead = false;
          host::trace_mark("k2_tail_no_room", static_cast<std::uint32_t>(im.block->standby_bytes() >> 20),
                           static_cast<std::uint32_t>(free_bytes >> 20));
        }
      }
      if (im.tail_ahead) {
        Result<std::uint64_t> mark = im.ctx.mark();
        if (!mark) return std::move(mark).take_error();
        const std::unique_ptr<h3::BlockWeightSource> next = krea_block_source(*im.file, kKrea2, idx + 1);
        if (Status queued = im.block->prefetch_with(*next, im.standby_reader_mark); !queued.ok()) return std::move(queued).take_error();
        im.tail_set_made = true;
        ++im.tail_prefetches;
        im.tail_run_mark = mark.value();
      }
    }
  }
  host_seconds("host: block loop", loop_begun);
  // 6. The final norm/modulation and projection consume the image suffix in place on the device.
  // Keep the worker's two affine steps (and their rounding) instead of algebraically folding them.
  for (LegState& leg : legs) {
    const std::uint32_t T = leg.T;
    if (Status s = im.device.ensure_final(im.ctx, T); !s.ok()) return std::move(s).take_error();
    if (Status s = ensure_dev_vector(im.ctx, im.last_norm, im.dev_last_norm); !s.ok()) return std::move(s).take_error();
    const std::uint64_t image_offset = static_cast<std::uint64_t>(leg.total - T) * kFeatures * act_bytes(act);
    if (Status s = zero_center_rms_norm(im.ctx, {leg.rows, image_offset}, {&*im.device.last_y, 0}, T,
                                        kFeatures, *im.dev_last_norm, act);
        !s.ok()) {
      return std::move(s).take_error();
    }
    std::vector<float> modulation(2 * kFeatures);
    for (std::uint32_t j = 0; j < kFeatures; ++j) {
      modulation[j] = tm[j] + im.last_mod_lin[j];
      modulation[kFeatures + j] = tm[j] + im.last_mod_lin[kFeatures + j];
    }
    if (Status s = im.ctx.upload(*im.device.last_mod, 0, std::as_bytes(std::span<const float>(modulation))); !s.ok()) {
      return std::move(s).take_error();
    }
    zethus_op_desc modulate = zethus::ltx25::detail::op_desc(ZETHUS_OP_ROW_NORM, act, T, kFeatures);
    modulate.aux_dtype = ZETHUS_DTYPE_F32;
    modulate.flags = ZETHUS_ROWNORM_SCALE | ZETHUS_ROWNORM_SCALE_PLUS_ONE | ZETHUS_ROWNORM_SHIFT;
    if (Status s = run_op(im.ctx, modulate,
                          {{&*im.device.last_y, 0}, {&*im.device.last_y, 0}, {&*im.device.last_mod, 0},
                           {&*im.device.last_mod, kFeatures * sizeof(float)}});
        !s.ok()) {
      return std::move(s).take_error();
    }
    if (act != DType::F32) {
      zethus_op_desc widen = zethus::ltx25::detail::op_desc(ZETHUS_OP_CONVERT_ROWS, DType::F32, T, kFeatures);
      widen.aux_dtype = ZETHUS_DTYPE_BF16;
      if (Status s = run_op(im.ctx, widen, {{&*im.device.last_y, 0}, {&*im.device.last_y_f32, 0}}); !s.ok()) {
        return std::move(s).take_error();
      }
    } else {
      zethus_op_desc widen = zethus::ltx25::detail::op_desc(ZETHUS_OP_CONVERT_ROWS, DType::F32, T, kFeatures);
      widen.aux_dtype = ZETHUS_DTYPE_F32;
      if (Status s = run_op(im.ctx, widen, {{&*im.device.last_y, 0}, {&*im.device.last_y_f32, 0}}); !s.ok()) {
        return std::move(s).take_error();
      }
    }
    if (Status s = device_linear(im.ctx, im.last_linear, {&*im.device.last_y_f32, 0}, T, {&*im.device.last_out, 0});
        !s.ok()) {
      return std::move(s).take_error();
    }
    leg.out.resize(static_cast<std::size_t>(T) * 64);
    if (Status s = im.ctx.download(*im.device.last_out, 0, std::as_writable_bytes(std::span<float>(leg.out))); !s.ok()) {
      return std::move(s).take_error();
    }
  }
  host_seconds("host: run total", run_begun);
  return {};
}

void K2DiT::release_transient() {
  Impl& im = *impl_;
  (void)im.ctx.synchronize();  // queued work may still read the buffers about to go
  if (im.block) im.block->discard_prefetched();  // and a copy staged for a step that never came is over: nothing is left staged
  const auto release_lin = [](Lin& l) {
    l.dev_w.reset();
    l.dev_b.reset();
  };
  const auto release_fusion = [&](TextFusionBlockW& b) {
    release_lin(b.wq); release_lin(b.wk); release_lin(b.wv); release_lin(b.wo); release_lin(b.gate);
    release_lin(b.mlp_gate); release_lin(b.mlp_up); release_lin(b.mlp_down);
    b.dev_qnorm.reset(); b.dev_knorm.reset(); b.dev_prenorm.reset(); b.dev_postnorm.reset();
  };
  release_lin(im.first); release_lin(im.tmlp0); release_lin(im.tmlp2); release_lin(im.tproj);
  release_lin(im.txtmlp1); release_lin(im.txtmlp3); release_lin(im.last_linear);
  for (TextFusionBlockW& b : im.layerwise) release_fusion(b);
  for (TextFusionBlockW& b : im.refiner) release_fusion(b);
  im.dev_txtmlp_norm.reset();
  im.dev_last_norm.reset();
  im.device = K2DeviceScratch{};
  im.step_patch_x.reset();
  im.step_tv_x.reset(); im.step_tv_y.reset();
  im.step_cond_x.reset();
  for (std::optional<host::Buffer>& buffer : im.leg_input) buffer.reset();
  for (std::optional<host::Buffer>& buffer : im.leg_stream) buffer.reset();
  im.prepared.clear();  // a job's contexts are its own: the next job prepares its
  if (im.block) (void)im.block->release_scratch();
}

void K2DiT::free_prompt_weights_after_encode(bool enable, std::uint32_t contexts) noexcept {
  impl_->free_prompt_weights = enable;
  impl_->free_after_contexts = contexts == 0 ? 1u : contexts;
}

}  // namespace zethus::core::dit2d
