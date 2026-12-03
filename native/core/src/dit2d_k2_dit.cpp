// Stage B3-B: the native Krea 2 DiT forward (the SingleStreamDiT port, krea2_mmdit.py).
//
// The DiT-level pieces run as host math on the context/latent tokens:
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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "zethus/core/dit2d_krea_block.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::core::dit2d {
namespace {

constexpr std::uint32_t kFeatures = 6144, kTdim = 256, kTxtdim = 2560;
constexpr std::uint32_t kTxtLayers = 12, kTxtHeads = 20, kTxtHeadDim = 128, kTxtFfn = 6912;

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
  mutable std::optional<host::Buffer> dev_w;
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

Status apply_host_adapters(Lin& dst, std::string_view module, const models::AdapterStack* adapters) {
  if (adapters == nullptr) return {};
  const std::span<const models::AdapterFactors> layers = adapters->layers(module);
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
    const float scale = static_cast<float>(f.factor);
    const std::uint32_t R = f.rank;
    const std::uint32_t C = dst.w.cols;
    for (std::uint32_t r = 0; r < dst.w.rows; ++r) {
      float* wr = dst.w.v.data() + static_cast<std::size_t>(r) * C;
      const float* br = b.value().data() + static_cast<std::size_t>(r) * R;
      for (std::uint32_t k = 0; k < R; ++k) {
        const float bk = br[k] * scale;
        const float* ak = a.value().data() + static_cast<std::size_t>(k) * C;
        for (std::uint32_t c = 0; c < C; ++c) wr[c] += bk * ak[c];
      }
    }
  }
  return {};
}

// y = x @ W^T (+ b); x is [n, W.cols], y is [n, W.rows]. Runs on the GPU via ctx.gemm.
void matvec(host::Context& ctx, const Lin& l, const float* x, std::uint32_t n, float* y) {
  if (!l.dev_w) {
    Result<host::Buffer> wbuf = ctx.allocate(l.w.v.size() * sizeof(float));
    if (wbuf && ctx.upload(wbuf.value(), 0, std::as_bytes(std::span<const float>(l.w.v))).ok()) {
      l.dev_w.emplace(std::move(wbuf).value());
    }
  }
  if (l.dev_w) {
    const std::size_t x_count = static_cast<std::size_t>(n) * l.w.cols;
    const std::size_t y_count = static_cast<std::size_t>(n) * l.w.rows;
    Result<host::Buffer> dx = ctx.allocate(x_count * sizeof(float));
    Result<host::Buffer> dy = ctx.allocate(y_count * sizeof(float));
    if (dx && dy && ctx.upload(dx.value(), 0, std::as_bytes(std::span<const float>(x, x_count))).ok()) {
      zethus_gemm_desc d = host::make_gemm_desc();
      d.m = static_cast<std::int64_t>(n);
      d.n = static_cast<std::int64_t>(l.w.rows);
      d.k = static_cast<std::int64_t>(l.w.cols);
      d.trans_a = 0;
      d.trans_b = 1;
      d.a_type = d.b_type = d.c_type = d.compute_type = ZETHUS_DTYPE_F32;
      d.lda = static_cast<std::int64_t>(l.w.cols);
      d.ldb = static_cast<std::int64_t>(l.w.cols);
      d.ldc = static_cast<std::int64_t>(l.w.rows);
      d.alpha = 1.0f;
      d.beta = 0.0f;
      if (ctx.gemm(d, {&dx.value(), 0}, {&*l.dev_w, 0}, {&dy.value(), 0}).ok() &&
          ctx.download(dy.value(), 0, std::as_writable_bytes(std::span<float>(y, y_count))).ok()) {
        if (!l.b.empty()) {
          for (std::uint32_t i = 0; i < n; ++i) {
            float* yr = y + static_cast<std::size_t>(i) * l.w.rows;
            for (std::uint32_t r = 0; r < l.w.rows; ++r) yr[r] += l.b[r];
          }
        }
        return;
      }
    }
  }
  for (std::uint32_t i = 0; i < n; ++i) {
    for (std::uint32_t r = 0; r < l.w.rows; ++r) {
      float acc = l.b.empty() ? 0.0F : l.b[r];
      const float* wr = l.w.v.data() + static_cast<std::size_t>(r) * l.w.cols;
      const float* xr = x + static_cast<std::size_t>(i) * l.w.cols;
      for (std::uint32_t c = 0; c < l.w.cols; ++c) acc += xr[c] * wr[c];
      y[static_cast<std::size_t>(i) * l.w.rows + r] = acc;
    }
  }
}

// The worker's zero-center RMSNorm (ops.zero_center_rms_norm): y = x * rsqrt(mean(x^2) + eps) * (scale + 1).
void zero_center_rms_norm(const float* x, float* y, std::uint32_t n, const float* scale, float eps) {
  double ss = 0.0;
  for (std::uint32_t c = 0; c < n; ++c) ss += static_cast<double>(x[c]) * x[c];
  const float norm = static_cast<float>(1.0 / std::sqrt(ss / n + eps));
  for (std::uint32_t c = 0; c < n; ++c) y[c] = x[c] * norm * (scale[c] + 1.0F);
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

float silu(float x) { return x * (1.0F / (1.0F + std::exp(-x))); }

// One TextFusionBlock over `n` tokens of dim 2560 (krea2_mmdit.py TextFusionBlock): prenorm ->
// attention(wq, wk, wv, qknorm, sigmoid gate, no rope) + residual; postnorm -> SwiGLU + residual.
struct TextFusionBlockW {
  Lin wq, wk, wv, wo, gate;
  Lin mlp_gate, mlp_up, mlp_down;
  std::vector<float> qnorm, knorm, prenorm, postnorm;
};

void text_fusion_block(host::Context& ctx, const TextFusionBlockW& b, float* x, std::uint32_t n) {
  constexpr std::uint32_t D = kTxtdim, H = kTxtHeads, d = kTxtHeadDim, inn = H * d;
  static_assert(inn == D, "the Krea 2 text fusion has no GQA");
  std::vector<float> normed(static_cast<std::size_t>(n) * D);
  std::vector<float> q(static_cast<std::size_t>(n) * inn), k(q.size()), v(q.size()), gate(static_cast<std::size_t>(n) * inn);
  for (std::uint32_t t = 0; t < n; ++t) zero_center_rms_norm(x + static_cast<std::size_t>(t) * D, normed.data() + static_cast<std::size_t>(t) * D, D, b.prenorm.data(), 1e-5F);
  matvec(ctx, b.wq, normed.data(), n, q.data());
  matvec(ctx, b.wk, normed.data(), n, k.data());
  matvec(ctx, b.wv, normed.data(), n, v.data());
  matvec(ctx, b.gate, normed.data(), n, gate.data());
  // qknorm per head channel, then the dense attention over all `n` tokens.
  std::vector<float> tmp(d);
  for (std::uint32_t t = 0; t < n; ++t) {
    for (std::uint32_t h = 0; h < H; ++h) {
      float* qh = q.data() + (static_cast<std::size_t>(t) * H + h) * d;
      float* kh = k.data() + (static_cast<std::size_t>(t) * H + h) * d;
      zero_center_rms_norm(qh, tmp.data(), d, b.qnorm.data(), 1e-5F);
      std::memcpy(qh, tmp.data(), d * 4);
      zero_center_rms_norm(kh, tmp.data(), d, b.knorm.data(), 1e-5F);
      std::memcpy(kh, tmp.data(), d * 4);
    }
  }
  std::vector<float> attn(static_cast<std::size_t>(n) * inn, 0.0F);
  const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(d));
  std::vector<double> probs(n);
  for (std::uint32_t h = 0; h < H; ++h) {
    for (std::uint32_t t = 0; t < n; ++t) {
      double mx = -1e300;
      for (std::uint32_t s = 0; s < n; ++s) {
        double acc = 0.0;
        for (std::uint32_t j = 0; j < d; ++j) {
          acc += static_cast<double>(q[(static_cast<std::size_t>(t) * H + h) * d + j]) *
                 static_cast<double>(k[(static_cast<std::size_t>(s) * H + h) * d + j]);
        }
        probs[s] = acc * inv_sqrt_d;
        mx = std::max(mx, probs[s]);
      }
      double sum = 0.0;
      for (std::uint32_t s = 0; s < n; ++s) sum += (probs[s] = std::exp(probs[s] - mx));
      for (std::uint32_t s = 0; s < n; ++s) {
        const double p = probs[s] / sum;
        for (std::uint32_t j = 0; j < d; ++j) {
          attn[(static_cast<std::size_t>(t) * H + h) * d + j] +=
              static_cast<float>(p * static_cast<double>(v[(static_cast<std::size_t>(s) * H + h) * d + j]));
        }
      }
    }
  }
  for (std::size_t i = 0; i < attn.size(); ++i) attn[i] *= krea_gate_multiplier(gate[i]);
  std::vector<float> out(static_cast<std::size_t>(n) * D);
  matvec(ctx, b.wo, attn.data(), n, out.data());
  for (std::size_t i = 0; i < out.size(); ++i) x[i] += out[i];

  // postnorm -> SwiGLU: down(silu(gate(n2)) * up(n2)), added to the residual.
  std::vector<float> n2(static_cast<std::size_t>(n) * D);
  for (std::uint32_t t = 0; t < n; ++t) zero_center_rms_norm(x + static_cast<std::size_t>(t) * D, n2.data() + static_cast<std::size_t>(t) * D, D, b.postnorm.data(), 1e-5F);
  std::vector<float> g(static_cast<std::size_t>(n) * kTxtFfn), u(g.size()), h(g.size());
  matvec(ctx, b.mlp_gate, n2.data(), n, g.data());
  matvec(ctx, b.mlp_up, n2.data(), n, u.data());
  for (std::size_t i = 0; i < g.size(); ++i) h[i] = silu(g[i]) * u[i];
  std::vector<float> y(static_cast<std::size_t>(n) * D);
  matvec(ctx, b.mlp_down, h.data(), n, y.data());
  for (std::size_t i = 0; i < y.size(); ++i) x[i] += y[i];
}

Result<TextFusionBlockW> read_text_fusion_block(const SafetensorsFile& file, const std::string& stem,
                                                const models::AdapterStack* adapters) {
  TextFusionBlockW b;
  auto lin = [&](const std::string& name) -> Result<Lin> {
    const std::string full = stem + name;
    Result<Lin> l = read_lin(file, full, false);
    if (!l) return std::move(l).take_error();
    if (Status s = apply_host_adapters(l.value(), full, adapters); !s.ok()) return std::move(s).take_error();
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

  std::vector<TextFusionBlockW> layerwise, refiner;
  std::vector<float> projector;  // Linear(12, 1), no bias

  const SafetensorsFile* file{nullptr};
  std::uint32_t block_total{0};
  std::unique_ptr<DitBlock> block;  // holds resident weight sets on one shared scratch pool; last slot streams any tail
  std::uint32_t resident_count{1};  // number of resident weight sets in `block` (1 = streaming only)
  mutable std::uint32_t loaded_block{0};
  const models::AdapterStack* adapters{nullptr};
  mutable std::vector<float> cached_context_in;
  mutable std::vector<float> cached_txt_emb;
  std::vector<std::vector<float>> block_mod_lin;  // each blocks.N.mod.lin [6 * features]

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
    Result<TextFusionBlockW> b = read_text_fusion_block(file, strf("txtfusion.layerwise_blocks.%u", i), adapters);
    if (!b) return std::move(b).take_error();
    impl->layerwise.push_back(std::move(b).value());
    Result<TextFusionBlockW> r = read_text_fusion_block(file, strf("txtfusion.refiner_blocks.%u", i), adapters);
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
  Result<DitBlock> b = krea2_turbo_block(context, file, 0, DType::F32);
  if (!b) return std::move(b).take_error();
  if (adapters != nullptr) {
    if (Status s = b.value().set_adapters(*adapters, 0); !s.ok()) return std::move(s).take_error();
  }
  const std::uint64_t after_b0 = context.allocation_stats().live_bytes;
  const std::uint64_t per_block = after_b0 > before_b0 ? (after_b0 - before_b0) : 0;
  impl->block = std::make_unique<DitBlock>(std::move(b).value());
  impl->loaded_block = 0;
  // All blocks share ONE scratch set via H3Block::make_resident, so only 1x weight size per block is needed.
  // Fit as many blocks as the VRAM budget allows (all 28 when they fit, or a partial bank + 1 streaming tail slot).
  if (block_count > 1 && resident_budget_bytes > before_b0 && per_block > 0) {
    const std::uint32_t fit = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(block_count, (resident_budget_bytes - before_b0) / per_block));
    if (fit > 1) {
      Status s = impl->block->make_resident(
          fit, [&](std::uint32_t idx) { return krea_block_source(file, kKrea2, idx); });
      if (s.ok()) {
        impl->resident_count = fit;
        impl->loaded_block = fit - 1;
      } else if (s.error().code != Errc::OutOfMemory) {
        return std::move(s).take_error();
      }
    }
  }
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

Result<std::vector<float>> K2DiT::run(const std::vector<float>& img_tokens, const std::vector<float>& context, double t,
                                          std::uint32_t grid_h, std::uint32_t grid_w) const {
  const Impl& im = *impl_;
  if (img_tokens.size() % 64 != 0 || img_tokens.empty()) {
    return make_error(Errc::InvalidArgument, "dit2d(K2): the patchified latent is not a multiple of 64 values");
  }
  if (context.size() % (kTxtLayers * kTxtdim) != 0 || context.empty()) {
    return make_error(Errc::InvalidArgument, "dit2d(K2): the text stack is not [L, 12, 2560]");
  }
  const std::uint32_t T = static_cast<std::uint32_t>(img_tokens.size() / 64);
  const std::uint32_t L = static_cast<std::uint32_t>(context.size() / (kTxtLayers * kTxtdim));

  // 1-2. txtfusion + txtmlp: constant across denoise steps for the same prompt context, so cache once.
  if (im.cached_context_in != context) {
    std::vector<float> stack = context;
    for (const TextFusionBlockW& b : im.layerwise) {
      for (std::uint32_t l = 0; l < L; ++l) text_fusion_block(im.ctx, b, stack.data() + static_cast<std::size_t>(l) * kTxtLayers * kTxtdim, kTxtLayers);
    }
    std::vector<float> txt(static_cast<std::size_t>(L) * kTxtdim);
    for (std::uint32_t l = 0; l < L; ++l) {
      for (std::uint32_t d = 0; d < kTxtdim; ++d) {
        double acc = 0.0;
        for (std::uint32_t n = 0; n < kTxtLayers; ++n) {
          acc += static_cast<double>(im.projector[n]) * stack[(static_cast<std::size_t>(l) * kTxtLayers + n) * kTxtdim + d];
        }
        txt[static_cast<std::size_t>(l) * kTxtdim + d] = static_cast<float>(acc);
      }
    }
    for (const TextFusionBlockW& b : im.refiner) text_fusion_block(im.ctx, b, txt.data(), L);

    std::vector<float> encoded(static_cast<std::size_t>(L) * kFeatures);
    std::vector<float> normed(kTxtdim), hidden(kFeatures);
    for (std::uint32_t l = 0; l < L; ++l) {
      zero_center_rms_norm(txt.data() + static_cast<std::size_t>(l) * kTxtdim, normed.data(), kTxtdim, im.txtmlp_norm.data(), 1e-5F);
      matvec(im.ctx, im.txtmlp1, normed.data(), 1, hidden.data());
      for (std::uint32_t j = 0; j < kFeatures; ++j) hidden[j] = gelu_tanh(hidden[j]);
      matvec(im.ctx, im.txtmlp3, hidden.data(), 1, encoded.data() + static_cast<std::size_t>(l) * kFeatures);
    }
    im.cached_context_in = context;
    im.cached_txt_emb = std::move(encoded);
  }
  const std::vector<float>& ctx = im.cached_txt_emb;

  // 3. Time vector: t = tmlp(temb(t)); tvec = tproj(t).
  const std::vector<float> tv = temb(t, kTdim, 1e4F, 1e3F);
  std::vector<float> tm(kFeatures), tvec(6 * kFeatures);
  matvec(im.ctx, im.tmlp0, tv.data(), 1, tm.data());
  for (float& v : tm) v = gelu_tanh(v);
  matvec(im.ctx, im.tmlp2, tm.data(), 1, tm.data());
  std::vector<float> tm_proj(kFeatures);
  for (std::uint32_t j = 0; j < kFeatures; ++j) tm_proj[j] = silu(tm[j]);
  matvec(im.ctx, im.tproj, tm_proj.data(), 1, tvec.data());

  // 4. Patch projection and the packed stream [ctx, img].
  std::vector<float> img(static_cast<std::size_t>(T) * kFeatures);
  matvec(im.ctx, im.first, img_tokens.data(), T, img.data());
  const std::uint32_t T_total = L + T;
  std::vector<float> stream(static_cast<std::size_t>(T_total) * kFeatures);
  std::memcpy(stream.data(), ctx.data(), ctx.size() * 4);
  std::memcpy(stream.data() + static_cast<std::size_t>(L) * kFeatures, img.data(), img.size() * 4);

  // The real interleaved 3-axis rope, built once and shared by the blocks. Without a grid the
  // host smoke test keeps the identity rope it always used.
  std::optional<h3::RopeTables> rope;
  if (grid_h != 0 && grid_w != 0) {
    if (static_cast<std::uint64_t>(grid_h) * grid_w != T) {
      return make_error(Errc::InvalidArgument, "dit2d(K2): the image grid is not the latent's token count");
    }
    Result<std::vector<float>> freqs = krea2_rope_table(L, grid_h, grid_w);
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
        h3::RopeTables::create(im.ctx, rd, DType::F32, T_total, cos, sin, h3::RopeMode::Interleaved);
    if (!made) return std::move(made).take_error();
    rope.emplace(std::move(made).value());
  }

  // 5. The native K2 blocks with the worker's DoubleSharedModulation (out = tvec + blocks.N.mod.lin).
  Result<host::Buffer> dev_stream = im.ctx.allocate(stream.size() * sizeof(float));
  if (!dev_stream) return std::move(dev_stream).take_error();
  if (Status s = im.ctx.upload(dev_stream.value(), 0, std::as_bytes(std::span<const float>(stream))); !s.ok()) {
    return std::move(s).take_error();
  }
  const bool resident_active = im.block->resident_ready();
  const bool all_resident = resident_active && im.resident_count == im.block_total;
  const std::uint32_t pinned_count =
      all_resident ? im.block_total : (resident_active && im.resident_count > 1 ? im.resident_count - 1 : 0);
  for (std::size_t i = 0; i < im.block_total; ++i) {
    const std::uint32_t idx = static_cast<std::uint32_t>(i);
    if (idx < pinned_count) {
      if (Status s = im.block->use_resident(idx); !s.ok()) return std::move(s).take_error();
      if (im.adapters != nullptr) {
        if (Status s = im.block->set_adapters(*im.adapters, idx); !s.ok()) return std::move(s).take_error();
      }
    } else {
      if (resident_active && im.resident_count > 1) {
        if (Status s = im.block->use_resident(im.resident_count - 1); !s.ok()) return std::move(s).take_error();
      }
      if (idx != im.loaded_block) {
        if (Status s = krea2_reload_block(*im.block, *im.file, idx); !s.ok()) return std::move(s).take_error();
        im.loaded_block = idx;
        if (im.adapters != nullptr) {
          if (Status s = im.block->set_adapters(*im.adapters, idx); !s.ok()) return std::move(s).take_error();
        }
      }
    }
    std::vector<float> mod(tvec.size());
    for (std::size_t j = 0; j < mod.size(); ++j) mod[j] = tvec[j] + im.block_mod_lin[i][j];
    const std::vector<float> row = native_mod_row(double_modulation(mod));
    if (row.empty()) return make_error(Errc::Corrupt, "dit2d(K2): a modulation row is not 6 * features");
    DitBlockIO io;
    io.hidden = &dev_stream.value();
    io.tokens = T_total;
    io.modulation_row = &row;
    if (rope) io.rope = &rope.value();
    Result<DitBlockResult> r = im.block->run(io);
    if (!r) return std::move(r).take_error();
  }
  if (Status s = im.ctx.download(dev_stream.value(), 0, std::as_writable_bytes(std::span<float>(stream))); !s.ok()) {
    return std::move(s).take_error();
  }

  // 6. last: RMSNorm(6144) + (1 + scale) * x + shift (SimpleModulation: scale, shift = tm + lin)
  //    then Linear(6144, 64, bias). Only the image tokens are read (target_len = T).
  std::vector<float> out(static_cast<std::size_t>(T) * 64);
  std::vector<float> last_y(kFeatures);
  for (std::uint32_t ti = 0; ti < T; ++ti) {
    const float* row = stream.data() + static_cast<std::size_t>(L + ti) * kFeatures;
    zero_center_rms_norm(row, last_y.data(), kFeatures, im.last_norm.data(), 1e-5F);
    for (std::uint32_t j = 0; j < kFeatures; ++j) {
      const float scale = tm[j] + im.last_mod_lin[j];
      const float shift = tm[j] + im.last_mod_lin[kFeatures + j];
      last_y[j] = last_y[j] * (1.0F + scale) + shift;
    }
    matvec(im.ctx, im.last_linear, last_y.data(), 1, out.data() + static_cast<std::size_t>(ti) * 64);
  }
  return out;
}

}  // namespace zethus::core::dit2d
