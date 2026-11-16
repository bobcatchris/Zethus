#include "zethus/core/gemma_text.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "ltx25_parallel.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::ltx25 {

namespace {

inline float bf16_to_f32_val(std::uint16_t b) noexcept {
  return bf16_to_f32(b);
}

inline float gelu_tanh(float x) noexcept {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kCoeff = 0.044715f;
  return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + kCoeff * x * x * x)));
}

struct QuantLinear {
  std::uint32_t out_features{0};
  std::uint32_t in_features{0};
  std::span<const std::int8_t> q;
  std::vector<float> row_scales;
  float scalar_scale{1.0f};

  void gemv(std::span<const float> in, std::span<float> out) const {
    const std::uint32_t out_f = out_features;
    const std::uint32_t in_f = in_features;
    const auto* q_ptr = q.data();
    const auto* s_ptr = row_scales.data();
    const float global_s = scalar_scale;

    detail::parallel_ranges(out_f, detail::worker_count(static_cast<std::uint64_t>(out_f) * in_f),
      [&](std::size_t begin_r, std::size_t end_r) {
        for (std::size_t r = begin_r; r < end_r; ++r) {
          const auto* row_q = q_ptr + r * in_f;
          double acc = 0.0;
          for (std::size_t c = 0; c < in_f; ++c) {
            acc += in[c] * static_cast<float>(row_q[c]);
          }
          const float s = s_ptr != nullptr && !row_scales.empty() ? s_ptr[r] : 1.0f;
          out[r] = static_cast<float>(acc) * s * global_s;
        }
      });
  }
};

struct GemmaLayer {
  std::vector<float> input_layernorm;
  std::vector<float> post_attention_layernorm;
  std::vector<float> pre_feedforward_layernorm;
  std::vector<float> post_feedforward_layernorm;
  std::vector<float> q_norm;
  std::vector<float> k_norm;

  QuantLinear q_proj;
  QuantLinear k_proj;
  QuantLinear v_proj;
  QuantLinear o_proj;
  QuantLinear gate_proj;
  QuantLinear up_proj;
  QuantLinear down_proj;
};

void rms_norm_row(std::span<const float> in, std::span<const float> weight, float eps, std::span<float> out) {
  const std::size_t n = in.size();
  double sum_sq = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    sum_sq += static_cast<double>(in[i]) * static_cast<double>(in[i]);
  }
  const float inv_rms = static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(n) + static_cast<double>(eps)));
  if (!weight.empty()) {
    for (std::size_t i = 0; i < n; ++i) {
      out[i] = (in[i] * inv_rms) * (1.0f + weight[i]);
    }
  } else {
    for (std::size_t i = 0; i < n; ++i) {
      out[i] = in[i] * inv_rms;
    }
  }
}

}  // namespace

struct GemmaEncoder::Impl {
  GemmaConfig config;
  std::shared_ptr<const SafetensorsFile> file;
  std::span<const std::uint16_t> embed_tokens;  // [vocab, dim] BF16
  std::uint32_t vocab_size{0};
  std::vector<GemmaLayer> layers;

  // Precomputed RoPE tables: [fixed_tokens, head_dim / 2]
  std::vector<float> rope_cos;
  std::vector<float> rope_sin;

  Status precompute_rope() {
    const std::uint32_t T = config.fixed_tokens;
    const std::uint32_t half_dim = config.head_dim / 2;
    rope_cos.resize(static_cast<std::size_t>(T) * half_dim);
    rope_sin.resize(static_cast<std::size_t>(T) * half_dim);

    std::vector<double> inv_freq(half_dim);
    for (std::uint32_t i = 0; i < half_dim; ++i) {
      inv_freq[i] = 1.0 / std::pow(config.rope_theta, (2.0 * i) / static_cast<double>(config.head_dim));
    }

    for (std::uint32_t t = 0; t < T; ++t) {
      for (std::uint32_t i = 0; i < half_dim; ++i) {
        const double angle = static_cast<double>(t) * inv_freq[i];
        rope_cos[static_cast<std::size_t>(t) * half_dim + i] = static_cast<float>(std::cos(angle));
        rope_sin[static_cast<std::size_t>(t) * half_dim + i] = static_cast<float>(std::sin(angle));
      }
    }
    return Status{};
  }

  Result<std::vector<float>> read_bf16_vec(const std::string& name) {
    const TensorInfo* info = file->index().find(name);
    if (!info) return make_error(Errc::NotFound, "missing tensor " + name);
    auto bytes = file->tensor_bytes(*info);
    if (!bytes) return std::move(bytes).take_error();

    std::vector<float> out(info->element_count);
    if (info->dtype == DType::BF16) {
      const auto* u16 = reinterpret_cast<const std::uint16_t*>(bytes->data());
      for (std::size_t i = 0; i < out.size(); ++i) out[i] = bf16_to_f32_val(u16[i]);
    } else if (info->dtype == DType::F32) {
      std::memcpy(out.data(), bytes->data(), out.size() * sizeof(float));
    } else {
      return make_error(Errc::Unsupported, "unexpected dtype for " + name);
    }
    return out;
  }

  Result<QuantLinear> load_quant_linear(const std::string& stem, std::uint32_t out_f, std::uint32_t in_f) {
    QuantLinear l;
    l.out_features = out_f;
    l.in_features = in_f;

    if (config.variant == GemmaVariant::Gemma4) {
      // Gemma 4: stem.weight [out, in] I8, stem.weight_scale [out, 1] or scalar BF16
      const TensorInfo* winfo = file->index().find(stem + ".weight");
      if (!winfo) return make_error(Errc::NotFound, "missing " + stem + ".weight");
      auto wbytes = file->tensor_bytes(*winfo);
      if (!wbytes) return std::move(wbytes).take_error();
      l.q = std::span<const std::int8_t>(reinterpret_cast<const std::int8_t*>(wbytes->data()), winfo->element_count);

      const TensorInfo* sinfo = file->index().find(stem + ".weight_scale");
      if (sinfo) {
        auto sbytes = file->tensor_bytes(*sinfo);
        if (!sbytes) return std::move(sbytes).take_error();
        if (sinfo->element_count == out_f) {
          l.row_scales.resize(out_f);
          if (sinfo->dtype == DType::BF16) {
            const auto* u16 = reinterpret_cast<const std::uint16_t*>(sbytes->data());
            for (std::size_t i = 0; i < out_f; ++i) l.row_scales[i] = bf16_to_f32_val(u16[i]);
          } else if (sinfo->dtype == DType::F32) {
            std::memcpy(l.row_scales.data(), sbytes->data(), out_f * sizeof(float));
          }
        } else if (sinfo->element_count == 1) {
          if (sinfo->dtype == DType::BF16) {
            l.scalar_scale = bf16_to_f32_val(*reinterpret_cast<const std::uint16_t*>(sbytes->data()));
          } else if (sinfo->dtype == DType::F32) {
            std::memcpy(&l.scalar_scale, sbytes->data(), sizeof(float));
          }
        }
      }
    } else {
      // Gemma 3: stem.weight._data [out, in] I8, stem.weight._scale [out, 1] BF16
      const TensorInfo* winfo = file->index().find(stem + ".weight._data");
      if (!winfo) return make_error(Errc::NotFound, "missing " + stem + ".weight._data");
      auto wbytes = file->tensor_bytes(*winfo);
      if (!wbytes) return std::move(wbytes).take_error();
      l.q = std::span<const std::int8_t>(reinterpret_cast<const std::int8_t*>(wbytes->data()), winfo->element_count);

      const TensorInfo* sinfo = file->index().find(stem + ".weight._scale");
      if (sinfo) {
        auto sbytes = file->tensor_bytes(*sinfo);
        if (!sbytes) return std::move(sbytes).take_error();
        l.row_scales.resize(out_f);
        if (sinfo->dtype == DType::BF16) {
          const auto* u16 = reinterpret_cast<const std::uint16_t*>(sbytes->data());
          for (std::size_t i = 0; i < out_f; ++i) l.row_scales[i] = bf16_to_f32_val(u16[i]);
        } else if (sinfo->dtype == DType::F32) {
          std::memcpy(l.row_scales.data(), sbytes->data(), out_f * sizeof(float));
        }
      }
    }
    return l;
  }
};

GemmaEncoder::GemmaEncoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
GemmaEncoder::GemmaEncoder(GemmaEncoder&&) noexcept = default;
GemmaEncoder& GemmaEncoder::operator=(GemmaEncoder&&) noexcept = default;
GemmaEncoder::~GemmaEncoder() = default;

const GemmaConfig& GemmaEncoder::config() const noexcept { return impl_->config; }

Result<GemmaEncoder> GemmaEncoder::create(host::Context&,
                                         const SafetensorsFile& file,
                                         GemmaConfig config,
                                         const std::function<bool()>& cancel) {
  auto impl = std::make_unique<Impl>();
  impl->config = config;
  impl->file = std::shared_ptr<const SafetensorsFile>(&file, [](const SafetensorsFile*) {});

  // Detect variant from keys
  const std::string g3_embed = "model.language_model.embed_tokens.weight";
  const std::string g4_embed = "model.embed_tokens.weight";
  std::string prefix;

  if (file.index().find(g3_embed) != nullptr) {
    impl->config.variant = GemmaVariant::Gemma3;
    prefix = "model.language_model.";
  } else if (file.index().find(g4_embed) != nullptr) {
    impl->config.variant = GemmaVariant::Gemma4;
    prefix = "model.";
  } else {
    return make_error(Errc::NotFound, "neither Gemma 3 nor Gemma 4 embedding tensor found in checkpoint");
  }

  // Load embedding table
  const std::string embed_name = prefix + "embed_tokens.weight";
  const TensorInfo* einfo = file.index().find(embed_name);
  if (!einfo || einfo->rank != 2 || einfo->dims[1] != impl->config.dim) {
    return make_error(Errc::Corrupt, "invalid embedding tensor " + embed_name);
  }
  impl->vocab_size = static_cast<std::uint32_t>(einfo->dims[0]);
  auto ebytes = file.tensor_bytes(*einfo);
  if (!ebytes) return std::move(ebytes).take_error();
  impl->embed_tokens = std::span<const std::uint16_t>(
      reinterpret_cast<const std::uint16_t*>(ebytes->data()), einfo->element_count);

  if (Status s = impl->precompute_rope(); !s.ok()) return std::move(s).take_error();

  // Load all 48 layers
  impl->layers.resize(impl->config.num_layers);
  for (std::uint32_t l = 0; l < impl->config.num_layers; ++l) {
    if (cancel && cancel()) return make_error(Errc::Cancelled, "cancelled during layer load");
    auto& layer = impl->layers[l];
    const std::string lp = prefix + "layers." + std::to_string(l) + ".";

    auto in_norm = impl->read_bf16_vec(lp + "input_layernorm.weight");
    if (!in_norm) return std::move(in_norm).take_error();
    layer.input_layernorm = std::move(*in_norm);

    auto post_attn_norm = impl->read_bf16_vec(lp + "post_attention_layernorm.weight");
    if (!post_attn_norm) return std::move(post_attn_norm).take_error();
    layer.post_attention_layernorm = std::move(*post_attn_norm);

    auto pre_ffn_norm = impl->read_bf16_vec(lp + "pre_feedforward_layernorm.weight");
    if (!pre_ffn_norm) return std::move(pre_ffn_norm).take_error();
    layer.pre_feedforward_layernorm = std::move(*pre_ffn_norm);

    auto post_ffn_norm = impl->read_bf16_vec(lp + "post_feedforward_layernorm.weight");
    if (!post_ffn_norm) return std::move(post_ffn_norm).take_error();
    layer.post_feedforward_layernorm = std::move(*post_ffn_norm);

    auto q_norm = impl->read_bf16_vec(lp + "self_attn.q_norm.weight");
    if (!q_norm) return std::move(q_norm).take_error();
    layer.q_norm = std::move(*q_norm);

    auto k_norm = impl->read_bf16_vec(lp + "self_attn.k_norm.weight");
    if (!k_norm) return std::move(k_norm).take_error();
    layer.k_norm = std::move(*k_norm);

    const std::uint32_t D = impl->config.dim;
    const std::uint32_t Q_dim = impl->config.num_heads * impl->config.head_dim;
    const std::uint32_t KV_dim = impl->config.num_kv_heads * impl->config.head_dim;
    const std::uint32_t FF_dim = impl->config.intermediate_dim;

    auto q_p = impl->load_quant_linear(lp + "self_attn.q_proj", Q_dim, D);
    if (!q_p) return std::move(q_p).take_error();
    layer.q_proj = std::move(*q_p);

    auto k_p = impl->load_quant_linear(lp + "self_attn.k_proj", KV_dim, D);
    if (!k_p) return std::move(k_p).take_error();
    layer.k_proj = std::move(*k_p);

    auto v_p = impl->load_quant_linear(lp + "self_attn.v_proj", KV_dim, D);
    if (!v_p) return std::move(v_p).take_error();
    layer.v_proj = std::move(*v_p);

    auto o_p = impl->load_quant_linear(lp + "self_attn.o_proj", D, Q_dim);
    if (!o_p) return std::move(o_p).take_error();
    layer.o_proj = std::move(*o_p);

    auto g_p = impl->load_quant_linear(lp + "mlp.gate_proj", FF_dim, D);
    if (!g_p) return std::move(g_p).take_error();
    layer.gate_proj = std::move(*g_p);

    auto u_p = impl->load_quant_linear(lp + "mlp.up_proj", FF_dim, D);
    if (!u_p) return std::move(u_p).take_error();
    layer.up_proj = std::move(*u_p);

    auto d_p = impl->load_quant_linear(lp + "mlp.down_proj", D, FF_dim);
    if (!d_p) return std::move(d_p).take_error();
    layer.down_proj = std::move(*d_p);
  }

  return GemmaEncoder(std::move(impl));
}

Result<StagedText> GemmaEncoder::encode(std::span<const std::int64_t> token_ids,
                                       std::span<const std::uint8_t> attention_mask,
                                       const std::function<bool()>& cancel) {
  const std::uint32_t T = impl_->config.fixed_tokens;
  const std::uint32_t D = impl_->config.dim;
  const std::uint32_t L = impl_->config.num_layers;
  const std::uint32_t total_layers = L + 1;  // 49

  if (token_ids.size() != T || attention_mask.size() != T) {
    return make_error(Errc::InvalidArgument, "token_ids and attention_mask must match fixed_tokens (1024)");
  }

  StagedText out;
  out.tokens = T;
  out.mask.assign(attention_mask.begin(), attention_mask.end());
  out.real_tokens = 0;
  for (std::uint8_t m : out.mask) {
    if (m != 0) out.real_tokens++;
  }

  out.hidden.assign(static_cast<std::size_t>(T) * D * total_layers, 0.0f);

  // Hidden state layout: index = token * (3840 * 49) + feature * 49 + layer
  const auto set_hidden = [&](std::uint32_t t, std::uint32_t d, std::uint32_t layer_idx, float val) {
    out.hidden[static_cast<std::size_t>(t) * (D * total_layers) + d * total_layers + layer_idx] = val;
  };

  // 1. Embed tokens (Layer 0)
  std::vector<float> x(static_cast<std::size_t>(T) * D, 0.0f);
  const float embed_scale = impl_->config.embed_scale;

  for (std::uint32_t t = 0; t < T; ++t) {
    if (out.mask[t] == 0) continue;
    const std::int64_t id = token_ids[t];
    if (id < 0 || static_cast<std::uint32_t>(id) >= impl_->vocab_size) {
      return make_error(Errc::InvalidArgument, "token ID out of vocabulary range");
    }
    const auto* src = impl_->embed_tokens.data() + static_cast<std::size_t>(id) * D;
    auto* dst = x.data() + static_cast<std::size_t>(t) * D;
    for (std::uint32_t d = 0; d < D; ++d) {
      const float val = bf16_to_f32_val(src[d]) * embed_scale;
      dst[d] = val;
      set_hidden(t, d, 0, val);
    }
  }

  // Work buffers
  const std::uint32_t Q_dim = impl_->config.num_heads * impl_->config.head_dim;
  const std::uint32_t KV_dim = impl_->config.num_kv_heads * impl_->config.head_dim;
  const std::uint32_t FF_dim = impl_->config.intermediate_dim;
  const std::uint32_t H = impl_->config.num_heads;
  const std::uint32_t KV_H = impl_->config.num_kv_heads;
  const std::uint32_t HD = impl_->config.head_dim;
  const std::uint32_t half_HD = HD / 2;
  const float query_scale = impl_->config.query_scale;

  std::vector<float> norm_buf(static_cast<std::size_t>(T) * D);
  std::vector<float> q_buf(static_cast<std::size_t>(T) * Q_dim);
  std::vector<float> k_buf(static_cast<std::size_t>(T) * KV_dim);
  std::vector<float> v_buf(static_cast<std::size_t>(T) * KV_dim);
  std::vector<float> attn_out(static_cast<std::size_t>(T) * Q_dim);
  std::vector<float> proj_out(static_cast<std::size_t>(T) * D);
  std::vector<float> gate_buf(static_cast<std::size_t>(T) * FF_dim);
  std::vector<float> up_buf(static_cast<std::size_t>(T) * FF_dim);
  std::vector<float> mlp_out(static_cast<std::size_t>(T) * D);

  // 2. Transformer layers 1..48
  for (std::uint32_t l = 0; l < L; ++l) {
    if (cancel && cancel()) return make_error(Errc::Cancelled, "cancelled during text encode forward");
    const auto& layer = impl_->layers[l];

    // a) Input layernorm
    detail::parallel_ranges(T, detail::worker_count(static_cast<std::uint64_t>(T) * D),
      [&](std::size_t begin_t, std::size_t end_t) {
        for (std::size_t t = begin_t; t < end_t; ++t) {
          if (out.mask[t] == 0) {
            std::fill_n(norm_buf.data() + t * D, D, 0.0f);
            continue;
          }
          rms_norm_row(std::span<const float>(x.data() + t * D, D), layer.input_layernorm,
                       impl_->config.eps, std::span<float>(norm_buf.data() + t * D, D));
        }
      });

    // b) Linear projections Q, K, V
    for (std::uint32_t t = 0; t < T; ++t) {
      if (out.mask[t] == 0) continue;
      std::span<const float> in_row(norm_buf.data() + static_cast<std::size_t>(t) * D, D);
      layer.q_proj.gemv(in_row, std::span<float>(q_buf.data() + static_cast<std::size_t>(t) * Q_dim, Q_dim));
      layer.k_proj.gemv(in_row, std::span<float>(k_buf.data() + static_cast<std::size_t>(t) * KV_dim, KV_dim));
      layer.v_proj.gemv(in_row, std::span<float>(v_buf.data() + static_cast<std::size_t>(t) * KV_dim, KV_dim));
    }

    // c) Q/K norm and RoPE
    for (std::uint32_t t = 0; t < T; ++t) {
      if (out.mask[t] == 0) continue;
      const float* c_tab = impl_->rope_cos.data() + static_cast<std::size_t>(t) * half_HD;
      const float* s_tab = impl_->rope_sin.data() + static_cast<std::size_t>(t) * half_HD;

      // Q norm + RoPE
      for (std::uint32_t h = 0; h < H; ++h) {
        float* q_head = q_buf.data() + static_cast<std::size_t>(t) * Q_dim + h * HD;
        rms_norm_row(std::span<const float>(q_head, HD), layer.q_norm, impl_->config.eps,
                     std::span<float>(q_head, HD));
        // Rotate half
        for (std::uint32_t i = 0; i < half_HD; ++i) {
          const float q1 = q_head[i];
          const float q2 = q_head[half_HD + i];
          const float cos_v = c_tab[i];
          const float sin_v = s_tab[i];
          q_head[i] = q1 * cos_v - q2 * sin_v;
          q_head[half_HD + i] = q2 * cos_v + q1 * sin_v;
        }
      }

      // K norm + RoPE
      for (std::uint32_t h = 0; h < KV_H; ++h) {
        float* k_head = k_buf.data() + static_cast<std::size_t>(t) * KV_dim + h * HD;
        rms_norm_row(std::span<const float>(k_head, HD), layer.k_norm, impl_->config.eps,
                     std::span<float>(k_head, HD));
        for (std::uint32_t i = 0; i < half_HD; ++i) {
          const float k1 = k_head[i];
          const float k2 = k_head[half_HD + i];
          const float cos_v = c_tab[i];
          const float sin_v = s_tab[i];
          k_head[i] = k1 * cos_v - k2 * sin_v;
          k_head[half_HD + i] = k2 * cos_v + k1 * sin_v;
        }
      }
    }

    // d) Attention forward across query tokens
    detail::parallel_ranges(T, detail::worker_count(static_cast<std::uint64_t>(T) * H),
      [&](std::size_t begin_t, std::size_t end_t) {
        std::vector<float> scores(T);
        for (std::size_t t_q = begin_t; t_q < end_t; ++t_q) {
          if (out.mask[t_q] == 0) {
            std::fill_n(attn_out.data() + t_q * Q_dim, Q_dim, 0.0f);
            continue;
          }
          for (std::uint32_t h = 0; h < H; ++h) {
            const std::uint32_t kv_h = h / 2;
            const float* q_ptr = q_buf.data() + t_q * Q_dim + h * HD;
            float max_s = -std::numeric_limits<float>::infinity();

            for (std::size_t t_k = 0; t_k < T; ++t_k) {
              if (out.mask[t_k] == 0 || t_k > t_q) {
                scores[t_k] = -1e9f;
              } else {
                const float* k_ptr = k_buf.data() + t_k * KV_dim + kv_h * HD;
                double dot = 0.0;
                for (std::uint32_t i = 0; i < HD; ++i) dot += q_ptr[i] * k_ptr[i];
                const float s = static_cast<float>(dot) * query_scale;
                scores[t_k] = s;
                if (s > max_s) max_s = s;
              }
            }

            double sum_exp = 0.0;
            for (std::size_t t_k = 0; t_k < T; ++t_k) {
              if (scores[t_k] <= -1e8f) {
                scores[t_k] = 0.0f;
              } else {
                const float exp_s = std::exp(scores[t_k] - max_s);
                scores[t_k] = exp_s;
                sum_exp += exp_s;
              }
            }

            const float inv_sum = sum_exp > 0.0 ? static_cast<float>(1.0 / sum_exp) : 0.0f;
            float* out_head = attn_out.data() + t_q * Q_dim + h * HD;
            std::fill_n(out_head, HD, 0.0f);

            for (std::size_t t_k = 0; t_k < T; ++t_k) {
              if (scores[t_k] == 0.0f) continue;
              const float weight = scores[t_k] * inv_sum;
              const float* v_ptr = v_buf.data() + t_k * KV_dim + kv_h * HD;
              for (std::uint32_t i = 0; i < HD; ++i) {
                out_head[i] += weight * v_ptr[i];
              }
            }
          }
        }
      });

    // e) Output projection and residual
    for (std::uint32_t t = 0; t < T; ++t) {
      if (out.mask[t] == 0) continue;
      std::span<const float> in_row(attn_out.data() + static_cast<std::size_t>(t) * Q_dim, Q_dim);
      layer.o_proj.gemv(in_row, std::span<float>(proj_out.data() + static_cast<std::size_t>(t) * D, D));

      // Post-attention layernorm
      rms_norm_row(std::span<const float>(proj_out.data() + static_cast<std::size_t>(t) * D, D),
                   layer.post_attention_layernorm, impl_->config.eps,
                   std::span<float>(proj_out.data() + static_cast<std::size_t>(t) * D, D));

      float* x_ptr = x.data() + static_cast<std::size_t>(t) * D;
      for (std::uint32_t d = 0; d < D; ++d) x_ptr[d] += proj_out[static_cast<std::size_t>(t) * D + d];
    }

    // f) MLP
    detail::parallel_ranges(T, detail::worker_count(static_cast<std::uint64_t>(T) * D),
      [&](std::size_t begin_t, std::size_t end_t) {
        for (std::size_t t = begin_t; t < end_t; ++t) {
          if (out.mask[t] == 0) {
            std::fill_n(norm_buf.data() + t * D, D, 0.0f);
            continue;
          }
          rms_norm_row(std::span<const float>(x.data() + t * D, D), layer.pre_feedforward_layernorm,
                       impl_->config.eps, std::span<float>(norm_buf.data() + t * D, D));
        }
      });

    for (std::uint32_t t = 0; t < T; ++t) {
      if (out.mask[t] == 0) continue;
      std::span<const float> in_row(norm_buf.data() + static_cast<std::size_t>(t) * D, D);
      layer.gate_proj.gemv(in_row, std::span<float>(gate_buf.data() + static_cast<std::size_t>(t) * FF_dim, FF_dim));
      layer.up_proj.gemv(in_row, std::span<float>(up_buf.data() + static_cast<std::size_t>(t) * FF_dim, FF_dim));

      float* g_ptr = gate_buf.data() + static_cast<std::size_t>(t) * FF_dim;
      const float* u_ptr = up_buf.data() + static_cast<std::size_t>(t) * FF_dim;
      for (std::uint32_t f = 0; f < FF_dim; ++f) {
        g_ptr[f] = gelu_tanh(g_ptr[f]) * u_ptr[f];
      }

      layer.down_proj.gemv(std::span<const float>(g_ptr, FF_dim),
                           std::span<float>(mlp_out.data() + static_cast<std::size_t>(t) * D, D));

      // Post-feedforward layernorm
      rms_norm_row(std::span<const float>(mlp_out.data() + static_cast<std::size_t>(t) * D, D),
                   layer.post_feedforward_layernorm, impl_->config.eps,
                   std::span<float>(mlp_out.data() + static_cast<std::size_t>(t) * D, D));

      float* x_ptr = x.data() + static_cast<std::size_t>(t) * D;
      for (std::uint32_t d = 0; d < D; ++d) {
        x_ptr[d] += mlp_out[static_cast<std::size_t>(t) * D + d];
        set_hidden(t, d, l + 1, x_ptr[d]);
      }
    }
  }

  // Abs max computation
  float max_val = 0.0f;
  for (float v : out.hidden) {
    const float a = std::abs(v);
    if (a > max_val) max_val = a;
  }
  out.abs_max = max_val;

  return out;
}

Result<StagedText> GemmaEncoder::encode_prompt(const std::string& prompt,
                                              const tokenizers::Tokenizer& tokenizer,
                                              const std::function<bool()>& cancel) {
  auto enc = tokenizer.encode(prompt);
  if (!enc) return std::move(enc).take_error();

  const std::size_t raw_len = enc->ids.size();
  const std::uint32_t T = impl_->config.fixed_tokens;

  std::vector<std::int64_t> ids(T, 0);
  std::vector<std::uint8_t> mask(T, 0);

  if (raw_len >= T) {
    for (std::size_t i = 0; i < T; ++i) {
      ids[i] = enc->ids[raw_len - T + i];
      mask[i] = 1;
    }
  } else {
    // Left-padding
    const std::size_t pad_count = T - raw_len;
    for (std::size_t i = 0; i < raw_len; ++i) {
      ids[pad_count + i] = enc->ids[i];
      mask[pad_count + i] = 1;
    }
  }

  return encode(ids, mask, cancel);
}

}  // namespace zethus::ltx25
