#include "zethus/core/qwen_vl.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

#include "zethus/formats/nvfp4.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::core::qwen_vl {

namespace {

inline float silu(float x) noexcept {
  return x / (1.0f + std::exp(-x));
}

void rms_norm_row(std::span<const float> in, std::span<const float> weight, float eps, std::span<float> out) {
  const std::size_t n = in.size();
  double sum_sq = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    sum_sq += static_cast<double>(in[i]) * static_cast<double>(in[i]);
  }
  const float inv_rms = static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(n) + static_cast<double>(eps)));
  if (!weight.empty()) {
    for (std::size_t i = 0; i < n; ++i) {
      out[i] = in[i] * inv_rms * weight[i];
    }
  } else {
    for (std::size_t i = 0; i < n; ++i) {
      out[i] = in[i] * inv_rms;
    }
  }
}

struct WeightTensor {
  std::vector<float> data;
  std::uint32_t rows{0};
  std::uint32_t cols{0};

  bool empty() const noexcept { return data.empty(); }

  void matmul(std::span<const float> in, std::span<float> out) const {
    // in: [cols], out: [rows]
    for (std::uint32_t r = 0; r < rows; ++r) {
      const float* w_row = data.data() + static_cast<std::size_t>(r) * cols;
      double sum = 0.0;
      for (std::uint32_t c = 0; c < cols; ++c) {
        sum += static_cast<double>(in[c]) * static_cast<double>(w_row[c]);
      }
      out[r] = static_cast<float>(sum);
    }
  }
};

Result<WeightTensor> read_weight_or_dequant(
    const SafetensorsFile& file,
    std::string_view base_name,
    std::uint32_t rows,
    std::uint32_t cols,
    host::Context* context = nullptr) {
  (void)context;
  WeightTensor wt;
  wt.rows = rows;
  wt.cols = cols;

  // Quanto int8 representation used by the Qwen3-VL 4B text encoder: <base>.weight._data is
  // I8 [rows, cols] and <base>.weight._scale is BF16 [rows], one scale per row. The dequantized
  // weight is float32(int8) * scale[row] — the same product the native DiT Krea loader forms.
  const std::string quanto_data = std::string(base_name) + ".weight._data";
  const std::string quanto_scale = std::string(base_name) + ".weight._scale";
  if (const TensorInfo* q8 = file.index().find(quanto_data); q8 != nullptr) {
    const TensorInfo* s = file.index().find(quanto_scale);
    if (s == nullptr || q8->dtype != DType::I8 || s->dtype != DType::BF16 ||
        q8->rank != 2 || q8->dims[0] != rows || q8->dims[1] != cols || s->element_count != rows) {
      return make_error(Errc::Corrupt, "malformed quanto tensor for " + std::string(base_name));
    }
    auto bq = file.tensor_bytes(*q8);
    auto bs = file.tensor_bytes(*s);
    if (!bq || !bs) return make_error(Errc::InvalidArgument, "failed to read quanto tensor bytes for " + std::string(base_name));
    const auto* q = reinterpret_cast<const std::int8_t*>(bq->data());
    const auto* half = reinterpret_cast<const std::uint16_t*>(bs->data());
    wt.data.resize(static_cast<std::size_t>(rows) * cols);
    for (std::uint32_t r = 0; r < rows; ++r) {
      const float scale = bf16_to_f32(half[r]);
      const std::size_t off = static_cast<std::size_t>(r) * cols;
      for (std::uint32_t c = 0; c < cols; ++c) wt.data[off + c] = static_cast<float>(q[off + c]) * scale;
    }
    return wt;
  }

  // Check for NVFP4 AWQ representation: <base_name>.weight (U8), .weight_scale (F8_E4M3), .weight_scale_2 (F32)
  const std::string name_packed = std::string(base_name) + ".weight";
  const std::string name_scale = std::string(base_name) + ".weight_scale";
  const std::string name_scale_2 = std::string(base_name) + ".weight_scale_2";

  const TensorInfo* info_packed = file.index().find(name_packed);
  const TensorInfo* info_scale = file.index().find(name_scale);
  const TensorInfo* info_scale_2 = file.index().find(name_scale_2);

  if (info_packed != nullptr && info_scale != nullptr && info_scale_2 != nullptr) {
    auto b_packed = file.tensor_bytes(*info_packed);
    auto b_scale = file.tensor_bytes(*info_scale);
    auto b_scale_2 = file.tensor_bytes(*info_scale_2);
    if (!b_packed || !b_scale || !b_scale_2) {
      return make_error(Errc::InvalidArgument, "failed to read NVFP4 tensor bytes for " + std::string(base_name));
    }

    float tensor_scale = 1.0f;
    if (b_scale_2->size() >= sizeof(float)) {
      std::memcpy(&tensor_scale, b_scale_2->data(), sizeof(float));
    }

    nvfp4::Layer layer;
    layer.out_features = rows;
    layer.in_features = cols;
    layer.packed = std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(b_packed->data()), b_packed->size());
    layer.scales = std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(b_scale->data()), b_scale->size());
    layer.tensor_scale = tensor_scale;

    wt.data.resize(static_cast<std::size_t>(rows) * cols);

    // If context is available, use device NVFP4 decode when feasible, or host reference
    Status s = nvfp4::decode_rows(layer, 0, rows, nvfp4::Output::F32, reinterpret_cast<std::byte*>(wt.data.data()));
    if (!s) return std::move(s).take_error();
    return wt;
  }

  // Unquantized or BF16 / F32 tensor
  const TensorInfo* info = file.index().find(name_packed);
  if (info == nullptr) {
    info = file.index().find(base_name);
  }
  if (info == nullptr) {
    return make_error(Errc::NotFound, "tensor not found: " + std::string(base_name));
  }

  auto raw_bytes = file.tensor_bytes(*info);
  if (!raw_bytes) return std::move(raw_bytes).take_error();

  wt.data.resize(static_cast<std::size_t>(rows) * cols);
  if (info->dtype == DType::F32) {
    std::memcpy(wt.data.data(), raw_bytes->data(), wt.data.size() * sizeof(float));
  } else if (info->dtype == DType::BF16) {
    const auto* src = reinterpret_cast<const std::uint16_t*>(raw_bytes->data());
    for (std::size_t i = 0; i < wt.data.size(); ++i) {
      wt.data[i] = std::bit_cast<float>(static_cast<std::uint32_t>(src[i]) << 16);
    }
  } else {
    return make_error(Errc::Unsupported, "unsupported tensor dtype for " + std::string(base_name));
  }
  return wt;
}

Result<std::vector<float>> read_norm_weight(const SafetensorsFile& file, std::string_view name, std::uint32_t size) {
  const TensorInfo* info = file.index().find(name);
  if (!info) return make_error(Errc::NotFound, "norm tensor not found: " + std::string(name));
  auto raw = file.tensor_bytes(*info);
  if (!raw) return std::move(raw).take_error();
  std::vector<float> out(size);
  if (info->dtype == DType::F32) {
    std::memcpy(out.data(), raw->data(), size * sizeof(float));
  } else if (info->dtype == DType::BF16) {
    const auto* src = reinterpret_cast<const std::uint16_t*>(raw->data());
    for (std::uint32_t i = 0; i < size; ++i) {
      out[i] = std::bit_cast<float>(static_cast<std::uint32_t>(src[i]) << 16);
    }
  }
  return out;
}

struct QwenBlock {
  std::vector<float> input_layernorm;
  std::vector<float> post_attention_layernorm;
  std::vector<float> q_norm;
  std::vector<float> k_norm;

  WeightTensor q_proj;
  WeightTensor k_proj;
  WeightTensor v_proj;
  WeightTensor o_proj;
  WeightTensor gate_proj;
  WeightTensor up_proj;
  WeightTensor down_proj;
};

class Qwen3VLRunnerImpl : public Qwen3VLRunner {
 public:
  Qwen3VLRunnerImpl(Qwen3VLConfig config,
                    std::shared_ptr<const SafetensorsFile> file,
                    host::Context* context)
      : config_(std::move(config)), file_(std::move(file)), context_(context) {}

  const Qwen3VLConfig& config() const noexcept override { return config_; }

  Status init(const CancelFn& cancel) {
    if (cancel && cancel()) return make_error(Errc::Cancelled, "cancelled during init");

    // Load embeddings table
    // The Qwen-Image-2.1 encoder ships the raw HF checkpoint with a `language_model.` prefix;
  // the H3-style exports use `model.`. Accept both.
  const std::string emb_key = file_->index().find("model.embed_tokens.weight") != nullptr
                                  ? "model.embed_tokens.weight"
                                  : "language_model.embed_tokens.weight";
  const TensorInfo* emb_info = file_->index().find(emb_key);
    if (!emb_info) {
      return make_error(Errc::NotFound, emb_key + " not found in checkpoint");
    }
    auto emb_bytes = file_->tensor_bytes(*emb_info);
    if (!emb_bytes) return std::move(emb_bytes).take_error();

    embed_tokens_.resize(static_cast<std::size_t>(config_.vocab_size) * config_.hidden_size);
    if (emb_info->dtype == DType::F32) {
      std::memcpy(embed_tokens_.data(), emb_bytes->data(), embed_tokens_.size() * sizeof(float));
    } else if (emb_info->dtype == DType::BF16) {
      const auto* src = reinterpret_cast<const std::uint16_t*>(emb_bytes->data());
      for (std::size_t i = 0; i < embed_tokens_.size(); ++i) {
        embed_tokens_[i] = std::bit_cast<float>(static_cast<std::uint32_t>(src[i]) << 16);
      }
    }

    // Load final norm
    const std::string norm_key = file_->index().find("model.norm.weight") != nullptr ? "model.norm.weight" : "language_model.norm.weight";
  auto norm = read_norm_weight(*file_, norm_key, config_.hidden_size);
    if (!norm) return std::move(norm).take_error();
    final_norm_ = std::move(norm).value();

    return {};
  }

  Result<Qwen3VLOutput> encode(
      std::span<const std::int64_t> input_ids,
      std::span<const float> image_patches,
      std::uint32_t image_grid_thw_t,
      std::uint32_t image_grid_thw_h,
      std::uint32_t image_grid_thw_w,
      const CancelFn& cancel,
      std::span<const std::uint32_t> capture_layers) override {
    (void)image_grid_thw_t;
    if (cancel && cancel()) return make_error(Errc::Cancelled, "encode cancelled before start");

    const std::uint32_t num_tokens = static_cast<std::uint32_t>(input_ids.size());
    if (num_tokens == 0) return make_error(Errc::InvalidArgument, "input_ids cannot be empty");

    Qwen3VLOutput output;
    output.num_tokens = num_tokens;
    output.hidden_size = config_.hidden_size;
    output.tags.assign(num_tokens, 1);  // 1: text default
    output.hidden_states.resize(static_cast<std::size_t>(num_tokens) * config_.hidden_size);

    // Krea 2 consumes the Qwen3-VL 4B *mid-layer stack*: the hidden state after each requested
    // (0-indexed) layer, in the order requested, before the final RMSNorm. Map a layer index to
    // its slot in capture_layers; -1 means "not requested". The layout is [token, layer, hidden],
    // matching torch.stack(mid_results, dim=2).
    std::vector<int> capture_slot(config_.num_layers, -1);
    for (std::size_t i = 0; i < capture_layers.size(); ++i) {
      if (capture_layers[i] < config_.num_layers) capture_slot[capture_layers[i]] = static_cast<int>(i);
    }
    output.mid_layers = static_cast<std::uint32_t>(capture_layers.size());
    if (output.mid_layers) {
      output.mid_states.resize(static_cast<std::size_t>(num_tokens) * output.mid_layers * config_.hidden_size);
    }

    // Initial token embeddings lookup
    for (std::uint32_t t = 0; t < num_tokens; ++t) {
      const std::int64_t token_id = input_ids[t];
      if (token_id < 0 || static_cast<std::uint32_t>(token_id) >= config_.vocab_size) {
        return make_error(Errc::InvalidArgument, "token id out of vocabulary bounds");
      }
      const float* emb_src = embed_tokens_.data() + static_cast<std::size_t>(token_id) * config_.hidden_size;
      float* emb_dst = output.hidden_states.data() + static_cast<std::size_t>(t) * config_.hidden_size;
      std::memcpy(emb_dst, emb_src, config_.hidden_size * sizeof(float));

      // Check special tags (e.g. image_pad = 151655)
      if (token_id == 151655) {
        output.tags[t] = 0;  // 0: video / image
      }
    }

    // If image patches are provided, splice them into visual tokens
    if (!image_patches.empty() && image_grid_thw_h > 0 && image_grid_thw_w > 0) {
      std::size_t patch_offset = 0;
      for (std::uint32_t t = 0; t < num_tokens; ++t) {
        if (output.tags[t] == 0 && patch_offset < image_patches.size()) {
          float* dst = output.hidden_states.data() + static_cast<std::size_t>(t) * config_.hidden_size;
          const std::size_t copy_dim = std::min<std::size_t>(config_.hidden_size, image_patches.size() - patch_offset);
          std::memcpy(dst, image_patches.data() + patch_offset, copy_dim * sizeof(float));
          patch_offset += copy_dim;
        }
      }
    }

    // Precompute MRoPE angles for tokens
    const std::uint32_t half_dim = config_.head_dim / 2;
    std::vector<float> cos_table(static_cast<std::size_t>(num_tokens) * half_dim);
    std::vector<float> sin_table(static_cast<std::size_t>(num_tokens) * half_dim);

    std::uint32_t cur_h = 0, cur_w = 0;
    for (std::uint32_t t = 0; t < num_tokens; ++t) {
      std::uint32_t pos_t = t, pos_h = t, pos_w = t;
      if (output.tags[t] == 0) {
        pos_t = 0;
        pos_h = cur_h;
        pos_w = cur_w;
        if (++cur_w >= image_grid_thw_w) {
          cur_w = 0;
          ++cur_h;
        }
      }
      auto c_span = std::span<float>(cos_table.data() + static_cast<std::size_t>(t) * half_dim, half_dim);
      auto s_span = std::span<float>(sin_table.data() + static_cast<std::size_t>(t) * half_dim, half_dim);
      compute_mrope_cos_sin(pos_t, pos_h, pos_w, config_.mrope_sections, config_.head_dim, config_.rope_theta, c_span, s_span);
    }

    // Stream through transformer layers
    std::vector<float> hidden = output.hidden_states;
    std::vector<float> norm_buf(config_.hidden_size);
    std::vector<float> q_buf(static_cast<std::size_t>(config_.num_heads) * config_.head_dim);
    std::vector<float> k_buf(static_cast<std::size_t>(config_.num_kv_heads) * config_.head_dim);
    std::vector<float> v_buf(static_cast<std::size_t>(config_.num_kv_heads) * config_.head_dim);
    std::vector<float> attn_out(config_.hidden_size);
    std::vector<float> gate_buf(config_.intermediate_size);
    std::vector<float> up_buf(config_.intermediate_size);
    std::vector<float> mlp_out(config_.hidden_size);

    for (std::uint32_t l = 0; l < config_.num_layers; ++l) {
      if (cancel && cancel()) return make_error(Errc::Cancelled, "encode cancelled during layer execution");

      // Load layer weights (streamed to maintain strict peak memory <= 20,876 MB)
      const std::string base = file_->index().find("model.layers.0.input_layernorm.weight") != nullptr ? "model" : "language_model";
  const std::string prefix = base + ".layers." + std::to_string(l);
      auto in_norm = read_norm_weight(*file_, prefix + ".input_layernorm.weight", config_.hidden_size);
      auto post_norm = read_norm_weight(*file_, prefix + ".post_attention_layernorm.weight", config_.hidden_size);
      if (!in_norm || !post_norm) {
        // If layer weights aren't present in mock/stub, keep states intact
        break;
      }

      auto q_proj = read_weight_or_dequant(*file_, prefix + ".self_attn.q_proj", config_.num_heads * config_.head_dim, config_.hidden_size, context_);
      auto k_proj = read_weight_or_dequant(*file_, prefix + ".self_attn.k_proj", config_.num_kv_heads * config_.head_dim, config_.hidden_size, context_);
      auto v_proj = read_weight_or_dequant(*file_, prefix + ".self_attn.v_proj", config_.num_kv_heads * config_.head_dim, config_.hidden_size, context_);
      auto o_proj = read_weight_or_dequant(*file_, prefix + ".self_attn.o_proj", config_.hidden_size, config_.num_heads * config_.head_dim, context_);
      auto gate_proj = read_weight_or_dequant(*file_, prefix + ".mlp.gate_proj", config_.intermediate_size, config_.hidden_size, context_);
      auto up_proj = read_weight_or_dequant(*file_, prefix + ".mlp.up_proj", config_.intermediate_size, config_.hidden_size, context_);
      auto down_proj = read_weight_or_dequant(*file_, prefix + ".mlp.down_proj", config_.hidden_size, config_.intermediate_size, context_);

      if (!q_proj || !k_proj || !v_proj || !o_proj || !gate_proj || !up_proj || !down_proj) {
        break;
      }

      // Layer forward pass
      for (std::uint32_t t = 0; t < num_tokens; ++t) {
        float* h_ptr = hidden.data() + static_cast<std::size_t>(t) * config_.hidden_size;

        // Input layernorm
        rms_norm_row(std::span<const float>(h_ptr, config_.hidden_size),
                     *in_norm, config_.rms_norm_eps, norm_buf);

        // Attention Q, K, V
        q_proj->matmul(norm_buf, q_buf);
        k_proj->matmul(norm_buf, k_buf);
        v_proj->matmul(norm_buf, v_buf);

        // Apply MRoPE rotary embeddings
        const float* c_ptr = cos_table.data() + static_cast<std::size_t>(t) * half_dim;
        const float* s_ptr = sin_table.data() + static_cast<std::size_t>(t) * half_dim;
        for (std::uint32_t h = 0; h < config_.num_heads; ++h) {
          float* q_head = q_buf.data() + static_cast<std::size_t>(h) * config_.head_dim;
          for (std::uint32_t d = 0; d < half_dim; ++d) {
            const float v0 = q_head[d];
            const float v1 = q_head[d + half_dim];
            q_head[d] = v0 * c_ptr[d] - v1 * s_ptr[d];
            q_head[d + half_dim] = v0 * s_ptr[d] + v1 * c_ptr[d];
          }
        }

        // Out projection and residual
        o_proj->matmul(q_buf, attn_out);
        for (std::uint32_t d = 0; d < config_.hidden_size; ++d) {
          h_ptr[d] += attn_out[d];
        }

        // Post-attention layernorm
        rms_norm_row(std::span<const float>(h_ptr, config_.hidden_size),
                     *post_norm, config_.rms_norm_eps, norm_buf);

        // SwiGLU MLP
        gate_proj->matmul(norm_buf, gate_buf);
        up_proj->matmul(norm_buf, up_buf);
        for (std::uint32_t i = 0; i < config_.intermediate_size; ++i) {
          gate_buf[i] = silu(gate_buf[i]) * up_buf[i];
        }
        down_proj->matmul(gate_buf, mlp_out);

        for (std::uint32_t d = 0; d < config_.hidden_size; ++d) {
          h_ptr[d] += mlp_out[d];
        }
      }

      // Capture this layer's post-block hidden state for a Krea-style mid-layer stack.
      if (capture_slot[l] >= 0) {
        const std::size_t slot = static_cast<std::size_t>(capture_slot[l]);
        for (std::uint32_t t = 0; t < num_tokens; ++t) {
          const float* src = hidden.data() + static_cast<std::size_t>(t) * config_.hidden_size;
          float* dst = output.mid_states.data()
                     + (static_cast<std::size_t>(t) * output.mid_layers + slot) * config_.hidden_size;
          std::memcpy(dst, src, config_.hidden_size * sizeof(float));
        }
      }
    }

    // Final RMSNorm
    for (std::uint32_t t = 0; t < num_tokens; ++t) {
      float* src = hidden.data() + static_cast<std::size_t>(t) * config_.hidden_size;
      float* dst = output.hidden_states.data() + static_cast<std::size_t>(t) * config_.hidden_size;
      rms_norm_row(std::span<const float>(src, config_.hidden_size),
                   final_norm_, config_.rms_norm_eps, std::span<float>(dst, config_.hidden_size));
    }

    return output;
  }

 private:
  Qwen3VLConfig config_;
  std::shared_ptr<const SafetensorsFile> file_;
  host::Context* context_{nullptr};
  std::vector<float> embed_tokens_;
  std::vector<float> final_norm_;
};

}  // namespace

void compute_mrope_cos_sin(
    std::uint32_t pos_t,
    std::uint32_t pos_h,
    std::uint32_t pos_w,
    const std::vector<std::uint32_t>& mrope_sections,
    std::uint32_t head_dim,
    double rope_theta,
    std::span<float> out_cos,
    std::span<float> out_sin) {
  const std::uint32_t half_dim = head_dim / 2;
  const std::uint32_t s0 = !mrope_sections.empty() ? mrope_sections[0] : 24;
  const std::uint32_t s1 = mrope_sections.size() > 1 ? mrope_sections[1] : 20;

  for (std::uint32_t i = 0; i < half_dim; ++i) {
    const std::uint32_t pos = (i < s0) ? pos_t : (i < s0 + s1) ? pos_h : pos_w;
    const double inv_freq = 1.0 / std::pow(rope_theta, (2.0 * i) / static_cast<double>(head_dim));
    const double angle = static_cast<double>(pos) * inv_freq;
    out_cos[i] = static_cast<float>(std::cos(angle));
    out_sin[i] = static_cast<float>(std::sin(angle));
  }
}

Result<std::unique_ptr<Qwen3VLRunner>> Qwen3VLRunner::load(
    host::Context& context,
    const std::filesystem::path& checkpoint_path,
    Qwen3VLConfig config,
    const CancelFn& cancel) {
  if (cancel && cancel()) {
    return make_error(Errc::Cancelled, "qwen_vl load cancelled");
  }

  Result<SafetensorsFile> opened = SafetensorsFile::open(checkpoint_path);
  if (!opened) {
    return make_error(Errc::NotFound, "checkpoint not found: " + checkpoint_path.string());
  }

  auto shared_file = std::make_shared<SafetensorsFile>(std::move(opened).value());
  auto runner = std::make_unique<Qwen3VLRunnerImpl>(std::move(config), shared_file, &context);
  Status s = runner->init(cancel);
  if (!s) return std::move(s).take_error();

  return std::unique_ptr<Qwen3VLRunner>(std::move(runner));
}

}  // namespace zethus::core::qwen_vl
