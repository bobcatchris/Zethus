#include "zethus/core/ph3_text.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

#include "zethus/core/ltx25_weights.hpp"
#include "zethus/core/qwen_vl.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/tokenizers/tokenizer.hpp"

namespace zethus::core::ph3 {

namespace {

constexpr std::uint32_t kTextPad = 151643;

float silu(float x) noexcept { return x / (1.0F + std::exp(-x)); }

void rms_norm(std::span<const float> in, std::span<const float> weight, float eps, std::span<float> out) {
  const std::size_t n = in.size();
  double sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) sum += static_cast<double>(in[i]) * in[i];
  const float inv = static_cast<float>(1.0 / std::sqrt(sum / static_cast<double>(n) + eps));
  for (std::size_t i = 0; i < n; ++i) out[i] = in[i] * inv * (weight.empty() ? 1.0F : weight[i]);
}

void rotate_group(std::span<const float> in, std::span<const float> h, std::uint32_t group, std::span<float> out) {
  for (std::uint32_t r = 0; r < group; ++r) {
    double sum = 0.0;
    for (std::uint32_t c = 0; c < group; ++c) {
      sum += static_cast<double>(in[c]) * static_cast<double>(h[static_cast<std::size_t>(c) * group + r]);
    }
    out[r] = static_cast<float>(sum);
  }
}

void apply_convrot(std::span<const float> in, std::span<const float> h, std::uint32_t group, std::span<float> out) {
  for (std::size_t base = 0; base < in.size(); base += group) {
    rotate_group(in.subspan(base, group), h, group, out.subspan(base, group));
  }
}

void linear(const ltx25::LinearWeights& w, std::span<const float> in, std::span<float> out,
            const std::vector<float>& hadamard, std::vector<float>& scratch) {
  if (w.in_features != in.size() || w.out_features != out.size()) return;
  if (w.rotation_group != 0) {
    if (static_cast<std::size_t>(w.in_features) != scratch.size()) scratch.resize(w.in_features);
    apply_convrot(in, hadamard, w.rotation_group, scratch);
    in = scratch;
  }
  for (std::uint32_t r = 0; r < w.out_features; ++r) {
    const float* row = w.weight.data() + static_cast<std::size_t>(r) * w.in_features;
    double sum = 0.0;
    for (std::uint32_t c = 0; c < w.in_features; ++c) {
      sum += static_cast<double>(in[c]) * static_cast<double>(row[c]);
    }
    out[r] = static_cast<float>(sum);
    if (!w.bias.empty()) out[r] += w.bias[r];
  }
}

void rotary(float* x, const float* cos, const float* sin, std::uint32_t head_dim) {
  const std::uint32_t half = head_dim / 2;
  for (std::uint32_t i = 0; i < half; ++i) {
    const float a = x[i];
    const float b = x[i + half];
    x[i] = a * cos[i] - b * sin[i];
    x[i + half] = a * sin[i] + b * cos[i];
  }
}

Result<Ph3TextConfig> read_config(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) return make_error(Errc::NotFound, "cannot open " + path.string());
  std::ostringstream buffer;
  buffer << stream.rdbuf();
  auto parsed = json::parse(buffer.str());
  if (!parsed) return std::move(parsed).take_error();
  const json::Value* text = parsed->find("text_config");
  if (text == nullptr) return make_error(Errc::Corrupt, "config.json has no text_config");
  Ph3TextConfig cfg;
  auto read_u32 = [&](const char* key, std::uint32_t& target) {
    const json::Value* v = text->find(key);
    if (v != nullptr && v->is_number()) target = static_cast<std::uint32_t>(v->as_number().u64);
  };
  read_u32("vocab_size", cfg.vocab_size);
  read_u32("hidden_size", cfg.hidden_size);
  read_u32("intermediate_size", cfg.intermediate_size);
  read_u32("num_hidden_layers", cfg.num_layers);
  read_u32("num_attention_heads", cfg.num_heads);
  read_u32("num_key_value_heads", cfg.num_kv_heads);
  read_u32("head_dim", cfg.head_dim);
  if (const json::Value* v = text->find("rms_norm_eps"); v != nullptr && v->is_number()) {
    cfg.rms_norm_eps = static_cast<float>(v->as_number().f64);
  }
  if (const json::Value* v = text->find("rope_theta"); v != nullptr && v->is_number()) {
    cfg.rope_theta = v->as_number().f64;
  }
  return cfg;
}

struct Ph3TextEncoderImpl final : Ph3TextEncoder {
  Ph3TextEncoderImpl(Ph3TextConfig cfg, std::shared_ptr<const SafetensorsFile> file, tokenizers::Tokenizer tokenizer)
      : config_(cfg), file_(std::move(file)), tokenizer_(std::move(tokenizer)) {}

  Result<void> init(const std::function<bool()>& cancel) {
    if (cancel && cancel()) return make_error(Errc::Cancelled, "ph3 text load cancelled");
    const TensorInfo* weight = file_->index().find("model.language_model.embed_tokens.weight");
    const TensorInfo* scale = file_->index().find("model.language_model.embed_tokens.weight_scale");
    if (weight == nullptr || scale == nullptr) {
      return make_error(Errc::NotFound, "ph3 text embedding tensors not found");
    }
    auto weight_bytes = file_->tensor_bytes(*weight);
    auto scale_bytes = file_->tensor_bytes(*scale);
    if (!weight_bytes || !scale_bytes) return make_error(Errc::Corrupt, "ph3 text embedding bytes unreadable");
    embedding_weight_ = *weight_bytes;
    embedding_scale_ = *scale_bytes;
    if (weight->dtype != DType::I8 || scale->dtype != DType::F32) {
      return make_error(Errc::Unsupported, "ph3 text embedding must be I8 with F32 scales");
    }
    auto hadamard = ltx25::regular_hadamard(256);
    if (!hadamard) return std::move(hadamard).take_error();
    hadamard_ = std::move(hadamard).value();
    auto final_norm = ltx25::read_vector(*file_, "model.language_model.norm.weight");
    if (!final_norm) return std::move(final_norm).take_error();
    final_norm_ = std::move(final_norm).value();
    struct ConnectorField {
      const char* key;
      std::vector<float>* target;
    };
    const ConnectorField fields[] = {
        {"text_connector.input_mean", &input_mean_},       {"text_connector.input_std", &input_std_},
        {"text_connector.output_mean", &output_mean_},     {"text_connector.output_std", &output_std_},
        {"text_connector.sink_embedding", &sink_embedding_},
    };
    for (const auto& field : fields) {
      auto value = ltx25::read_vector(*file_, field.key);
      if (!value) return std::move(value).take_error();
      *field.target = std::move(value).value();
    }
    auto proj = ltx25::read_linear(*file_, "text_connector.proj");
    if (!proj) return std::move(proj).take_error();
    connector_proj_ = std::move(proj).value();
    if (connector_proj_.rotation_group != 0) {
      return make_error(Errc::Unsupported, "the PH3 connector projection must not be ConvRot quantized");
    }
    return {};
  }

  Result<Ph3TextOutput> encode(std::string_view prompt, const std::function<bool()>& cancel) override {
    if (cancel && cancel()) return make_error(Errc::Cancelled, "ph3 text encode cancelled");
    std::string text(prompt);
    if (text.empty()) text = " " + std::to_string(kTextPad);
    auto encoded = tokenizer_.encode(text, false);
    if (!encoded) return std::move(encoded).take_error();
    std::vector<std::int64_t> ids = std::move(encoded).value().ids;
    if (ids.empty()) ids.push_back(static_cast<std::int64_t>(kTextPad));
    const std::uint32_t tokens = static_cast<std::uint32_t>(ids.size());
    if (tokens > 512) return make_error(Errc::InvalidArgument, "ph3 prompt exceeds 512 tokens");

    const std::uint32_t hidden = config_.hidden_size;
    const std::uint32_t inner = config_.num_heads * config_.head_dim;
    const std::uint32_t kv_inner = config_.num_kv_heads * config_.head_dim;
    const std::uint32_t half = config_.head_dim / 2;

    std::vector<float> states(static_cast<std::size_t>(tokens) * hidden);
    std::vector<float> embed_row(hidden);
    for (std::uint32_t t = 0; t < tokens; ++t) {
      const std::int64_t id = ids[t];
      if (id < 0 || static_cast<std::uint64_t>(id) >= config_.vocab_size) {
        return make_error(Errc::InvalidArgument, "ph3 token id out of range");
      }
      const auto row = static_cast<std::size_t>(id);
      const auto* q = reinterpret_cast<const std::int8_t*>(embedding_weight_.data()) + row * hidden;
      const float scale = reinterpret_cast<const float*>(embedding_scale_.data())[row];
      for (std::uint32_t i = 0; i < hidden; ++i) embed_row[i] = static_cast<float>(q[i]) * scale;
      apply_convrot(embed_row, hadamard_, 256,
                    std::span<float>(states.data() + static_cast<std::size_t>(t) * hidden, hidden));
    }


    std::vector<float> cos(static_cast<std::size_t>(tokens) * half);
    std::vector<float> sin(static_cast<std::size_t>(tokens) * half);
    for (std::uint32_t t = 0; t < tokens; ++t) {
      qwen_vl::compute_mrope_cos_sin(t, t, t, {24, 20, 20}, config_.head_dim, config_.rope_theta,
                                     std::span<float>(cos.data() + static_cast<std::size_t>(t) * half, half),
                                     std::span<float>(sin.data() + static_cast<std::size_t>(t) * half, half));
    }

    const std::vector<std::uint32_t> capture_layers{12, 18, 24, 30};
    std::vector<std::vector<float>> captured;
    captured.reserve(capture_layers.size());

    std::vector<float> norm_buf(hidden);
    std::vector<float> q_buf(inner);
    std::vector<float> k_buf(kv_inner);
    std::vector<float> v_buf(kv_inner);
    std::vector<float> attn(inner);
    std::vector<float> gate_buf(config_.intermediate_size);
    std::vector<float> up_buf(config_.intermediate_size);
    std::vector<float> mlp_buf(hidden);
    std::vector<float> scratch;
    std::vector<float> q_all(static_cast<std::size_t>(tokens) * inner);
    std::vector<float> k_all(static_cast<std::size_t>(tokens) * kv_inner);
    std::vector<float> v_all(static_cast<std::size_t>(tokens) * kv_inner);

    for (std::uint32_t layer = 0; layer < config_.num_layers; ++layer) {
      if (cancel && cancel()) return make_error(Errc::Cancelled, "ph3 text layer cancelled");
      const std::string prefix = "model.language_model.layers." + std::to_string(layer);
      auto in_norm = ltx25::read_vector(*file_, prefix + ".input_layernorm.weight");
      auto post_norm = ltx25::read_vector(*file_, prefix + ".post_attention_layernorm.weight");
      auto q_norm = ltx25::read_vector(*file_, prefix + ".self_attn.q_norm.weight");
      auto k_norm = ltx25::read_vector(*file_, prefix + ".self_attn.k_norm.weight");
      if (!in_norm || !post_norm || !q_norm || !k_norm) {
        return make_error(Errc::NotFound, "ph3 text layer norm tensors missing at layer " + std::to_string(layer));
      }
      auto q_proj = ltx25::read_linear(*file_, prefix + ".self_attn.q_proj");
      auto k_proj = ltx25::read_linear(*file_, prefix + ".self_attn.k_proj");
      auto v_proj = ltx25::read_linear(*file_, prefix + ".self_attn.v_proj");
      auto o_proj = ltx25::read_linear(*file_, prefix + ".self_attn.o_proj");
      auto gate_proj = ltx25::read_linear(*file_, prefix + ".mlp.gate_proj");
      auto up_proj = ltx25::read_linear(*file_, prefix + ".mlp.up_proj");
      auto down_proj = ltx25::read_linear(*file_, prefix + ".mlp.down_proj");
      if (!q_proj || !k_proj || !v_proj || !o_proj || !gate_proj || !up_proj || !down_proj) {
        return make_error(Errc::NotFound, "ph3 text layer weight tensors missing at layer " + std::to_string(layer));
      }
      auto& qw = q_proj.value();
      auto& kw = k_proj.value();
      auto& vw = v_proj.value();
      auto& ow = o_proj.value();
      auto& gw = gate_proj.value();
      auto& uw = up_proj.value();
      auto& dw = down_proj.value();

      for (std::uint32_t t = 0; t < tokens; ++t) {
        const float* h = states.data() + static_cast<std::size_t>(t) * hidden;
        rms_norm(std::span<const float>(h, hidden), in_norm.value(), config_.rms_norm_eps, norm_buf);
        linear(qw, norm_buf, q_buf, hadamard_, scratch);
        linear(kw, norm_buf, k_buf, hadamard_, scratch);
        linear(vw, norm_buf, v_buf, hadamard_, scratch);
        for (std::uint32_t head = 0; head < config_.num_heads; ++head) {
          float* q = q_buf.data() + static_cast<std::size_t>(head) * config_.head_dim;
          rms_norm(std::span<const float>(q, config_.head_dim), q_norm.value(), config_.rms_norm_eps,
                   std::span<float>(q, config_.head_dim));
          rotary(q, cos.data() + static_cast<std::size_t>(t) * half, sin.data() + static_cast<std::size_t>(t) * half,
                 config_.head_dim);
        }
        for (std::uint32_t head = 0; head < config_.num_kv_heads; ++head) {
          float* k = k_buf.data() + static_cast<std::size_t>(head) * config_.head_dim;
          rms_norm(std::span<const float>(k, config_.head_dim), k_norm.value(), config_.rms_norm_eps,
                   std::span<float>(k, config_.head_dim));
          rotary(k, cos.data() + static_cast<std::size_t>(t) * half, sin.data() + static_cast<std::size_t>(t) * half,
                 config_.head_dim);
        }
        std::memcpy(q_all.data() + static_cast<std::size_t>(t) * inner, q_buf.data(), q_buf.size() * sizeof(float));
        std::memcpy(k_all.data() + static_cast<std::size_t>(t) * kv_inner, k_buf.data(), k_buf.size() * sizeof(float));
        std::memcpy(v_all.data() + static_cast<std::size_t>(t) * kv_inner, v_buf.data(), v_buf.size() * sizeof(float));
      }

      const std::uint32_t repeats = config_.num_heads / config_.num_kv_heads;
      const float scale = 1.0F / std::sqrt(static_cast<float>(config_.head_dim));
      std::vector<float> scores(tokens);
      for (std::uint32_t t = 0; t < tokens; ++t) {
        std::fill(attn.begin(), attn.end(), 0.0F);
        for (std::uint32_t head = 0; head < config_.num_heads; ++head) {
          const float* q = q_all.data() + (static_cast<std::size_t>(t) * inner) + head * config_.head_dim;
          for (std::uint32_t s = 0; s <= t; ++s) {
            const float* k = k_all.data() + (static_cast<std::size_t>(s) * kv_inner) + (head / repeats) * config_.head_dim;
            double dot = 0.0;
            for (std::uint32_t d = 0; d < config_.head_dim; ++d) dot += static_cast<double>(q[d]) * k[d];
            scores[s] = static_cast<float>(dot * scale);
          }
          float max_score = scores[0];
          for (std::uint32_t s = 1; s <= t; ++s) max_score = std::max(max_score, scores[s]);
          double total = 0.0;
          for (std::uint32_t s = 0; s <= t; ++s) {
            scores[s] = std::exp(scores[s] - max_score);
            total += scores[s];
          }
          float* out_head = attn.data() + head * config_.head_dim;
          for (std::uint32_t s = 0; s <= t; ++s) {
            const float* v = v_all.data() + (static_cast<std::size_t>(s) * kv_inner) + (head / repeats) * config_.head_dim;
            const float weight = scores[s] / static_cast<float>(total);
            for (std::uint32_t d = 0; d < config_.head_dim; ++d) out_head[d] += weight * v[d];
          }
        }
        linear(ow, attn, mlp_buf, hadamard_, scratch);
        float* h = states.data() + static_cast<std::size_t>(t) * hidden;
        for (std::uint32_t i = 0; i < hidden; ++i) h[i] += mlp_buf[i];
        rms_norm(std::span<const float>(h, hidden), post_norm.value(), config_.rms_norm_eps, norm_buf);
        linear(gw, norm_buf, gate_buf, hadamard_, scratch);
        linear(uw, norm_buf, up_buf, hadamard_, scratch);
        for (std::uint32_t i = 0; i < config_.intermediate_size; ++i) gate_buf[i] = silu(gate_buf[i]) * up_buf[i];
        linear(dw, gate_buf, mlp_buf, hadamard_, scratch);
        for (std::uint32_t i = 0; i < hidden; ++i) h[i] += mlp_buf[i];
      }

      if (std::find(capture_layers.begin(), capture_layers.end(), layer) != capture_layers.end()) {
        captured.push_back(states);
      }
    }

    if (captured.size() != 4) return make_error(Errc::Corrupt, "ph3 text capture layers incomplete");

    std::vector<float> final(static_cast<std::size_t>(tokens) * hidden);
    for (std::uint32_t t = 0; t < tokens; ++t) {
      rms_norm(std::span<const float>(states.data() + static_cast<std::size_t>(t) * hidden, hidden), final_norm_,
               config_.rms_norm_eps, std::span<float>(final.data() + static_cast<std::size_t>(t) * hidden, hidden));
    }

    Ph3TextOutput output;
    output.num_tokens = tokens;
    output.hidden_size = 5120;
    output.tags.assign(tokens, 1);
    output.token_ids = ids;
    output.hidden_states.resize(static_cast<std::size_t>(tokens) * 5120);
    const std::uint32_t connector_in = 5 * hidden;
    std::vector<float> stack(connector_in);
    std::vector<float> projected(5120);
    for (std::uint32_t t = 0; t < tokens; ++t) {
      for (std::uint32_t layer = 0; layer < 4; ++layer) {
        std::memcpy(stack.data() + layer * hidden, captured[layer].data() + static_cast<std::size_t>(t) * hidden,
                    hidden * sizeof(float));
      }
      std::memcpy(stack.data() + 4 * hidden, final.data() + static_cast<std::size_t>(t) * hidden, hidden * sizeof(float));
      for (std::uint32_t i = 0; i < connector_in; ++i) stack[i] = (stack[i] - input_mean_[i]) / input_std_[i];
      linear(connector_proj_, stack, projected, {}, scratch);
      for (std::uint32_t i = 0; i < 5120; ++i) projected[i] = output_mean_[i] + projected[i] * output_std_[i];
      if (t == 0) std::memcpy(projected.data(), sink_embedding_.data(), 5120 * sizeof(float));
      std::memcpy(output.hidden_states.data() + static_cast<std::size_t>(t) * 5120, projected.data(), 5120 * sizeof(float));
    }
    return output;
  }

  Ph3TextConfig config_;
  std::shared_ptr<const SafetensorsFile> file_;
  tokenizers::Tokenizer tokenizer_;
  std::span<const std::byte> embedding_weight_;
  std::span<const std::byte> embedding_scale_;
  std::vector<float> hadamard_;
  std::vector<float> final_norm_;
  std::vector<float> input_mean_;
  std::vector<float> input_std_;
  std::vector<float> output_mean_;
  std::vector<float> output_std_;
  std::vector<float> sink_embedding_;
  ltx25::LinearWeights connector_proj_;
};

}  // namespace

Result<std::unique_ptr<Ph3TextEncoder>> Ph3TextEncoder::load(const std::filesystem::path& checkpoint_path,
                                                             const std::filesystem::path& tokenizer_path,
                                                             const std::filesystem::path& config_path,
                                                             const std::function<bool()>& cancel) {
  if (cancel && cancel()) return make_error(Errc::Cancelled, "ph3 text load cancelled");
  auto opened = SafetensorsFile::open(checkpoint_path);
  if (!opened) return make_error(Errc::NotFound, "cannot open " + checkpoint_path.string());
  auto tokenizer = tokenizers::Tokenizer::from_file(tokenizer_path);
  if (!tokenizer) return std::move(tokenizer).take_error();
  auto config = read_config(config_path);
  if (!config) return std::move(config).take_error();
  auto file = std::make_shared<SafetensorsFile>(std::move(opened).value());
  auto impl = std::make_unique<Ph3TextEncoderImpl>(config.value(), file, std::move(tokenizer).value());
  if (auto status = impl->init(cancel); !status) return std::move(status).take_error();
  return std::unique_ptr<Ph3TextEncoder>(std::move(impl));
}

}  // namespace zethus::core::ph3
