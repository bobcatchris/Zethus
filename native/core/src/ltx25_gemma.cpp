#include "zethus/core/ltx25_gemma.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string_view>
#include <utility>

#include "ltx25_device.hpp"
#include "ltx25_stage_ops.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::ltx25 {
namespace {

using detail::code;
using detail::kAux;
using detail::kAuxBytes;
using detail::LinearDevice;

#define ZT_TRY_STAGE(stage, expr)                                                      \
  do {                                                                                 \
    ::zethus::Status zt_status = (expr);                                               \
    if (!zt_status.ok()) return stage_error((stage), std::move(zt_status).take_error()); \
  } while (false)

double seconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

Status check_activation(DType activation) {
  if (activation != DType::F32 && activation != DType::BF16) {
    return make_error(Errc::Unsupported,
                      strf("LTX 2.5 Gemma encoder: activations of type %s are not supported (F32 or BF16)", dtype_name(activation)));
  }
  return {};
}

constexpr std::size_t index_of(GemmaLinear s) noexcept { return static_cast<std::size_t>(s); }
constexpr std::size_t index_of(GemmaVector s) noexcept { return static_cast<std::size_t>(s); }

// ------------------------------------------------------------------------------------------------------------------ the configuration

Status read_u32(const json::Value& object, const char* key, bool required, std::uint32_t& out) {
  const json::Value* value = object.find(key);
  if (value == nullptr || value->is_null()) {
    if (required) return make_error(Errc::Corrupt, strf("gemma_config: the text configuration has no '%s'", key));
    return {};
  }
  if (!value->is_number() || !value->as_number().fits_u64 || value->as_number().u64 > 0xFFFFFFFFull) {
    return make_error(Errc::Corrupt, strf("gemma_config: '%s' is not an unsigned integer", key));
  }
  out = static_cast<std::uint32_t>(value->as_number().u64);
  return {};
}

Status read_double(const json::Value& object, const char* key, bool required, double& out) {
  const json::Value* value = object.find(key);
  if (value == nullptr || value->is_null()) {
    if (required) return make_error(Errc::Corrupt, strf("gemma_config: the text configuration has no '%s'", key));
    return {};
  }
  if (!value->is_number() || !std::isfinite(value->as_number().f64)) {
    return make_error(Errc::Corrupt, strf("gemma_config: '%s' is not a number", key));
  }
  out = value->as_number().f64;
  return {};
}

Status read_bool(const json::Value& object, const char* key, bool& out) {
  const json::Value* value = object.find(key);
  if (value == nullptr || value->is_null()) return {};
  if (!value->is_bool()) return make_error(Errc::Corrupt, strf("gemma_config: '%s' is not a boolean", key));
  out = value->as_bool();
  return {};
}

// A string field; `out` keeps its default when the field is absent.
Status read_text(const json::Value& object, const char* key, std::string& out) {
  const json::Value* value = object.find(key);
  if (value == nullptr || value->is_null()) return {};
  if (!value->is_string()) return make_error(Errc::Corrupt, strf("gemma_config: '%s' is not a string", key));
  out = value->as_string();
  return {};
}

Status check_dims(const GemmaDims& d) {
  if (d.vocab == 0 || d.hidden == 0 || d.ffn == 0 || d.layers == 0 || d.heads == 0 || d.head_dim == 0 || d.kv_heads == 0 || d.global_head_dim == 0 ||
      d.global_kv_heads == 0 || d.sliding_window == 0) {
    return make_error(Errc::InvalidArgument, "LTX 2.5 Gemma encoder: every dimension must be non-zero");
  }
  if (d.full.size() != d.layers) {
    return make_error(Errc::InvalidArgument, strf("LTX 2.5 Gemma encoder: %zu layer kinds for %u layers", d.full.size(), d.layers));
  }
  if (d.head_dim % 2 != 0 || d.global_head_dim % 2 != 0) {
    return make_error(Errc::InvalidArgument, "LTX 2.5 Gemma encoder: the head widths must be even (split RoPE rotates halves)");
  }
  if (d.heads % d.kv_heads != 0 || d.heads % d.global_kv_heads != 0) {
    return make_error(Errc::InvalidArgument, strf("LTX 2.5 Gemma encoder: %u query heads are not a multiple of %u (or %u) key/value heads", d.heads,
                                                  d.kv_heads, d.global_kv_heads));
  }
  if (!(d.norm_eps >= 0.0F) || !std::isfinite(d.norm_eps)) {
    return make_error(Errc::InvalidArgument, "LTX 2.5 Gemma encoder: the norm epsilon must be finite and not negative");
  }
  if (!(d.sliding_theta > 1.0) || !std::isfinite(d.sliding_theta) || !(d.full_theta > 1.0) || !std::isfinite(d.full_theta)) {
    return make_error(Errc::InvalidArgument, "LTX 2.5 Gemma encoder: the RoPE thetas must be finite and above 1");
  }
  if (!(d.full_rotary_fraction > 0.0) || d.full_rotary_fraction > 1.0) {
    return make_error(Errc::InvalidArgument, "LTX 2.5 Gemma encoder: the rotary fraction of the full layers must be in (0, 1]");
  }
  return {};
}

}  // namespace

Result<GemmaDims> parse_gemma_config(std::string_view gemma_config_json) {
  Result<json::Value> parsed = json::parse(gemma_config_json);
  if (!parsed) {
    Error e = std::move(parsed).take_error();
    e.message = "gemma_config: " + e.message;
    return e;
  }
  const json::Value& root = parsed.value();
  if (!root.is_object()) return make_error(Errc::Corrupt, "gemma_config is not a JSON object");
  const json::Value* text_config = root.find("text_config");
  const json::Value& text = text_config != nullptr ? *text_config : root;
  if (!text.is_object()) return make_error(Errc::Corrupt, "gemma_config: text_config is not an object");

  GemmaDims d;
  d.global_kv_heads = 0;  // "absent" below means the sliding layers' count
  const std::pair<const char*, std::uint32_t*> required[] = {{"vocab_size", &d.vocab},          {"hidden_size", &d.hidden},
                                                             {"intermediate_size", &d.ffn},      {"num_hidden_layers", &d.layers},
                                                             {"num_attention_heads", &d.heads},  {"num_key_value_heads", &d.kv_heads},
                                                             {"head_dim", &d.head_dim}};
  for (const auto& [key, out] : required) {
    if (Status s = read_u32(text, key, true, *out); !s.ok()) return std::move(s).take_error();
  }
  if (Status s = read_u32(text, "global_head_dim", false, d.global_head_dim); !s.ok()) return std::move(s).take_error();
  if (Status s = read_u32(text, "num_global_key_value_heads", false, d.global_kv_heads); !s.ok()) return std::move(s).take_error();
  if (d.global_kv_heads == 0) d.global_kv_heads = d.kv_heads;
  d.keys_are_values = false;
  if (Status s = read_bool(text, "attention_k_eq_v", d.keys_are_values); !s.ok()) return std::move(s).take_error();
  if (Status s = read_u32(text, "sliding_window", false, d.sliding_window); !s.ok()) return std::move(s).take_error();
  double eps = d.norm_eps;
  if (Status s = read_double(text, "rms_norm_eps", false, eps); !s.ok()) return std::move(s).take_error();
  d.norm_eps = static_cast<float>(eps);

  // What this port does not implement is refused by name rather than run as something else.
  std::string activation = "gelu_pytorch_tanh";
  if (Status s = read_text(text, "hidden_activation", activation); !s.ok()) return std::move(s).take_error();
  if (activation != "gelu_pytorch_tanh") {
    return make_error(Errc::Unsupported, strf("gemma_config: hidden_activation '%s' (the port implements gelu_pytorch_tanh)", activation.c_str()));
  }
  std::string bidirectional = "vision";
  if (Status s = read_text(text, "use_bidirectional_attention", bidirectional); !s.ok()) return std::move(s).take_error();
  if (bidirectional != "vision") {
    return make_error(Errc::Unsupported, strf("gemma_config: use_bidirectional_attention '%s' (a text prompt is causal)", bidirectional.c_str()));
  }
  bool flag = false;
  for (const char* key : {"attention_bias", "enable_moe_block", "use_double_wide_mlp"}) {
    flag = false;
    if (Status s = read_bool(text, key, flag); !s.ok()) return std::move(s).take_error();
    if (flag) return make_error(Errc::Unsupported, strf("gemma_config: %s is set (the port implements the plain text layer)", key));
  }
  for (const char* key : {"hidden_size_per_layer_input", "num_kv_shared_layers"}) {
    std::uint32_t value = 0;
    if (Status s = read_u32(text, key, false, value); !s.ok()) return std::move(s).take_error();
    if (value != 0) return make_error(Errc::Unsupported, strf("gemma_config: %s is %u (the port implements none)", key, value));
  }

  // layer kinds
  d.full.assign(d.layers, 0);
  const json::Value* kinds = text.find("layer_types");
  if (kinds != nullptr && !kinds->is_null()) {
    if (!kinds->is_array() || kinds->as_array().size() != d.layers) {
      return make_error(Errc::Corrupt, strf("gemma_config: layer_types is not a list of %u kinds", d.layers));
    }
    for (std::size_t i = 0; i < d.layers; ++i) {
      const json::Value& kind = kinds->as_array()[i];
      if (!kind.is_string() || (kind.as_string() != "sliding_attention" && kind.as_string() != "full_attention")) {
        return make_error(Errc::Unsupported, strf("gemma_config: layer %zu has a layer type the port does not implement", i));
      }
      d.full[i] = kind.as_string() == "full_attention" ? 1 : 0;
    }
  } else {
    for (std::uint32_t i = 0; i < d.layers; ++i) d.full[i] = ((i + 1) % 6 == 0) ? 1 : 0;  // the model's own default
  }

  // RoPE: the sliding layers' default rotation, the full layers' default or "proportional" one
  if (const json::Value* rope = text.find("rope_parameters"); rope != nullptr && !rope->is_null()) {
    if (!rope->is_object()) return make_error(Errc::Corrupt, "gemma_config: rope_parameters is not an object");
    for (const char* which : {"sliding_attention", "full_attention"}) {
      const json::Value* params = rope->find(which);
      if (params == nullptr || params->is_null()) continue;
      if (!params->is_object()) return make_error(Errc::Corrupt, strf("gemma_config: rope_parameters.%s is not an object", which));
      std::string type = "default";
      if (Status s = read_text(*params, "rope_type", type); !s.ok()) return std::move(s).take_error();
      const bool full = std::string_view(which) == "full_attention";
      if (type != "default" && !(full && type == "proportional")) {
        return make_error(Errc::Unsupported, strf("gemma_config: rope_parameters.%s has rope_type '%s' (the port implements default, and "
                                                  "proportional on the full layers)", which, type.c_str()));
      }
      double theta = full ? d.full_theta : d.sliding_theta;
      if (Status s = read_double(*params, "rope_theta", false, theta); !s.ok()) return std::move(s).take_error();
      double factor = 1.0;
      if (Status s = read_double(*params, "factor", false, factor); !s.ok()) return std::move(s).take_error();
      if (factor != 1.0) return make_error(Errc::Unsupported, strf("gemma_config: rope_parameters.%s has a scaling factor %g", which, factor));
      if (full) {
        d.full_theta = theta;
        double fraction = 1.0;
        if (type == "proportional") {
          if (Status s = read_double(*params, "partial_rotary_factor", false, fraction); !s.ok()) return std::move(s).take_error();
        }
        d.full_rotary_fraction = fraction;
      } else {
        d.sliding_theta = theta;
      }
    }
  }
  if (Status s = check_dims(d); !s.ok()) return std::move(s).take_error();
  return d;
}

Result<GemmaDims> read_gemma_dims(const SafetensorsFile& file) {
  const std::string* metadata = file.index().find_metadata("gemma_config");
  if (metadata == nullptr) return make_error(Errc::NotFound, "the checkpoint has no 'gemma_config' metadata");
  return parse_gemma_config(*metadata);
}

const char* gemma_linear_name(GemmaLinear slot) noexcept {
  switch (slot) {
    case GemmaLinear::Q: return "self_attn.q_proj";
    case GemmaLinear::K: return "self_attn.k_proj";
    case GemmaLinear::V: return "self_attn.v_proj";
    case GemmaLinear::Out: return "self_attn.o_proj";
    case GemmaLinear::Gate: return "mlp.gate_proj";
    case GemmaLinear::Up: return "mlp.up_proj";
    case GemmaLinear::Down: return "mlp.down_proj";
  }
  return "?";
}

const char* gemma_vector_name(GemmaVector slot) noexcept {
  switch (slot) {
    case GemmaVector::InputNorm: return "input_layernorm.weight";
    case GemmaVector::PostAttentionNorm: return "post_attention_layernorm.weight";
    case GemmaVector::PreFeedForwardNorm: return "pre_feedforward_layernorm.weight";
    case GemmaVector::PostFeedForwardNorm: return "post_feedforward_layernorm.weight";
    case GemmaVector::QNorm: return "self_attn.q_norm.weight";
    case GemmaVector::KNorm: return "self_attn.k_norm.weight";
  }
  return "?";
}

// ------------------------------------------------------------------------------------------------------------------------ the source

Result<QuantizedLinear> GemmaWeightSource::linear_quantized(std::uint32_t, GemmaLinear) {
  return make_error(Errc::Unsupported, "this weight source supplies decoded values only");
}

namespace {

std::string layer_key(std::uint32_t layer, const char* name) { return "model.layers." + std::to_string(layer) + "." + name; }

constexpr const char* kEmbeddingKey = "model.embed_tokens.weight";

}  // namespace

CheckpointGemmaSource::CheckpointGemmaSource(const SafetensorsFile& file) : file_(file) {}

Result<EncodedLinear> CheckpointGemmaSource::linear_encoded(std::uint32_t layer, GemmaLinear slot, DType storage) {
  return read_linear_encoded(file_, layer_key(layer, gemma_linear_name(slot)), storage);
}

Result<QuantizedLinear> CheckpointGemmaSource::linear_quantized(std::uint32_t layer, GemmaLinear slot) {
  return read_linear_quantized(file_, layer_key(layer, gemma_linear_name(slot)));
}

Result<std::vector<float>> CheckpointGemmaSource::vector(std::uint32_t layer, GemmaVector slot) {
  return read_vector(file_, layer_key(layer, gemma_vector_name(slot)));
}

Result<float> CheckpointGemmaSource::layer_scalar(std::uint32_t layer) {
  Result<std::vector<float>> values = read_vector(file_, layer_key(layer, "layer_scalar"));
  if (!values) return std::move(values).take_error();
  if (values.value().size() != 1) {
    return make_error(Errc::Corrupt, strf("layer %u's layer_scalar holds %zu values, expected 1", layer, values.value().size()));
  }
  return values.value()[0];
}

Result<std::vector<float>> CheckpointGemmaSource::final_norm() { return read_vector(file_, "model.norm.weight"); }

Result<std::vector<float>> CheckpointGemmaSource::embedding_rows(std::span<const std::int32_t> ids) {
  const TensorInfo* table = file_.index().find(kEmbeddingKey);
  if (table == nullptr) return make_error(Errc::NotFound, strf("the checkpoint has no tensor '%s'", kEmbeddingKey));
  if (table->dtype != DType::BF16 || table->rank != 2) {
    return make_error(Errc::Unsupported, strf("'%s' is not a bfloat16 matrix", kEmbeddingKey));
  }
  const std::uint64_t vocab = table->dims[0], width = table->dims[1];
  std::vector<float> out(ids.size() * static_cast<std::size_t>(width));
  std::vector<std::byte> row(static_cast<std::size_t>(width) * 2);
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (ids[i] < 0 || static_cast<std::uint64_t>(ids[i]) >= vocab) {
      return make_error(Errc::InvalidArgument, strf("token id %d is outside the vocabulary (%llu)", ids[i], static_cast<unsigned long long>(vocab)));
    }
    if (Status s = file_.copy_tensor_range(*table, static_cast<std::uint64_t>(ids[i]) * width * 2, row); !s.ok()) return std::move(s).take_error();
    for (std::size_t c = 0; c < width; ++c) {
      std::uint16_t h;
      std::memcpy(&h, row.data() + 2 * c, sizeof h);
      out[i * static_cast<std::size_t>(width) + c] = bf16_to_f32(h);
    }
  }
  return out;
}

void CheckpointGemmaSource::will_need() {
  try {
    if (!prefaulter_made_) {
      prefaulter_made_ = true;
      prefaulter_ = make_prefaulter("ZETHUS_LTX_PREFAULT");
    }
    if (prefaulter_) prefault_tensors(*prefaulter_, file_, "model.layers.");
  } catch (...) {
    // a hint: the reader faults the pages in itself
  }
}

// ========================================================================================================================== the encoder

namespace {

// One kind of layer's weights on the device (the shapes of the two kinds differ, so each has a set of its own): the buffers are made from the first layer
// of the kind and every later layer of the kind is written over them.
struct LayerSet {
  bool made{false};
  bool full{false};
  std::uint32_t head_dim{0};
  std::uint32_t kv_heads{0};
  bool has_v{false};
  std::vector<LinearDevice> linears;  // by GemmaLinear (the V slot of a layer without values holds a placeholder nobody reads)
  std::vector<host::Buffer> norms;    // by GemmaVector, float32: [hidden] four times, then [head_dim] twice
  std::optional<host::Buffer> scalar;  // float32 [hidden]: the layer's scalar on every column
};

struct LayerShape {
  std::uint32_t out;
  std::uint32_t in;
};

}  // namespace

struct Ltx25Gemma::Impl : detail::StageOps {
  GemmaDims dims;
  GemmaWeightSource* weights{nullptr};
  LayerSet sets[2];  // 0: sliding layers, 1: full layers
  WeightDecodeCounts decoded;

  struct Scratch {
    std::uint32_t tokens{0};
    std::uint32_t window{0};
    bool tables_ready{false};                                   // the masks and the RoPE tables hold this prompt length and window
    std::optional<host::Buffer> x, n, attn, f, h1, h2;          // [T, hidden] (x, n, attn, f) and [T, ffn] (h1, h2)
    std::optional<host::Buffer> q, qh, ctxh, ctx;               // [T, heads * widest head]
    std::optional<host::Buffer> k, v, kh, vh;                   // [T, widest key/value width]
    std::optional<host::Buffer> scores, probs;                  // float32 [heads * T * T]; the activation type's, for a narrow one
    std::optional<host::Buffer> mask[2];                        // float32 [heads * T * T] by kind: 0 where a key is visible, -1e30 where it is not
    std::optional<host::Buffer> cos_q[2], sin_q[2];             // float32 [heads, T, head_dim / 2] by kind
    std::optional<host::Buffer> cos_k[2], sin_k[2];             // float32 [kv heads, T, head_dim / 2] by kind
    std::optional<host::Buffer> final_norm;                     // float32 [hidden]
  } scratch;

  Impl(host::Context& context, const GemmaDims& d, DType activation, BlockOptions block_options)
      : StageOps(context, activation, std::move(block_options), d.heads, d.head_dim, d.norm_eps, "LTX 2.5 Gemma encoder"), dims(d) {}

  bool kind_present(std::uint32_t kind) const {
    return std::any_of(dims.full.begin(), dims.full.end(), [kind](std::uint8_t f) { return (f != 0) == (kind == 1); });
  }
  std::uint32_t first_layer_of(std::uint32_t kind) const {
    for (std::uint32_t i = 0; i < dims.layers; ++i) {
      if ((dims.full[i] != 0) == (kind == 1)) return i;
    }
    return 0;
  }
  std::uint32_t kind_head_dim(std::uint32_t kind) const { return kind == 1 ? dims.global_head_dim : dims.head_dim; }
  std::uint32_t kind_kv_heads(std::uint32_t kind) const { return kind == 1 ? dims.global_kv_heads : dims.kv_heads; }

  LayerShape expected_shape(GemmaLinear slot, std::uint32_t kind) const {
    const std::uint32_t hd = kind_head_dim(kind);
    switch (slot) {
      case GemmaLinear::Q: return {dims.heads * hd, dims.hidden};
      case GemmaLinear::K:
      case GemmaLinear::V: return {kind_kv_heads(kind) * hd, dims.hidden};
      case GemmaLinear::Out: return {dims.hidden, dims.heads * hd};
      case GemmaLinear::Gate:
      case GemmaLinear::Up: return {dims.ffn, dims.hidden};
      case GemmaLinear::Down: return {dims.hidden, dims.ffn};
    }
    return {0, 0};
  }

  std::uint32_t vector_width(GemmaVector slot, std::uint32_t kind) const {
    return (slot == GemmaVector::QNorm || slot == GemmaVector::KNorm) ? kind_head_dim(kind) : dims.hidden;
  }

  // ---------------------------------------------------------------------------------------------------------------------- operations
  // Every one of these writes a buffer a ConvRot rotation may have been cached from, so each drops the cache.

  // dst = rms_norm(src) [* weight] over `rows` rows of `cols`, rounded once to the activation type.
  Status rms(const host::Buffer& src, const host::Buffer& dst, std::uint64_t rows, std::uint64_t cols, const host::Buffer* weight) {
    rotation.valid = false;
    zethus_op_desc d = op_desc(ZETHUS_OP_ROW_NORM, act, rows, cols);
    d.flags = static_cast<std::uint32_t>(ZETHUS_ROWNORM_RMS) | (weight != nullptr ? static_cast<std::uint32_t>(ZETHUS_ROWNORM_WEIGHT) : 0U);
    if (weight != nullptr) d.aux_dtype = code(kAux);  // a norm without a weight takes no vector, so the descriptor names no aux type
    d.eps = static_cast<double>(norm_eps);
    if (weight != nullptr) return run_op(d, {{&src, 0}, {&dst, 0}, {weight, 0}});
    return run_op(d, {{&src, 0}, {&dst, 0}});
  }

  // x = x * scale[c] over `rows` rows of `cols`.
  Status scale_columns(const host::Buffer& x, std::uint64_t rows, std::uint64_t cols, const host::Buffer& scale) {
    rotation.valid = false;
    zethus_op_desc d = op_desc(ZETHUS_OP_ROW_NORM, act, rows, cols);
    d.flags = ZETHUS_ROWNORM_SCALE;
    d.aux_dtype = code(kAux);
    return run_op(d, {{&x, 0}, {&x, 0}, {&scale, 0}});
  }

  // x = x + a, element by element, in the activation type (one rounding).
  Status add_into(const host::Buffer& x, const host::Buffer& a, std::uint64_t rows, std::uint64_t cols) {
    rotation.valid = false;
    return run_op(op_desc(ZETHUS_OP_ADD, act, rows, cols), {{&x, 0}, {&a, 0}, {&x, 0}});
  }

  // x = x * a, element by element.
  Status mul_into(const host::Buffer& x, const host::Buffer& a, std::uint64_t rows, std::uint64_t cols) {
    rotation.valid = false;
    return run_op(op_desc(ZETHUS_OP_MUL, act, rows, cols), {{&x, 0}, {&a, 0}, {&x, 0}});
  }

  // [tokens, heads * head_dim] to head-major [heads, tokens, head_dim], with split RoPE when the tables ([heads, tokens, head_dim / 2] float32) are given.
  Status split_heads(const host::Buffer& x, const host::Buffer& y, std::uint64_t tokens, std::uint32_t head_count, std::uint32_t width,
                     const host::Buffer* cos, const host::Buffer* sin) {
    zethus_op_desc d = op_desc(ZETHUS_OP_HEADS_SPLIT, act, tokens, 0);
    d.heads = head_count;
    d.head_dim = width;
    if (cos != nullptr && sin != nullptr) {
      d.flags = ZETHUS_HEADS_SPLIT_ROPE;
      d.aux_dtype = code(kAux);
      return run_op(d, {{&x, 0}, {&y, 0}, {cos, 0}, {sin, 0}});
    }
    return run_op(d, {{&x, 0}, {&y, 0}});
  }

  // head-major [heads, tokens, head_dim] to [tokens, heads * head_dim].
  Status merge_heads(const host::Buffer& x, const host::Buffer& y, std::uint64_t tokens, std::uint32_t head_count, std::uint32_t width) {
    rotation.valid = false;
    zethus_op_desc d = op_desc(ZETHUS_OP_HEADS_MERGE, act, tokens, 0);
    d.heads = head_count;
    d.head_dim = width;
    return run_op(d, {{&x, 0}, {&y, 0}});
  }

  // ----------------------------------------------------------------------------------------------------------------------- scratch

  Result<host::Buffer> make(std::uint64_t bytes) { return ctx->allocate(std::max<std::uint64_t>(bytes, 16)); }

  Status ensure_scratch(std::uint32_t tokens, std::uint32_t window) {
    if (scratch.x && scratch.tokens == tokens && scratch.window == window) return {};
    rotation.valid = false;
    if (Status s = ctx->synchronize(); !s.ok()) return s;
    Scratch fresh;
    fresh.tokens = tokens;
    fresh.window = window;
    const std::uint64_t a = act_bytes();
    const std::uint64_t T = tokens, H = dims.hidden, F = dims.ffn, query_heads = dims.heads;
    std::uint64_t widest_q = 0, widest_kv = 0;
    for (std::uint32_t kind = 0; kind < 2; ++kind) {
      if (!kind_present(kind)) continue;
      widest_q = std::max<std::uint64_t>(widest_q, query_heads * kind_head_dim(kind));
      widest_kv = std::max<std::uint64_t>(widest_kv, static_cast<std::uint64_t>(kind_kv_heads(kind)) * kind_head_dim(kind));
    }
    struct Item {
      std::optional<host::Buffer>* slot;
      std::uint64_t bytes;
    };
    const bool narrow = act != DType::F32;
    const Item items[] = {
        {&fresh.x, T * H * a},        {&fresh.n, T * H * a},         {&fresh.attn, T * H * a},        {&fresh.f, T * H * a},
        {&fresh.h1, T * F * a},       {&fresh.h2, T * F * a},        {&fresh.q, T * widest_q * a},    {&fresh.qh, T * widest_q * a},
        {&fresh.ctxh, T * widest_q * a}, {&fresh.ctx, T * widest_q * a}, {&fresh.k, T * widest_kv * a}, {&fresh.v, T * widest_kv * a},
        {&fresh.kh, T * widest_kv * a}, {&fresh.vh, T * widest_kv * a}, {&fresh.scores, query_heads * T * T * 4},
        {&fresh.probs, narrow ? query_heads * T * T * a : 16},
        {&fresh.final_norm, H * kAuxBytes},
    };
    for (const Item& item : items) {
      Result<host::Buffer> buffer = make(item.bytes);
      if (!buffer) return std::move(buffer).take_error();
      item.slot->emplace(std::move(buffer).value());
    }
    for (std::uint32_t kind = 0; kind < 2; ++kind) {
      if (!kind_present(kind)) continue;
      const std::uint64_t pairs = kind_head_dim(kind) / 2, kv = kind_kv_heads(kind);
      Result<host::Buffer> mask = make(query_heads * T * T * 4);
      Result<host::Buffer> cq = make(query_heads * T * pairs * kAuxBytes), sq = make(query_heads * T * pairs * kAuxBytes);
      Result<host::Buffer> ck = make(kv * T * pairs * kAuxBytes), sk = make(kv * T * pairs * kAuxBytes);
      for (const Result<host::Buffer>* buffer : {&mask, &cq, &sq, &ck, &sk}) {
        if (!*buffer) return Status(Error(buffer->error()));
      }
      fresh.mask[kind].emplace(std::move(mask).value());
      fresh.cos_q[kind].emplace(std::move(cq).value());
      fresh.sin_q[kind].emplace(std::move(sq).value());
      fresh.cos_k[kind].emplace(std::move(ck).value());
      fresh.sin_k[kind].emplace(std::move(sk).value());
    }
    const std::uint64_t widest_input = std::max<std::uint64_t>({H, widest_q, F});
    if (Status s = ensure_rot(T * widest_input); !s.ok()) return s;
    scratch = std::move(fresh);
    return {};
  }

  // The mask of a kind of layer: row i of the prompt sees key j when j <= i, and for the sliding kind when i - j is under the window. Every
  // head has the same rows, so the matrix is written once per head.
  Status upload_mask(std::uint32_t kind) {
    const std::uint64_t T = scratch.tokens, query_heads = dims.heads;
    std::vector<float> rows(static_cast<std::size_t>(T * T));
    for (std::uint64_t i = 0; i < T; ++i) {
      for (std::uint64_t j = 0; j < T; ++j) {
        const bool visible = j <= i && (kind == 1 || i - j < dims.sliding_window);
        rows[static_cast<std::size_t>(i * T + j)] = visible ? 0.0F : -1.0e30F;
      }
    }
    std::vector<float> all(static_cast<std::size_t>(query_heads * T * T));
    for (std::uint64_t h = 0; h < query_heads; ++h) std::copy(rows.begin(), rows.end(), all.begin() + static_cast<std::ptrdiff_t>(h * T * T));
    return upload_into(*scratch.mask[kind], kAux, all);
  }

  // The RoPE tables of a kind of layer for the prompt's positions, computed the way the engine's rotary embedding does (float32 frequencies, the
  // angle one float32 product, the cosine and sine rounded to the activation type), replicated over the query heads and over the key/value heads.
  Status upload_tables(std::uint32_t kind, std::uint32_t first_position) {
    const std::uint64_t T = scratch.tokens;
    const std::uint32_t hd = kind_head_dim(kind), pairs = hd / 2;
    const double theta = kind == 1 ? dims.full_theta : dims.sliding_theta;
    // frequencies as torch makes them: 1 / (theta ** (arange(0, 2 * rotated, 2, float32) / head_dim)), the rest zero ("proportional")
    std::uint32_t rotated = pairs;
    if (kind == 1) rotated = static_cast<std::uint32_t>(std::floor(dims.full_rotary_fraction * static_cast<double>(hd) / 2.0));
    rotated = std::min(rotated, pairs);
    std::vector<float> inverse(pairs, 0.0F);
    for (std::uint32_t p = 0; p < rotated; ++p) {
      const float exponent = static_cast<float>(2 * p) / static_cast<float>(hd);
      inverse[p] = 1.0F / std::pow(static_cast<float>(theta), exponent);
    }
    std::vector<float> cos_table(static_cast<std::size_t>(T * pairs)), sin_table(static_cast<std::size_t>(T * pairs));
    for (std::uint64_t t = 0; t < T; ++t) {
      const float position = static_cast<float>(first_position + t);
      for (std::uint32_t p = 0; p < pairs; ++p) {
        const float angle = position * inverse[p];
        float c = std::cos(angle), s = std::sin(angle);
        if (act == DType::BF16) {
          c = bf16_to_f32(f32_to_bf16(c));
          s = bf16_to_f32(f32_to_bf16(s));
        }
        cos_table[static_cast<std::size_t>(t * pairs + p)] = c;
        sin_table[static_cast<std::size_t>(t * pairs + p)] = s;
      }
    }
    const auto replicate = [&](const std::vector<float>& table, std::uint32_t copies) {
      std::vector<float> out(static_cast<std::size_t>(copies) * table.size());
      for (std::uint32_t h = 0; h < copies; ++h) std::copy(table.begin(), table.end(), out.begin() + static_cast<std::ptrdiff_t>(h * table.size()));
      return out;
    };
    const std::uint32_t kv = kind_kv_heads(kind);
    if (Status s = upload_into(*scratch.cos_q[kind], kAux, replicate(cos_table, dims.heads)); !s.ok()) return s;
    if (Status s = upload_into(*scratch.sin_q[kind], kAux, replicate(sin_table, dims.heads)); !s.ok()) return s;
    if (Status s = upload_into(*scratch.cos_k[kind], kAux, replicate(cos_table, kv)); !s.ok()) return s;
    return upload_into(*scratch.sin_k[kind], kAux, replicate(sin_table, kv));
  }

  // ------------------------------------------------------------------------------------------------------------------------ weights

  // The buffers of a kind's set, made from the shapes of the kind's first layer (its weights are written by load_layer, not here).
  Status make_set(std::uint32_t kind) {
    LayerSet fresh;
    fresh.full = kind == 1;
    fresh.head_dim = kind_head_dim(kind);
    fresh.kv_heads = kind_kv_heads(kind);
    const std::uint32_t first = first_layer_of(kind);
    fresh.has_v = dims.layer_has_values(first);
    fresh.linears.reserve(kGemmaLinearCount);
    for (std::size_t i = 0; i < kGemmaLinearCount; ++i) {
      const auto slot = static_cast<GemmaLinear>(i);
      if (slot == GemmaLinear::V && !fresh.has_v) {
        Result<host::Buffer> placeholder = make(16);
        if (!placeholder) return std::move(placeholder).take_error();
        fresh.linears.push_back(LinearDevice{std::move(placeholder).value(), std::nullopt, std::nullopt, 0, 0, 0});
        continue;
      }
      const std::string what = strf("layer %u '%s'", first, gemma_linear_name(slot));
      const LayerShape want = expected_shape(slot, kind);
      // the group and the shape come from the checkpoint's own record of the layer; nothing of the weights is read
      std::uint32_t group = 0;
      Result<QuantizedLinear> rows = weights->linear_quantized(first, slot);
      if (rows) {
        group = rows.value().rotation_group;
      } else if (rows.error().code == Errc::Unsupported) {
        Result<EncodedLinear> layer = weights->linear_encoded(first, slot, act);
        if (!layer) {
          Error e = std::move(layer).take_error();
          e.message = what + ": " + e.message;
          return e;
        }
        group = layer.value().rotation_group;
      } else {
        Error e = std::move(rows).take_error();
        e.message = what + ": " + e.message;
        return e;
      }
      Result<host::Buffer> weight = make(static_cast<std::uint64_t>(want.out) * want.in * act_bytes());
      if (!weight) return std::move(weight).take_error();
      fresh.linears.push_back(LinearDevice{std::move(weight).value(), std::nullopt, std::nullopt, want.out, want.in, group});
      if (Status s = ensure_hadamard(group); !s.ok()) return s;
    }
    for (std::size_t i = 0; i < kGemmaVectorCount; ++i) {
      Result<host::Buffer> buffer = make(static_cast<std::uint64_t>(vector_width(static_cast<GemmaVector>(i), kind)) * kAuxBytes);
      if (!buffer) return std::move(buffer).take_error();
      fresh.norms.push_back(std::move(buffer).value());
    }
    Result<host::Buffer> scalar = make(static_cast<std::uint64_t>(dims.hidden) * kAuxBytes);
    if (!scalar) return std::move(scalar).take_error();
    fresh.scalar.emplace(std::move(scalar).value());
    fresh.made = true;
    sets[kind] = std::move(fresh);
    return {};
  }

  // Writes layer `index`'s weights over its kind's set: the int8 layers go up as the checkpoint stores them and are decoded on the device
  // (StageOps::reload_layer decides, and falls back to the host for a layer that is not int8 or a backend without the operation).
  Status load_layer(std::uint32_t index) {
    const std::uint32_t kind = dims.is_full(index) ? 1 : 0;
    if (!sets[kind].made) {
      if (Status s = make_set(kind); !s.ok()) return stage_error("layer buffers", std::move(s).take_error());
    }
    LayerSet& set = sets[kind];
    if (dims.layer_has_values(index) != set.has_v) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 Gemma encoder: layer %u does not have the value projection its kind's first layer had", index));
    }
    rotation.valid = false;
    for (std::size_t i = 0; i < kGemmaLinearCount; ++i) {
      const auto slot = static_cast<GemmaLinear>(i);
      if (slot == GemmaLinear::V && !set.has_v) continue;
      const std::string what = strf("layer %u '%s'", index, gemma_linear_name(slot));
      const LayerShape want = expected_shape(slot, kind);
      const Status done = reload_layer(
          set.linears[i], what, want.out, want.in, [&] { return weights->linear_quantized(index, slot); },
          [&] { return weights->linear_encoded(index, slot, act); }, decoded);
      if (!done.ok()) return done;
    }
    for (std::size_t i = 0; i < kGemmaVectorCount; ++i) {
      const auto slot = static_cast<GemmaVector>(i);
      const std::string what = strf("layer %u vector '%s'", index, gemma_vector_name(slot));
      Result<std::vector<float>> values = weights->vector(index, slot);
      if (!values) {
        Error e = std::move(values).take_error();
        e.message = what + ": " + e.message;
        return e;
      }
      if (values.value().size() != vector_width(slot, kind)) {
        return make_error(Errc::InvalidArgument, strf("%s has %zu values, expected %u", what.c_str(), values.value().size(), vector_width(slot, kind)));
      }
      if (Status s = upload_into(set.norms[i], kAux, values.value()); !s.ok()) return s;
    }
    Result<float> scalar = weights->layer_scalar(index);
    if (!scalar) {
      Error e = std::move(scalar).take_error();
      e.message = strf("layer %u's layer scalar: ", index) + e.message;
      return e;
    }
    return upload_into(*set.scalar, kAux, std::vector<float>(dims.hidden, scalar.value()));
  }

  // ------------------------------------------------------------------------------------------------------------------------- a layer

  Status run_layer(std::uint32_t index, bool capture, std::vector<BlockStage>& stages) {
    Scratch& s = scratch;
    const std::uint32_t kind = dims.is_full(index) ? 1 : 0;
    LayerSet& set = sets[kind];
    const std::uint64_t T = s.tokens, H = dims.hidden, F = dims.ffn;
    const std::uint32_t query_heads = dims.heads, hd = set.head_dim, kv = set.kv_heads, group = query_heads / kv;
    const std::uint64_t q_width = static_cast<std::uint64_t>(query_heads) * hd, kv_width = static_cast<std::uint64_t>(kv) * hd;
    const std::uint64_t a = act_bytes();
    const auto stage_name = [&](const char* what) { return strf("L%u.%s", index, what); };
    const auto norm = [&](GemmaVector slot) -> const host::Buffer& { return set.norms[index_of(slot)]; };
    const auto lin = [&](GemmaLinear slot) -> const LinearDevice& { return set.linears[index_of(slot)]; };

    // attention
    ZT_TRY_STAGE("attention norm", rms(*s.x, *s.n, T, H, &norm(GemmaVector::InputNorm)));
    ZT_TRY_STAGE("query projection", linear(lin(GemmaLinear::Q), *s.n, T, *s.q, act));
    ZT_TRY_STAGE("key projection", linear(lin(GemmaLinear::K), *s.n, T, *s.k, act));
    // a layer without a value projection takes the keys' projection (before the key norm and RoPE) for its values
    ZT_TRY_STAGE("value projection", linear(set.has_v ? lin(GemmaLinear::V) : lin(GemmaLinear::K), *s.n, T, *s.v, act));
    if (capture) {
      ZT_TRY_STAGE("capture query projection", take(stages, stage_name("q_proj"), *s.q, T * q_width, act));
      ZT_TRY_STAGE("capture key projection", take(stages, stage_name("k_proj"), *s.k, T * kv_width, act));
    }
    ZT_TRY_STAGE("query norm", rms_weighted(*s.q, T * query_heads, hd, norm(GemmaVector::QNorm)));
    ZT_TRY_STAGE("key norm", rms_weighted(*s.k, T * kv, hd, norm(GemmaVector::KNorm)));
    ZT_TRY_STAGE("value norm", rms(*s.v, *s.v, T * kv, hd, nullptr));
    ZT_TRY_STAGE("query heads", split_heads(*s.q, *s.qh, T, query_heads, hd, &*s.cos_q[kind], &*s.sin_q[kind]));
    ZT_TRY_STAGE("key heads", split_heads(*s.k, *s.kh, T, kv, hd, &*s.cos_k[kind], &*s.sin_k[kind]));
    ZT_TRY_STAGE("value heads", split_heads(*s.v, *s.vh, T, kv, hd, nullptr, nullptr));

    // softmax(q k^T + mask) v, scale 1.0: one product per key/value head over the rows of every query head that shares it (adjacent in the
    // head-major layout, so those rows are one matrix)
    const bool narrow = act != DType::F32;
    const host::Buffer& probability_buffer = narrow ? *s.probs : *s.scores;
    const std::uint64_t probability_bytes = narrow ? a : 4;
    for (std::uint32_t g = 0; g < kv; ++g) {
      GemmShape scores;
      scores.m = static_cast<std::int64_t>(group * T);
      scores.n = static_cast<std::int64_t>(T);
      scores.k = static_cast<std::int64_t>(hd);
      scores.trans_b = true;
      scores.a = scores.b = act;
      scores.c = DType::F32;
      scores.lda = scores.ldb = static_cast<std::int64_t>(hd);
      scores.ldc = static_cast<std::int64_t>(T);
      scores.alpha = 1.0;
      ZT_TRY_STAGE("attention scores", gemm(scores, {&*s.qh, static_cast<std::uint64_t>(g) * group * T * hd * a}, {&*s.kh, static_cast<std::uint64_t>(g) * T * hd * a},
                                            {&*s.scores, static_cast<std::uint64_t>(g) * group * T * T * 4}));
    }
    ZT_TRY_STAGE("attention mask", run_op(op_desc(ZETHUS_OP_ADD, DType::F32, static_cast<std::uint64_t>(query_heads) * T, T),
                                          {{&*s.scores, 0}, {&*s.mask[kind], 0}, {&*s.scores, 0}}));
    zethus_op_desc softmax = op_desc(ZETHUS_OP_SOFTMAX_ROWS, DType::F32, static_cast<std::uint64_t>(query_heads) * T, T);
    if (narrow) {
      softmax.flags = ZETHUS_SOFTMAX_OUTPUT_AUX;
      softmax.aux_dtype = code(act);
      ZT_TRY_STAGE("attention softmax", run_op(softmax, {{&*s.scores, 0}, {&probability_buffer, 0}}));
    } else {
      ZT_TRY_STAGE("attention softmax", run_op(softmax, {{&*s.scores, 0}, {&*s.scores, 0}}));
    }
    for (std::uint32_t g = 0; g < kv; ++g) {
      GemmShape values;
      values.m = static_cast<std::int64_t>(group * T);
      values.n = static_cast<std::int64_t>(hd);
      values.k = static_cast<std::int64_t>(T);
      values.a = values.b = values.c = act;
      values.lda = static_cast<std::int64_t>(T);
      values.ldb = static_cast<std::int64_t>(hd);
      values.ldc = static_cast<std::int64_t>(hd);
      ZT_TRY_STAGE("attention values", gemm(values, {&probability_buffer, static_cast<std::uint64_t>(g) * group * T * T * probability_bytes},
                                            {&*s.vh, static_cast<std::uint64_t>(g) * T * hd * a}, {&*s.ctxh, static_cast<std::uint64_t>(g) * group * T * hd * a}));
    }
    ZT_TRY_STAGE("heads merge", merge_heads(*s.ctxh, *s.ctx, T, query_heads, hd));
    ZT_TRY_STAGE("output projection", linear(lin(GemmaLinear::Out), *s.ctx, T, *s.attn, act));
    if (capture) ZT_TRY_STAGE("capture attention", take(stages, stage_name("attn"), *s.attn, T * H, act));
    ZT_TRY_STAGE("post-attention norm", rms(*s.attn, *s.n, T, H, &norm(GemmaVector::PostAttentionNorm)));
    if (capture) ZT_TRY_STAGE("capture post-attention norm", take(stages, stage_name("attn_n"), *s.n, T * H, act));
    ZT_TRY_STAGE("attention residual", add_into(*s.x, *s.n, T, H));

    // feed-forward: down(gelu_tanh(gate(x)) * up(x))
    ZT_TRY_STAGE("feed-forward norm", rms(*s.x, *s.n, T, H, &norm(GemmaVector::PreFeedForwardNorm)));
    ZT_TRY_STAGE("gate projection", linear(lin(GemmaLinear::Gate), *s.n, T, *s.h1, act));
    ZT_TRY_STAGE("up projection", linear(lin(GemmaLinear::Up), *s.n, T, *s.h2, act));
    ZT_TRY_STAGE("feed-forward activation", gelu(*s.h1, T, F));
    ZT_TRY_STAGE("feed-forward product", mul_into(*s.h1, *s.h2, T, F));
    ZT_TRY_STAGE("down projection", linear(lin(GemmaLinear::Down), *s.h1, T, *s.f, act));
    if (capture) ZT_TRY_STAGE("capture feed-forward", take(stages, stage_name("mlp"), *s.f, T * H, act));
    ZT_TRY_STAGE("post-feed-forward norm", rms(*s.f, *s.n, T, H, &norm(GemmaVector::PostFeedForwardNorm)));
    if (capture) ZT_TRY_STAGE("capture post-feed-forward norm", take(stages, stage_name("mlp_n"), *s.n, T * H, act));
    ZT_TRY_STAGE("feed-forward residual", add_into(*s.x, *s.n, T, H));
    ZT_TRY_STAGE("layer scalar", scale_columns(*s.x, T, H, *set.scalar));
    if (capture) ZT_TRY_STAGE("capture layer output", take(stages, stage_name("out"), *s.x, T * H, act));
    return {};
  }

  // ---------------------------------------------------------------------------------------------------------------------------- run

  // The device's [tokens, hidden] activations stored into the states array at layer index `state`: states[t, c, state].
  void scatter_state(std::span<const float> rows, std::uint32_t state, std::vector<float>& states) const {
    const std::uint64_t T = scratch.tokens, H = dims.hidden, S = dims.states();
    for (std::uint64_t t = 0; t < T; ++t) {
      const float* from = rows.data() + t * H;
      float* to = states.data() + t * H * S + state;
      for (std::uint64_t c = 0; c < H; ++c) to[c * S] = from[c];
    }
  }

  Status download_state(const host::Buffer& buffer, std::uint32_t state, std::vector<float>& states) {
    const std::uint64_t count = static_cast<std::uint64_t>(scratch.tokens) * dims.hidden;
    std::vector<std::byte> bytes(static_cast<std::size_t>(count * act_bytes()));
    ZT_TRY_STAGE("synchronize", ctx->synchronize());
    ZT_TRY_STAGE("download a state", ctx->download(buffer, 0, bytes));
    scatter_state(detail::decode(act, bytes), state, states);
    return {};
  }

  Result<GemmaResult> run(const GemmaInputs& in, bool capture, std::span<const std::uint32_t> capture_layers) {
    const auto started = std::chrono::steady_clock::now();
    const std::uint32_t n = static_cast<std::uint32_t>(in.ids.size());
    if (in.ids.empty() || in.ids.size() > kGemmaMaxTokens) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 Gemma encoder: %zu tokens, the encoder takes 1 to %u", in.ids.size(), kGemmaMaxTokens));
    }
    if (in.window < n || in.window > kGemmaMaxTokens) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 Gemma encoder: the prompt window is %u, a prompt of %u tokens needs %u to %u", in.window, n, n, kGemmaMaxTokens));
    }
    std::vector<std::uint8_t> keep(dims.layers, capture ? 1 : 0);
    if (capture && !capture_layers.empty()) {
      std::fill(keep.begin(), keep.end(), std::uint8_t{0});
      for (std::uint32_t layer : capture_layers) {
        if (layer < keep.size()) keep[layer] = 1;
      }
    }

    GemmaResult result;
    result.tokens = n;
    const std::uint64_t H = dims.hidden;
    result.states.assign(static_cast<std::size_t>(n) * H * dims.states(), 0.0F);

    // the embedding output: the token rows times sqrt(hidden), the scale rounded to the activation type as the engine's embedding does, the product
    // rounded to it once
    Result<std::vector<float>> rows = weights->embedding_rows(in.ids);
    if (!rows) return stage_error("token embedding", std::move(rows).take_error());
    if (rows.value().size() != static_cast<std::size_t>(n) * H) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 Gemma encoder: the token table's rows are %zu values for %u tokens of width %llu", rows.value().size(), n,
                                                    static_cast<unsigned long long>(H)));
    }
    float embed_scale = static_cast<float>(std::sqrt(static_cast<double>(dims.hidden)));
    if (act == DType::BF16) embed_scale = bf16_to_f32(f32_to_bf16(embed_scale));
    std::vector<float> embedded(rows.value().size());
    for (std::size_t i = 0; i < embedded.size(); ++i) embedded[i] = rows.value()[i] * embed_scale;
    const std::vector<float> stored = detail::decode(act, detail::encode(act, embedded));

    ZT_TRY_STAGE("scratch buffers", ensure_scratch(n, in.window));
    Scratch& s = scratch;
    const std::uint32_t first_position = in.window - n;
    if (!s.tables_ready) {
      for (std::uint32_t kind = 0; kind < 2; ++kind) {
        if (!kind_present(kind)) continue;
        ZT_TRY_STAGE("attention mask", upload_mask(kind));
        ZT_TRY_STAGE("RoPE tables", upload_tables(kind, first_position));
      }
      s.tables_ready = true;
    }
    ZT_TRY_STAGE("upload the embedding", upload_into(*s.x, act, stored));
    rotation.valid = false;
    scatter_state(stored, 0, result.states);
    if (capture && std::any_of(keep.begin(), keep.end(), [](std::uint8_t k) { return k != 0; })) {
      ZT_TRY_STAGE("capture embedding", take(result.stages, "embed", *s.x, static_cast<std::uint64_t>(n) * H, act));
    }

    weights->will_need();
    for (std::uint32_t i = 0; i < dims.layers; ++i) {
      if (in.cancelled && in.cancelled()) {
        return make_error(Errc::Cancelled, strf("LTX 2.5 Gemma encoder: cancelled before layer %u of %u", i + 1, dims.layers));
      }
      const auto loading = std::chrono::steady_clock::now();
      if (Status st = load_layer(i); !st.ok()) return std::move(st).take_error();
      result.layer_load_seconds += seconds_since(loading);
      const auto running = std::chrono::steady_clock::now();
      if (Status st = run_layer(i, keep[i] != 0, result.stages); !st.ok()) return std::move(st).take_error();
      if (i + 1 < dims.layers) {
        if (Status st = download_state(*s.x, i + 1, result.states); !st.ok()) return std::move(st).take_error();
      }
      result.layer_run_seconds += seconds_since(running);
    }

    // the last state is the final norm of the last layer's output
    Result<std::vector<float>> final_weight = weights->final_norm();
    if (!final_weight) return stage_error("final norm weight", std::move(final_weight).take_error());
    if (final_weight.value().size() != H) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 Gemma encoder: the final norm has %zu values, expected %llu", final_weight.value().size(),
                                                    static_cast<unsigned long long>(H)));
    }
    ZT_TRY_STAGE("final norm weight", upload_into(*s.final_norm, kAux, final_weight.value()));
    ZT_TRY_STAGE("final norm", rms(*s.x, *s.n, n, H, &*s.final_norm));
    if (Status st = download_state(*s.n, dims.layers, result.states); !st.ok()) return std::move(st).take_error();
    result.seconds = seconds_since(started);
    return result;
  }

  Status give_back() {
    if (Status s = ctx->synchronize(); !s.ok()) return s;
    rotation.valid = false;
    for (LayerSet& set : sets) set = LayerSet{};
    scratch = Scratch{};
    release_activation_scratch();
    dequant_q.reset();
    dequant_scale.reset();
    dequant_q_bytes = dequant_scale_bytes = 0;
    return {};
  }
};

Ltx25Gemma::Ltx25Gemma(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Ltx25Gemma::Ltx25Gemma(Ltx25Gemma&&) noexcept = default;
Ltx25Gemma& Ltx25Gemma::operator=(Ltx25Gemma&&) noexcept = default;
Ltx25Gemma::~Ltx25Gemma() = default;

const GemmaDims& Ltx25Gemma::dims() const noexcept { return impl_->dims; }
DType Ltx25Gemma::activation() const noexcept { return impl_->act; }
WeightDecodeCounts Ltx25Gemma::weight_decode_counts() const noexcept { return impl_->decoded; }

Result<GemmaResult> Ltx25Gemma::run(const GemmaInputs& inputs, bool capture_stages, std::span<const std::uint32_t> capture_layers) {
  return impl_->run(inputs, capture_stages, capture_layers);
}

Status Ltx25Gemma::release() { return impl_->give_back(); }

Result<Ltx25Gemma> Ltx25Gemma::create(host::Context& context, const GemmaDims& dims, DType activation, GemmaWeightSource& weights, BlockOptions options) {
  if (Status s = check_activation(activation); !s.ok()) return std::move(s).take_error();
  if (Status s = check_dims(dims); !s.ok()) return std::move(s).take_error();
  auto impl = std::make_unique<Impl>(context, dims, activation, std::move(options));
  impl->weights = &weights;
  return Ltx25Gemma(std::move(impl));
}

}  // namespace zethus::ltx25

#undef ZT_TRY_STAGE
