#include "zethus/core/h3_text.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <optional>
#include <sstream>
#include <string_view>
#include <utility>

#include "ltx25_device.hpp"
#include "ltx25_stage_ops.hpp"
#include "zethus/core/h3_vision.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::h3 {
namespace {

using ltx25::BlockOptions;
using ltx25::BlockStage;
using ltx25::Nvfp4Linear;
using ltx25::WeightDecodeCounts;
using ltx25::detail::code;
using ltx25::detail::kAux;
using ltx25::detail::kAuxBytes;
using ltx25::detail::LinearDevice;

#define ZT_TRY_STAGE(stage, expr)                                                          \
  do {                                                                                     \
    ::zethus::Status zt_status = (expr);                                                   \
    if (!zt_status.ok()) return stage_error((stage), std::move(zt_status).take_error());   \
  } while (false)

constexpr const char* kLabel = "H3 text encoder";

Error with_context(Error error, const std::string& prefix) {
  error.message = prefix + ": " + error.message;
  return error;
}

double seconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

constexpr std::size_t index_of(TextLinear s) noexcept { return static_cast<std::size_t>(s); }
constexpr std::size_t index_of(TextVector s) noexcept { return static_cast<std::size_t>(s); }

Status check_activation(DType activation) {
  if (activation != DType::F32 && activation != DType::BF16) {
    return make_error(Errc::Unsupported, strf("%s: activations of type %s are not supported (F32 or BF16)", kLabel, dtype_name(activation)));
  }
  return {};
}

// ------------------------------------------------------------------------------------------------------------------ the configuration

Status read_u32(const json::Value& object, const char* key, std::uint32_t& out) {
  const json::Value* value = object.find(key);
  if (value == nullptr || value->is_null()) return make_error(Errc::Corrupt, strf("the Qwen3-VL text configuration has no '%s'", key));
  if (!value->is_number() || !value->as_number().fits_u64 || value->as_number().u64 > 0xFFFFFFFFull) {
    return make_error(Errc::Corrupt, strf("the Qwen3-VL text configuration's '%s' is not an unsigned integer", key));
  }
  out = static_cast<std::uint32_t>(value->as_number().u64);
  return {};
}

Status read_double(const json::Value& object, const char* key, double& out) {
  const json::Value* value = object.find(key);
  if (value == nullptr || value->is_null()) return make_error(Errc::Corrupt, strf("the Qwen3-VL text configuration has no '%s'", key));
  if (!value->is_number() || !std::isfinite(value->as_number().f64)) {
    return make_error(Errc::Corrupt, strf("the Qwen3-VL text configuration's '%s' is not a number", key));
  }
  out = value->as_number().f64;
  return {};
}

Status check_dims(const TextDims& d) {
  if (d.vocab == 0 || d.hidden == 0 || d.ffn == 0 || d.layers == 0 || d.heads == 0 || d.kv_heads == 0 || d.head_dim == 0) {
    return make_error(Errc::InvalidArgument, strf("%s: every dimension must be non-zero", kLabel));
  }
  if (d.head_dim % 2 != 0) return make_error(Errc::InvalidArgument, strf("%s: the head width must be even (split RoPE rotates halves)", kLabel));
  if (d.heads % d.kv_heads != 0) {
    return make_error(Errc::InvalidArgument, strf("%s: %u query heads are not a multiple of %u key/value heads", kLabel, d.heads, d.kv_heads));
  }
  if (!(d.norm_eps >= 0.0F) || !std::isfinite(d.norm_eps)) {
    return make_error(Errc::InvalidArgument, strf("%s: the norm epsilon must be finite and not negative", kLabel));
  }
  if (!(d.rope_theta > 1.0) || !std::isfinite(d.rope_theta)) {
    return make_error(Errc::InvalidArgument, strf("%s: the RoPE theta must be finite and above 1", kLabel));
  }
  return {};
}

}  // namespace

Result<TextDims> parse_text_config(std::string_view config_json) {
  Result<json::Value> parsed = json::parse(config_json);
  if (!parsed) {
    Error e = std::move(parsed).take_error();
    e.message = "Qwen3-VL config: " + e.message;
    return e;
  }
  const json::Value& root = parsed.value();
  if (!root.is_object()) return make_error(Errc::Corrupt, "the Qwen3-VL config is not a JSON object");
  const json::Value* text_config = root.find("text_config");
  const json::Value& text = text_config != nullptr ? *text_config : root;
  if (!text.is_object()) return make_error(Errc::Corrupt, "the Qwen3-VL config's text_config is not an object");

  TextDims d;
  const std::pair<const char*, std::uint32_t*> required[] = {{"vocab_size", &d.vocab},         {"hidden_size", &d.hidden},
                                                             {"intermediate_size", &d.ffn},    {"num_hidden_layers", &d.layers},
                                                             {"num_attention_heads", &d.heads}, {"num_key_value_heads", &d.kv_heads},
                                                             {"head_dim", &d.head_dim}};
  for (const auto& [key, field] : required) {
    if (Status s = read_u32(text, key, *field); !s.ok()) return std::move(s).take_error();
  }
  double eps = 0.0;
  if (Status s = read_double(text, "rms_norm_eps", eps); !s.ok()) return std::move(s).take_error();
  d.norm_eps = static_cast<float>(eps);
  if (Status s = read_double(text, "rope_theta", d.rope_theta); !s.ok()) return std::move(s).take_error();

  // what the port does not implement is refused by name
  if (const json::Value* bias = text.find("attention_bias"); bias != nullptr && bias->is_bool() && bias->as_bool()) {
    return make_error(Errc::Unsupported, "the Qwen3-VL text configuration has attention_bias; the port's projections have none");
  }
  if (const json::Value* act = text.find("hidden_act"); act != nullptr && act->is_string() && act->as_string() != "silu") {
    return make_error(Errc::Unsupported, strf("the Qwen3-VL text configuration's hidden_act is '%s'; the port implements silu", act->as_string().c_str()));
  }
  if (const json::Value* scaling = text.find("rope_scaling"); scaling != nullptr && scaling->is_object()) {
    if (const json::Value* type = scaling->find("rope_type"); type != nullptr && type->is_string() && type->as_string() != "default") {
      return make_error(Errc::Unsupported, strf("the Qwen3-VL text configuration's rope_type is '%s'; the port implements 'default'", type->as_string().c_str()));
    }
    if (const json::Value* inter = scaling->find("mrope_interleaved"); inter != nullptr && inter->is_bool() && !inter->as_bool()) {
      return make_error(Errc::Unsupported, "the Qwen3-VL text configuration's mrope is not interleaved; the port implements the interleaved form");
    }
    if (const json::Value* sections = scaling->find("mrope_section"); sections != nullptr && !sections->is_null()) {
      if (!sections->is_array() || sections->as_array().size() != 3) {
        return make_error(Errc::Corrupt, "the Qwen3-VL text configuration's mrope_section is not three integers");
      }
      for (std::size_t i = 0; i < 3; ++i) {
        const json::Value& entry = sections->as_array()[i];
        if (!entry.is_number() || !entry.as_number().fits_u64 || entry.as_number().u64 > 0xFFFFu) {
          return make_error(Errc::Corrupt, "the Qwen3-VL text configuration's mrope_section is not three small unsigned integers");
        }
        d.mrope_section[i] = static_cast<std::uint32_t>(entry.as_number().u64);
      }
    }
  }
  if (const json::Value* image = root.find("image_token_id"); image != nullptr && !image->is_null()) {
    if (!image->is_number() || !image->as_number().fits_u64 || image->as_number().u64 > 0x7FFFFFFFull) {
      return make_error(Errc::Corrupt, "the Qwen3-VL config's image_token_id is not a token id");
    }
    d.image_token = static_cast<std::int32_t>(image->as_number().u64);
  }
  if (Status s = check_dims(d); !s.ok()) return std::move(s).take_error();
  return d;
}

namespace {

std::string layer_key(std::uint32_t layer, const char* name) { return "model.layers." + std::to_string(layer) + "." + name; }

constexpr const char* kEmbeddingKey = "model.embed_tokens.weight";
constexpr const char* kEmbeddingScaleKey = "model.embed_tokens.weight_scale";

}  // namespace

Result<TextDims> read_text_dims(const std::filesystem::path& config_json, const SafetensorsFile& file) {
  std::ifstream in(config_json, std::ios::binary);
  if (!in) return make_error(Errc::NotFound, strf("cannot open the Qwen3-VL config '%s'", path_to_utf8(config_json).c_str()));
  std::ostringstream text;
  text << in.rdbuf();
  Result<TextDims> dims = parse_text_config(text.str());
  if (!dims) return dims;
  std::uint32_t present = 0;
  while (present < dims.value().layers && file.index().find(layer_key(present, "input_layernorm.weight")) != nullptr) ++present;
  if (present == 0) return make_error(Errc::NotFound, strf("the checkpoint has no tensor '%s'", layer_key(0, "input_layernorm.weight").c_str()));
  dims.value().layers = present;
  return dims;
}

const char* text_linear_name(TextLinear slot) noexcept {
  switch (slot) {
    case TextLinear::Q: return "self_attn.q_proj";
    case TextLinear::K: return "self_attn.k_proj";
    case TextLinear::V: return "self_attn.v_proj";
    case TextLinear::Out: return "self_attn.o_proj";
    case TextLinear::Gate: return "mlp.gate_proj";
    case TextLinear::Up: return "mlp.up_proj";
    case TextLinear::Down: return "mlp.down_proj";
  }
  return "?";
}

const char* text_vector_name(TextVector slot) noexcept {
  switch (slot) {
    case TextVector::InputNorm: return "input_layernorm.weight";
    case TextVector::PostAttentionNorm: return "post_attention_layernorm.weight";
    case TextVector::QNorm: return "self_attn.q_norm.weight";
    case TextVector::KNorm: return "self_attn.k_norm.weight";
  }
  return "?";
}

// ------------------------------------------------------------------------------------------------------------------------ the source

CheckpointTextSource::CheckpointTextSource(const SafetensorsFile& file) : file_(file) {}

Result<Nvfp4Linear> CheckpointTextSource::linear(std::uint32_t layer, TextLinear slot) {
  return ltx25::read_linear_nvfp4(file_, layer_key(layer, text_linear_name(slot)));
}

Result<std::vector<float>> CheckpointTextSource::vector(std::uint32_t layer, TextVector slot) {
  return ltx25::read_vector(file_, layer_key(layer, text_vector_name(slot)));
}

Result<std::vector<float>> CheckpointTextSource::embedding_rows(std::span<const std::int32_t> ids) {
  const TensorInfo* table = file_.index().find(kEmbeddingKey);
  if (table == nullptr) return make_error(Errc::NotFound, strf("the checkpoint has no tensor '%s'", kEmbeddingKey));
  if (table->rank != 2 || (table->dtype != DType::I8 && table->dtype != DType::BF16)) {
    return make_error(Errc::Unsupported, strf("'%s' is not an int8 or bfloat16 matrix", kEmbeddingKey));
  }
  const std::uint64_t vocab = table->dims[0], width = table->dims[1];
  const bool quantized = table->dtype == DType::I8;
  const TensorInfo* scales = quantized ? file_.index().find(kEmbeddingScaleKey) : nullptr;
  if (quantized) {
    if (scales == nullptr) return make_error(Errc::NotFound, strf("the checkpoint has no tensor '%s'", kEmbeddingScaleKey));
    if (scales->dtype != DType::F32 || scales->element_count != vocab) {
      return make_error(Errc::InvalidArgument, strf("'%s' must be %llu float32 values, one per row", kEmbeddingScaleKey, static_cast<unsigned long long>(vocab)));
    }
  }
  std::vector<float> out(ids.size() * static_cast<std::size_t>(width));
  std::vector<std::byte> row(static_cast<std::size_t>(width) * (quantized ? 1 : 2));
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (ids[i] < 0 || static_cast<std::uint64_t>(ids[i]) >= vocab) {
      return make_error(Errc::InvalidArgument, strf("token id %d is outside the vocabulary (%llu)", ids[i], static_cast<unsigned long long>(vocab)));
    }
    const std::uint64_t id = static_cast<std::uint64_t>(ids[i]);
    if (Status s = file_.copy_tensor_range(*table, id * width * (quantized ? 1 : 2), row); !s.ok()) return std::move(s).take_error();
    float* to = out.data() + i * static_cast<std::size_t>(width);
    if (quantized) {
      // the engine's Int8TensorwiseEmbedding: the int8 row and the row's scale are both brought to bfloat16 and multiplied there
      std::byte raw[4];
      if (Status s = file_.copy_tensor_range(*scales, id * 4, raw); !s.ok()) return std::move(s).take_error();
      float scale;
      std::memcpy(&scale, raw, sizeof scale);
      const float scale_bf16 = bf16_to_f32(f32_to_bf16(scale));
      for (std::size_t c = 0; c < width; ++c) {
        const float q = static_cast<float>(static_cast<std::int8_t>(row[c]));
        to[c] = bf16_to_f32(f32_to_bf16(q * scale_bf16));
      }
    } else {
      for (std::size_t c = 0; c < width; ++c) {
        std::uint16_t h;
        std::memcpy(&h, row.data() + 2 * c, sizeof h);
        to[c] = bf16_to_f32(h);
      }
    }
  }
  return out;
}

void CheckpointTextSource::will_need() {
  try {
    if (!prefaulter_made_) {
      prefaulter_made_ = true;
      prefaulter_ = ltx25::make_prefaulter("ZETHUS_H3_TEXT_PREFAULT");
    }
    if (prefaulter_) ltx25::prefault_tensors(*prefaulter_, file_, "model.layers.");
  } catch (...) {
    // a hint: the reader faults the pages in itself
  }
}

// ========================================================================================================================== the encoder

namespace {

// The resident set of buffers every layer's weights are written over, made from the first layer.
struct LayerSet {
  bool made{false};
  std::vector<LinearDevice> linears;                              // by TextLinear
  std::array<bool, kTextLinearCount> as_fp4{};                    // the slot is kept as codes for the 4-bit product (decided once, from the shapes and the backend)
  std::vector<host::Buffer> norms;                                // by TextVector, float32: [hidden] twice, then [head_dim] twice
  std::array<std::optional<host::Buffer>, kTextLinearCount> pre;  // AWQ's factors, float32 [in], for the slots that have them
  std::array<bool, kTextLinearCount> has_pre{};                   // the layer now loaded has a vector for the slot
};

struct LayerShape {
  std::uint32_t out;
  std::uint32_t in;
};

}  // namespace

struct H3TextEncoder::Impl : ltx25::detail::StageOps {
  TextDims dims;
  TextWeightSource* weights{nullptr};
  LayerSet set;
  WeightDecodeCounts decoded;
  bool fp4_wanted{false};   // the option (or the variable) is the 4-bit product
  bool fp4_asked{false};    // ... and said so explicitly: a backend without the units is an error
  bool fp4_probed{false};
  bool fp4_mode{false};     // the backend has the units

  struct Scratch {
    std::uint32_t tokens{0};
    bool tables_ready{false};                        // the mask and the RoPE tables hold this prompt length
    bool tables_visual{false};                       // ... and the tables were made for a prompt with pictures (their positions are that prompt's own)
    std::optional<host::Buffer> x, n, attn, f;       // [T, hidden]
    std::optional<host::Buffer> h1, h2;              // [T, ffn]
    std::optional<host::Buffer> q, qh, ctxh, ctx;    // [T, q_width]
    std::optional<host::Buffer> k, v, kh, vh;        // [T, kv_width]
    std::optional<host::Buffer> scores, probs;       // float32 [group * T * T] (one key/value head's query rows); the activation type's, for a narrow one
    std::optional<host::Buffer> mask;                // float32 [group * T, T]: 0 where a key is visible, -1e30 where it is not
    std::optional<host::Buffer> cos_q, sin_q;        // float32 [heads, T, head_dim / 2]
    std::optional<host::Buffer> cos_k, sin_k;        // float32 [kv heads, T, head_dim / 2]
  } scratch;

  Impl(host::Context& context, const TextDims& d, DType activation, BlockOptions block_options)
      : StageOps(context, activation, std::move(block_options), d.heads, d.head_dim, d.norm_eps, kLabel), dims(d) {
    // A prompt reads every layer once: the resident weight cache would only take the card's free memory away from the transformer that follows.
    q6k_cache_budget = 0;
  }

  LayerShape expected_shape(TextLinear slot) const {
    switch (slot) {
      case TextLinear::Q: return {dims.q_width(), dims.hidden};
      case TextLinear::K:
      case TextLinear::V: return {dims.kv_width(), dims.hidden};
      case TextLinear::Out: return {dims.hidden, dims.q_width()};
      case TextLinear::Gate:
      case TextLinear::Up: return {dims.ffn, dims.hidden};
      case TextLinear::Down: return {dims.hidden, dims.ffn};
    }
    return {0, 0};
  }

  std::uint32_t vector_width(TextVector slot) const {
    return (slot == TextVector::QNorm || slot == TextVector::KNorm) ? dims.head_dim : dims.hidden;
  }

  // ---------------------------------------------------------------------------------------------------------------------- operations

  // dst = rms_norm(src) * weight over `rows` rows of `cols`, rounded once to the activation type.
  Status rms(const host::Buffer& src, const host::Buffer& dst, std::uint64_t rows, std::uint64_t cols, const host::Buffer& weight) {
    rotation.valid = false;
    zethus_op_desc d = op_desc(ZETHUS_OP_ROW_NORM, act, rows, cols);
    d.flags = static_cast<std::uint32_t>(ZETHUS_ROWNORM_RMS) | static_cast<std::uint32_t>(ZETHUS_ROWNORM_WEIGHT);
    d.aux_dtype = code(kAux);
    d.eps = static_cast<double>(norm_eps);
    return run_op(d, {{&src, 0}, {&dst, 0}, {&weight, 0}});
  }

  // x = x * scale[c] over `rows` rows of `cols`.
  Status scale_columns(const host::Buffer& x, std::uint64_t rows, std::uint64_t cols, const host::Buffer& scale) {
    rotation.valid = false;
    zethus_op_desc d = op_desc(ZETHUS_OP_ROW_NORM, act, rows, cols);
    d.flags = ZETHUS_ROWNORM_SCALE;
    d.aux_dtype = code(kAux);
    return run_op(d, {{&x, 0}, {&x, 0}, {&scale, 0}});
  }

  // x = silu(x), in place.
  Status silu(const host::Buffer& x, std::uint64_t rows, std::uint64_t cols) {
    rotation.valid = false;
    zethus_op_desc d = op_desc(ZETHUS_OP_ROW_NORM, act, rows, cols);
    d.flags = ZETHUS_ROWNORM_SILU;
    return run_op(d, {{&x, 0}, {&x, 0}});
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
  Status split_heads(const host::Buffer& x, const host::Buffer& y, std::uint64_t tokens, std::uint32_t head_count, const host::Buffer* cos,
                     const host::Buffer* sin) {
    zethus_op_desc d = op_desc(ZETHUS_OP_HEADS_SPLIT, act, tokens, 0);
    d.heads = head_count;
    d.head_dim = dims.head_dim;
    if (cos != nullptr && sin != nullptr) {
      d.flags = ZETHUS_HEADS_SPLIT_ROPE;
      d.aux_dtype = code(kAux);
      return run_op(d, {{&x, 0}, {&y, 0}, {cos, 0}, {sin, 0}});
    }
    return run_op(d, {{&x, 0}, {&y, 0}});
  }

  // head-major [heads, tokens, head_dim] to [tokens, heads * head_dim].
  Status merge_heads(const host::Buffer& x, const host::Buffer& y, std::uint64_t tokens) {
    rotation.valid = false;
    zethus_op_desc d = op_desc(ZETHUS_OP_HEADS_MERGE, act, tokens, 0);
    d.heads = dims.heads;
    d.head_dim = dims.head_dim;
    return run_op(d, {{&x, 0}, {&y, 0}});
  }

  // ----------------------------------------------------------------------------------------------------------------------- scratch

  Result<host::Buffer> make(std::uint64_t bytes) { return ctx->allocate(std::max<std::uint64_t>(bytes, 16)); }

  Status ensure_scratch(std::uint32_t tokens) {
    if (scratch.x && scratch.tokens == tokens) return {};
    rotation.valid = false;
    if (Status s = ctx->synchronize(); !s.ok()) return s;
    Scratch fresh;
    fresh.tokens = tokens;
    const std::uint64_t a = act_bytes();
    const std::uint64_t T = tokens, H = dims.hidden, F = dims.ffn, QW = dims.q_width(), KW = dims.kv_width(), G = dims.group();
    const bool narrow = act != DType::F32;
    const std::uint64_t pairs = dims.head_dim / 2;
    struct Item {
      std::optional<host::Buffer>* slot;
      std::uint64_t bytes;
    };
    const Item items[] = {
        {&fresh.x, T * H * a},       {&fresh.n, T * H * a},        {&fresh.attn, T * H * a},         {&fresh.f, T * H * a},
        {&fresh.h1, T * F * a},      {&fresh.h2, T * F * a},       {&fresh.q, T * QW * a},           {&fresh.qh, T * QW * a},
        {&fresh.ctxh, T * QW * a},   {&fresh.ctx, T * QW * a},     {&fresh.k, T * KW * a},           {&fresh.v, T * KW * a},
        {&fresh.kh, T * KW * a},     {&fresh.vh, T * KW * a},      {&fresh.scores, G * T * T * 4},   {&fresh.probs, narrow ? G * T * T * a : 16},
        {&fresh.mask, G * T * T * 4}, {&fresh.cos_q, static_cast<std::uint64_t>(dims.heads) * T * pairs * kAuxBytes},
        {&fresh.sin_q, static_cast<std::uint64_t>(dims.heads) * T * pairs * kAuxBytes},
        {&fresh.cos_k, static_cast<std::uint64_t>(dims.kv_heads) * T * pairs * kAuxBytes},
        {&fresh.sin_k, static_cast<std::uint64_t>(dims.kv_heads) * T * pairs * kAuxBytes},
    };
    for (const Item& item : items) {
      Result<host::Buffer> buffer = make(item.bytes);
      if (!buffer) return std::move(buffer).take_error();
      item.slot->emplace(std::move(buffer).value());
    }
    scratch = std::move(fresh);
    return {};
  }

  // The causal mask of one key/value group: row i of a head's block sees key j when j <= i. Every head of the group has the same rows.
  Status upload_mask() {
    const std::uint64_t T = scratch.tokens, G = dims.group();
    std::vector<float> all(static_cast<std::size_t>(G * T * T));
    for (std::uint64_t h = 0; h < G; ++h) {
      for (std::uint64_t i = 0; i < T; ++i) {
        float* row = all.data() + static_cast<std::size_t>((h * T + i) * T);
        for (std::uint64_t j = 0; j < T; ++j) row[j] = j <= i ? 0.0F : -1.0e30F;
      }
    }
    return upload_into(*scratch.mask, kAux, all);
  }

  // The RoPE tables for positions 0 .. T - 1, computed the way the engine's rotary embedding does (float32 frequencies, the angle one float32 product, the
  // cosine and sine rounded to the activation type), replicated over the query heads and over the key/value heads.
  // `positions`: the three axes of a prompt with pictures (vision::mrope_positions), or null for the plain positions 0 .. T - 1 on every axis. The pair p turns with the
  // axis the interleaved mrope gives it (the engine's `apply_interleaved_mrope`: height for p = 1, 4, ... below 3 * section[1], width for p = 2, 5, ... below
  // 3 * section[2], temporal for the rest); the angle is the position times the pair's float32 frequency, one float32 product.
  Status upload_tables(const std::array<std::vector<std::int64_t>, 3>* positions) {
    const std::uint64_t T = scratch.tokens;
    const std::uint32_t hd = dims.head_dim, pairs = hd / 2;
    const auto axis_of = [&](std::uint32_t p) -> std::size_t {
      if (positions == nullptr) return 0;
      if (p % 3 == 1 && p < dims.mrope_section[1] * 3) return 1;
      if (p % 3 == 2 && p < dims.mrope_section[2] * 3) return 2;
      return 0;
    };
    std::vector<float> inverse(pairs);
    for (std::uint32_t p = 0; p < pairs; ++p) {
      const float exponent = static_cast<float>(2 * p) / static_cast<float>(hd);
      inverse[p] = 1.0F / std::pow(static_cast<float>(dims.rope_theta), exponent);
    }
    std::vector<float> cos_table(static_cast<std::size_t>(T * pairs)), sin_table(static_cast<std::size_t>(T * pairs));
    for (std::uint64_t t = 0; t < T; ++t) {
      for (std::uint32_t p = 0; p < pairs; ++p) {
        const float position = static_cast<float>(positions == nullptr ? static_cast<std::int64_t>(t) : (*positions)[axis_of(p)][static_cast<std::size_t>(t)]);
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
    if (Status s = upload_into(*scratch.cos_q, kAux, replicate(cos_table, dims.heads)); !s.ok()) return s;
    if (Status s = upload_into(*scratch.sin_q, kAux, replicate(sin_table, dims.heads)); !s.ok()) return s;
    if (Status s = upload_into(*scratch.cos_k, kAux, replicate(cos_table, dims.kv_heads)); !s.ok()) return s;
    return upload_into(*scratch.sin_k, kAux, replicate(sin_table, dims.kv_heads));
  }

  // ------------------------------------------------------------------------------------------------------------------------ weights

  // How the layers are multiplied: the option, else the diagnostic variable, else the decoded weight (a prompt has a few rows, so the product reads the weights
  // and the 4-bit units would only round the activations). Settled once.
  Status settle_compute() {
    using Mode = BlockOptions::Nvfp4Compute;
    Mode mode = options.nvfp4_compute;
    if (mode == Mode::Auto) {
      if (const char* text = std::getenv("ZETHUS_H3_TEXT_COMPUTE"); text != nullptr) {
        const std::string_view named(text);
        if (named == "fp4") mode = Mode::Fp4;
        if (named == "dequant") mode = Mode::Dequant;
      }
    }
    fp4_asked = mode == Mode::Fp4;
    fp4_wanted = mode == Mode::Fp4;
    if (!fp4_wanted) return {};
    if (Status s = probe_fp4(); !s.ok()) return s;
    fp4_probed = true;
    fp4_mode = fp4_support == Fp4Support::Yes;
    if (!fp4_mode && fp4_asked) {
      return make_error(Errc::Unsupported, strf("%s: the 4-bit product was asked for, and the backend has no QUANT_NVFP4 and GEMM_NVFP4 for %s activations",
                                                kLabel, dtype_name(act)));
    }
    return {};
  }

  // The buffers of the set, made from the shapes of the model (nothing of the weights is read).
  Status make_set() {
    if (!fp4_probed && !fp4_wanted) {
      if (Status s = settle_compute(); !s.ok()) return s;
    }
    LayerSet fresh;
    fresh.linears.reserve(kTextLinearCount);
    for (std::size_t i = 0; i < kTextLinearCount; ++i) {
      const auto slot = static_cast<TextLinear>(i);
      const LayerShape want = expected_shape(slot);
      const bool fp4 = fp4_mode && fp4_shape_ok(want.out, want.in, want.out);
      fresh.as_fp4[i] = fp4;
      // the decoded weight's size, for a layer kept as codes too: the stage operations check the target against the layer's shape (a lazy weight buffer is open work)
      Result<host::Buffer> weight = make(static_cast<std::uint64_t>(want.out) * want.in * act_bytes());
      if (!weight) return std::move(weight).take_error();
      fresh.linears.push_back(LinearDevice{std::move(weight).value(), std::nullopt, std::nullopt, want.out, want.in, 0});
    }
    for (std::size_t i = 0; i < kTextVectorCount; ++i) {
      Result<host::Buffer> buffer = make(static_cast<std::uint64_t>(vector_width(static_cast<TextVector>(i))) * kAuxBytes);
      if (!buffer) return std::move(buffer).take_error();
      fresh.norms.push_back(std::move(buffer).value());
    }
    fresh.made = true;
    set = std::move(fresh);
    return {};
  }

  // Writes layer `index`'s weights over the set: the codes go up, DEQUANT_NVFP4 forms the weight (or the codes stay for the 4-bit product), the AWQ vectors and the
  // norms are uploaded.
  Status load_layer(std::uint32_t index) {
    if (!set.made) {
      if (Status s = make_set(); !s.ok()) return stage_error("layer buffers", std::move(s).take_error());
    }
    rotation.valid = false;
    for (std::size_t i = 0; i < kTextLinearCount; ++i) {
      const auto slot = static_cast<TextLinear>(i);
      const std::string what = strf("layer %u '%s'", index, text_linear_name(slot));
      const LayerShape want = expected_shape(slot);
      Result<Nvfp4Linear> w = weights->linear(index, slot);
      if (!w) {
        Error e = std::move(w).take_error();
        e.message = what + ": " + e.message;
        return e;
      }
      if (!w.value().bias.empty()) return make_error(Errc::Unsupported, what + ": a bias; the encoder's projections have none");
      Status placed = refill_nvfp4_layer(set.linears[i], what, w.value(), want.out, want.in, set.as_fp4[i]);
      if (!placed.ok() && set.as_fp4[i] && placed.error().code == Errc::Unsupported) {
        // the layer is not one the 4-bit product takes after all: it is decoded, as the layers of that kind will be from here on
        set.as_fp4[i] = false;
        placed = refill_nvfp4_layer(set.linears[i], what, w.value(), want.out, want.in, false);
      }
      if (!placed.ok()) return placed;
      ++decoded.device_layers;
      if (set.as_fp4[i]) ++decoded.fp4_layers;
      // AWQ: the factors multiply the layer's input
      const std::vector<float>& factors = w.value().pre_scale;
      set.has_pre[i] = !factors.empty();
      if (!factors.empty()) {
        if (factors.size() != want.in) return make_error(Errc::InvalidArgument, strf("%s: %zu AWQ factors, expected %u", what.c_str(), factors.size(), want.in));
        if (!set.pre[i]) {
          Result<host::Buffer> buffer = make(static_cast<std::uint64_t>(want.in) * kAuxBytes);
          if (!buffer) return std::move(buffer).take_error();
          set.pre[i].emplace(std::move(buffer).value());
        }
        if (Status s = upload_into(*set.pre[i], kAux, factors); !s.ok()) return s;
      }
    }
    for (std::size_t i = 0; i < kTextVectorCount; ++i) {
      const auto slot = static_cast<TextVector>(i);
      const std::string what = strf("layer %u vector '%s'", index, text_vector_name(slot));
      Result<std::vector<float>> values = weights->vector(index, slot);
      if (!values) {
        Error e = std::move(values).take_error();
        e.message = what + ": " + e.message;
        return e;
      }
      if (values.value().size() != vector_width(slot)) {
        return make_error(Errc::InvalidArgument, strf("%s has %zu values, expected %u", what.c_str(), values.value().size(), vector_width(slot)));
      }
      if (Status s = upload_into(set.norms[i], kAux, values.value()); !s.ok()) return s;
    }
    return {};
  }

  // ------------------------------------------------------------------------------------------------------------------------- a layer

  // dst = linear(src) with AWQ's factors applied to `src` first, in place: the input of the output projection and of the down projection is a buffer nothing reads
  // after the product.
  Status project(TextLinear slot, const host::Buffer& src, std::uint64_t rows, const host::Buffer& dst) {
    const std::size_t i = index_of(slot);
    if (set.has_pre[i]) {
      if (Status s = scale_columns(src, rows, set.linears[i].in, *set.pre[i]); !s.ok()) return s;
    }
    return linear(set.linears[i], src, rows, dst, act);
  }

  Status run_layer(std::uint32_t index, bool capture, std::vector<BlockStage>& stages) {
    Scratch& s = scratch;
    const std::uint64_t T = s.tokens, H = dims.hidden, F = dims.ffn;
    const std::uint32_t query_heads = dims.heads, kv = dims.kv_heads, hd = dims.head_dim, group = dims.group();
    const std::uint64_t q_width = dims.q_width(), kv_width = dims.kv_width();
    const std::uint64_t a = act_bytes();
    const auto stage_name = [&](const char* what) { return strf("L%u.%s", index, what); };
    const auto norm = [&](TextVector slot) -> const host::Buffer& { return set.norms[index_of(slot)]; };

    // attention
    ZT_TRY_STAGE("attention norm", rms(*s.x, *s.n, T, H, norm(TextVector::InputNorm)));
    ZT_TRY_STAGE("query projection", project(TextLinear::Q, *s.n, T, *s.q));
    ZT_TRY_STAGE("key projection", project(TextLinear::K, *s.n, T, *s.k));
    ZT_TRY_STAGE("value projection", project(TextLinear::V, *s.n, T, *s.v));
    if (capture) {
      ZT_TRY_STAGE("capture query projection", take(stages, stage_name("q_proj"), *s.q, T * q_width, act));
      ZT_TRY_STAGE("capture key projection", take(stages, stage_name("k_proj"), *s.k, T * kv_width, act));
    }
    ZT_TRY_STAGE("query norm", rms_weighted(*s.q, T * query_heads, hd, norm(TextVector::QNorm)));
    ZT_TRY_STAGE("key norm", rms_weighted(*s.k, T * kv, hd, norm(TextVector::KNorm)));
    ZT_TRY_STAGE("query heads", split_heads(*s.q, *s.qh, T, query_heads, &*s.cos_q, &*s.sin_q));
    ZT_TRY_STAGE("key heads", split_heads(*s.k, *s.kh, T, kv, &*s.cos_k, &*s.sin_k));
    ZT_TRY_STAGE("value heads", split_heads(*s.v, *s.vh, T, kv, nullptr, nullptr));

    // softmax(q k^T / sqrt(head_dim) + mask) v: one product per key/value head over the rows of every query head that shares it (adjacent in the head-major
    // layout, so those rows are one matrix); the scores of one group are made, softmaxed and consumed before the next group's
    const bool narrow = act != DType::F32;
    const host::Buffer& probability_buffer = narrow ? *s.probs : *s.scores;
    const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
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
      scores.alpha = scale;
      ZT_TRY_STAGE("attention scores", gemm(scores, {&*s.qh, static_cast<std::uint64_t>(g) * group * T * hd * a}, {&*s.kh, static_cast<std::uint64_t>(g) * T * hd * a},
                                            {&*s.scores, 0}));
      ZT_TRY_STAGE("attention mask", run_op(op_desc(ZETHUS_OP_ADD, DType::F32, static_cast<std::uint64_t>(group) * T, T), {{&*s.scores, 0}, {&*s.mask, 0}, {&*s.scores, 0}}));
      zethus_op_desc softmax = op_desc(ZETHUS_OP_SOFTMAX_ROWS, DType::F32, static_cast<std::uint64_t>(group) * T, T);
      if (narrow) {
        softmax.flags = ZETHUS_SOFTMAX_OUTPUT_AUX;
        softmax.aux_dtype = code(act);
        ZT_TRY_STAGE("attention softmax", run_op(softmax, {{&*s.scores, 0}, {&probability_buffer, 0}}));
      } else {
        ZT_TRY_STAGE("attention softmax", run_op(softmax, {{&*s.scores, 0}, {&*s.scores, 0}}));
      }
      GemmShape values;
      values.m = static_cast<std::int64_t>(group * T);
      values.n = static_cast<std::int64_t>(hd);
      values.k = static_cast<std::int64_t>(T);
      values.a = values.b = values.c = act;
      values.lda = static_cast<std::int64_t>(T);
      values.ldb = static_cast<std::int64_t>(hd);
      values.ldc = static_cast<std::int64_t>(hd);
      ZT_TRY_STAGE("attention values", gemm(values, {&probability_buffer, 0}, {&*s.vh, static_cast<std::uint64_t>(g) * T * hd * a},
                                            {&*s.ctxh, static_cast<std::uint64_t>(g) * group * T * hd * a}));
    }
    ZT_TRY_STAGE("heads merge", merge_heads(*s.ctxh, *s.ctx, T));
    ZT_TRY_STAGE("output projection", project(TextLinear::Out, *s.ctx, T, *s.attn));
    if (capture) ZT_TRY_STAGE("capture attention", take(stages, stage_name("attn"), *s.attn, T * H, act));
    ZT_TRY_STAGE("attention residual", add_into(*s.x, *s.attn, T, H));
    if (capture) ZT_TRY_STAGE("capture attention residual", take(stages, stage_name("x1"), *s.x, T * H, act));

    // feed-forward: down(silu(gate(x)) * up(x))
    ZT_TRY_STAGE("feed-forward norm", rms(*s.x, *s.n, T, H, norm(TextVector::PostAttentionNorm)));
    ZT_TRY_STAGE("gate projection", project(TextLinear::Gate, *s.n, T, *s.h1));
    ZT_TRY_STAGE("up projection", project(TextLinear::Up, *s.n, T, *s.h2));
    ZT_TRY_STAGE("feed-forward activation", silu(*s.h1, T, F));
    ZT_TRY_STAGE("feed-forward product", mul_into(*s.h1, *s.h2, T, F));
    ZT_TRY_STAGE("down projection", project(TextLinear::Down, *s.h1, T, *s.f));
    if (capture) ZT_TRY_STAGE("capture feed-forward", take(stages, stage_name("mlp"), *s.f, T * H, act));
    ZT_TRY_STAGE("feed-forward residual", add_into(*s.x, *s.f, T, H));
    if (capture) ZT_TRY_STAGE("capture layer output", take(stages, stage_name("out"), *s.x, T * H, act));
    return {};
  }

  // The pictures of a run held against the prompt: in order, not overlapping, inside it, each row of one the placeholder id, the features as long as the rows, and every
  // picture bringing as many deep-stack maps as the first. Fills `spans` (the layout vision::mrope_positions and token_tags take) and `maps`.
  Status check_visuals(const TextInputs& in, std::uint32_t n, std::vector<vision::VisualSpan>& spans, std::size_t& maps) const {
    const std::uint64_t H = dims.hidden;
    std::uint64_t cursor = 0;
    maps = 0;
    for (std::size_t i = 0; i < in.visuals.size(); ++i) {
      const TextVisual& v = in.visuals[i];
      const std::uint64_t tokens = static_cast<std::uint64_t>(v.rows) * v.cols;
      const auto refuse = [&](const std::string& why) { return make_error(Errc::InvalidArgument, strf("%s: picture %zu %s", kLabel, i + 1, why.c_str())); };
      if (tokens == 0) return refuse("has no rows");
      if (v.start < cursor) return refuse(strf("starts at row %u, inside the rows before it (pictures are in order and do not overlap)", v.start));
      if (static_cast<std::uint64_t>(v.start) + tokens > n) return refuse(strf("runs from row %u for %llu rows, past the prompt's %u tokens", v.start, static_cast<unsigned long long>(tokens), n));
      if (v.merged.size() != tokens * H) {
        return refuse(strf("has %zu feature values for %llu rows of width %llu", v.merged.size(), static_cast<unsigned long long>(tokens), static_cast<unsigned long long>(H)));
      }
      if (i == 0) {
        maps = v.deepstack.size();
        if (maps > dims.layers) return refuse(strf("brings %zu deep-stack maps, and the encoder has %u layers", maps, dims.layers));
      } else if (v.deepstack.size() != maps) {
        return refuse(strf("brings %zu deep-stack maps, the first picture %zu", v.deepstack.size(), maps));
      }
      for (std::size_t k = 0; k < v.deepstack.size(); ++k) {
        if (v.deepstack[k].size() != tokens * H) {
          return refuse(strf("has %zu values in deep-stack map %zu, expected %llu", v.deepstack[k].size(), k, static_cast<unsigned long long>(tokens * H)));
        }
      }
      for (std::uint64_t r = v.start; r < v.start + tokens; ++r) {
        if (in.ids[static_cast<std::size_t>(r)] != dims.image_token) {
          return refuse(strf("has row %llu holding token %d, not the picture placeholder %d", static_cast<unsigned long long>(r), in.ids[static_cast<std::size_t>(r)],
                             dims.image_token));
        }
      }
      cursor = static_cast<std::uint64_t>(v.start) + tokens;
      spans.push_back({v.start, v.rows, v.cols});
    }
    return {};
  }

  // ---------------------------------------------------------------------------------------------------------------------------- run

  Result<TextResult> run(const TextInputs& in, bool capture, std::span<const std::uint32_t> capture_layers) {
    const auto started = std::chrono::steady_clock::now();
    const std::uint32_t n = static_cast<std::uint32_t>(in.ids.size());
    if (in.ids.empty() || in.ids.size() > kTextMaxTokens) {
      return make_error(Errc::InvalidArgument, strf("%s: %zu tokens, the encoder takes 1 to %u", kLabel, in.ids.size(), kTextMaxTokens));
    }
    std::vector<vision::VisualSpan> spans;
    std::size_t maps = 0;
    if (Status st = check_visuals(in, n, spans, maps); !st.ok()) return std::move(st).take_error();
    const bool pictured = !in.visuals.empty();
    std::vector<std::uint8_t> keep(dims.layers, capture ? 1 : 0);
    if (capture && !capture_layers.empty()) {
      std::fill(keep.begin(), keep.end(), std::uint8_t{0});
      for (std::uint32_t layer : capture_layers) {
        if (layer < keep.size()) keep[layer] = 1;
      }
    }

    TextResult result;
    result.tokens = n;
    const std::uint64_t H = dims.hidden;

    Result<std::vector<float>> rows = weights->embedding_rows(in.ids);
    if (!rows) return stage_error("token embedding", std::move(rows).take_error());
    if (rows.value().size() != static_cast<std::size_t>(n) * H) {
      return make_error(Errc::InvalidArgument, strf("%s: the token table's rows are %zu values for %u tokens of width %llu", kLabel, rows.value().size(), n,
                                                    static_cast<unsigned long long>(H)));
    }
    std::vector<float> stored = ltx25::detail::decode(act, ltx25::detail::encode(act, rows.value()));
    // the pictures' rows are the tower's features, in the embedding's type (`embeds[0, start:end] = merged.to(dtype)`)
    for (const TextVisual& v : in.visuals) {
      const std::vector<float> placed = ltx25::detail::decode(act, ltx25::detail::encode(act, std::vector<float>(v.merged.begin(), v.merged.end())));
      std::copy(placed.begin(), placed.end(), stored.begin() + static_cast<std::ptrdiff_t>(static_cast<std::uint64_t>(v.start) * H));
    }

    ZT_TRY_STAGE("scratch buffers", ensure_scratch(n));
    Scratch& s = scratch;
    // the mask depends on the length alone; the RoPE tables on the positions, which a prompt with pictures decides for itself
    std::array<std::vector<std::int64_t>, 3> positions;
    if (pictured) positions = vision::mrope_positions(spans, n);
    if (!s.tables_ready) ZT_TRY_STAGE("attention mask", upload_mask());
    if (!s.tables_ready || pictured || s.tables_visual) {
      ZT_TRY_STAGE("RoPE tables", upload_tables(pictured ? &positions : nullptr));
      s.tables_visual = pictured;
    }
    s.tables_ready = true;
    // the deep-stack maps, one buffer each ([the pictures' rows joined, hidden]), added to the visual rows after the first layers
    std::vector<host::Buffer> deep;
    if (maps > 0) {
      std::uint64_t total_rows = 0;
      for (const TextVisual& v : in.visuals) total_rows += static_cast<std::uint64_t>(v.rows) * v.cols;
      for (std::size_t k = 0; k < maps; ++k) {
        std::vector<float> joined;
        joined.reserve(static_cast<std::size_t>(total_rows * H));
        for (const TextVisual& v : in.visuals) joined.insert(joined.end(), v.deepstack[k].begin(), v.deepstack[k].end());
        Result<host::Buffer> buffer = make(total_rows * H * act_bytes());
        if (!buffer) return stage_error("deep-stack buffers", std::move(buffer).take_error());
        ZT_TRY_STAGE("upload the deep-stack maps", upload_into(buffer.value(), act, joined));
        deep.push_back(std::move(buffer).value());
      }
    }
    ZT_TRY_STAGE("upload the embedding", upload_into(*s.x, act, stored));
    rotation.valid = false;
    if (capture && std::any_of(keep.begin(), keep.end(), [](std::uint8_t k) { return k != 0; })) {
      ZT_TRY_STAGE("capture embedding", take(result.stages, "embed", *s.x, static_cast<std::uint64_t>(n) * H, act));
    }

    weights->will_need();
    for (std::uint32_t i = 0; i < dims.layers; ++i) {
      if (in.cancelled && in.cancelled()) {
        return make_error(Errc::Cancelled, strf("%s: cancelled before layer %u of %u", kLabel, i + 1, dims.layers));
      }
      const auto loading = std::chrono::steady_clock::now();
      if (Status st = load_layer(i); !st.ok()) return std::move(st).take_error();
      result.layer_load_seconds += seconds_since(loading);
      const auto running = std::chrono::steady_clock::now();
      if (Status st = run_layer(i, keep[i] != 0, result.stages); !st.ok()) return std::move(st).take_error();
      if (i < deep.size()) {
        // the engine's `_deepstack_process`: the layer's output rows of every picture plus the tower's map, one rounding in the activation type
        rotation.valid = false;
        std::uint64_t consumed = 0;
        for (const TextVisual& v : in.visuals) {
          const std::uint64_t tokens = static_cast<std::uint64_t>(v.rows) * v.cols;
          const std::uint64_t at = static_cast<std::uint64_t>(v.start) * H * act_bytes();
          Status added = run_op(op_desc(ZETHUS_OP_ADD, act, tokens, H), {{&*s.x, at}, {&deep[i], consumed * H * act_bytes()}, {&*s.x, at}});
          if (!added.ok()) return stage_error("deep-stack add", std::move(added).take_error());
          consumed += tokens;
        }
      }
      result.layer_run_seconds += seconds_since(running);
    }

    // the states are the last layer's output, with no final norm
    ZT_TRY_STAGE("synchronize", ctx->synchronize());
    std::vector<std::byte> bytes(static_cast<std::size_t>(static_cast<std::uint64_t>(n) * H * act_bytes()));
    ZT_TRY_STAGE("download the states", ctx->download(*s.x, 0, bytes));
    result.states = ltx25::detail::decode(act, bytes);
    if (pictured) result.tags = vision::token_tags(spans, n);
    result.seconds = seconds_since(started);
    return result;
  }

  Status give_back() {
    if (Status s = ctx->synchronize(); !s.ok()) return s;
    rotation.valid = false;
    set = LayerSet{};
    scratch = Scratch{};
    release_activation_scratch();
    dequant_q.reset();
    dequant_scale.reset();
    dequant_q_bytes = dequant_scale_bytes = 0;
    return {};
  }
};

H3TextEncoder::H3TextEncoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
H3TextEncoder::H3TextEncoder(H3TextEncoder&&) noexcept = default;
H3TextEncoder& H3TextEncoder::operator=(H3TextEncoder&&) noexcept = default;
H3TextEncoder::~H3TextEncoder() = default;

const TextDims& H3TextEncoder::dims() const noexcept { return impl_->dims; }
DType H3TextEncoder::activation() const noexcept { return impl_->act; }
WeightDecodeCounts H3TextEncoder::weight_decode_counts() const noexcept { return impl_->decoded; }

Result<TextResult> H3TextEncoder::run(const TextInputs& inputs, bool capture_stages, std::span<const std::uint32_t> capture_layers) {
  return impl_->run(inputs, capture_stages, capture_layers);
}

Status H3TextEncoder::release() { return impl_->give_back(); }

Result<H3TextEncoder> H3TextEncoder::create(host::Context& context, const TextDims& dims, DType activation, TextWeightSource& weights, BlockOptions options) {
  if (Status s = check_activation(activation); !s.ok()) return std::move(s).take_error();
  if (Status s = check_dims(dims); !s.ok()) return std::move(s).take_error();
  auto impl = std::make_unique<Impl>(context, dims, activation, std::move(options));
  impl->weights = &weights;
  return H3TextEncoder(std::move(impl));
}

Result<EncodedPrompt> encode_text_from_ids(host::Context& context, const std::filesystem::path& checkpoint, std::span<const std::int32_t> ids,
                                           const std::function<bool()>& cancelled, BlockOptions options) {
  const auto begun = std::chrono::steady_clock::now();
  Result<SafetensorsFile> file = SafetensorsFile::open(checkpoint);
  if (!file) return with_context(std::move(file).take_error(), strf("%s checkpoint '%s'", kLabel, path_to_utf8(checkpoint).c_str()));
  const std::filesystem::path config = checkpoint.parent_path() / "config.json";
  Result<TextDims> dims = read_text_dims(config, file.value());
  if (!dims) return with_context(std::move(dims).take_error(), strf("%s configuration '%s'", kLabel, path_to_utf8(config).c_str()));
  CheckpointTextSource source(file.value());
  Result<H3TextEncoder> encoder = H3TextEncoder::create(context, dims.value(), DType::BF16, source, std::move(options));
  if (!encoder) return std::move(encoder).take_error();
  TextInputs inputs;
  inputs.ids = ids;
  inputs.cancelled = cancelled;
  Result<TextResult> run = encoder->run(inputs);
  // the card is given back whatever the run did (the encoder's resident layers and scratch), before the file or the encoder go
  Status released = encoder->release();
  if (!run) return std::move(run).take_error();
  if (!released.ok()) return std::move(released).take_error();
  EncodedPrompt out;
  out.run = std::move(run).value();
  out.decoded = encoder->weight_decode_counts();
  out.seconds = seconds_since(begun);
  return out;
}

}  // namespace zethus::h3

#undef ZT_TRY_STAGE
