#include "zethus/models/wan22_checkpoint.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "zethus/models/wan22_weights.hpp"
#include "zethus/runtime/float_convert.hpp"

namespace zethus::models::wan22 {
namespace {

Status ask(const std::function<bool()>& cancel, std::string_view name) {
  if (cancel && cancel()) {
    return make_error(Errc::Cancelled, "Wan checkpoint: cancelled while loading '" + std::string(name) + "'");
  }
  return {};
}

Status block_config(const BlockConfig& config) {
  if (config.dim == 0 || config.dim > 5120 || config.num_heads == 0 ||
      config.dim % config.num_heads != 0 || config.head_dim() != 128 ||
      config.ffn_dim == 0 || config.ffn_dim > 13824 || !std::isfinite(config.eps) || config.eps <= 0) {
    return make_error(Errc::InvalidArgument, "Wan checkpoint: invalid BlockConfig (dim<=5120, head_dim=128, ffn_dim<=13824, finite positive eps)");
  }
  return {};
}

Status model_config(const ModelConfig& config) {
  if (auto status = block_config(config.block); !status) return status;
  if (config.frequency_dim == 0 || config.frequency_dim > 256 || config.frequency_dim % 2 != 0 ||
      config.text_dim == 0 || config.text_dim > 4096 || config.text_tokens == 0 || config.text_tokens > 512 ||
      config.blocks == 0 || config.blocks > 40) {
    return make_error(Errc::InvalidArgument, "Wan checkpoint: invalid ModelConfig (even frequency_dim<=256, text_dim<=4096, text_tokens<=512, blocks<=40)");
  }
  return {};
}

Status tensor(const SafetensorsIndex& index, const std::string& name, DType dtype,
              std::span<const std::uint64_t> shape, const std::function<bool()>& cancel) {
  if (auto status = ask(cancel, name); !status) return status;
  const auto* info = index.find(name);
  if (!info) return make_error(Errc::NotFound, "Wan checkpoint: missing tensor '" + name + "'");
  if (info->dtype != dtype) {
    return make_error(Errc::Unsupported, "Wan checkpoint: tensor '" + name + "' is " + dtype_name(info->dtype) +
                                       "; expected " + dtype_name(dtype));
  }
  if (info->rank != shape.size() || !std::equal(shape.begin(), shape.end(), info->dims.begin())) {
    return make_error(Errc::InvalidArgument, "Wan checkpoint: tensor '" + name + "' has an unexpected shape");
  }
  return {};
}

Status tensor(const SafetensorsIndex& index, const std::string& name, DType dtype,
              std::initializer_list<std::uint64_t> shape, const std::function<bool()>& cancel) {
  return tensor(index, name, dtype, std::span<const std::uint64_t>(shape.begin(), shape.size()), cancel);
}

Status absent(const SafetensorsIndex& index, const std::string& name, const std::function<bool()>& cancel) {
  if (auto status = ask(cancel, name); !status) return status;
  if (index.find(name)) return make_error(Errc::Unsupported, "Wan checkpoint: unsupported layout tensor '" + name + "'");
  return {};
}

struct ModelLinear {
  const char* stem;
  std::uint32_t out, in;
  DType dtype;
  std::vector<std::uint64_t> shape;
  LinearWeights ModelWeights::* member;
};

std::array<ModelLinear, 7> model_linears(const ModelConfig& config) {
  const auto dim = config.block.dim;
  return {{{"patch_embedding", dim, kInputChannels * 4, DType::F32, {dim, kInputChannels, 1, 2, 2}, &ModelWeights::patch},
           {"text_embedding.0", dim, config.text_dim, DType::BF16, {dim, config.text_dim}, &ModelWeights::text_in},
           {"text_embedding.2", dim, dim, DType::BF16, {dim, dim}, &ModelWeights::text_out},
           {"time_embedding.0", dim, config.frequency_dim, DType::F32, {dim, config.frequency_dim}, &ModelWeights::time_in},
           {"time_embedding.2", dim, dim, DType::F32, {dim, dim}, &ModelWeights::time_out},
           {"time_projection.1", 6 * dim, dim, DType::F32, {6 * dim, dim}, &ModelWeights::time_projection},
           {"head.head", 64, dim, DType::F32, {64, dim}, &ModelWeights::head}}};
}

struct BlockLinear {
  const char* suffix;
  std::uint32_t out, in;
  LinearWeights BlockWeights::* member;
};

std::array<BlockLinear, 10> block_linears(const BlockConfig& config) {
  const auto dim = config.dim;
  return {{{"self_attn.q", dim, dim, &BlockWeights::self_q},
           {"self_attn.k", dim, dim, &BlockWeights::self_k},
           {"self_attn.v", dim, dim, &BlockWeights::self_v},
           {"self_attn.o", dim, dim, &BlockWeights::self_o},
           {"cross_attn.q", dim, dim, &BlockWeights::cross_q},
           {"cross_attn.k", dim, dim, &BlockWeights::cross_k},
           {"cross_attn.v", dim, dim, &BlockWeights::cross_v},
           {"cross_attn.o", dim, dim, &BlockWeights::cross_o},
           {"ffn.0", config.ffn_dim, dim, &BlockWeights::ffn_up},
           {"ffn.2", dim, config.ffn_dim, &BlockWeights::ffn_down}}};
}

struct BlockNorm {
  const char* suffix;
  DType dtype;
  bool bias;
  NormWeights BlockWeights::* member;
};

constexpr std::array<BlockNorm, 5> block_norms{{
    {"self_attn.norm_q", DType::BF16, false, &BlockWeights::self_norm_q},
    {"self_attn.norm_k", DType::BF16, false, &BlockWeights::self_norm_k},
    {"cross_attn.norm_q", DType::BF16, false, &BlockWeights::cross_norm_q},
    {"cross_attn.norm_k", DType::BF16, false, &BlockWeights::cross_norm_k},
    {"norm3", DType::F32, true, &BlockWeights::norm3}}};

std::string block_prefix(std::uint32_t index) { return "blocks." + std::to_string(index) + "."; }

// Byte decoding uses memcpy, including narrow types: safetensors payloads need not be aligned.
// The exact dtype/shape was already validated for the ENTIRE requested scope before getting here.
Result<std::vector<float>> widen(std::span<const std::byte> bytes, DType dtype, std::size_t count,
                                 const std::string& name, const std::function<bool()>& cancel) {
  if (auto status = ask(cancel, name); !status) return std::move(status).take_error();
  std::vector<float> values(count);
  const auto width = dtype_size(dtype);
  for (std::size_t start = 0; start < count; start += kWeightBlockElements) {
    if (start != 0) {
      if (auto status = ask(cancel, name); !status) return std::move(status).take_error();
    }
    const auto end = start + std::min<std::size_t>(kWeightBlockElements, count - start);
    for (std::size_t i = start; i < end; ++i) {
      float value;
      if (dtype == DType::F32) {
        std::memcpy(&value, bytes.data() + i * width, sizeof value);
      } else {
        std::uint16_t bits;
        std::memcpy(&bits, bytes.data() + i * width, sizeof bits);
        value = bf16_to_f32(bits);
      }
      if (!std::isfinite(value)) {
        return make_error(Errc::Corrupt, "Wan checkpoint: tensor '" + name + "' contains a non-finite value");
      }
      values[i] = value;
    }
  }
  return values;
}

Result<std::vector<float>> read(const SafetensorsFile& file, const std::string& name,
                                const std::function<bool()>& cancel) {
  if (auto status = ask(cancel, name); !status) return std::move(status).take_error();
  const auto* info = file.index().find(name);  // guaranteed by the metadata preflight
  auto bytes = file.tensor_bytes(*info);
  if (!bytes) {
    auto error = std::move(bytes).take_error();
    error.message = "Wan checkpoint: tensor '" + name + "': " + error.message;
    return error;
  }
  return widen(*bytes, info->dtype, static_cast<std::size_t>(info->element_count), name, cancel);
}

Status assign(const SafetensorsFile& file, const std::string& name, std::vector<float>& destination,
              const std::function<bool()>& cancel) {
  auto values = read(file, name, cancel);
  if (!values) return std::move(values).take_error();
  destination = std::move(values).value();
  return {};
}

Result<LinearWeights> quanto(const SafetensorsFile& file, const std::string& stem,
                             const std::function<bool()>& cancel) {
  // Reject non-finite row scales/biases BEFORE the large dequant allocation. The existing generic
  // quanto reader accepts floats without a finite check; the typed checkpoint boundary is stricter.
  // Scalar scales are checked but deliberately never fed to dequantization or activation math.
  for (const char* suffix : {".weight._scale", ".bias", ".input_scale", ".output_scale"}) {
    auto values = read(file, stem + suffix, cancel);
    if (!values) return std::move(values).take_error();
  }
  if (auto status = ask(cancel, stem + ".weight._data"); !status) return std::move(status).take_error();
  // &cancel aliases a live synchronous caller argument; no pointer or callback escapes this call.
  auto decoded = load_quanto_linear(file, stem, DType::BF16, cancel ? &cancel : nullptr);
  if (!decoded) return std::move(decoded).take_error();
  auto values = widen(decoded->weight, DType::BF16,
                       static_cast<std::size_t>(decoded->out_features) * decoded->in_features,
                       stem + ".weight._data", cancel);
  if (!values) return std::move(values).take_error();
  LinearWeights weights;
  weights.out = decoded->out_features;
  weights.in = decoded->in_features;
  weights.weight = std::move(values).value();
  weights.bias = std::move(decoded->bias);
  return weights;
}

}  // namespace

Status validate_model_checkpoint(const SafetensorsIndex& index, const ModelConfig& config,
                                 const std::function<bool()>& cancel) {
  if (auto status = ask(cancel, "model"); !status) return status;
  if (auto status = model_config(config); !status) return status;
  for (const auto& binding : model_linears(config)) {
    const std::string stem(binding.stem);
    // Globals are known PLAIN layouts, never a fallback when a quanto pair is broken.
    for (const char* suffix : {".weight._data", ".weight._scale"}) {
      if (auto status = absent(index, stem + suffix, cancel); !status) return status;
    }
    if (auto status = tensor(index, stem + ".weight", binding.dtype, binding.shape, cancel); !status) return status;
    if (auto status = tensor(index, stem + ".bias", binding.dtype, {binding.out}, cancel); !status) return status;
  }
  return tensor(index, "head.modulation", DType::F32, {1, 2, config.block.dim}, cancel);
}

Status validate_block_checkpoint(const SafetensorsIndex& index, std::uint32_t block_index,
                                 const BlockConfig& config, const std::function<bool()>& cancel) {
  if (auto status = ask(cancel, "block"); !status) return status;
  if (auto status = block_config(config); !status) return status;
  if (block_index >= 40) return make_error(Errc::InvalidArgument, "Wan checkpoint: block index must be below 40");
  const auto prefix = block_prefix(block_index);
  for (const auto& binding : block_linears(config)) {
    const auto stem = prefix + binding.suffix;
    if (auto status = absent(index, stem + ".weight", cancel); !status) return status;
    if (auto status = tensor(index, stem + ".weight._data", DType::I8, {binding.out, binding.in}, cancel); !status) return status;
    if (auto status = tensor(index, stem + ".weight._scale", DType::BF16, {binding.out, 1}, cancel); !status) return status;
    if (auto status = tensor(index, stem + ".bias", DType::BF16, {binding.out}, cancel); !status) return status;
    if (auto status = tensor(index, stem + ".input_scale", DType::BF16, {}, cancel); !status) return status;
    if (auto status = tensor(index, stem + ".output_scale", DType::BF16, {}, cancel); !status) return status;
  }
  for (const auto& binding : block_norms) {
    const auto stem = prefix + binding.suffix;
    if (auto status = tensor(index, stem + ".weight", binding.dtype, {config.dim}, cancel); !status) return status;
    if (binding.bias) {
      if (auto status = tensor(index, stem + ".bias", binding.dtype, {config.dim}, cancel); !status) return status;
    } else {
      if (auto status = absent(index, stem + ".bias", cancel); !status) return status;
    }
  }
  for (const char* suffix : {"norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"}) {
    if (auto status = absent(index, prefix + suffix, cancel); !status) return status;
  }
  return tensor(index, prefix + "modulation", DType::BF16, {1, 6, config.dim}, cancel);
}

Result<ModelWeights> load_model_weights(const SafetensorsFile& file, const ModelConfig& config,
                                       const std::function<bool()>& cancel) {
  if (auto status = validate_model_checkpoint(file.index(), config, cancel); !status) return std::move(status).take_error();
  ModelWeights weights;
  for (const auto& binding : model_linears(config)) {
    auto& target = weights.*binding.member;
    target.out = binding.out;
    target.in = binding.in;
    const std::string stem(binding.stem);
    if (auto status = assign(file, stem + ".weight", target.weight, cancel); !status) return std::move(status).take_error();
    if (auto status = assign(file, stem + ".bias", target.bias, cancel); !status) return std::move(status).take_error();
  }
  if (auto status = assign(file, "head.modulation", weights.head_modulation, cancel); !status) return std::move(status).take_error();
  if (auto status = ask(cancel, "model"); !status) return std::move(status).take_error();
  return weights;
}

Result<BlockWeights> load_block_weights(const SafetensorsFile& file, std::uint32_t block_index,
                                       const BlockConfig& config, const std::function<bool()>& cancel) {
  if (auto status = validate_block_checkpoint(file.index(), block_index, config, cancel); !status) return std::move(status).take_error();
  const auto prefix = block_prefix(block_index);
  BlockWeights weights;
  for (const auto& binding : block_linears(config)) {
    auto values = quanto(file, prefix + binding.suffix, cancel);
    if (!values) return std::move(values).take_error();
    weights.*binding.member = std::move(values).value();
  }
  for (const auto& binding : block_norms) {
    auto& target = weights.*binding.member;
    const auto stem = prefix + binding.suffix;
    if (auto status = assign(file, stem + ".weight", target.weight, cancel); !status) return std::move(status).take_error();
    if (binding.bias) {
      if (auto status = assign(file, stem + ".bias", target.bias, cancel); !status) return std::move(status).take_error();
    }
  }
  if (auto status = assign(file, prefix + "modulation", weights.modulation, cancel); !status) return std::move(status).take_error();
  if (auto status = ask(cancel, prefix + "modulation"); !status) return std::move(status).take_error();
  return weights;
}

}  // namespace zethus::models::wan22
