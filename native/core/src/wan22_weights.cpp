#include "zethus/core/wan22_weights.hpp"

#include <array>
#include <cmath>
#include <cstring>
#include <string>
#include <utility>

#include "zethus/models/wan22_checkpoint.hpp"
#include "zethus/runtime/float_convert.hpp"

namespace zethus::wan22 {
namespace {

constexpr std::array<const char*, 10> linear_names{
    "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
    "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o", "ffn.0", "ffn.2"};
constexpr std::array<const char*, 7> parameter_names{
    "self_attn.norm_q.weight", "self_attn.norm_k.weight", "norm3.weight", "norm3.bias",
    "cross_attn.norm_q.weight", "cross_attn.norm_k.weight", "modulation"};

Status ask(const std::function<bool()>& cancel, const std::string& name) {
  if (cancel && cancel())
    return make_error(Errc::Cancelled, "Wan mapped quanto: cancelled before '" + name + "'");
  return {};
}

Result<std::span<const std::byte>> read_bytes(const SafetensorsFile& file, const std::string& name,
                                             const std::function<bool()>& cancel) {
  if (auto status = ask(cancel, name); !status) return std::move(status).take_error();
  const auto* info = file.index().find(name);
  if (!info) return make_error(Errc::NotFound, "Wan mapped quanto: missing tensor '" + name + "'");
  auto bytes = file.tensor_bytes(*info);
  if (!bytes) {
    auto error = std::move(bytes).take_error();
    error.message = "Wan mapped quanto: tensor '" + name + "': " + error.message;
    return error;
  }
  return bytes;
}

Result<float> decode(const std::byte* bytes, DType dtype, const std::string& name) {
  float value;
  if (dtype == DType::F32) {
    std::memcpy(&value, bytes, sizeof value);
  } else {
    std::uint16_t bits;
    std::memcpy(&bits, bytes, sizeof bits);
    value = bf16_to_f32(bits);
  }
  if (!std::isfinite(value))
    return make_error(Errc::Corrupt, "Wan mapped quanto: tensor '" + name + "' contains a non-finite value");
  return value;
}

Status read_floats(const SafetensorsFile& file, const std::string& name, std::vector<float>& destination,
                   const std::function<bool()>& cancel, bool row_scale = false) {
  auto bytes = read_bytes(file, name, cancel);
  if (!bytes) return std::move(bytes).take_error();
  const auto* info = file.index().find(name);
  destination.resize(static_cast<std::size_t>(info->element_count));
  const auto width = dtype_size(info->dtype);
  for (std::size_t i = 0; i < destination.size(); ++i) {
    auto value = decode(bytes->data() + i * width, info->dtype, name);
    if (!value) return std::move(value).take_error();
    if (row_scale && std::abs(*value) > 0x1.fep127f / 128.0f)
      return make_error(Errc::Corrupt, "Wan mapped quanto: tensor '" + name + "' has a row scale that can overflow BF16 weights");
    destination[i] = *value;
  }
  return {};
}

Status validate_scalar(const SafetensorsFile& file, const std::string& name,
                       const std::function<bool()>& cancel) {
  auto bytes = read_bytes(file, name, cancel);
  if (!bytes) return std::move(bytes).take_error();
  auto value = decode(bytes->data(), DType::BF16, name);
  if (!value) return std::move(value).take_error();
  return {};
}

}

Result<MappedQuantoBlock> MappedQuantoBlock::open(const SafetensorsFile& file, std::uint32_t block_index,
                                                  models::wan22::BlockConfig config,
                                                  const std::function<bool()>& cancel) {
  if (auto status = models::wan22::validate_block_checkpoint(file.index(), block_index, config, cancel); !status)
    return std::move(status).take_error();

  MappedQuantoBlock block;
  const auto prefix = "blocks." + std::to_string(block_index) + ".";
  for (std::size_t i = 0; i < block.linears_.size(); ++i) {
    auto& linear = block.linears_[i];
    linear.out = i == 8 ? config.ffn_dim : config.dim;
    linear.in = i == 9 ? config.ffn_dim : config.dim;
    const auto stem = prefix + linear_names[i];
    auto bytes = read_bytes(file, stem + ".weight._data", cancel);
    if (!bytes) return std::move(bytes).take_error();
    linear.data = {reinterpret_cast<const std::int8_t*>(bytes->data()), bytes->size()};
    if (auto status = read_floats(file, stem + ".weight._scale", linear.scale, cancel, true); !status)
      return std::move(status).take_error();
    if (auto status = read_floats(file, stem + ".bias", linear.bias, cancel); !status)
      return std::move(status).take_error();
    for (const char* suffix : {".input_scale", ".output_scale"}) {
      if (auto status = validate_scalar(file, stem + suffix, cancel); !status)
        return std::move(status).take_error();
    }
  }
  for (std::size_t i = 0; i < block.parameters_.size(); ++i) {
    if (auto status = read_floats(file, prefix + parameter_names[i], block.parameters_[i], cancel); !status)
      return std::move(status).take_error();
  }
  if (auto status = ask(cancel, prefix + "block publication"); !status) return std::move(status).take_error();
  return block;
}

QuantoBlockView MappedQuantoBlock::view() const noexcept {
  QuantoBlockView result;
  for (std::size_t i = 0; i < linears_.size(); ++i) {
    const auto& linear = linears_[i];
    result.linears[i] = {linear.out, linear.in, linear.data, linear.scale, linear.bias};
  }
  for (std::size_t i = 0; i < parameters_.size(); ++i) result.parameters[i] = parameters_[i];
  return result;
}

}
