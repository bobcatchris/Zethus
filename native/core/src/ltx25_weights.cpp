#include "zethus/core/ltx25_weights.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <thread>
#include <utility>

#include "ltx25_device.hpp"
#include "ltx25_weight_load.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/formats/nvfp4.hpp"
#include "zethus/formats/w4a8.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::ltx25 {
namespace {

constexpr std::array<const char*, kLinearSlotCount> kLinearNames = {
    "attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0", "attn1.to_gate_logits", "attn2.to_q",
    "attn2.to_k", "attn2.to_v", "attn2.to_out.0", "attn2.to_gate_logits", "ff.net.0.proj", "ff.net.2",
};

constexpr std::array<const char*, kVectorSlotCount> kVectorNames = {
    "attn1.q_norm.weight", "attn1.k_norm.weight", "attn2.q_norm.weight",
    "attn2.k_norm.weight", "scale_shift_table",   "prompt_scale_shift_table",
};

// A layer that does not fit 32-bit extents, or whose float32 copy would not fit comfortably in memory, is
// not a layer of this model; refusing it keeps a hostile header from asking for gigabytes.
constexpr std::uint64_t kMaxLayerElements = std::uint64_t{1} << 31;

bool is_power_of_four(std::uint64_t v) noexcept {
  return v >= 4 && std::has_single_bit(v) && (std::countr_zero(v) % 2) == 0;
}

constexpr std::uint32_t kMaxRotationGroup = 1024;

std::string quoted(const std::string& key) { return "'" + key + "'"; }

// ------------------------------------------------------------------------------------------ tensor access

class Reader {
 public:
  explicit Reader(const SafetensorsFile& file) : file_(file) {}

  const TensorInfo* find(const std::string& key) const { return file_.index().find(key); }

  Result<const TensorInfo*> need(const std::string& key) const {
    const TensorInfo* info = find(key);
    if (info == nullptr) return make_error(Errc::NotFound, strf("the checkpoint has no tensor %s", quoted(key).c_str()));
    return info;
  }

  // Float32, BF16 and F16 tensors decoded to float32.
  Result<std::vector<float>> floats(const std::string& key, const TensorInfo& info) const {
    if (info.dtype != DType::F32 && info.dtype != DType::BF16 && info.dtype != DType::F16) {
      return make_error(Errc::Unsupported, strf("tensor %s is %s; the block loader reads F32, BF16 and F16", quoted(key).c_str(),
                                                dtype_name(info.dtype)));
    }
    if (info.element_count > kMaxLayerElements) {
      return make_error(Errc::LimitExceeded, strf("tensor %s has %llu elements, more than a block layer may have", quoted(key).c_str(),
                                                  static_cast<unsigned long long>(info.element_count)));
    }
    Result<std::span<const std::byte>> raw = file_.tensor_bytes(info);
    if (!raw) return std::move(raw).take_error();
    const std::byte* src = raw.value().data();
    std::vector<float> out(static_cast<std::size_t>(info.element_count));
    // Z-351b: in slices of about weight_block_elements() values, asking the cancel in scope (ltx25_weight_load.hpp; none: no ask) between them. The
    // distilled model's head layers are BF16 (adaln_single.linear is 36,864 x 4,096, 604 MB as float32): this is the read B2c's cold load waited out.
    // The conversion of each value is the one it always was; a slice is a run of them.
    const std::size_t slice = static_cast<std::size_t>(std::max<std::uint64_t>(1, detail::weight_block_elements()));
    for (std::size_t at = 0; at < out.size(); at += slice) {
      if (at != 0) {
        if (Status asked = detail::ask_decode(); !asked.ok()) return std::move(asked).take_error();
      }
      const std::size_t end = std::min(out.size(), at + slice);
      switch (info.dtype) {
        case DType::F32: std::memcpy(out.data() + at, src + at * sizeof(float), (end - at) * sizeof(float)); break;
        case DType::BF16:
          for (std::size_t i = at; i < end; ++i) {
            std::uint16_t h;
            std::memcpy(&h, src + 2 * i, sizeof h);
            out[i] = bf16_to_f32(h);
          }
          break;
        default:
          for (std::size_t i = at; i < end; ++i) {
            std::uint16_t h;
            std::memcpy(&h, src + 2 * i, sizeof h);
            out[i] = f16_to_f32(h);
          }
          break;
      }
    }
    return out;
  }

  Result<std::span<const std::byte>> bytes(const TensorInfo& info) const { return file_.tensor_bytes(info); }

 private:
  const SafetensorsFile& file_;
};

Status expect_shape(const std::string& key, const TensorInfo& info, std::initializer_list<std::uint64_t> shape) {
  bool same = info.rank == shape.size();
  if (same) {
    std::uint32_t i = 0;
    for (const std::uint64_t d : shape) same = same && info.dims[i++] == d;
  }
  if (same) return {};
  std::string want;
  for (const std::uint64_t d : shape) want += (want.empty() ? "" : ", ") + std::to_string(d);
  std::string have;
  for (std::uint32_t i = 0; i < info.rank; ++i) have += (have.empty() ? "" : ", ") + std::to_string(info.dims[i]);
  return make_error(Errc::InvalidArgument, strf("tensor %s has shape [%s], expected [%s]", quoted(key).c_str(), have.c_str(), want.c_str()));
}

}  // namespace

const char* linear_slot_name(LinearSlot slot) noexcept {
  const auto index = static_cast<std::size_t>(slot);
  return index < kLinearNames.size() ? kLinearNames[index] : "?";
}

const char* vector_slot_name(VectorSlot slot) noexcept {
  const auto index = static_cast<std::size_t>(slot);
  return index < kVectorNames.size() ? kVectorNames[index] : "?";
}

// ---------------------------------------------------------------------------------------------- ConvRot

namespace {

// The ConvRot fields of a quantization record (the int8 one and the W4A8 one carry the same two): `convrot` must be true, `convrot_groupsize` defaults to 256.
Result<ConvRotConfig> convrot_fields(const json::Value& root, bool allow_absent_convrot = false) {
  const json::Value* convrot = root.find("convrot");
  if (convrot == nullptr) {
    // convrot_w4a4 records omit the flag (the format is ConvRot by definition), as do some W4A8 exports.
    if (allow_absent_convrot) {
      ConvRotConfig config;
      config.group_size = 256;
      if (const json::Value* group = root.find("convrot_groupsize")) {
        if (!group->is_number() || !group->as_number().integral || !group->as_number().fits_u64) {
          return make_error(Errc::Corrupt, "the field 'convrot_groupsize' is not a non-negative integer");
        }
        const std::uint64_t value = group->as_number().u64;
        if (!is_power_of_four(value) || value > kMaxRotationGroup) {
          return make_error(Errc::Unsupported, strf("ConvRot group size %llu is not supported (a power of four from 4 to %u)",
                                                    static_cast<unsigned long long>(value), kMaxRotationGroup));
        }
        config.group_size = static_cast<std::uint32_t>(value);
      }
      return config;
    }
    return make_error(Errc::Unsupported, "a quantized weight without a ConvRot rotation is not supported ('convrot' is absent)");
  }
  if (!convrot->is_bool()) return make_error(Errc::Corrupt, "the field 'convrot' is not a boolean");
  if (!convrot->as_bool()) {
    return make_error(Errc::Unsupported, "a quantized weight without a ConvRot rotation is not supported ('convrot' is false)");
  }

  ConvRotConfig config;
  config.group_size = 256;
  if (const json::Value* group = root.find("convrot_groupsize")) {
    if (!group->is_number() || !group->as_number().integral || !group->as_number().fits_u64) {
      return make_error(Errc::Corrupt, "the field 'convrot_groupsize' is not a non-negative integer");
    }
    const std::uint64_t value = group->as_number().u64;
    if (!is_power_of_four(value) || value > kMaxRotationGroup) {
      return make_error(Errc::Unsupported, strf("ConvRot group size %llu is not supported (a power of four from 4 to %u)",
                                                static_cast<unsigned long long>(value), kMaxRotationGroup));
    }
    config.group_size = static_cast<std::uint32_t>(value);
  }
  return config;
}

}  // namespace

Result<ConvRotConfig> parse_convrot_config(std::string_view json_text) {
  Result<json::Value> parsed = json::parse(json_text);
  if (!parsed) {
    return make_error(Errc::Corrupt, "the quantization record is not valid JSON: " + parsed.error().message);
  }
  const json::Value& root = parsed.value();
  if (!root.is_object()) return make_error(Errc::Corrupt, "the quantization record is not a JSON object");

  const json::Value* format = root.find("format");
  if (format == nullptr || !format->is_string()) {
    return make_error(Errc::Corrupt, "the quantization record has no string field 'format'");
  }
  ConvRotConfig fmt;
  if (format->as_string() == "convrot_w4a4") {
    fmt.nibble_int4 = true;
  } else if (format->as_string() != "int8_tensorwise") {
    return make_error(Errc::Unsupported,
                      strf("quantization format '%s' is not supported (int8_tensorwise or convrot_w4a4)", format->as_string().c_str()));
  }

  Result<ConvRotConfig> fields = convrot_fields(root, fmt.nibble_int4);
  if (!fields) return fields;
  fields.value().nibble_int4 = fmt.nibble_int4;
  return fields;
}

Result<std::vector<float>> regular_hadamard(std::uint32_t group_size) {
  if (!is_power_of_four(group_size) || group_size > kMaxRotationGroup) {
    return make_error(Errc::InvalidArgument, strf("a Hadamard group must be a power of four from 4 to %u, not %u", kMaxRotationGroup,
                                                  group_size));
  }
  constexpr int h4[16] = {1, 1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1, 1};
  std::vector<int> current(h4, h4 + 16);
  std::size_t size = 4;
  int levels = 1;
  while (size < group_size) {
    const std::size_t next = size * 4;
    std::vector<int> grown(next * next);
    for (std::size_t i = 0; i < size; ++i) {
      for (std::size_t j = 0; j < size; ++j) {
        for (std::size_t k = 0; k < 4; ++k) {
          for (std::size_t l = 0; l < 4; ++l) grown[(i * 4 + k) * next + (j * 4 + l)] = current[i * size + j] * h4[k * 4 + l];
        }
      }
    }
    current = std::move(grown);
    size = next;
    ++levels;
  }
  // group^(-1/2) = 2^-levels exactly, so no entry is rounded.
  const float scale = std::ldexp(1.0F, -levels);
  std::vector<float> out(current.size());
  for (std::size_t i = 0; i < current.size(); ++i) out[i] = static_cast<float>(current[i]) * scale;
  return out;
}

// ---------------------------------------------------------------------------------- the checkpoint source

const char* stream_name(Stream stream) noexcept { return stream == Stream::Audio ? "audio" : "video"; }

const char* stream_prefix(Stream stream) noexcept { return stream == Stream::Audio ? "audio_" : ""; }

CheckpointBlockSource::CheckpointBlockSource(const SafetensorsFile& file, std::uint32_t block_index, Stream stream)
    : file_(file), prefix_("model.diffusion_model.transformer_blocks." + std::to_string(block_index) + "."), stream_(stream) {}

CheckpointBlockSource::CheckpointBlockSource(const SafetensorsFile& file, std::string key_prefix, Stream stream)
    : file_(file), prefix_(std::move(key_prefix)), stream_(stream) {}

Result<LinearWeights> CheckpointBlockSource::linear(LinearSlot slot) {
  return read_linear(file_, prefix_ + stream_prefix(stream_) + linear_slot_name(slot));
}

Result<EncodedLinear> CheckpointBlockSource::linear_encoded(LinearSlot slot, DType storage) {
  return read_linear_encoded(file_, prefix_ + stream_prefix(stream_) + linear_slot_name(slot), storage);
}

Result<QuantizedLinear> CheckpointBlockSource::linear_quantized(LinearSlot slot) {
  return read_linear_quantized(file_, prefix_ + stream_prefix(stream_) + linear_slot_name(slot));
}

Result<Nvfp4Linear> CheckpointBlockSource::linear_nvfp4(LinearSlot slot) {
  return read_linear_nvfp4(file_, prefix_ + stream_prefix(stream_) + linear_slot_name(slot));
}

Result<W4a8Linear> CheckpointBlockSource::linear_w4a8(LinearSlot slot) {
  return read_linear_w4a8(file_, prefix_ + stream_prefix(stream_) + linear_slot_name(slot));
}

Result<EncodedLinear> BlockWeightSource::linear_encoded(LinearSlot slot, DType storage) {
  Result<LinearWeights> layer = linear(slot);
  if (!layer) return std::move(layer).take_error();
  return encode_linear_weights(layer.value(), storage);
}

Result<QuantizedLinear> BlockWeightSource::linear_quantized(LinearSlot) {
  return make_error(Errc::Unsupported, "this weight source supplies decoded values only");
}

Result<BlockQuantLinear> BlockWeightSource::linear_blockquant(LinearSlot) {
  return make_error(Errc::Unsupported, "this weight source supplies decoded values only");
}

Result<Nvfp4Linear> BlockWeightSource::linear_nvfp4(LinearSlot) {
  return make_error(Errc::Unsupported, "this weight source supplies decoded values only");
}

Result<W4a8Linear> BlockWeightSource::linear_w4a8(LinearSlot) {
  return make_error(Errc::Unsupported, "this weight source supplies decoded values only");
}

Result<std::vector<LowRankFactors>> BlockWeightSource::adapters(LinearSlot) { return std::vector<LowRankFactors>{}; }

Result<EncodedLinear> encode_linear_weights(const LinearWeights& w, DType storage) {
  if (storage != DType::F32 && storage != DType::BF16 && storage != DType::F16) {
    return make_error(Errc::Unsupported, strf("a layer is stored as F32, BF16 or F16, not %s", dtype_name(storage)));
  }
  EncodedLinear out;
  out.out_features = w.out_features;
  out.in_features = w.in_features;
  out.rotation_group = w.rotation_group;
  out.storage = storage;
  out.bias = w.bias;
  const std::vector<std::byte> bytes = detail::encode(storage, w.weight);
  out.weight_bytes = bytes.size();
  out.weight.reset(new std::byte[bytes.size()]);
  std::memcpy(out.weight.get(), bytes.data(), bytes.size());
  return out;
}

Result<std::vector<float>> CheckpointBlockSource::vector(VectorSlot slot) {
  return read_vector(file_, prefix_ + stream_prefix(stream_) + vector_slot_name(slot));
}

namespace {

// Worker threads for the decode of one layer: ZETHUS_DECODE_THREADS pins the count (a diagnostic: the bytes do not depend on it),
// otherwise the hardware's, up to 16; never more than one per ~1M weights, so a small layer does not pay for threads it cannot use.
unsigned decode_workers(std::uint64_t elements) {
  static const unsigned configured = [] {
    if (const char* text = std::getenv("ZETHUS_DECODE_THREADS")) {
      char* end = nullptr;
      const unsigned long value = std::strtoul(text, &end, 10);
      if (end != text && value >= 1 && value <= 256) return static_cast<unsigned>(value);
    }
    const unsigned hardware = std::thread::hardware_concurrency();
    return std::clamp(hardware == 0 ? 1u : hardware, 1u, 16u);
  }();
  const std::uint64_t by_size = std::max<std::uint64_t>(elements >> 20, 1);
  return static_cast<unsigned>(std::min<std::uint64_t>(configured, by_size));
}

// Rows [row_begin, row_end) of  float32(int8) * float32(row scale)  stored as `storage` (one rounding to nearest even for the narrow
// types: the same product and the same rounding as decoding to float32 first and encoding after).
void dequantize_rows(const std::int8_t* q, const float* scales, std::size_t cols, DType storage, std::byte* dst, std::size_t row_begin,
                     std::size_t row_end) {
  for (std::size_t row = row_begin; row < row_end; ++row) {
    const float s = scales[row];
    const std::int8_t* src = q + row * cols;
    if (storage == DType::F32) {
      float* out = reinterpret_cast<float*>(dst) + row * cols;
      for (std::size_t col = 0; col < cols; ++col) out[col] = static_cast<float>(src[col]) * s;
    } else if (storage == DType::BF16) {
      std::uint16_t* out = reinterpret_cast<std::uint16_t*>(dst) + row * cols;
      for (std::size_t col = 0; col < cols; ++col) out[col] = f32_to_bf16(static_cast<float>(src[col]) * s);
    } else {
      std::uint16_t* out = reinterpret_cast<std::uint16_t*>(dst) + row * cols;
      for (std::size_t col = 0; col < cols; ++col) out[col] = f32_to_f16(static_cast<float>(src[col]) * s);
    }
  }
}

// The rows of a layer split between this thread and helpers; a thread that cannot be started leaves its rows to this one.
void dequantize_parallel(const std::int8_t* q, const float* scales, std::size_t rows, std::size_t cols, DType storage, std::byte* dst) {
  const unsigned workers = decode_workers(static_cast<std::uint64_t>(rows) * cols);
  if (workers <= 1 || rows < 2) {
    dequantize_rows(q, scales, cols, storage, dst, 0, rows);
    return;
  }
  const std::size_t per = (rows + workers - 1) / workers;
  std::vector<std::thread> helpers;
  helpers.reserve(workers - 1);
  for (unsigned t = 1; t < workers; ++t) {
    const std::size_t begin = std::min(rows, static_cast<std::size_t>(t) * per);
    const std::size_t end = std::min(rows, begin + per);
    if (begin >= end) break;
    try {
      helpers.emplace_back(dequantize_rows, q, scales, cols, storage, dst, begin, end);
    } catch (...) {
      dequantize_rows(q, scales, cols, storage, dst, begin, end);
    }
  }
  dequantize_rows(q, scales, cols, storage, dst, 0, std::min(rows, per));
  for (std::thread& helper : helpers) helper.join();
}

// Rows [row_begin, row_end) of float32(fp8) * float32(scale) stored as `storage`: one per-tensor scale, no rotation, one
// rounding to nearest even for the narrow types (the same product and rounding as decoding to float32 first and encoding after).
// `decode` is e4m3_to_f32 or e5m2_to_f32, chosen once for the layer; the product is the one the engine's W8A16 kernel forms.
void dequantize_fp8_rows(const std::uint8_t* q, float scale, float (*decode)(std::uint8_t) noexcept, std::size_t cols, DType storage,
                         std::byte* dst, std::size_t row_begin, std::size_t row_end) {
  for (std::size_t row = row_begin; row < row_end; ++row) {
    const std::uint8_t* src = q + row * cols;
    if (storage == DType::F32) {
      float* out = reinterpret_cast<float*>(dst) + row * cols;
      for (std::size_t col = 0; col < cols; ++col) out[col] = decode(src[col]) * scale;
    } else if (storage == DType::BF16) {
      std::uint16_t* out = reinterpret_cast<std::uint16_t*>(dst) + row * cols;
      for (std::size_t col = 0; col < cols; ++col) out[col] = f32_to_bf16(decode(src[col]) * scale);
    } else {
      std::uint16_t* out = reinterpret_cast<std::uint16_t*>(dst) + row * cols;
      for (std::size_t col = 0; col < cols; ++col) out[col] = f32_to_f16(decode(src[col]) * scale);
    }
  }
}

// The rows of an FP8 layer split between this thread and helpers; a thread that cannot be started leaves its rows to this one.
void dequantize_fp8_parallel(const std::uint8_t* q, float scale, float (*decode)(std::uint8_t) noexcept, std::size_t rows, std::size_t cols,
                             DType storage, std::byte* dst) {
  const unsigned workers = decode_workers(static_cast<std::uint64_t>(rows) * cols);
  if (workers <= 1 || rows < 2) {
    dequantize_fp8_rows(q, scale, decode, cols, storage, dst, 0, rows);
    return;
  }
  const std::size_t per = (rows + workers - 1) / workers;
  std::vector<std::thread> helpers;
  helpers.reserve(workers - 1);
  for (unsigned t = 1; t < workers; ++t) {
    const std::size_t begin = std::min(rows, static_cast<std::size_t>(t) * per);
    const std::size_t end = std::min(rows, begin + per);
    if (begin >= end) break;
    try {
      helpers.emplace_back(dequantize_fp8_rows, q, scale, decode, cols, storage, dst, begin, end);
    } catch (...) {
      dequantize_fp8_rows(q, scale, decode, cols, storage, dst, begin, end);
    }
  }
  dequantize_fp8_rows(q, scale, decode, cols, storage, dst, 0, std::min(rows, per));
  for (std::thread& helper : helpers) helper.join();
}

// The quantization record of a U8 weight: {"format": "nvfp4"} is the one format read here.
Status check_nvfp4_record(const std::string& record_key, std::string_view text) {
  Result<json::Value> parsed = json::parse(text);
  if (!parsed) return make_error(Errc::Corrupt, quoted(record_key) + ": the quantization record is not valid JSON: " + parsed.error().message);
  if (!parsed->is_object()) return make_error(Errc::Corrupt, quoted(record_key) + ": the quantization record is not a JSON object");
  const json::Value* format = parsed->find("format");
  if (format == nullptr || !format->is_string()) {
    return make_error(Errc::Corrupt, quoted(record_key) + ": the quantization record has no string field 'format'");
  }
  if (format->as_string() != "nvfp4") {
    return make_error(Errc::Unsupported, strf("%s: quantization format '%s' on a packed U8 weight is not supported (only nvfp4)",
                                              quoted(record_key).c_str(), format->as_string().c_str()));
  }
  return {};
}

// A whole NVFP4 layer into `dst` (row-major `output` values), across the cores, in slices of about weight_block_elements() weights when a cancel
// is in scope (the rows are independent, so the bytes are those of the one call).
Status decode_nvfp4_layer(const nvfp4::Layer& layer, nvfp4::Output output, std::byte* dst) {
  const std::size_t value_bytes = output == nvfp4::Output::F32 ? sizeof(float) : sizeof(std::uint16_t);
  const std::size_t row_bytes = static_cast<std::size_t>(layer.in_features) * value_bytes;
  const std::uint32_t slice_rows =
      detail::current_decode_cancel.cancel == nullptr
          ? layer.out_features
          : static_cast<std::uint32_t>(std::min<std::uint64_t>(layer.out_features, detail::rows_per_block(layer.in_features, detail::weight_block_elements())));
  for (std::uint32_t row = 0; row < layer.out_features; row += slice_rows) {
    if (row != 0) {
      if (Status asked = detail::ask_decode(); !asked.ok()) return asked;
    }
    const std::uint32_t count = std::min<std::uint32_t>(slice_rows, layer.out_features - row);
    std::byte* base = dst + static_cast<std::size_t>(row) * row_bytes;
    const unsigned workers = decode_workers(static_cast<std::uint64_t>(count) * layer.in_features);
    if (workers <= 1 || count < 2) {
      if (Status s = nvfp4::decode_rows(layer, row, row + count, output, base); !s.ok()) return s;
      continue;
    }
    const std::uint32_t per = (count + workers - 1) / workers;
    std::vector<std::thread> helpers;
    helpers.reserve(workers - 1);
    for (unsigned t = 1; t < workers; ++t) {
      const std::uint32_t begin = std::min(count, t * per);
      const std::uint32_t end = std::min(count, begin + per);
      if (begin >= end) break;
      auto run = [&layer, output, base, row_bytes, row, begin, end] {
        (void)nvfp4::decode_rows(layer, row + begin, row + end, output, base + static_cast<std::size_t>(begin) * row_bytes);
      };
      try {
        helpers.emplace_back(run);
      } catch (...) {
        run();  // a thread that cannot be started leaves its rows to this one
      }
    }
    const Status first = nvfp4::decode_rows(layer, row, row + std::min(count, per), output, base);
    for (std::thread& helper : helpers) helper.join();
    if (!first.ok()) return first;
  }
  return {};
}

// The rows of an int8 ConvRot layer (the checkpoint's own, or a W4A8 layer's decoded ones) formed as the caller asked: left as they are (`view`: a device
// that decodes for itself, DEQUANT_INT8), dequantized straight into `storage`, or dequantized to float32 in `out.weight`: float32(int8) * float32(scale),
// one float32 product, as the engine forms it.
Status emit_int8_rows(const std::int8_t* q, std::uint64_t element_count, std::vector<float> scales, QuantizedLinear* view, const std::optional<DType>& storage,
                      LinearWeights& out, EncodedLinear& encoded) {
  if (view != nullptr) {
    // A device that decodes for itself (DEQUANT_INT8): the rows stay where they are, in the mapped file.
    view->q = std::span<const std::int8_t>(q, static_cast<std::size_t>(element_count));
    view->scale = std::move(scales);
  } else if (storage) {
    // Straight into the storage type, across the cores: no float32 copy of the layer, no clearing pass, no second conversion pass.
    encoded.weight_bytes = element_count * dtype_size(*storage);
    encoded.weight.reset(new std::byte[static_cast<std::size_t>(encoded.weight_bytes)]);
    // Z-351b: with a cancel in scope (ltx25_weight_load.hpp) the rows go in slices of about weight_block_elements() weights, asking it between
    // them; the rows are independent, so the bytes are those of the one call. No cancel in scope: the one call.
    if (detail::current_decode_cancel.cancel == nullptr) {
      dequantize_parallel(q, scales.data(), out.out_features, out.in_features, *storage, encoded.weight.get());
    } else {
      const std::size_t slice_rows = static_cast<std::size_t>(detail::rows_per_block(out.in_features, detail::weight_block_elements()));
      const std::size_t row_bytes = static_cast<std::size_t>(out.in_features) * dtype_size(*storage);
      for (std::size_t row = 0; row < out.out_features; row += slice_rows) {
        if (row != 0) {
          if (Status asked = detail::ask_decode(); !asked.ok()) return asked;
        }
        const std::size_t count = std::min<std::size_t>(slice_rows, out.out_features - row);
        dequantize_parallel(q + row * out.in_features, scales.data() + row, count, out.in_features, *storage,
                            encoded.weight.get() + row * row_bytes);
      }
    }
  } else {
    out.weight.resize(static_cast<std::size_t>(element_count));
    // Z-351b: the cancel in scope (none: no ask) is asked every `slice_rows` rows, the loop below unchanged.
    const std::uint64_t slice_rows = detail::rows_per_block(out.in_features, detail::weight_block_elements());
    for (std::size_t row = 0; row < out.out_features; ++row) {
      if (row != 0 && row % slice_rows == 0) {
        if (Status asked = detail::ask_decode(); !asked.ok()) return asked;
      }
      const float s = scales[row];
      const std::int8_t* src = q + row * out.in_features;
      float* dst = out.weight.data() + row * out.in_features;
      for (std::size_t col = 0; col < out.in_features; ++col) dst[col] = static_cast<float>(src[col]) * s;
    }
  }
  return {};
}

// The quantization record of an I8 weight that is a W4A8 layer: {"format": "asym_w4a8_int8", "group_size": 16, "convrot": true, "convrot_groupsize": 256}.
// ComfyUI exports write it in one of two places: as the layer's own U8 tensor "<stem>.comfy_quant" (the Ref2VA file), or as the entry for the layer in the file's header
// metadata "_quantization_metadata" ({"layers": {"<stem>": {...}}}, the FL2VA file, whose layers have no tensor of their own for it).
bool value_names_w4a8(const json::Value& record) {
  if (!record.is_object()) return false;
  const json::Value* format = record.find("format");
  return format != nullptr && format->is_string() && format->as_string() == "asym_w4a8_int8";
}

struct W4a8Record {
  json::Value value;
  std::string where;  // quoted, for the messages: the tensor's name, or the metadata entry's
};

// The W4A8 record of the layer `stem`, where it is written; nothing where the layer has no such record (a record that cannot be read at all, or that names another format, is the
// other branches' to report). A layer's own tensor wins over the file's metadata.
std::optional<W4a8Record> find_w4a8_record(const Reader& reader, const SafetensorsFile& file, const std::string& stem, const TensorInfo* tensor, const std::string& tensor_key) {
  if (tensor != nullptr) {
    if (tensor->dtype != DType::U8 || tensor->rank != 1 || tensor->element_count == 0 || tensor->element_count > 4096) return std::nullopt;
    Result<std::span<const std::byte>> bytes = reader.bytes(*tensor);
    if (!bytes) return std::nullopt;
    Result<json::Value> parsed = json::parse(std::string_view(reinterpret_cast<const char*>(bytes.value().data()), bytes.value().size()));
    if (!parsed || !value_names_w4a8(parsed.value())) return std::nullopt;
    return W4a8Record{parsed.value(), quoted(tensor_key)};
  }
  const std::string* text = file.index().find_metadata("_quantization_metadata");
  if (text == nullptr) return std::nullopt;
  Result<json::Value> parsed = json::parse(*text);
  if (!parsed || !parsed->is_object()) return std::nullopt;
  const json::Value* layers = parsed->find("layers");
  if (layers == nullptr || !layers->is_object()) return std::nullopt;
  const json::Value* entry = layers->find(stem);
  if (entry == nullptr || !value_names_w4a8(*entry)) return std::nullopt;
  return W4a8Record{*entry, "the entry " + quoted(stem) + " of " + quoted("_quantization_metadata")};
}

// The ConvRot group of a W4A8 record, after the checks of its other fields: the format's group is 16 (zethus/formats/w4a8.hpp) and the input is rotated.
Result<std::uint32_t> w4a8_record_rotation(const W4a8Record& record) {
  if (const json::Value* group = record.value.find("group_size")) {
    if (!group->is_number() || !group->as_number().integral || !group->as_number().fits_u64) {
      return make_error(Errc::Corrupt, record.where + ": the field 'group_size' is not a non-negative integer");
    }
    if (group->as_number().u64 != w4a8::kGroup) {
      return make_error(Errc::Unsupported, strf("%s: a W4A8 group of %llu values is not supported (only %u)", record.where.c_str(),
                                                static_cast<unsigned long long>(group->as_number().u64), w4a8::kGroup));
    }
  }
  Result<ConvRotConfig> config = convrot_fields(record.value, true);  // W4A8 is ConvRot by design; P-H3 states it, the hybrid omits it
  if (!config) {
    Error e = std::move(config).take_error();
    e.message = record.where + ": " + e.message;
    return e;
  }
  return config.value().group_size;
}

// A whole W4A8 layer decoded to int8 rows in `dst` (out_features * in_features bytes), across the cores, in slices of about weight_block_elements() weights when
// a cancel is in scope (the rows are independent, so the bytes are those of the one call).
Status decode_w4a8_layer(const w4a8::Layer& layer, std::int8_t* dst) {
  const std::uint32_t slice_rows =
      detail::current_decode_cancel.cancel == nullptr
          ? layer.out_features
          : static_cast<std::uint32_t>(std::min<std::uint64_t>(layer.out_features, detail::rows_per_block(layer.in_features, detail::weight_block_elements())));
  for (std::uint32_t row = 0; row < layer.out_features; row += slice_rows) {
    if (row != 0) {
      if (Status asked = detail::ask_decode(); !asked.ok()) return asked;
    }
    const std::uint32_t count = std::min<std::uint32_t>(slice_rows, layer.out_features - row);
    std::int8_t* base = dst + static_cast<std::size_t>(row) * layer.in_features;
    const unsigned workers = decode_workers(static_cast<std::uint64_t>(count) * layer.in_features);
    if (workers <= 1 || count < 2) {
      if (Status s = w4a8::decode_rows(layer, row, row + count, base); !s.ok()) return s;
      continue;
    }
    const std::uint32_t per = (count + workers - 1) / workers;
    std::vector<std::thread> helpers;
    helpers.reserve(workers - 1);
    for (unsigned t = 1; t < workers; ++t) {
      const std::uint32_t begin = std::min(count, t * per);
      const std::uint32_t end = std::min(count, begin + per);
      if (begin >= end) break;
      auto run = [&layer, base, row, begin, end, width = layer.in_features] {
        (void)w4a8::decode_rows(layer, row + begin, row + end, base + static_cast<std::size_t>(begin) * width);
      };
      try {
        helpers.emplace_back(run);
      } catch (...) {
        run();  // a thread that cannot be started leaves its rows to this one
      }
    }
    const Status first = w4a8::decode_rows(layer, row, row + std::min(count, per), base);
    for (std::thread& helper : helpers) helper.join();
    if (!first.ok()) return first;
  }
  return {};
}

// The one reader of a layer, for all of its forms: float32 values in `plain` (`storage` empty), the weights already stored in `storage`
// in `encoded`, or, when `view` is set, the quantized rows left as the checkpoint stores them (an int8 layer only). The checks are the
// same whichever, so the forms cannot disagree about what a valid layer is.
Status read_layer(const SafetensorsFile& file, const std::string& stem, std::optional<DType> storage, LinearWeights& plain,
                  EncodedLinear& encoded, QuantizedLinear* view = nullptr, Nvfp4Linear* nvfp4_view = nullptr, W4a8Linear* w4a8_view = nullptr) {
  const Reader reader(file);
  const std::string weight_key = stem + ".weight";
  const std::string scale_key = stem + ".weight_scale";
  const std::string record_key = stem + ".comfy_quant";
  const std::string bias_key = stem + ".bias";

  Result<const TensorInfo*> weight = reader.need(weight_key);
  if (!weight) return std::move(weight).take_error();
  const TensorInfo& winfo = *weight.value();
  if (winfo.rank != 2) {
    return make_error(Errc::InvalidArgument, strf("tensor %s has rank %u, expected a matrix", quoted(weight_key).c_str(), winfo.rank));
  }
  if (winfo.dims[0] == 0 || winfo.dims[1] == 0 || winfo.dims[0] > std::numeric_limits<std::uint32_t>::max() ||
      winfo.dims[1] > std::numeric_limits<std::uint32_t>::max() || winfo.element_count > kMaxLayerElements) {
    return make_error(Errc::LimitExceeded, strf("tensor %s has an extent outside what a block layer may have", quoted(weight_key).c_str()));
  }

  if (nvfp4_view != nullptr && winfo.dtype != DType::U8) {
    return make_error(Errc::Unsupported, strf("the weight %s is stored as %s, not packed nvfp4: there is nothing to decode with DEQUANT_NVFP4",
                                              quoted(weight_key).c_str(), dtype_name(winfo.dtype)));
  }

  LinearWeights out;
  out.out_features = static_cast<std::uint32_t>(winfo.dims[0]);
  out.in_features = static_cast<std::uint32_t>(winfo.dims[1]);

  const TensorInfo* scale = reader.find(scale_key);
  const TensorInfo* record = reader.find(record_key);

  std::optional<W4a8Record> w4a8_record;
  if (winfo.dtype == DType::I8) w4a8_record = find_w4a8_record(reader, file, stem, record, record_key);
  const bool w4a8 = w4a8_record.has_value();
  if (w4a8_view != nullptr && !w4a8) {
    return make_error(Errc::Unsupported, strf("the weight %s is not a W4A8 layer (an I8 weight whose record, the tensor comfy_quant or the layer's entry in _quantization_metadata, says asym_w4a8_int8): there is nothing to decode with DEQUANT_W4A8",
                                              quoted(weight_key).c_str()));
  }

  if (w4a8) {
    // W4A8 (ComfyUI quantization record {"format": "asym_w4a8_int8"}, in `comfy_quant` or in the file's _quantization_metadata): two 4-bit indices to a byte, an E4M3 scale per 16 values, a 16-entry codebook and one float32 scale per
    // output row. The rows the decode forms are an int8 ConvRot layer's (zethus/formats/w4a8.hpp), so the host forms go on as an int8 layer's do.
    if (view != nullptr) {
      return make_error(Errc::Unsupported, strf("the weight %s is W4A8, not int8: it is decoded with DEQUANT_W4A8 (linear_w4a8) or on the host", quoted(weight_key).c_str()));
    }
    const std::string codebook_key = stem + ".weight_codebook";
    const std::string s_rel_key = stem + ".weight_s_rel";
    const std::string s_channel_key = stem + ".weight_s_channel";
    if (reader.find(stem + ".weight_correction") != nullptr) {
      return make_error(Errc::Unsupported, strf("the W4A8 layer %s has a %s tensor (a per-group correction term of the product): it is not applied, so the layer is not read",
                                                quoted(stem).c_str(), quoted(stem + ".weight_correction").c_str()));
    }
    Result<std::uint32_t> rotation = w4a8_record_rotation(*w4a8_record);
    if (!rotation) return std::move(rotation).take_error();
    out.rotation_group = rotation.value();
    if (winfo.dims[1] > std::numeric_limits<std::uint32_t>::max() / 2) {
      return make_error(Errc::LimitExceeded, strf("tensor %s has an extent outside what a block layer may have", quoted(weight_key).c_str()));
    }
    out.in_features = static_cast<std::uint32_t>(winfo.dims[1] * 2);
    if (static_cast<std::uint64_t>(out.out_features) * out.in_features > kMaxLayerElements) {
      return make_error(Errc::LimitExceeded, strf("tensor %s unpacks to more elements than a block layer may have", quoted(weight_key).c_str()));
    }
    if (out.in_features % w4a8::kGroup != 0) {
      return make_error(Errc::InvalidArgument, strf("%s unpacks to %u input features, not a multiple of %u", quoted(weight_key).c_str(), out.in_features, w4a8::kGroup));
    }
    if (out.in_features % out.rotation_group != 0) {
      return make_error(Errc::InvalidArgument, strf("%s has %u input features, not a multiple of its ConvRot group %u", quoted(weight_key).c_str(), out.in_features,
                                                    out.rotation_group));
    }
    Result<const TensorInfo*> codebook_info = reader.need(codebook_key);
    if (!codebook_info) return std::move(codebook_info).take_error();
    Result<const TensorInfo*> s_rel_info = reader.need(s_rel_key);
    if (!s_rel_info) return std::move(s_rel_info).take_error();
    Result<const TensorInfo*> s_channel_info = reader.need(s_channel_key);
    if (!s_channel_info) return std::move(s_channel_info).take_error();
    if (codebook_info.value()->dtype != DType::F32 || codebook_info.value()->element_count != w4a8::kCodebookSize) {
      return make_error(Errc::InvalidArgument, strf("%s must be %u F32 values, one per index", quoted(codebook_key).c_str(), w4a8::kCodebookSize));
    }
    if (s_rel_info.value()->dtype != DType::F8E4M3) {
      return make_error(Errc::InvalidArgument, strf("%s must be F8_E4M3", quoted(s_rel_key).c_str()));
    }
    if (Status shape = expect_shape(s_rel_key, *s_rel_info.value(), {winfo.dims[0], out.in_features / w4a8::kGroup}); !shape.ok()) return shape;
    const TensorInfo& channel = *s_channel_info.value();
    if (channel.dtype != DType::F32 || channel.element_count != winfo.dims[0] || channel.rank == 0 || channel.rank > 2 || (channel.rank == 2 && channel.dims[1] != 1) ||
        (channel.rank == 1 && channel.dims[0] != winfo.dims[0])) {
      return make_error(Errc::InvalidArgument, strf("%s must be F32 with one scale per output row (%llu)", quoted(s_channel_key).c_str(),
                                                    static_cast<unsigned long long>(winfo.dims[0])));
    }
    Result<std::span<const std::byte>> packed = reader.bytes(winfo);
    if (!packed) return std::move(packed).take_error();
    Result<std::span<const std::byte>> group_scales = reader.bytes(*s_rel_info.value());
    if (!group_scales) return std::move(group_scales).take_error();
    Result<std::vector<float>> codebook = reader.floats(codebook_key, *codebook_info.value());
    if (!codebook) return std::move(codebook).take_error();
    Result<std::vector<float>> channel_scale = reader.floats(s_channel_key, channel);
    if (!channel_scale) return std::move(channel_scale).take_error();

    w4a8::Layer layer;
    layer.out_features = out.out_features;
    layer.in_features = out.in_features;
    layer.packed = std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(packed.value().data()), packed.value().size());
    layer.scales = std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(group_scales.value().data()), group_scales.value().size());
    layer.codebook = codebook.value();
    if (Status checked = w4a8::check(layer); !checked.ok()) return std::move(checked).take_error();

    if (w4a8_view != nullptr) {
      // A device that decodes for itself (DEQUANT_W4A8): the indices and the group scales stay where they are, in the mapped file.
      w4a8_view->packed = layer.packed;
      w4a8_view->scales = layer.scales;
      w4a8_view->codebook = std::move(codebook).value();
      w4a8_view->channel_scale = std::move(channel_scale).value();
    } else {
      std::unique_ptr<std::int8_t[]> rows(new std::int8_t[static_cast<std::size_t>(out.out_features) * out.in_features]);
      if (Status decoded = decode_w4a8_layer(layer, rows.get()); !decoded.ok()) return decoded;
      if (Status emitted = emit_int8_rows(rows.get(), static_cast<std::uint64_t>(out.out_features) * out.in_features, std::move(channel_scale).value(), nullptr, storage, out, encoded);
          !emitted.ok()) {
        return emitted;
      }
    }
  } else if (winfo.dtype == DType::I8) {
    if (scale == nullptr) {
      return make_error(Errc::Corrupt, strf("the int8 weight %s has no %s", quoted(weight_key).c_str(), quoted(scale_key).c_str()));
    }
    if (record == nullptr) {
      return make_error(Errc::Unsupported, strf("the int8 weight %s has no quantization record %s; only ConvRot weights are read",
                                                quoted(weight_key).c_str(), quoted(record_key).c_str()));
    }
    if (scale->dtype != DType::F32 || scale->element_count != winfo.dims[0] || scale->rank == 0 || scale->rank > 2 ||
        (scale->rank == 2 && scale->dims[1] != 1) || (scale->rank == 1 && scale->dims[0] != winfo.dims[0])) {
      return make_error(Errc::InvalidArgument, strf("%s must be F32 with one scale per output row (%llu)", quoted(scale_key).c_str(),
                                                    static_cast<unsigned long long>(winfo.dims[0])));
    }
    if (record->dtype != DType::U8 || record->rank != 1 || record->element_count == 0 || record->element_count > 4096) {
      return make_error(Errc::InvalidArgument, strf("%s must be a short U8 tensor holding JSON", quoted(record_key).c_str()));
    }
    Result<std::span<const std::byte>> record_bytes = reader.bytes(*record);
    if (!record_bytes) return std::move(record_bytes).take_error();
    const std::string_view text(reinterpret_cast<const char*>(record_bytes.value().data()), record_bytes.value().size());
    Result<ConvRotConfig> config = parse_convrot_config(text);
    if (!config) {
      Error e = std::move(config).take_error();
      e.message = quoted(record_key) + ": " + e.message;
      return e;
    }
    out.rotation_group = config.value().group_size;
    const bool nibble = config.value().nibble_int4;
    if (nibble && view != nullptr) {
      // A packed int4 layer goes out as it is stored ([out, in / 2], two signed 4-bit values a byte, `in_features` the
      // unpacked extent) with packed_int4 saying so: the reader cannot unpack into a view (the bytes are the mapped
      // file's), and the caller unpacks once into memory that stays put before a device reads them.
      Result<std::span<const std::byte>> quantized = reader.bytes(winfo);
      if (!quantized) return std::move(quantized).take_error();
      Result<std::vector<float>> scales = reader.floats(scale_key, *scale);
      if (!scales) return std::move(scales).take_error();
      view->out_features = out.out_features;
      view->in_features = static_cast<std::uint32_t>(winfo.dims[1] * 2);  // packed int4: the stored extent is half of it
      view->rotation_group = out.rotation_group;
      view->q = std::span<const std::int8_t>(reinterpret_cast<const std::int8_t*>(quantized.value().data()),
                                             static_cast<std::size_t>(winfo.element_count));
      view->scale = std::move(scales).value();
      view->packed_int4 = true;
      return {};
    }
    if (nibble) {
      // convrot_w4a4: the stored matrix is [out, in/2]; each byte holds two signed 4-bit indices.
      if (winfo.dims[1] > std::numeric_limits<std::uint32_t>::max() / 2) {
        return make_error(Errc::LimitExceeded, strf("tensor %s has an extent outside what a block layer may have", quoted(weight_key).c_str()));
      }
      out.in_features = static_cast<std::uint32_t>(winfo.dims[1] * 2);
    }
    if (out.in_features % out.rotation_group != 0) {
      return make_error(Errc::InvalidArgument, strf("%s has %u input features, not a multiple of its ConvRot group %u",
                                                    quoted(weight_key).c_str(), out.in_features, out.rotation_group));
    }

    Result<std::span<const std::byte>> quantized = reader.bytes(winfo);
    if (!quantized) return std::move(quantized).take_error();
    Result<std::vector<float>> scales = reader.floats(scale_key, *scale);
    if (!scales) return std::move(scales).take_error();

    // The dequantized weight is  float32(int8) * float32(scale): one float32 product, as the engine forms it.
    if (nibble) {
      const std::size_t rows = out.out_features, cols = out.in_features;
      std::unique_ptr<std::int8_t[]> unpacked(new std::int8_t[rows * cols]);
      const auto* packed = reinterpret_cast<const std::uint8_t*>(quantized.value().data());
      for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c2 = 0; c2 < cols / 2; ++c2) {
          const std::uint8_t byte = packed[r * (cols / 2) + c2];
          int lo = byte & 0x0F, hi = (byte >> 4) & 0x0F;
          if (lo >= 8) lo -= 16;
          if (hi >= 8) hi -= 16;
          unpacked[r * cols + 2 * c2] = static_cast<std::int8_t>(lo);
          unpacked[r * cols + 2 * c2 + 1] = static_cast<std::int8_t>(hi);
        }
      }
      if (Status s = emit_int8_rows(unpacked.get(), rows * cols, std::move(scales).value(), view, storage, out, encoded); !s.ok()) return s;
    } else {
      const auto* q = reinterpret_cast<const std::int8_t*>(quantized.value().data());
      if (Status s = emit_int8_rows(q, winfo.element_count, std::move(scales).value(), view, storage, out, encoded); !s.ok()) return s;
    }
  } else if (winfo.dtype == DType::U8) {
    // NVFP4 (ComfyUI `comfy_quant` {"format": "nvfp4"}): two E2M1 codes per byte, an E4M3 scale per 16 values in swizzled tiles, one tensor scale.
    const std::string scale2_key = stem + ".weight_scale_2";
    if (record == nullptr) {
      return make_error(Errc::Unsupported, strf("the packed U8 weight %s has no quantization record %s; only nvfp4 weights are read",
                                                quoted(weight_key).c_str(), quoted(record_key).c_str()));
    }
    if (record->dtype != DType::U8 || record->rank != 1 || record->element_count == 0 || record->element_count > 4096) {
      return make_error(Errc::InvalidArgument, strf("%s must be a short U8 tensor holding JSON", quoted(record_key).c_str()));
    }
    Result<std::span<const std::byte>> record_bytes = reader.bytes(*record);
    if (!record_bytes) return std::move(record_bytes).take_error();
    if (Status s = check_nvfp4_record(record_key, std::string_view(reinterpret_cast<const char*>(record_bytes.value().data()),
                                                                    record_bytes.value().size()));
        !s.ok()) {
      return s;
    }
    // AWQ: the activation is multiplied by this vector, column by column, before the product. A read that forms the weights (a decode to host or
    // to storage) cannot apply it and refuses; the read that leaves the codes as they are (nvfp4_view) carries the vector for the caller to apply.
    const TensorInfo* pre_scale_info = reader.find(stem + ".pre_quant_scale");
    if (pre_scale_info != nullptr && nvfp4_view == nullptr) {
      return make_error(Errc::Unsupported, strf("the nvfp4 layer %s has a pre_quant_scale (AWQ): the activation must be scaled before the product, "
                                                "which a weight decode cannot do", quoted(stem).c_str()));
    }
    if (view != nullptr) {
      return make_error(Errc::Unsupported, strf("the weight %s is nvfp4, not int8: it is decoded on the host", quoted(weight_key).c_str()));
    }
    if (winfo.dims[1] > std::numeric_limits<std::uint32_t>::max() / 2) {
      return make_error(Errc::LimitExceeded, strf("tensor %s has an extent outside what a block layer may have", quoted(weight_key).c_str()));
    }
    out.in_features = static_cast<std::uint32_t>(winfo.dims[1] * 2);
    if (static_cast<std::uint64_t>(out.out_features) * out.in_features > kMaxLayerElements) {
      return make_error(Errc::LimitExceeded, strf("tensor %s unpacks to more elements than a block layer may have", quoted(weight_key).c_str()));
    }
    if (out.in_features % nvfp4::kGroup != 0) {
      return make_error(Errc::InvalidArgument, strf("%s unpacks to %u input features, not a multiple of %u", quoted(weight_key).c_str(),
                                                    out.in_features, nvfp4::kGroup));
    }
    Result<const TensorInfo*> scale_info = reader.need(scale_key);
    if (!scale_info) return std::move(scale_info).take_error();
    Result<const TensorInfo*> scale2_info = reader.need(scale2_key);
    if (!scale2_info) return std::move(scale2_info).take_error();
    if (scale_info.value()->dtype != DType::F8E4M3 || scale_info.value()->rank != 2 ||
        scale_info.value()->element_count < nvfp4::scale_storage_bytes(out.out_features, out.in_features)) {
      return make_error(Errc::InvalidArgument, strf("%s must be F8_E4M3 with %llu swizzled block scales for a %u x %u layer", quoted(scale_key).c_str(),
                                                    static_cast<unsigned long long>(nvfp4::scale_storage_bytes(out.out_features, out.in_features)),
                                                    out.out_features, out.in_features));
    }
    if (scale2_info.value()->dtype != DType::F32 || scale2_info.value()->element_count != 1) {
      return make_error(Errc::InvalidArgument, strf("%s must be one F32 value", quoted(scale2_key).c_str()));
    }
    Result<std::span<const std::byte>> packed = reader.bytes(winfo);
    if (!packed) return std::move(packed).take_error();
    Result<std::span<const std::byte>> block_scales = reader.bytes(*scale_info.value());
    if (!block_scales) return std::move(block_scales).take_error();
    Result<std::vector<float>> tensor_scale = reader.floats(scale2_key, *scale2_info.value());
    if (!tensor_scale) return std::move(tensor_scale).take_error();

    nvfp4::Layer layer;
    layer.out_features = out.out_features;
    layer.in_features = out.in_features;
    layer.packed = std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(packed.value().data()), packed.value().size());
    layer.scales = std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(block_scales.value().data()), block_scales.value().size());
    layer.tensor_scale = tensor_scale.value().front();
    if (Status s = nvfp4::check(layer); !s.ok()) return std::move(s).take_error();
    out.rotation_group = 0;  // NVFP4 weights are not rotated

    if (nvfp4_view != nullptr) {
      // A device that decodes for itself (DEQUANT_NVFP4): the codes and the block scales stay where they are, in the mapped file.
      nvfp4_view->packed = layer.packed;
      nvfp4_view->scales = layer.scales.first(static_cast<std::size_t>(nvfp4::scale_storage_bytes(out.out_features, out.in_features)));
      nvfp4_view->tensor_scale = layer.tensor_scale;
      nvfp4_view->pre_scale.clear();
      if (pre_scale_info != nullptr) {
        const std::string pre_key = stem + ".pre_quant_scale";
        if (pre_scale_info->rank != 1 || pre_scale_info->element_count != out.in_features ||
            (pre_scale_info->dtype != DType::BF16 && pre_scale_info->dtype != DType::F16 && pre_scale_info->dtype != DType::F32)) {
          return make_error(Errc::InvalidArgument, strf("%s must be a float vector of %u values, one per input feature", quoted(pre_key).c_str(), out.in_features));
        }
        Result<std::vector<float>> values = reader.floats(pre_key, *pre_scale_info);
        if (!values) return std::move(values).take_error();
        for (float v : values.value()) {
          if (!std::isfinite(v)) return make_error(Errc::Corrupt, strf("%s holds a value that is not finite", quoted(pre_key).c_str()));
        }
        nvfp4_view->pre_scale = std::move(values).value();
      }
    } else if (storage) {
      encoded.weight_bytes = static_cast<std::uint64_t>(out.out_features) * out.in_features * dtype_size(*storage);
      encoded.weight.reset(new std::byte[static_cast<std::size_t>(encoded.weight_bytes)]);
      const nvfp4::Output form = *storage == DType::F32 ? nvfp4::Output::F32 : *storage == DType::BF16 ? nvfp4::Output::BF16 : nvfp4::Output::F16;
      if (Status s = decode_nvfp4_layer(layer, form, encoded.weight.get()); !s.ok()) return s;
    } else {
      out.weight.resize(static_cast<std::size_t>(out.out_features) * out.in_features);
      if (Status s = decode_nvfp4_layer(layer, nvfp4::Output::F32, reinterpret_cast<std::byte*>(out.weight.data())); !s.ok()) return s;
    }
  } else if (winfo.dtype == DType::F8E4M3 || winfo.dtype == DType::F8E5M2) {
    // FP8 (W8A16): E4M3/E5M2 weights with one per-tensor F32 scale and a comfy_quant record naming the format. No rotation.
    // The dequantized weight is float32(fp8) * float32(scale), rounded once to the storage type, the product the engine's
    // Triton W8A16 kernel forms in registers.
    if (scale == nullptr) {
      return make_error(Errc::Corrupt, strf("the %s weight %s has no %s", dtype_name(winfo.dtype), quoted(weight_key).c_str(),
                                            quoted(scale_key).c_str()));
    }
    if (scale->dtype != DType::F32 || scale->element_count != 1) {
      return make_error(Errc::InvalidArgument, strf("%s must be a single F32 per-tensor scale", quoted(scale_key).c_str()));
    }
    if (record == nullptr) {
      return make_error(Errc::Unsupported, strf("the %s weight %s has no quantization record %s", dtype_name(winfo.dtype),
                                                quoted(weight_key).c_str(), quoted(record_key).c_str()));
    }
    if (record->dtype != DType::U8 || record->rank != 1 || record->element_count == 0 || record->element_count > 4096) {
      return make_error(Errc::InvalidArgument, strf("%s must be a short U8 tensor holding JSON", quoted(record_key).c_str()));
    }
    Result<std::span<const std::byte>> record_bytes = reader.bytes(*record);
    if (!record_bytes) return std::move(record_bytes).take_error();
    const std::string_view text(reinterpret_cast<const char*>(record_bytes.value().data()), record_bytes.value().size());
    Result<DType> format = parse_fp8_format(text);
    if (!format) {
      Error e = std::move(format).take_error();
      e.message = quoted(record_key) + ": " + e.message;
      return e;
    }
    if (format.value() != winfo.dtype) {
      return make_error(Errc::InvalidArgument, strf("%s names %s but the weight is stored as %s", quoted(record_key).c_str(),
                                                    dtype_name(format.value()), dtype_name(winfo.dtype)));
    }
    if (view != nullptr) {
      return make_error(Errc::Unsupported,
                        strf("the weight %s is FP8: a device decodes int8 ConvRot and Q6_K only, so FP8 is dequantized on the host",
                             quoted(weight_key).c_str()));
    }
    out.rotation_group = 0;
    Result<std::span<const std::byte>> quantized = reader.bytes(winfo);
    if (!quantized) return std::move(quantized).take_error();
    Result<std::vector<float>> scale_values = reader.floats(scale_key, *scale);
    if (!scale_values) return std::move(scale_values).take_error();
    const float s = scale_values.value()[0];
    const auto* q = reinterpret_cast<const std::uint8_t*>(quantized.value().data());
    float (*decode)(std::uint8_t) noexcept = winfo.dtype == DType::F8E5M2 ? &e5m2_to_f32 : &e4m3_to_f32;
    if (storage) {
      // Straight into the storage type, across the cores, as the int8 path does: no float32 copy of the layer.
      encoded.weight_bytes = winfo.element_count * dtype_size(*storage);
      encoded.weight.reset(new std::byte[static_cast<std::size_t>(encoded.weight_bytes)]);
      if (detail::current_decode_cancel.cancel == nullptr) {
        dequantize_fp8_parallel(q, s, decode, out.out_features, out.in_features, *storage, encoded.weight.get());
      } else {
        const std::size_t slice_rows = static_cast<std::size_t>(detail::rows_per_block(out.in_features, detail::weight_block_elements()));
        const std::size_t row_bytes = static_cast<std::size_t>(out.in_features) * dtype_size(*storage);
        for (std::size_t row = 0; row < out.out_features; row += slice_rows) {
          if (row != 0) {
            if (Status asked = detail::ask_decode(); !asked.ok()) return asked;
          }
          const std::size_t count = std::min<std::size_t>(slice_rows, out.out_features - row);
          dequantize_fp8_parallel(q + row * out.in_features, s, decode, count, out.in_features, *storage,
                                  encoded.weight.get() + row * row_bytes);
        }
      }
    } else {
      out.weight.resize(static_cast<std::size_t>(winfo.element_count));
      const std::uint64_t slice_rows = detail::rows_per_block(out.in_features, detail::weight_block_elements());
      for (std::size_t row = 0; row < out.out_features; ++row) {
        if (row != 0 && row % slice_rows == 0) {
          if (Status asked = detail::ask_decode(); !asked.ok()) return asked;
        }
        const std::uint8_t* src = q + row * out.in_features;
        float* dst = out.weight.data() + row * out.in_features;
        for (std::size_t col = 0; col < out.in_features; ++col) dst[col] = decode(src[col]) * s;
      }
    }
  } else {
    if (scale != nullptr || record != nullptr) {
      return make_error(Errc::Unsupported, strf("the %s weight %s carries a quantization record; only int8 ConvRot and FP8 weights are read",
                                                dtype_name(winfo.dtype), quoted(weight_key).c_str()));
    }
    if (view != nullptr) {
      return make_error(Errc::Unsupported, strf("the weight %s is stored as %s, not int8: there is nothing to decode on a device",
                                                quoted(weight_key).c_str(), dtype_name(winfo.dtype)));
    }
    out.rotation_group = 0;
    if (storage && winfo.dtype == *storage) {
      // Stored in the type the stage holds: the values are already what the device is fed, so the bytes stay where the checkpoint has them
      // (a view into the mapped file). Decoding to float32 and encoding back is the identity for these, at 8 bytes of traffic per value.
      if (winfo.element_count > kMaxLayerElements) {
        return make_error(Errc::LimitExceeded, strf("tensor %s has %llu elements, more than a block layer may have", quoted(weight_key).c_str(),
                                                    static_cast<unsigned long long>(winfo.element_count)));
      }
      Result<std::span<const std::byte>> raw = reader.bytes(winfo);
      if (!raw) return std::move(raw).take_error();
      encoded.mapped = raw.value();
      encoded.weight_bytes = raw.value().size();
    } else {
      Result<std::vector<float>> values = reader.floats(weight_key, winfo);
      if (!values) return std::move(values).take_error();
      out.weight = std::move(values).value();
      if (storage) {  // a layer stored in a float type is small next to the quantized ones; it is encoded after its read
        const std::vector<std::byte> bytes = detail::encode(*storage, out.weight);
        encoded.weight_bytes = bytes.size();
        encoded.weight.reset(new std::byte[bytes.size()]);
        std::memcpy(encoded.weight.get(), bytes.data(), bytes.size());
        out.weight = {};
      }
    }
  }

  if (const TensorInfo* bias = reader.find(bias_key)) {
    if (Status s = expect_shape(bias_key, *bias, {winfo.dims[0]}); !s.ok()) return std::move(s).take_error();
    Result<std::vector<float>> values = reader.floats(bias_key, *bias);
    if (!values) return std::move(values).take_error();
    out.bias = std::move(values).value();
  }

  if (view != nullptr) {
    view->out_features = out.out_features;
    view->in_features = out.in_features;
    view->rotation_group = out.rotation_group;
    view->bias = std::move(out.bias);
    return {};
  }
  if (w4a8_view != nullptr) {
    w4a8_view->out_features = out.out_features;
    w4a8_view->in_features = out.in_features;
    w4a8_view->rotation_group = out.rotation_group;
    w4a8_view->bias = std::move(out.bias);
    return {};
  }
  if (nvfp4_view != nullptr) {
    nvfp4_view->out_features = out.out_features;
    nvfp4_view->in_features = out.in_features;
    nvfp4_view->rotation_group = 0;
    nvfp4_view->bias = std::move(out.bias);
    return {};
  }
  if (!storage) {
    plain = std::move(out);
    return {};
  }
  encoded.out_features = out.out_features;
  encoded.in_features = out.in_features;
  encoded.rotation_group = out.rotation_group;
  encoded.storage = *storage;
  encoded.bias = std::move(out.bias);
  return {};
}

}  // namespace

Result<LinearWeights> read_linear(const SafetensorsFile& file, const std::string& stem) {
  LinearWeights plain;
  EncodedLinear unused;
  if (Status s = read_layer(file, stem, std::nullopt, plain, unused); !s.ok()) return std::move(s).take_error();
  return plain;
}

Result<EncodedLinear> read_linear_encoded(const SafetensorsFile& file, const std::string& stem, DType storage) {
  if (storage != DType::F32 && storage != DType::BF16 && storage != DType::F16) {
    return make_error(Errc::Unsupported, strf("a layer is stored as F32, BF16 or F16, not %s", dtype_name(storage)));
  }
  LinearWeights unused;
  EncodedLinear encoded;
  if (Status s = read_layer(file, stem, storage, unused, encoded); !s.ok()) return std::move(s).take_error();
  return encoded;
}

Result<QuantizedLinear> read_linear_quantized(const SafetensorsFile& file, const std::string& stem) {
  LinearWeights unused_plain;
  EncodedLinear unused_encoded;
  QuantizedLinear view;
  if (Status s = read_layer(file, stem, std::nullopt, unused_plain, unused_encoded, &view); !s.ok()) return std::move(s).take_error();
  return view;
}

Result<Nvfp4Linear> read_linear_nvfp4(const SafetensorsFile& file, const std::string& stem) {
  LinearWeights unused_plain;
  EncodedLinear unused_encoded;
  Nvfp4Linear view;
  if (Status s = read_layer(file, stem, std::nullopt, unused_plain, unused_encoded, nullptr, &view); !s.ok()) return std::move(s).take_error();
  return view;
}

Result<W4a8Linear> read_linear_w4a8(const SafetensorsFile& file, const std::string& stem) {
  LinearWeights unused_plain;
  EncodedLinear unused_encoded;
  W4a8Linear view;
  if (Status s = read_layer(file, stem, std::nullopt, unused_plain, unused_encoded, nullptr, nullptr, &view); !s.ok()) return std::move(s).take_error();
  return view;
}

Result<std::vector<float>> read_vector(const SafetensorsFile& file, const std::string& key) {
  const Reader reader(file);
  Result<const TensorInfo*> info = reader.need(key);
  if (!info) return std::move(info).take_error();
  return reader.floats(key, *info.value());
}

// -------------------------------------------------------------------------------------- the GGUF source

namespace {

DType gguf_plain_dtype(GgufType type) noexcept {
  switch (type) {
    case GgufType::F32: return DType::F32;
    case GgufType::F16: return DType::F16;
    case GgufType::BF16: return DType::BF16;
    default: return DType::Invalid;
  }
}

std::string gguf_shape_text(const GgufTensorInfo& info) {
  std::string have;
  for (std::uint32_t i = 0; i < info.rank; ++i) {
    have += (have.empty() ? "" : ", ") + std::to_string(info.row_major_dim(i));
  }
  return have;
}

// Z-351b: dequantize_q6_k and its two siblings in slices of about `weight_block_elements()` weights, the cancel in scope (ltx25_weight_load.hpp) asked before each slice after
// the first. The blocks are independent (210 bytes in, 256 weights out, one template for all three), so the bytes out are those of the one call; with no cancel in scope, or
// a tensor of one slice, or a size the decoder will refuse, it is that one call.
template <class Out>
Status dequantize_q6_k_sliced(Status (*decode)(std::span<const std::byte>, std::span<Out>), std::span<const std::byte> blocks, std::span<Out> out) {
  const std::uint64_t per_slice = std::max<std::uint64_t>(1, detail::weight_block_elements() / kQ6KBlockElements);
  const std::uint64_t total = blocks.size() / kQ6KBlockBytes;
  if (detail::current_decode_cancel.cancel == nullptr || blocks.size() % kQ6KBlockBytes != 0 || out.size() != total * kQ6KBlockElements || total <= per_slice) {
    return decode(blocks, out);
  }
  for (std::uint64_t at = 0; at < total; at += per_slice) {
    if (at != 0) {
      if (Status asked = detail::ask_decode(); !asked.ok()) return asked;
    }
    const std::uint64_t count = std::min(per_slice, total - at);
    Status done = decode(blocks.subspan(static_cast<std::size_t>(at * kQ6KBlockBytes), static_cast<std::size_t>(count * kQ6KBlockBytes)),
                         out.subspan(static_cast<std::size_t>(at * kQ6KBlockElements), static_cast<std::size_t>(count * kQ6KBlockElements)));
    if (!done.ok()) return done;
  }
  return {};
}

// One GGUF tensor decoded to float32, whichever of the supported types stores it.
Result<std::vector<float>> gguf_floats(const GgufFile& file, const std::string& key, const GgufTensorInfo& info) {
  if (info.element_count > kMaxLayerElements) {
    return make_error(Errc::LimitExceeded, strf("tensor %s has %llu elements, more than a block layer may have", quoted(key).c_str(),
                                                static_cast<unsigned long long>(info.element_count)));
  }
  Result<std::span<const std::byte>> raw = file.tensor_bytes(info);
  if (!raw) return std::move(raw).take_error();
  std::vector<float> out(static_cast<std::size_t>(info.element_count));
  if (info.type == GgufType::Q6_K) {
    if (Status s = dequantize_q6_k_sliced<float>(&dequantize_q6_k, raw.value(), out); !s.ok()) return std::move(s).take_error();
    return out;
  }
  const std::byte* src = raw.value().data();
  switch (info.type) {
    case GgufType::F32: std::memcpy(out.data(), src, out.size() * sizeof(float)); break;
    case GgufType::BF16:
      for (std::size_t i = 0; i < out.size(); ++i) {
        std::uint16_t h;
        std::memcpy(&h, src + 2 * i, sizeof h);
        out[i] = bf16_to_f32(h);
      }
      break;
    case GgufType::F16:
      for (std::size_t i = 0; i < out.size(); ++i) {
        std::uint16_t h;
        std::memcpy(&h, src + 2 * i, sizeof h);
        out[i] = f16_to_f32(h);
      }
      break;
    default:
      return make_error(Errc::Unsupported, strf("tensor %s is %s; the block loader reads F32, BF16, F16 and Q6_K", quoted(key).c_str(),
                                                gguf_type_name(static_cast<std::uint32_t>(info.type))));
  }
  return out;
}

// The one reader of a GGUF layer, for all of its forms: float32 values in `plain`, the weights already stored in `storage`
// in `encoded`, or, when `view` is set, the Q6_K blocks left as the file stores them (a Q6_K layer only). The checks are the
// same whichever, so the forms cannot disagree about what a valid layer is.
Status read_gguf_layer(const GgufFile& file, const std::string& stem, std::optional<DType> storage, LinearWeights& plain,
                       EncodedLinear& encoded, BlockQuantLinear* view = nullptr) {
  const std::string weight_key = stem + ".weight";
  const std::string bias_key = stem + ".bias";
  const GgufTensorInfo* winfo_ptr = file.index().find(weight_key);
  if (winfo_ptr == nullptr) return make_error(Errc::NotFound, strf("the GGUF file has no tensor %s", quoted(weight_key).c_str()));
  const GgufTensorInfo& winfo = *winfo_ptr;
  if (winfo.rank != 2) {
    return make_error(Errc::InvalidArgument,
                      strf("tensor %s has shape [%s], expected a matrix", quoted(weight_key).c_str(), gguf_shape_text(winfo).c_str()));
  }
  const std::uint64_t out_u = winfo.row_major_dim(0);
  const std::uint64_t in_u = winfo.row_major_dim(1);
  if (out_u == 0 || in_u == 0 || out_u > std::numeric_limits<std::uint32_t>::max() || in_u > std::numeric_limits<std::uint32_t>::max() ||
      winfo.element_count > kMaxLayerElements) {
    return make_error(Errc::LimitExceeded, strf("tensor %s has an extent outside what a block layer may have", quoted(weight_key).c_str()));
  }

  LinearWeights out;
  out.out_features = static_cast<std::uint32_t>(out_u);
  out.in_features = static_cast<std::uint32_t>(in_u);
  out.rotation_group = 0;  // a GGUF layer takes its input as it is: there is no rotation

  if (winfo.type == GgufType::Q6_K) {
    if (in_u % kQ6KBlockElements != 0) {
      return make_error(Errc::Corrupt, strf("tensor %s has %llu input features, not a whole number of 256-element Q6_K blocks",
                                            quoted(weight_key).c_str(), static_cast<unsigned long long>(in_u)));
    }
    Result<std::span<const std::byte>> raw = file.tensor_bytes(winfo);
    if (!raw) return std::move(raw).take_error();
    if (view != nullptr) {
      view->blocks = raw.value();
    } else if (storage) {
      encoded.weight_bytes = winfo.element_count * dtype_size(*storage);
      encoded.weight.reset(new std::byte[static_cast<std::size_t>(encoded.weight_bytes)]);
      const std::size_t elements = static_cast<std::size_t>(winfo.element_count);
      Status decoded;
      switch (*storage) {
        case DType::F32:
          decoded = dequantize_q6_k_sliced<float>(&dequantize_q6_k, raw.value(), std::span<float>(reinterpret_cast<float*>(encoded.weight.get()), elements));
          break;
        case DType::BF16:
          decoded = dequantize_q6_k_sliced<std::uint16_t>(&dequantize_q6_k_bf16, raw.value(), std::span<std::uint16_t>(reinterpret_cast<std::uint16_t*>(encoded.weight.get()), elements));
          break;
        default:
          decoded = dequantize_q6_k_sliced<std::uint16_t>(&dequantize_q6_k_f16, raw.value(), std::span<std::uint16_t>(reinterpret_cast<std::uint16_t*>(encoded.weight.get()), elements));
          break;
      }
      if (!decoded) return std::move(decoded).take_error();
    } else {
      out.weight.resize(static_cast<std::size_t>(winfo.element_count));
      if (Status s = dequantize_q6_k_sliced<float>(&dequantize_q6_k, raw.value(), out.weight); !s.ok()) return std::move(s).take_error();
    }
  } else {
    if (view != nullptr) {
      return make_error(Errc::Unsupported, strf("the weight %s is stored as %s, not Q6_K: there is nothing to decode on a device",
                                                quoted(weight_key).c_str(),
                                                gguf_type_name(static_cast<std::uint32_t>(winfo.type))));
    }
    if (storage && gguf_plain_dtype(winfo.type) == *storage) {
      // Stored in the type the stage holds: the bytes stay where the file has them (a view into the mapped file).
      Result<std::span<const std::byte>> raw = file.tensor_bytes(winfo);
      if (!raw) return std::move(raw).take_error();
      encoded.mapped = raw.value();
      encoded.weight_bytes = raw.value().size();
    } else {
      Result<std::vector<float>> values = gguf_floats(file, weight_key, winfo);
      if (!values) return std::move(values).take_error();
      out.weight = std::move(values).value();
      if (storage) {
        const std::vector<std::byte> bytes = detail::encode(*storage, out.weight);
        encoded.weight_bytes = bytes.size();
        encoded.weight.reset(new std::byte[bytes.size()]);
        std::memcpy(encoded.weight.get(), bytes.data(), bytes.size());
        out.weight = {};
      }
    }
  }

  if (const GgufTensorInfo* bias = file.index().find(bias_key)) {
    if (bias->rank != 1 || bias->element_count != out_u) {
      return make_error(Errc::InvalidArgument, strf("tensor %s has shape [%s], expected [%llu]", quoted(bias_key).c_str(),
                                                    gguf_shape_text(*bias).c_str(), static_cast<unsigned long long>(out_u)));
    }
    Result<std::vector<float>> values = gguf_floats(file, bias_key, *bias);
    if (!values) return std::move(values).take_error();
    out.bias = std::move(values).value();
  }

  if (view != nullptr) {
    view->out_features = out.out_features;
    view->in_features = out.in_features;
    view->bias = std::move(out.bias);
    return {};
  }
  if (!storage) {
    plain = std::move(out);
    return {};
  }
  encoded.out_features = out.out_features;
  encoded.in_features = out.in_features;
  encoded.rotation_group = out.rotation_group;
  encoded.storage = *storage;
  encoded.bias = std::move(out.bias);
  return {};
}

}  // namespace

GgufBlockSource::GgufBlockSource(const GgufFile& file, std::uint32_t block_index, Stream stream)
    : file_(file), prefix_("transformer_blocks." + std::to_string(block_index) + "."), stream_(stream) {}

GgufBlockSource::GgufBlockSource(const GgufFile& file, std::string key_prefix, Stream stream)
    : file_(file), prefix_(std::move(key_prefix)), stream_(stream) {}

Result<LinearWeights> GgufBlockSource::linear(LinearSlot slot) {
  LinearWeights plain;
  EncodedLinear unused;
  if (Status s = read_gguf_layer(file_, prefix_ + stream_prefix(stream_) + linear_slot_name(slot), std::nullopt, plain, unused);
      !s.ok()) {
    return std::move(s).take_error();
  }
  return plain;
}

Result<EncodedLinear> GgufBlockSource::linear_encoded(LinearSlot slot, DType storage) {
  if (storage != DType::F32 && storage != DType::BF16 && storage != DType::F16) {
    return make_error(Errc::Unsupported, strf("a layer is stored as F32, BF16 or F16, not %s", dtype_name(storage)));
  }
  LinearWeights unused;
  EncodedLinear encoded;
  if (Status s = read_gguf_layer(file_, prefix_ + stream_prefix(stream_) + linear_slot_name(slot), storage, unused, encoded); !s.ok()) {
    return std::move(s).take_error();
  }
  return encoded;
}

Result<BlockQuantLinear> GgufBlockSource::linear_blockquant(LinearSlot slot) {
  LinearWeights unused_plain;
  EncodedLinear unused_encoded;
  BlockQuantLinear view;
  if (Status s = read_gguf_layer(file_, prefix_ + stream_prefix(stream_) + linear_slot_name(slot), std::nullopt, unused_plain,
                                 unused_encoded, &view);
      !s.ok()) {
    return std::move(s).take_error();
  }
  return view;
}

Result<std::vector<float>> GgufBlockSource::vector(VectorSlot slot) {
  const std::string key = prefix_ + stream_prefix(stream_) + vector_slot_name(slot);
  const GgufTensorInfo* info = file_.index().find(key);
  if (info == nullptr) return make_error(Errc::NotFound, strf("the GGUF file has no tensor %s", quoted(key).c_str()));
  return gguf_floats(file_, key, *info);
}

Result<LinearWeights> read_linear_gguf(const GgufFile& file, const std::string& stem) {
  LinearWeights plain;
  EncodedLinear unused;
  if (Status s = read_gguf_layer(file, stem, std::nullopt, plain, unused); !s.ok()) return std::move(s).take_error();
  return plain;
}

Result<EncodedLinear> read_linear_encoded_gguf(const GgufFile& file, const std::string& stem, DType storage) {
  if (storage != DType::F32 && storage != DType::BF16 && storage != DType::F16) {
    return make_error(Errc::Unsupported, strf("a layer is stored as F32, BF16 or F16, not %s", dtype_name(storage)));
  }
  LinearWeights unused;
  EncodedLinear encoded;
  if (Status s = read_gguf_layer(file, stem, storage, unused, encoded); !s.ok()) return std::move(s).take_error();
  return encoded;
}

Result<BlockQuantLinear> read_linear_blockquant_gguf(const GgufFile& file, const std::string& stem) {
  LinearWeights unused_plain;
  EncodedLinear unused_encoded;
  BlockQuantLinear view;
  if (Status s = read_gguf_layer(file, stem, std::nullopt, unused_plain, unused_encoded, &view); !s.ok()) {
    return std::move(s).take_error();
  }
  return view;
}

Result<std::vector<float>> read_vector_gguf(const GgufFile& file, const std::string& key) {
  const GgufTensorInfo* info = file.index().find(key);
  if (info == nullptr) return make_error(Errc::NotFound, strf("the GGUF file has no tensor %s", quoted(key).c_str()));
  return gguf_floats(file, key, *info);
}

// ------------------------------------------------------------------------------------------------ making the pages ready

std::vector<std::pair<std::uint64_t, std::uint64_t>> tensor_ranges(const SafetensorsFile& file, std::string_view prefix) {
  std::vector<std::pair<std::uint64_t, std::uint64_t>> runs;
  for (const TensorInfo& tensor : file.index().tensors) {
    if (tensor.nbytes == 0 || !std::string_view(tensor.name).starts_with(prefix)) continue;
    runs.emplace_back(tensor.file_offset, tensor.nbytes);
  }
  // The index lists the tensors in the checkpoint's key order, which need not be the order they lie in the file.
  std::sort(runs.begin(), runs.end());
  std::vector<std::pair<std::uint64_t, std::uint64_t>> joined;
  joined.reserve(runs.size());
  for (const auto& [offset, length] : runs) {
    if (!joined.empty() && joined.back().first + joined.back().second >= offset) {
      const std::uint64_t end = std::max(joined.back().first + joined.back().second, offset + length);
      joined.back().second = end - joined.back().first;
    } else {
      joined.emplace_back(offset, length);
    }
  }
  return joined;
}

std::unique_ptr<Prefaulter> make_prefaulter(const char* variable) {
  unsigned threads = 0;  // the machine's suggestion
  if (const char* text = std::getenv(variable); text != nullptr && *text != '\0') {
    if (std::string_view(text) == "0") return nullptr;
    const unsigned long named = std::strtoul(text, nullptr, 10);
    if (named > 0 && named <= 64) threads = static_cast<unsigned>(named);
  }
  try {
    return std::make_unique<Prefaulter>(threads);
  } catch (...) {
    return nullptr;  // a hint: the reader faults the pages in itself
  }
}

void prefault_tensors(Prefaulter& prefaulter, const SafetensorsFile& file, std::string_view prefix) noexcept {
  try {
    const std::shared_ptr<const MappedFile> mapping = file.mapping();
    if (!mapping) return;
    for (const auto& [offset, length] : tensor_ranges(file, prefix)) prefaulter.queue(mapping, offset, length);
  } catch (...) {
    // a hint: the reader reads what the helpers did not get to, a fault at a time
  }
}

std::vector<std::pair<std::uint64_t, std::uint64_t>> tensor_ranges(const GgufFile& file, std::string_view prefix) {
  std::vector<std::pair<std::uint64_t, std::uint64_t>> runs;
  for (const GgufTensorInfo& tensor : file.index().tensors) {
    if (tensor.nbytes == 0 || !std::string_view(tensor.name).starts_with(prefix)) continue;
    runs.emplace_back(tensor.file_offset, tensor.nbytes);
  }
  std::sort(runs.begin(), runs.end());
  std::vector<std::pair<std::uint64_t, std::uint64_t>> joined;
  joined.reserve(runs.size());
  for (const auto& [offset, length] : runs) {
    if (!joined.empty() && joined.back().first + joined.back().second >= offset) {
      const std::uint64_t end = std::max(joined.back().first + joined.back().second, offset + length);
      joined.back().second = end - joined.back().first;
    } else {
      joined.emplace_back(offset, length);
    }
  }
  return joined;
}

void prefault_tensors(Prefaulter& prefaulter, const GgufFile& file, std::string_view prefix) noexcept {
  try {
    const std::shared_ptr<const MappedFile> mapping = file.mapping();
    if (!mapping) return;
    for (const auto& [offset, length] : tensor_ranges(file, prefix)) prefaulter.queue(mapping, offset, length);
  } catch (...) {
    // a hint: the reader reads what the helpers did not get to, a fault at a time
  }
}

Result<DType> parse_fp8_format(std::string_view json_text) {
  Result<json::Value> parsed = json::parse(json_text);
  if (!parsed) {
    return make_error(Errc::Corrupt, "the quantization record is not valid JSON: " + parsed.error().message);
  }
  const json::Value& root = parsed.value();
  if (!root.is_object()) return make_error(Errc::Corrupt, "the quantization record is not a JSON object");

  const json::Value* format = root.find("format");
  if (format == nullptr || !format->is_string()) {
    return make_error(Errc::Corrupt, "the quantization record has no string field 'format'");
  }
  const std::string& name = format->as_string();
  if (name == "float8_e4m3fn") return DType::F8E4M3;
  if (name == "float8_e5m2") return DType::F8E5M2;
  return make_error(Errc::Unsupported,
                    strf("quantization format '%s' is not a supported FP8 format (float8_e4m3fn, float8_e5m2)", name.c_str()));
}

}  // namespace
