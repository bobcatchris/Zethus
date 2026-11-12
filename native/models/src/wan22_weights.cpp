#include "zethus/models/wan22_weights.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::models::wan22 {

namespace {

std::string qname(std::string_view key) { return "'" + std::string(key) + "'"; }

bool is_float(DType t) noexcept { return t == DType::F32 || t == DType::BF16 || t == DType::F16; }

// A float tensor decoded to float32: the scale and the bias are one row per output, small enough to
// read whole. F32 is copied; BF16 and F16 are widened with the same round-to-nearest-even the device uses.
Result<std::vector<float>> read_floats(const SafetensorsFile& file, const TensorInfo& info) {
  if (!is_float(info.dtype)) {
    return make_error(Errc::Unsupported, strf("tensor %s is %s; a scale or bias is F32, BF16 or F16", qname(info.name).c_str(),
                                              dtype_name(info.dtype)));
  }
  Result<std::span<const std::byte>> raw = file.tensor_bytes(info);
  if (!raw) return std::move(raw).take_error();
  const std::byte* src = raw.value().data();
  std::vector<float> out(static_cast<std::size_t>(info.element_count));
  switch (info.dtype) {
    case DType::F32:
      std::memcpy(out.data(), src, out.size() * sizeof(float));
      break;
    case DType::BF16:
      for (std::size_t i = 0; i < out.size(); ++i) {
        std::uint16_t h;
        std::memcpy(&h, src + 2 * i, sizeof h);
        out[i] = bf16_to_f32(h);
      }
      break;
    default:
      for (std::size_t i = 0; i < out.size(); ++i) {
        std::uint16_t h;
        std::memcpy(&h, src + 2 * i, sizeof h);
        out[i] = f16_to_f32(h);
      }
      break;
  }
  return out;
}

// `rows` output rows of  float32(int8) * float32(row scale)  stored as `storage`: one float32 product,
// rounded once to the narrow types (the same value as decoding to float32 first and encoding after).
void dequantize_rows(const std::int8_t* q, const float* scales, std::size_t cols, DType storage, std::byte* dst, std::size_t rows) {
  for (std::size_t row = 0; row < rows; ++row) {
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

// The rows of a block: about `block_elements` weights, never less than one row (a row is never cut).
std::uint64_t rows_per_block(std::uint64_t row_elements, std::uint64_t block_elements) noexcept {
  return std::max<std::uint64_t>(1, block_elements / std::max<std::uint64_t>(row_elements, 1));
}

Status ask(const std::function<bool()>* cancel, std::string_view stem) {
  if (cancel != nullptr && (*cancel)()) {
    return make_error(Errc::Cancelled, strf("the job was cancelled while loading %s", qname(stem).c_str()));
  }
  return {};
}

}  // namespace

const char* tensor_kind_name(TensorKind kind) noexcept {
  switch (kind) {
    case TensorKind::LinearData: return "linear_data";
    case TensorKind::LinearScale: return "linear_scale";
    case TensorKind::Bias: return "bias";
    case TensorKind::Modulation: return "modulation";
    case TensorKind::Norm: return "norm";
    case TensorKind::Plain: return "plain";
  }
  return "plain";
}

TensorKind classify_tensor(std::string_view name) noexcept {
  if (name.ends_with(".weight._data")) return TensorKind::LinearData;
  if (name.ends_with(".weight._scale")) return TensorKind::LinearScale;
  if (name.ends_with(".bias")) return TensorKind::Bias;
  if (name.ends_with(".modulation")) return TensorKind::Modulation;
  if (name.ends_with(".weight") && name.find("norm") != std::string_view::npos) return TensorKind::Norm;
  return TensorKind::Plain;
}

std::string_view linear_stem_of(std::string_view name) noexcept {
  if (name.ends_with(".weight._data")) return name.substr(0, name.size() - 13);
  if (name.ends_with(".weight._scale")) return name.substr(0, name.size() - 14);
  return {};
}

Result<QuantoLinear> load_quanto_linear(const SafetensorsFile& file, std::string_view stem, DType storage,
                                        const std::function<bool()>* cancel, std::uint64_t block_elements) {
  if (!is_float(storage)) {
    return make_error(Errc::Unsupported, strf("a Wan linear is stored as F32, BF16 or F16, not %s", dtype_name(storage)));
  }
  const std::string data_key = std::string(stem) + ".weight._data";
  const std::string scale_key = std::string(stem) + ".weight._scale";
  const std::string bias_key = std::string(stem) + ".bias";

  const TensorInfo* data = file.index().find(data_key);
  if (data == nullptr) return make_error(Errc::NotFound, strf("the checkpoint has no tensor %s", qname(data_key).c_str()));
  if (data->dtype != DType::I8) {
    return make_error(Errc::InvalidArgument, strf("tensor %s is %s; a quanto weight is I8", qname(data_key).c_str(), dtype_name(data->dtype)));
  }
  if (data->rank != 2) {
    return make_error(Errc::InvalidArgument, strf("tensor %s has rank %u, expected a matrix [out, in]", qname(data_key).c_str(), data->rank));
  }
  if (data->dims[0] == 0 || data->dims[1] == 0 || data->dims[0] > std::numeric_limits<std::uint32_t>::max() ||
      data->dims[1] > std::numeric_limits<std::uint32_t>::max() || data->element_count > kMaxLayerElements) {
    return make_error(Errc::LimitExceeded, strf("tensor %s has an extent outside what a Wan linear may have", qname(data_key).c_str()));
  }
  const std::uint32_t out_features = static_cast<std::uint32_t>(data->dims[0]);
  const std::uint32_t in_features = static_cast<std::uint32_t>(data->dims[1]);

  const TensorInfo* scale = file.index().find(scale_key);
  if (scale == nullptr) {
    return make_error(Errc::Corrupt, strf("the quanto weight %s has no %s", qname(data_key).c_str(), qname(scale_key).c_str()));
  }
  if (!is_float(scale->dtype) || scale->element_count != out_features || scale->rank == 0 || scale->rank > 2 ||
      (scale->rank == 2 && scale->dims[1] != 1) || (scale->rank == 1 && scale->dims[0] != out_features)) {
    return make_error(Errc::InvalidArgument, strf("%s must be a float with one scale per output row (%u)", qname(scale_key).c_str(), out_features));
  }
  Result<std::vector<float>> scales = read_floats(file, *scale);
  if (!scales) return std::move(scales).take_error();

  std::vector<float> bias;
  if (const TensorInfo* binfo = file.index().find(bias_key)) {
    if (!is_float(binfo->dtype) || binfo->rank != 1 || binfo->element_count != out_features) {
      return make_error(Errc::InvalidArgument, strf("%s must be a float vector of one bias per output row (%u)", qname(bias_key).c_str(), out_features));
    }
    Result<std::vector<float>> read = read_floats(file, *binfo);
    if (!read) return std::move(read).take_error();
    bias = std::move(read).value();
  }

  Result<std::span<const std::byte>> quantized = file.tensor_bytes(*data);
  if (!quantized) return std::move(quantized).take_error();
  const auto* q = reinterpret_cast<const std::int8_t*>(quantized.value().data());

  QuantoLinear out;
  out.out_features = out_features;
  out.in_features = in_features;
  out.storage = storage;
  out.weight.resize(static_cast<std::size_t>(data->element_count) * dtype_size(storage));
  out.bias = std::move(bias);

  const std::size_t row_bytes = static_cast<std::size_t>(in_features) * dtype_size(storage);
  const std::size_t slice_rows = static_cast<std::size_t>(rows_per_block(in_features, block_elements));
  for (std::size_t row = 0; row < out_features; row += slice_rows) {
    if (row != 0) {
      if (Status asked = ask(cancel, stem); !asked.ok()) return std::move(asked).take_error();
    }
    const std::size_t count = std::min<std::size_t>(slice_rows, out_features - row);
    dequantize_rows(q + row * in_features, scales.value().data() + row, in_features, storage,
                    out.weight.data() + row * row_bytes, count);
  }
  return out;
}

Result<TensorInventory> inventory(const SafetensorsFile& file) {
  TensorInventory inv;
  std::vector<std::string> data_stems;
  std::vector<std::string> scale_stems;
  inv.entries.reserve(file.index().tensors.size());
  for (const TensorInfo& t : file.index().tensors) {
    const TensorKind kind = classify_tensor(t.name);
    inv.entries.emplace_back(t.name, kind);
    if (kind == TensorKind::LinearData) {
      data_stems.emplace_back(linear_stem_of(t.name));
    } else if (kind == TensorKind::LinearScale) {
      scale_stems.emplace_back(linear_stem_of(t.name));
    }
  }
  std::sort(data_stems.begin(), data_stems.end());
  std::sort(scale_stems.begin(), scale_stems.end());
  for (const std::string& stem : data_stems) {
    if (!std::binary_search(scale_stems.begin(), scale_stems.end(), stem)) {
      return make_error(Errc::Corrupt, strf("the quanto weight %s.weight._data has no %s.weight._scale", qname(stem).c_str(), qname(stem).c_str()));
    }
  }
  for (const std::string& stem : scale_stems) {
    if (!std::binary_search(data_stems.begin(), data_stems.end(), stem)) {
      return make_error(Errc::Corrupt, strf("the quanto scale %s.weight._scale has no %s.weight._data", qname(stem).c_str(), qname(stem).c_str()));
    }
  }
  inv.linear_stems = std::move(data_stems);
  return inv;
}

}  // namespace zethus::models::wan22