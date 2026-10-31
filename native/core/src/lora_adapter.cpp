#include "zethus/core/lora_adapter.hpp"

#include <cmath>
#include <cstring>
#include <limits>

#include "zethus/runtime/strutil.hpp"

namespace zethus::lora {
namespace {

float sanitize(float value) { return std::isfinite(value) ? value : 0.0f; }

// Round to nearest, ties to even: the rule both bf16 and the int8 encoder use here, and the rule a GPU's conversion
// instruction applies, so a host encode and a device encode agree.
float round_half_even(float value) {
  const float rounded = std::nearbyint(value);  // the default rounding mode is to nearest, ties to even
  return rounded;
}

}  // namespace

float bf16_to_f32(std::uint16_t value) noexcept {
  const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof out);
  return out;
}

std::uint16_t f32_to_bf16(float value) noexcept {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof bits);
  const std::uint32_t rounded = bits + 0x7fffu + ((bits >> 16) & 1u);  // round to nearest, ties to even
  return static_cast<std::uint16_t>(rounded >> 16);
}

// E4M3 as the OCP/FP8 checkpoints define it: sign, four exponent bits with a bias of 7, three mantissa bits, subnormals
// at exponent 0, and the two largest-magnitude patterns reserved - 0x7f is NaN and 0x7e is 448. Decoding is exact.
float e4m3_to_f32(std::uint8_t value) noexcept {
  const int sign = (value >> 7) & 1;
  const int exponent = (value >> 3) & 0x0f;
  const int mantissa = value & 0x07;
  if (exponent == 0x0f && mantissa == 0x07) return std::numeric_limits<float>::quiet_NaN();
  float magnitude;
  if (exponent == 0) {
    magnitude = static_cast<float>(mantissa) * (1.0f / 8.0f) * std::ldexp(1.0f, -6);
  } else {
    magnitude = (1.0f + static_cast<float>(mantissa) / 8.0f) * std::ldexp(1.0f, exponent - 7);
  }
  return sign != 0 ? -magnitude : magnitude;
}

std::uint8_t f32_to_e4m3(float value) noexcept {
  if (std::isnan(value)) return 0x7f;
  const int sign = std::signbit(value) ? 1 : 0;
  float magnitude = std::fabs(value);
  if (magnitude == 0.0f) return static_cast<std::uint8_t>(sign << 7);
  if (magnitude >= 448.0f) return static_cast<std::uint8_t>((sign << 7) | 0x7e);  // saturate to the largest finite
  if (magnitude < std::ldexp(1.0f, -9)) {  // below half the smallest subnormal: rounds to zero
    return static_cast<std::uint8_t>(sign << 7);
  }
  if (magnitude < std::ldexp(1.0f, -6)) {  // subnormal: mantissa = round(magnitude / 2^-9)
    const float scaled = round_half_even(magnitude / std::ldexp(1.0f, -9));
    int mantissa = static_cast<int>(scaled);
    if (mantissa >= 8) return static_cast<std::uint8_t>((sign << 7) | 0x08);  // rounded up into the normal range
    return static_cast<std::uint8_t>((sign << 7) | mantissa);
  }
  int exponent = 0;
  float norm = std::frexp(magnitude, &exponent);  // magnitude = norm * 2^exponent, norm in [0.5, 1)
  int biased = exponent - 1 + 7;                  // the leading 1 makes the effective exponent exponent - 1
  int mantissa = static_cast<int>(round_half_even((norm * 2.0f - 1.0f) * 8.0f));
  if (mantissa >= 8) {
    mantissa = 0;
    ++biased;
  }
  // Exponent 15 is a real bracket here - its finite values run to 448 - and only 0x7f is NaN, so the top of the range is
  // 0x7e (mantissa 6). Capping at 15 too early is what a first version of this did, and it truncated every value above
  // 256 to 448.
  if (biased > 0x0f) return static_cast<std::uint8_t>((sign << 7) | 0x7e);
  if (biased == 0x0f && mantissa > 6) return static_cast<std::uint8_t>((sign << 7) | 0x7e);
  return static_cast<std::uint8_t>((sign << 7) | (biased << 3) | mantissa);
}

Result<double> peft_factor(const Adapter& adapter) {
  if (adapter.rank <= 0) {
    return make_error(Errc::InvalidArgument, strf("a LoRA adapter needs a rank of at least 1 (got %lld)",
                                                  static_cast<long long>(adapter.rank)));
  }
  if (!std::isfinite(adapter.alpha) || !std::isfinite(adapter.strength)) {
    return make_error(Errc::InvalidArgument, "a LoRA adapter's alpha and strength must be finite");
  }
  // PEFT forms `lora_alpha / r` once and the strength multiplies that: one division in double, then one product.
  const double scaling = adapter.alpha / static_cast<double>(adapter.rank);
  return scaling * adapter.strength;
}

Result<Matrix> decode(const std::uint8_t* data, std::int64_t rows, std::int64_t cols, Storage storage,
                      std::span<const float> row_scales, float tensor_scale) {
  if (rows <= 0 || cols <= 0) {
    return make_error(Errc::InvalidArgument, strf("a tensor of %lld x %lld is not one", static_cast<long long>(rows),
                                                  static_cast<long long>(cols)));
  }
  if (data == nullptr) return make_error(Errc::InvalidArgument, "the base tensor has no data");
  if (!row_scales.empty() && static_cast<std::int64_t>(row_scales.size()) != rows) {
    return make_error(Errc::InvalidArgument,
                      strf("%zu row scales were given for %lld rows", row_scales.size(), static_cast<long long>(rows)));
  }
  const std::size_t count = static_cast<std::size_t>(rows * cols);
  Matrix out;
  out.rows = rows;
  out.cols = cols;
  out.values.resize(count);
  const auto scale_of = [&row_scales, tensor_scale](std::int64_t row) {
    return row_scales.empty() ? tensor_scale : row_scales[static_cast<std::size_t>(row)];
  };
  for (std::int64_t row = 0; row < rows; ++row) {
    const std::size_t base = static_cast<std::size_t>(row * cols);
    const float scale = scale_of(row);
    for (std::int64_t col = 0; col < cols; ++col) {
      const std::size_t at = base + static_cast<std::size_t>(col);
      switch (storage) {
        case Storage::F32: {
          float value = 0.0f;
          std::memcpy(&value, data + at * sizeof(float), sizeof value);
          out.values[at] = value;
          break;
        }
        case Storage::Bf16: {
          std::uint16_t bits = 0;
          std::memcpy(&bits, data + at * sizeof(std::uint16_t), sizeof bits);
          out.values[at] = bf16_to_f32(bits);
          break;
        }
        case Storage::Int8:
          out.values[at] = static_cast<float>(reinterpret_cast<const std::int8_t*>(data)[at]) * scale;
          break;
        case Storage::Fp8E4M3:
          out.values[at] = e4m3_to_f32(data[at]) * scale;
          break;
      }
    }
  }
  return out;
}

Result<Matrix> apply(const Matrix& base, const Adapter& adapter) {
  auto factor = peft_factor(adapter);
  if (!factor) return std::move(factor).take_error();
  const double scale = factor.value();
  if (base.rows <= 0 || base.cols <= 0 ||
      base.values.size() != static_cast<std::size_t>(base.rows * base.cols)) {
    return make_error(Errc::InvalidArgument, "the base tensor's shape and its values disagree");
  }
  if (adapter.a.rows != adapter.rank || adapter.a.cols != base.cols ||
      adapter.a.values.size() != static_cast<std::size_t>(adapter.a.rows * adapter.a.cols)) {
    return make_error(Errc::InvalidArgument,
                      strf("the adapter's A is %lld x %lld for a rank of %lld and a base of %lld columns",
                           static_cast<long long>(adapter.a.rows), static_cast<long long>(adapter.a.cols),
                           static_cast<long long>(adapter.rank), static_cast<long long>(base.cols)));
  }
  if (adapter.b.rows != base.rows || adapter.b.cols != adapter.rank ||
      adapter.b.values.size() != static_cast<std::size_t>(adapter.b.rows * adapter.b.cols)) {
    return make_error(Errc::InvalidArgument,
                      strf("the adapter's B is %lld x %lld for a base of %lld rows and a rank of %lld",
                           static_cast<long long>(adapter.b.rows), static_cast<long long>(adapter.b.cols),
                           static_cast<long long>(base.rows), static_cast<long long>(adapter.rank)));
  }

  const float factor_f = static_cast<float>(scale);  // the one rounding of the factor, as PEFT does it
  Matrix out = base;
  // The delta is B A, accumulated over the rank in ascending order (the order B @ A sums in), then scaled and added.
  std::vector<float> delta(static_cast<std::size_t>(base.rows * base.cols), 0.0f);
  for (std::int64_t row = 0; row < base.rows; ++row) {
    for (std::int64_t col = 0; col < base.cols; ++col) {
      float sum = 0.0f;
      for (std::int64_t k = 0; k < adapter.rank; ++k) {
        const float b = adapter.b.values[static_cast<std::size_t>(row * adapter.rank + k)];
        const float a = adapter.a.values[static_cast<std::size_t>(k * base.cols + col)];
        sum += b * a;
      }
      delta[static_cast<std::size_t>(row * base.cols + col)] = sum;
    }
  }
  for (std::size_t i = 0; i < out.values.size(); ++i) {
    out.values[i] = base.values[i] + factor_f * delta[i];
  }
  return out;
}

Result<std::vector<float>> branch(const Matrix& base, const Adapter& adapter, const float* x, std::int64_t tokens) {
  auto factor = peft_factor(adapter);
  if (!factor) return std::move(factor).take_error();
  const float factor_f = static_cast<float>(factor.value());
  if (tokens <= 0) {
    return make_error(Errc::InvalidArgument, strf("a branch over %lld activations is not one", static_cast<long long>(tokens)));
  }
  if (x == nullptr) return make_error(Errc::InvalidArgument, "the branch has no activations");
  if (base.rows <= 0 || base.cols <= 0 || base.values.size() != static_cast<std::size_t>(base.rows * base.cols)) {
    return make_error(Errc::InvalidArgument, "the base tensor's shape and its values disagree");
  }
  if (adapter.a.rows != adapter.rank || adapter.a.cols != base.cols ||
      adapter.a.values.size() != static_cast<std::size_t>(adapter.a.rows * adapter.a.cols)) {
    return make_error(Errc::InvalidArgument, "the adapter's A does not match the base's columns and its rank");
  }
  if (adapter.b.rows != base.rows || adapter.b.cols != adapter.rank ||
      adapter.b.values.size() != static_cast<std::size_t>(adapter.b.rows * adapter.b.cols)) {
    return make_error(Errc::InvalidArgument, "the adapter's B does not match the base's rows and its rank");
  }
  std::vector<float> out(static_cast<std::size_t>(tokens * base.rows), 0.0f);
  std::vector<float> down(static_cast<std::size_t>(adapter.rank), 0.0f);
  for (std::int64_t token = 0; token < tokens; ++token) {
    const float* row = x + static_cast<std::int64_t>(token * base.cols);
    // A x: one value per rank, summed over the input channels in ascending order.
    for (std::int64_t r = 0; r < adapter.rank; ++r) {
      float sum = 0.0f;
      const float* a_row = adapter.a.values.data() + static_cast<std::size_t>(r * base.cols);
      for (std::int64_t c = 0; c < base.cols; ++c) sum += a_row[static_cast<std::size_t>(c)] * row[c];
      down[static_cast<std::size_t>(r)] = sum;
    }
    // y = W0 x + factor * B (A x): the base product first, then the branch, the factor applied to the branch's sum.
    float* target = out.data() + static_cast<std::size_t>(token * base.rows);
    for (std::int64_t o = 0; o < base.rows; ++o) {
      const float* w_row = base.values.data() + static_cast<std::size_t>(o * base.cols);
      float base_sum = 0.0f;
      for (std::int64_t c = 0; c < base.cols; ++c) base_sum += w_row[static_cast<std::size_t>(c)] * row[c];
      float branch_sum = 0.0f;
      const float* b_row = adapter.b.values.data() + static_cast<std::size_t>(o * adapter.rank);
      for (std::int64_t r = 0; r < adapter.rank; ++r) {
        branch_sum += b_row[static_cast<std::size_t>(r)] * down[static_cast<std::size_t>(r)];
      }
      target[static_cast<std::size_t>(o)] = base_sum + factor_f * branch_sum;
    }
  }
  return out;
}

Result<std::vector<std::uint16_t>> encode_bf16(const Matrix& matrix) {
  if (matrix.values.size() != static_cast<std::size_t>(matrix.rows * matrix.cols)) {
    return make_error(Errc::InvalidArgument, "the tensor's shape and its values disagree");
  }
  std::vector<std::uint16_t> out(matrix.values.size());
  for (std::size_t i = 0; i < out.size(); ++i) out[i] = f32_to_bf16(matrix.values[i]);
  return out;
}

Result<std::vector<std::int8_t>> encode_int8(const Matrix& matrix, std::vector<float>& row_scales) {
  if (matrix.rows <= 0 || matrix.cols <= 0 ||
      matrix.values.size() != static_cast<std::size_t>(matrix.rows * matrix.cols)) {
    return make_error(Errc::InvalidArgument, "the tensor's shape and its values disagree");
  }
  std::vector<std::int8_t> out(matrix.values.size(), 0);
  row_scales.assign(static_cast<std::size_t>(matrix.rows), 1.0f);
  for (std::int64_t row = 0; row < matrix.rows; ++row) {
    const std::size_t base = static_cast<std::size_t>(row * matrix.cols);
    float peak = 0.0f;
    for (std::int64_t col = 0; col < matrix.cols; ++col) {
      peak = std::max(peak, std::fabs(sanitize(matrix.values[base + static_cast<std::size_t>(col)])));
    }
    // An empty row keeps a scale of 1 and encodes to zeros, the convention the ConvRot checkpoints use.
    const float scale = peak > 0.0f ? peak / 127.0f : 1.0f;
    row_scales[static_cast<std::size_t>(row)] = scale;
    for (std::int64_t col = 0; col < matrix.cols; ++col) {
      const float value = sanitize(matrix.values[base + static_cast<std::size_t>(col)]);
      float quantized = round_half_even(value / scale);
      quantized = std::min(127.0f, std::max(-127.0f, quantized));
      out[base + static_cast<std::size_t>(col)] = static_cast<std::int8_t>(quantized);
    }
  }
  return out;
}

}  // namespace zethus::lora
