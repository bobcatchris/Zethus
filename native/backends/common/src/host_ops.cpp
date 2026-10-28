#include "zethus/backend/host_ops.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::backend {
namespace {

// Loads n elements starting at element `first` of a tensor of type t into float32.
void load_row(DType t, const void* base, std::uint64_t first, std::uint64_t n, float* out) noexcept {
  switch (t) {
    case DType::F32: {
      std::memcpy(out, static_cast<const float*>(base) + first, static_cast<std::size_t>(n) * sizeof(float));
      break;
    }
    case DType::BF16: {
      const auto* p = static_cast<const std::uint16_t*>(base) + first;
      for (std::uint64_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p[i]);
      break;
    }
    case DType::F16: {
      const auto* p = static_cast<const std::uint16_t*>(base) + first;
      for (std::uint64_t i = 0; i < n; ++i) out[i] = f16_to_f32(p[i]);
      break;
    }
    default: break;  // never reached: host_ops_supports() admits only the three types above
  }
}

// Rounds n float32 values to type t (nearest even) and stores them from element `first`.
void store_row(DType t, void* base, std::uint64_t first, std::uint64_t n, const float* in) noexcept {
  switch (t) {
    case DType::F32: {
      std::memcpy(static_cast<float*>(base) + first, in, static_cast<std::size_t>(n) * sizeof(float));
      break;
    }
    case DType::BF16: {
      auto* p = static_cast<std::uint16_t*>(base) + first;
      for (std::uint64_t i = 0; i < n; ++i) p[i] = f32_to_bf16(in[i]);
      break;
    }
    case DType::F16: {
      auto* p = static_cast<std::uint16_t*>(base) + first;
      for (std::uint64_t i = 0; i < n; ++i) p[i] = f32_to_f16(in[i]);
      break;
    }
    default: break;
  }
}

std::vector<float> load_vector(DType t, const void* base, std::uint64_t n) {
  std::vector<float> out(static_cast<std::size_t>(n));
  load_row(t, base, 0, n, out.data());
  return out;
}

constexpr float kGeluScale = 0.7978845608028654f;  // sqrt(2 / pi)
constexpr float kGeluCubic = 0.044715f;

inline float gelu_tanh(float x) noexcept {
  const float inner = kGeluScale * (x + kGeluCubic * x * x * x);
  return 0.5f * x * (1.0f + std::tanh(inner));
}

inline float sigmoid(float g) noexcept { return 1.0f / (1.0f + std::exp(-g)); }

Status run_row_norm(const OpProblem& p, const OpOperands& o) {
  const auto cols = static_cast<std::uint64_t>(p.cols);
  std::size_t at = 2;
  std::vector<float> weight, scale, shift;
  if (p.has(ZETHUS_ROWNORM_WEIGHT)) weight = load_vector(p.aux_dtype, o.ptr[at++], cols);
  if (p.has(ZETHUS_ROWNORM_SCALE)) scale = load_vector(p.aux_dtype, o.ptr[at++], cols);
  if (p.has(ZETHUS_ROWNORM_SHIFT)) shift = load_vector(p.aux_dtype, o.ptr[at++], cols);
  const bool rms = p.has(ZETHUS_ROWNORM_RMS);
  const bool plus_one = p.has(ZETHUS_ROWNORM_SCALE_PLUS_ONE);
  std::vector<float> row(static_cast<std::size_t>(cols));
  for (std::int64_t r = 0; r < p.rows; ++r) {
    const std::uint64_t first = static_cast<std::uint64_t>(r) * cols;
    load_row(p.dtype, o.ptr[0], first, cols, row.data());
    float inv = 1.0f;
    if (rms) {
      double sum = 0.0;
      for (float v : row) sum += static_cast<double>(v) * static_cast<double>(v);
      const float mean = static_cast<float>(sum / static_cast<double>(cols));
      inv = 1.0f / std::sqrt(mean + p.eps);
    }
    for (std::size_t c = 0; c < row.size(); ++c) {
      float v = row[c];
      if (rms) v *= inv;
      if (!weight.empty()) v *= weight[c];
      if (!scale.empty()) v *= plus_one ? 1.0f + scale[c] : scale[c];
      if (!shift.empty()) v += shift[c];
      row[c] = v;
    }
    store_row(p.dtype, o.ptr[1], first, cols, row.data());
  }
  return {};
}

Status run_bias_add(const OpProblem& p, const OpOperands& o) {
  const auto cols = static_cast<std::uint64_t>(p.cols);
  const std::vector<float> bias = load_vector(p.aux_dtype, o.ptr[2], cols);
  std::vector<float> row(static_cast<std::size_t>(cols));
  for (std::int64_t r = 0; r < p.rows; ++r) {
    const std::uint64_t first = static_cast<std::uint64_t>(r) * cols;
    load_row(p.dtype, o.ptr[0], first, cols, row.data());
    for (std::size_t c = 0; c < row.size(); ++c) row[c] += bias[c];
    store_row(p.dtype, o.ptr[1], first, cols, row.data());
  }
  return {};
}

Status run_gelu_tanh(const OpProblem& p, const OpOperands& o) {
  const auto cols = static_cast<std::uint64_t>(p.cols);
  std::vector<float> row(static_cast<std::size_t>(cols));
  for (std::int64_t r = 0; r < p.rows; ++r) {
    const std::uint64_t first = static_cast<std::uint64_t>(r) * cols;
    load_row(p.dtype, o.ptr[0], first, cols, row.data());
    for (float& v : row) v = gelu_tanh(v);
    store_row(p.dtype, o.ptr[1], first, cols, row.data());
  }
  return {};
}

Status run_softmax_rows(const OpProblem& p, const OpOperands& o) {
  const auto cols = static_cast<std::uint64_t>(p.cols);
  const DType out_type = p.has(ZETHUS_SOFTMAX_OUTPUT_AUX) ? p.aux_dtype : p.dtype;
  std::vector<float> row(static_cast<std::size_t>(cols));
  for (std::int64_t r = 0; r < p.rows; ++r) {
    const std::uint64_t first = static_cast<std::uint64_t>(r) * cols;
    load_row(p.dtype, o.ptr[0], first, cols, row.data());
    float peak = row[0];
    for (float v : row) peak = v > peak ? v : peak;
    double sum = 0.0;
    for (float& v : row) {
      v = std::exp(v - peak);
      sum += static_cast<double>(v);
    }
    const float denominator = static_cast<float>(sum);
    for (float& v : row) v /= denominator;
    store_row(out_type, o.ptr[1], first, cols, row.data());
  }
  return {};
}

Status run_heads_split(const OpProblem& p, const OpOperands& o) {
  const auto tokens = static_cast<std::uint64_t>(p.rows);
  const auto heads = static_cast<std::uint64_t>(p.heads);
  const auto d = static_cast<std::uint64_t>(p.head_dim);
  const bool rope = p.has(ZETHUS_HEADS_SPLIT_ROPE);
  const std::uint64_t half = d / 2;
  std::vector<float> in(static_cast<std::size_t>(d)), out(static_cast<std::size_t>(d));
  std::vector<float> cosv(static_cast<std::size_t>(half)), sinv(static_cast<std::size_t>(half));
  for (std::uint64_t t = 0; t < tokens; ++t) {
    for (std::uint64_t h = 0; h < heads; ++h) {
      load_row(p.dtype, o.ptr[0], t * heads * d + h * d, d, in.data());
      const std::uint64_t destination = (h * tokens + t) * d;
      if (!rope) {
        store_row(p.dtype, o.ptr[1], destination, d, in.data());
        continue;
      }
      load_row(p.aux_dtype, o.ptr[2], (h * tokens + t) * half, half, cosv.data());
      load_row(p.aux_dtype, o.ptr[3], (h * tokens + t) * half, half, sinv.data());
      for (std::uint64_t i = 0; i < half; ++i) {
        const float a = in[i], b = in[half + i];
        out[i] = a * cosv[i] - b * sinv[i];
        out[half + i] = b * cosv[i] + a * sinv[i];
      }
      store_row(p.dtype, o.ptr[1], destination, d, out.data());
    }
  }
  return {};
}

Status run_heads_merge(const OpProblem& p, const OpOperands& o) {
  const auto tokens = static_cast<std::uint64_t>(p.rows);
  const auto heads = static_cast<std::uint64_t>(p.heads);
  const auto d = static_cast<std::uint64_t>(p.head_dim);
  const bool gated = p.has(ZETHUS_HEADS_MERGE_GATE);
  std::vector<float> row(static_cast<std::size_t>(d));
  float gate = 0.0f;
  for (std::uint64_t t = 0; t < tokens; ++t) {
    for (std::uint64_t h = 0; h < heads; ++h) {
      load_row(p.dtype, o.ptr[0], (h * tokens + t) * d, d, row.data());
      if (gated) {
        load_row(p.aux_dtype, o.ptr[2], t * heads + h, 1, &gate);
        const float factor = p.scalar * sigmoid(gate);
        for (float& v : row) v *= factor;
      }
      store_row(p.dtype, o.ptr[1], t * heads * d + h * d, d, row.data());
    }
  }
  return {};
}

Status run_gated_residual(const OpProblem& p, const OpOperands& o) {
  const auto cols = static_cast<std::uint64_t>(p.cols);
  const std::vector<float> gate = load_vector(p.aux_dtype, o.ptr[2], cols);
  std::vector<float> x(static_cast<std::size_t>(cols)), a(static_cast<std::size_t>(cols));
  for (std::int64_t r = 0; r < p.rows; ++r) {
    const std::uint64_t first = static_cast<std::uint64_t>(r) * cols;
    load_row(p.dtype, o.ptr[0], first, cols, x.data());
    load_row(p.dtype, o.ptr[1], first, cols, a.data());
    for (std::size_t c = 0; c < x.size(); ++c) x[c] += a[c] * gate[c];
    store_row(p.dtype, o.ptr[3], first, cols, x.data());
  }
  return {};
}

}  // namespace

bool host_ops_dtype_supported(DType type) noexcept {
  return type == DType::F32 || type == DType::BF16 || type == DType::F16;
}

Status host_ops_supports(const OpProblem& p) {
  if (!host_ops_dtype_supported(p.dtype)) {
    return make_error(Errc::Unsupported, strf("the host reference stores operation tensors as F32, BF16 or F16; %s is not one of them (%s)",
                                              dtype_name(p.dtype), describe_op(p).c_str()));
  }
  if (op_uses_aux(p.kind, p.flags) && !host_ops_dtype_supported(p.aux_dtype)) {
    return make_error(Errc::Unsupported, strf("the host reference stores operation vectors as F32, BF16 or F16; %s is not one of them (%s)",
                                              dtype_name(p.aux_dtype), describe_op(p).c_str()));
  }
  return {};
}

Status host_op_run(const OpProblem& p, const OpOperands& o) {
  if (Status supported = host_ops_supports(p); !supported.ok()) return supported;
  for (std::size_t i = 0; i < o.count; ++i) {
    if (o.ptr[i] == nullptr) return make_error(Errc::InvalidArgument, "the host reference operation was given a null operand");
  }
  switch (p.kind) {
    case OpKind::RowNorm: return run_row_norm(p, o);
    case OpKind::BiasAdd: return run_bias_add(p, o);
    case OpKind::GeluTanh: return run_gelu_tanh(p, o);
    case OpKind::SoftmaxRows: return run_softmax_rows(p, o);
    case OpKind::HeadsSplit: return run_heads_split(p, o);
    case OpKind::HeadsMerge: return run_heads_merge(p, o);
    case OpKind::GatedResidual: return run_gated_residual(p, o);
  }
  return make_error(Errc::Unsupported, strf("the host reference has no implementation of %s", describe_op(p).c_str()));
}

}  // namespace zethus::backend
