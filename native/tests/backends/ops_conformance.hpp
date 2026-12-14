// The operation cases of the backend conformance suite (ABI 1.1 and 1.2): ROW_NORM (with its SILU flag),
// BIAS_ADD, GELU_TANH, SOFTMAX_ROWS, HEADS_SPLIT, HEADS_MERGE, GATED_RESIDUAL, ADD, DEPTH_TO_SPACE and CONV.
//
// The arrangement is the GEMM suite's: one set of cases, run through the C ABI against every plugin, the
// host-only mock on every build and the vendor plugins when a GPU is available. The expected values come
// from an oracle written here straight from the definitions in zethus/abi/backend.h, in double precision;
// it shares no code with any plugin, and it does not use the plugin kit's own buffer layout either.
//
// These operations are transcendental, so the data are ordinary decimals rather than the dyadic numbers
// the GEMM suite uses. The oracle sees exactly the values the device sees (every input is rounded to its
// storage type before the oracle reads it) and the result is judged within the tolerance of the output
// type: a few float32 ulps, or one ulp of BF16/F16 plus the float32 rounding noise of the arithmetic.
//
// Every operand lives in a buffer of its own, with guard elements set to NaN before and after it. A kernel
// that reads the wrong offset, writes outside its extent or modifies an input shows at once.
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "gemm_conformance_cases.hpp"

namespace zethus::conformance {

// ------------------------------------------------------------------------------------ flag shorthands

inline constexpr std::uint32_t kNormRms = ZETHUS_ROWNORM_RMS;
inline constexpr std::uint32_t kNormWeight = ZETHUS_ROWNORM_WEIGHT;
inline constexpr std::uint32_t kNormScale = ZETHUS_ROWNORM_SCALE;
inline constexpr std::uint32_t kNormShift = ZETHUS_ROWNORM_SHIFT;
inline constexpr std::uint32_t kNormScalePlusOne = ZETHUS_ROWNORM_SCALE_PLUS_ONE;
inline constexpr std::uint32_t kNormSilu = ZETHUS_ROWNORM_SILU;
inline constexpr std::uint32_t kNormL2Clamp = ZETHUS_ROWNORM_L2_CLAMP;
inline constexpr std::uint32_t kSplitRope = ZETHUS_HEADS_SPLIT_ROPE;
inline constexpr std::uint32_t kMergeGate = ZETHUS_HEADS_MERGE_GATE;
inline constexpr std::uint32_t kMergeGateChannel = ZETHUS_HEADS_MERGE_GATE_CHANNEL;
inline constexpr std::uint32_t kSoftmaxOutputAux = ZETHUS_SOFTMAX_OUTPUT_AUX;
inline constexpr std::uint32_t kConvBias = ZETHUS_CONV_BIAS;
inline constexpr std::uint32_t kConvReplicate0 = ZETHUS_CONV_REPLICATE_AXIS0;
inline constexpr std::uint32_t kConvReplicate1 = ZETHUS_CONV_REPLICATE_AXIS1;
inline constexpr std::uint32_t kConvReplicate2 = ZETHUS_CONV_REPLICATE_AXIS2;
inline constexpr std::uint32_t kConvReflect0 = ZETHUS_CONV_REFLECT_AXIS0;
inline constexpr std::uint32_t kConvReflect1 = ZETHUS_CONV_REFLECT_AXIS1;
inline constexpr std::uint32_t kConvReflect2 = ZETHUS_CONV_REFLECT_AXIS2;
inline constexpr std::uint32_t kShuffleDropFirst = ZETHUS_DEPTH_TO_SPACE_DROP_FIRST;
inline constexpr std::uint32_t kShuffleWidthFirst = ZETHUS_DEPTH_TO_SPACE_WIDTH_FIRST;
inline constexpr std::uint32_t kTransposeBias = ZETHUS_CONV_TRANSPOSE_BIAS;
inline constexpr std::uint32_t kTransposeReplicate0 = ZETHUS_CONV_TRANSPOSE_REPLICATE_AXIS0;
inline constexpr std::uint32_t kTransposeReplicate1 = ZETHUS_CONV_TRANSPOSE_REPLICATE_AXIS1;
inline constexpr std::uint32_t kTransposeReplicate2 = ZETHUS_CONV_TRANSPOSE_REPLICATE_AXIS2;
inline constexpr std::uint32_t kHeadRopeNorm = ZETHUS_HEAD_ROPE_NORM;

inline std::uint64_t as_u64(std::int64_t v) { return static_cast<std::uint64_t>(v); }
inline std::size_t as_size(std::uint64_t v) { return static_cast<std::size_t>(v); }

// ------------------------------------------------------------------------------------------ a case

struct OpSpec {
  zethus_op_kind kind{ZETHUS_OP_INVALID};
  std::uint32_t flags{0};
  DType dtype{DType::F32};
  DType aux{DType::Invalid};  // Invalid: the operation takes no vectors or tables
  std::int64_t rows{1}, cols{0}, heads{0}, head_dim{0};
  double eps{0.0}, scalar{0.0};
  // The geometry of CONV and DEPTH_TO_SPACE (ABI 1.2); the other operations leave it alone. For DEPTH_TO_SPACE `stride` is the block, `cin`
  // must be cout times its volume and the rest is unused.
  std::int64_t extent[3]{1, 1, 1};
  std::int64_t cin{0}, cout{0}, groups{1};
  std::int64_t kernel[3]{1, 1, 1}, stride[3]{1, 1, 1}, dilation[3]{1, 1, 1}, pad_before[3]{0, 0, 0}, pad_after[3]{0, 0, 0};
  bool in_place{false};     // y is x: the same buffer at the same offset
  std::uint64_t offset{0};  // guard elements before every operand
  std::uint64_t tail{0};    // guard elements after every operand
  double magnitude{2.0};    // inputs are uniform in [-magnitude, magnitude]
  std::uint64_t seed{1};
};

inline bool spec_has_geometry(zethus_op_kind kind) {
  return kind == ZETHUS_OP_CONV || kind == ZETHUS_OP_DEPTH_TO_SPACE || kind == ZETHUS_OP_CONV_TRANSPOSE;
}

// The extent of the result along axis a, from the formulas in zethus/abi/backend.h (written again here, not taken from the plugin kit).
inline std::int64_t spec_out_extent(const OpSpec& s, int a) {
  if (s.kind == ZETHUS_OP_DEPTH_TO_SPACE) {
    return s.extent[a] * s.stride[a] - ((a == 0 && (s.flags & kShuffleDropFirst) != 0) ? 1 : 0);
  }
  if (s.kind == ZETHUS_OP_CONV_TRANSPOSE) {
    return (s.extent[a] - 1) * s.stride[a] + s.dilation[a] * (s.kernel[a] - 1) + 1 - s.pad_before[a] - s.pad_after[a];
  }
  return (s.pad_before[a] + s.extent[a] + s.pad_after[a] - s.dilation[a] * (s.kernel[a] - 1) - 1) / s.stride[a] + 1;
}

// The number of products that make up one element of y: what the float32 arithmetic of a device accumulates.
inline double spec_terms(const OpSpec& s) {
  if (s.kind != ZETHUS_OP_CONV && s.kind != ZETHUS_OP_CONV_TRANSPOSE) return 1.0;
  return static_cast<double>(s.kernel[0] * s.kernel[1] * s.kernel[2]) * static_cast<double>(s.cin / s.groups);
}

inline const char* op_label(zethus_op_kind kind) {
  switch (kind) {
    case ZETHUS_OP_ROW_NORM: return "ROW_NORM";
    case ZETHUS_OP_BIAS_ADD: return "BIAS_ADD";
    case ZETHUS_OP_GELU_TANH: return "GELU_TANH";
    case ZETHUS_OP_SOFTMAX_ROWS: return "SOFTMAX_ROWS";
    case ZETHUS_OP_HEADS_SPLIT: return "HEADS_SPLIT";
    case ZETHUS_OP_HEADS_MERGE: return "HEADS_MERGE";
    case ZETHUS_OP_GATED_RESIDUAL: return "GATED_RESIDUAL";
    case ZETHUS_OP_ADD: return "ADD";
    case ZETHUS_OP_DEPTH_TO_SPACE: return "DEPTH_TO_SPACE";
    case ZETHUS_OP_CONV: return "CONV";
    case ZETHUS_OP_CONV_TRANSPOSE: return "CONV_TRANSPOSE";
    case ZETHUS_OP_SNAKE: return "SNAKE";
    case ZETHUS_OP_CLAMP: return "CLAMP";
    case ZETHUS_OP_MUL: return "MUL";
    case ZETHUS_OP_SQRT: return "SQRT";
    case ZETHUS_OP_LOG: return "LOG";
    case ZETHUS_OP_DEQUANT_INT8: return "DEQUANT_INT8";
    case ZETHUS_OP_TILE_SCORES: return "TILE_SCORES";
    case ZETHUS_OP_SCATTER_GATED: return "SCATTER_GATED";
    case ZETHUS_OP_ROTATE_QUANT_INT8: return "ROTATE_QUANT_INT8";
    case ZETHUS_OP_DEQUANT_ACC: return "DEQUANT_ACC";
    case ZETHUS_OP_HEAD_ROPE: return "HEAD_ROPE";
    case ZETHUS_OP_SWIGLU_ACC: return "SWIGLU_ACC";
    case ZETHUS_OP_VSA_SELECT: return "VSA_SELECT";
    case ZETHUS_OP_CONVERT_ROWS: return "CONVERT_ROWS";
    case ZETHUS_OP_DIV_ROWS: return "DIV_ROWS";
    case ZETHUS_OP_FINITE_ROWS: return "FINITE_ROWS";
    default: return "?";
  }
}

inline std::string describe_op_spec(const OpSpec& s) {
  std::string text = strf("%s flags=0x%x %s/aux %s rows=%lld cols=%lld heads=%lld head_dim=%lld eps=%g scalar=%g in_place=%d offset=%llu "
                          "tail=%llu magnitude=%g",
                          op_label(s.kind), static_cast<unsigned>(s.flags), dtype_name(s.dtype), dtype_name(s.aux),
                          static_cast<long long>(s.rows), static_cast<long long>(s.cols), static_cast<long long>(s.heads),
                          static_cast<long long>(s.head_dim), s.eps, s.scalar, s.in_place ? 1 : 0,
                          static_cast<unsigned long long>(s.offset), static_cast<unsigned long long>(s.tail), s.magnitude);
  if (spec_has_geometry(s.kind)) {
    auto triple = [](const std::int64_t (&v)[3]) {
      return strf("%lld,%lld,%lld", static_cast<long long>(v[0]), static_cast<long long>(v[1]), static_cast<long long>(v[2]));
    };
    text += strf(" extent=%s cin=%lld cout=%lld groups=%lld kernel=%s stride=%s dilation=%s pad_before=%s pad_after=%s", triple(s.extent).c_str(),
                 static_cast<long long>(s.cin), static_cast<long long>(s.cout), static_cast<long long>(s.groups), triple(s.kernel).c_str(),
                 triple(s.stride).c_str(), triple(s.dilation).c_str(), triple(s.pad_before).c_str(), triple(s.pad_after).c_str());
  }
  return text;
}

// The ABI descriptor of a spec.
inline zethus_op_desc to_op_desc(const OpSpec& s) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = s.kind;
  d.flags = s.flags;
  d.dtype = static_cast<zethus_dtype>(s.dtype);
  d.aux_dtype = static_cast<zethus_dtype>(s.aux);
  d.rows = s.rows;
  d.cols = s.cols;
  d.heads = s.heads;
  d.head_dim = s.head_dim;
  d.eps = s.eps;
  d.scalar = s.scalar;
  if (spec_has_geometry(s.kind)) {
    d.rows = d.cols = d.heads = d.head_dim = 0;  // the geometry replaces them
    d.channels_in = s.cin;
    d.channels_out = s.cout;
    d.groups = s.kind == ZETHUS_OP_DEPTH_TO_SPACE ? 0 : s.groups;
    for (int a = 0; a < 3; ++a) {
      d.extent[a] = s.extent[a];
      d.stride[a] = s.stride[a];
      if (s.kind != ZETHUS_OP_DEPTH_TO_SPACE) {
        d.kernel[a] = s.kernel[a];
        d.dilation[a] = s.dilation[a];
        d.pad_before[a] = s.pad_before[a];
        d.pad_after[a] = s.pad_after[a];
      }
    }
  }
  return d;
}

// ------------------------------------------------------------------------------------------- operands

struct OpOperand {
  const char* name;
  DType type;
  std::uint64_t elements;
  bool output;
};

// The buffers of the operation in call order, from the ABI text.
inline std::vector<OpOperand> op_operands(const OpSpec& s) {
  std::vector<OpOperand> v;
  const std::uint64_t rows = as_u64(s.rows), cols = as_u64(s.cols), heads = as_u64(s.heads), d = as_u64(s.head_dim);
  auto act = [&](const char* name, std::uint64_t n, bool out) { v.push_back({name, s.dtype, n, out}); };
  auto aux = [&](const char* name, std::uint64_t n) { v.push_back({name, s.aux, n, false}); };
  switch (s.kind) {
    case ZETHUS_OP_ROW_NORM:
      act("x", rows * cols, false);
      act("y", rows * cols, true);
      if ((s.flags & kNormWeight) != 0) aux("weight", cols);
      if ((s.flags & kNormScale) != 0) aux("scale", cols);
      if ((s.flags & kNormShift) != 0) aux("shift", cols);
      break;
    case ZETHUS_OP_DIV_ROWS:
      act("x", rows * cols, false);
      act("y", rows * cols, true);
      aux("divisor", cols);
      break;
    case ZETHUS_OP_FINITE_ROWS:
      act("x", rows * cols, false);
      v.push_back({"flags", s.aux, rows, true});
      break;
    case ZETHUS_OP_BIAS_ADD:
      act("x", rows * cols, false);
      act("y", rows * cols, true);
      aux("bias", cols);
      break;
    case ZETHUS_OP_GELU_TANH:
      act("x", rows * cols, false);
      act("y", rows * cols, true);
      break;
    case ZETHUS_OP_SOFTMAX_ROWS:
      act("x", rows * cols, false);
      // With OUTPUT_AUX the type of y is the aux type.
      v.push_back({"y", (s.flags & kSoftmaxOutputAux) != 0 ? s.aux : s.dtype, rows * cols, true});
      break;
    case ZETHUS_OP_HEADS_SPLIT:
      act("x", rows * heads * d, false);
      act("y", rows * heads * d, true);
      if ((s.flags & kSplitRope) != 0) {
        aux("cos", heads * rows * (d / 2));
        aux("sin", heads * rows * (d / 2));
      }
      break;
    case ZETHUS_OP_HEADS_MERGE:
      act("x", rows * heads * d, false);
      act("y", rows * heads * d, true);
      if ((s.flags & kMergeGateChannel) != 0) aux("gate", rows * heads * d);
      else if ((s.flags & kMergeGate) != 0) aux("gate", rows * heads);
      break;
    case ZETHUS_OP_GATED_RESIDUAL:
      act("x", rows * cols, false);
      act("a", rows * cols, false);
      aux("gate", cols);
      act("y", rows * cols, true);
      break;
    case ZETHUS_OP_ADD:
      act("x", rows * cols, false);
      act("a", rows * cols, false);
      act("y", rows * cols, true);
      break;
    case ZETHUS_OP_DEPTH_TO_SPACE:
      act("x", as_u64(s.extent[0] * s.extent[1] * s.extent[2] * s.cin), false);
      act("y", as_u64(spec_out_extent(s, 0) * spec_out_extent(s, 1) * spec_out_extent(s, 2) * s.cout), true);
      break;
    case ZETHUS_OP_CONV:
      act("x", as_u64(s.extent[0] * s.extent[1] * s.extent[2] * s.cin), false);
      act("y", as_u64(spec_out_extent(s, 0) * spec_out_extent(s, 1) * spec_out_extent(s, 2) * s.cout), true);
      aux("weight", as_u64(s.cout * s.kernel[0] * s.kernel[1] * s.kernel[2] * (s.cin / s.groups)));
      if ((s.flags & kConvBias) != 0) aux("bias", as_u64(s.cout));
      break;
    case ZETHUS_OP_CONV_TRANSPOSE:
      act("x", as_u64(s.extent[0] * s.extent[1] * s.extent[2] * s.cin), false);
      act("y", as_u64(spec_out_extent(s, 0) * spec_out_extent(s, 1) * spec_out_extent(s, 2) * s.cout), true);
      aux("weight", as_u64(s.cin * s.kernel[0] * s.kernel[1] * s.kernel[2] * (s.cout / s.groups)));
      if ((s.flags & kTransposeBias) != 0) aux("bias", as_u64(s.cout));
      break;
    case ZETHUS_OP_SNAKE:
      act("x", rows * cols, false);
      act("y", rows * cols, true);
      aux("alpha", cols);
      aux("beta", cols);
      break;
    case ZETHUS_OP_CLAMP:
      act("x", rows * cols, false);
      act("y", rows * cols, true);
      break;
    case ZETHUS_OP_MUL:
      act("x", rows * cols, false);
      act("a", rows * cols, false);
      act("y", rows * cols, true);
      break;
    case ZETHUS_OP_SQRT:
      act("x", rows * cols, false);
      act("y", rows * cols, true);
      break;
    case ZETHUS_OP_LOG:
      act("x", rows * cols, false);
      act("y", rows * cols, true);
      break;
    case ZETHUS_OP_DEQUANT_INT8:  // ABI 1.6: the quantized rows (I8), one F32 scale per row, and the result in the activation type
      v.push_back({"q", DType::I8, rows * cols, false});
      v.push_back({"scale", s.aux, rows, false});
      act("out", rows * cols, true);
      break;
    default: break;
  }
  return v;
}

inline std::size_t op_output_index(const OpSpec& s) {
  switch (s.kind) {
    case ZETHUS_OP_GATED_RESIDUAL: return 3u;
    case ZETHUS_OP_ADD: return 2u;
    case ZETHUS_OP_MUL: return 2u;
    case ZETHUS_OP_DEQUANT_INT8: return 2u;
    default: return 1u;
  }
}

// ----------------------------------------------------------------------------------------- the oracle

inline double gelu_tanh_reference(double x) {
  const double k = std::sqrt(2.0 / 3.14159265358979323846);
  return 0.5 * x * (1.0 + std::tanh(k * (x + 0.044715 * x * x * x)));
}

inline double sigmoid_reference(double g) { return 1.0 / (1.0 + std::exp(-g)); }

// The written elements of y, unrounded. `host[k]` holds operand k with its guards, as the device sees it.
inline std::vector<double> op_oracle(const OpSpec& s, const std::vector<std::vector<double>>& host) {
  auto at = [&](std::size_t operand, std::uint64_t i) { return host[operand][as_size(s.offset + i)]; };
  std::vector<double> y;
  const std::uint64_t rows = as_u64(s.rows), cols = as_u64(s.cols), heads = as_u64(s.heads), d = as_u64(s.head_dim);
  switch (s.kind) {
    case ZETHUS_OP_DIV_ROWS:
      y.resize(as_size(rows * cols));
      for (std::uint64_t i = 0; i < rows * cols; ++i) {
        // Independent literal float32 oracle; volatile prevents a compiler from hoisting reciprocals.
        volatile float x = static_cast<float>(at(0, i));
        volatile float divisor = static_cast<float>(at(2, i % cols));
        y[as_size(i)] = x / divisor;
      }
      break;
    case ZETHUS_OP_FINITE_ROWS:
      y.assign(as_size(rows), 1.0);
      for (std::uint64_t r = 0; r < rows; ++r) {
        for (std::uint64_t c = 0; c < cols; ++c) {
          if (!std::isfinite(at(0, r * cols + c))) y[as_size(r)] = 0.0;
        }
      }
      break;
    case ZETHUS_OP_ROW_NORM: {
      y.resize(as_size(rows * cols));
      std::size_t next = 2, weight = 0, scale = 0, shift = 0;
      if ((s.flags & kNormWeight) != 0) weight = next++;
      if ((s.flags & kNormScale) != 0) scale = next++;
      if ((s.flags & kNormShift) != 0) shift = next++;
      const bool rms = (s.flags & kNormRms) != 0;
      const bool l2_clamp = (s.flags & kNormL2Clamp) != 0;
      const bool plus_one = (s.flags & kNormScalePlusOne) != 0;
      const double eps = static_cast<double>(static_cast<float>(s.eps));  // the ABI rounds eps to float32
      for (std::uint64_t r = 0; r < rows; ++r) {
        double inv = 1.0, denominator = 1.0;
        if (rms || l2_clamp) {
          double sum = 0.0;
          for (std::uint64_t c = 0; c < cols; ++c) {
            const double v = at(0, r * cols + c);
            sum += v * v;
          }
          if (rms) inv = 1.0 / std::sqrt(sum / static_cast<double>(cols) + eps);
          else denominator = std::max(std::sqrt(sum), eps);
        }
        for (std::uint64_t c = 0; c < cols; ++c) {
          double v = at(0, r * cols + c);
          if (rms) v *= inv;
          if (l2_clamp) v = (v / denominator) * std::sqrt(static_cast<double>(cols));
          if (weight != 0) v *= at(weight, c);
          if (scale != 0) v *= plus_one ? 1.0 + at(scale, c) : at(scale, c);
          if (shift != 0) v += at(shift, c);
          if ((s.flags & kNormSilu) != 0) v *= sigmoid_reference(v);
          y[as_size(r * cols + c)] = v;
        }
      }
      break;
    }
    case ZETHUS_OP_BIAS_ADD:
      y.resize(as_size(rows * cols));
      for (std::uint64_t r = 0; r < rows; ++r) {
        for (std::uint64_t c = 0; c < cols; ++c) y[as_size(r * cols + c)] = at(0, r * cols + c) + at(2, c);
      }
      break;
    case ZETHUS_OP_GELU_TANH:
      y.resize(as_size(rows * cols));
      for (std::uint64_t i = 0; i < rows * cols; ++i) y[as_size(i)] = gelu_tanh_reference(at(0, i));
      break;
    case ZETHUS_OP_SOFTMAX_ROWS:
      y.resize(as_size(rows * cols));
      for (std::uint64_t r = 0; r < rows; ++r) {
        double most = -std::numeric_limits<double>::infinity();
        for (std::uint64_t c = 0; c < cols; ++c) most = std::max(most, at(0, r * cols + c));
        double sum = 0.0;
        for (std::uint64_t c = 0; c < cols; ++c) sum += std::exp(at(0, r * cols + c) - most);
        for (std::uint64_t c = 0; c < cols; ++c) y[as_size(r * cols + c)] = std::exp(at(0, r * cols + c) - most) / sum;
      }
      break;
    case ZETHUS_OP_HEADS_SPLIT: {
      y.resize(as_size(heads * rows * d));
      const bool rope = (s.flags & kSplitRope) != 0;
      const std::uint64_t half = d / 2;
      for (std::uint64_t h = 0; h < heads; ++h) {
        for (std::uint64_t t = 0; t < rows; ++t) {
          for (std::uint64_t i = 0; i < d; ++i) {
            double out = 0.0;
            if (!rope) {
              out = at(0, t * heads * d + h * d + i);
            } else {
              const std::uint64_t j = i < half ? i : i - half;
              const double a = at(0, t * heads * d + h * d + j);
              const double b = at(0, t * heads * d + h * d + half + j);
              const double c = at(2, (h * rows + t) * half + j);
              const double sn = at(3, (h * rows + t) * half + j);
              out = i < half ? a * c - b * sn : b * c + a * sn;
            }
            y[as_size((h * rows + t) * d + i)] = out;
          }
        }
      }
      break;
    }
    case ZETHUS_OP_HEADS_MERGE: {
      y.resize(as_size(rows * heads * d));
      const bool gate = (s.flags & kMergeGate) != 0;
      const bool gate_channel = (s.flags & kMergeGateChannel) != 0;
      const double scalar = static_cast<double>(static_cast<float>(s.scalar));
      for (std::uint64_t t = 0; t < rows; ++t) {
        for (std::uint64_t h = 0; h < heads; ++h) {
          const double factor = gate ? scalar * sigmoid_reference(at(2, t * heads + h)) : 1.0;
          for (std::uint64_t i = 0; i < d; ++i) {
            const double f = gate_channel ? scalar * sigmoid_reference(at(2, (t * heads + h) * d + i)) : factor;
            y[as_size(t * heads * d + h * d + i)] = at(0, (h * rows + t) * d + i) * f;
          }
        }
      }
      break;
    }
    case ZETHUS_OP_GATED_RESIDUAL:
      y.resize(as_size(rows * cols));
      for (std::uint64_t r = 0; r < rows; ++r) {
        for (std::uint64_t c = 0; c < cols; ++c) y[as_size(r * cols + c)] = at(0, r * cols + c) + at(1, r * cols + c) * at(2, c);
      }
      break;
    case ZETHUS_OP_ADD:
      y.resize(as_size(rows * cols));
      for (std::uint64_t i = 0; i < rows * cols; ++i) y[as_size(i)] = at(0, i) + at(1, i);
      break;
    case ZETHUS_OP_DEPTH_TO_SPACE: {
      // A gather: every element of y is looked up in x, which is the inverse of the scatter the plugin kit writes.
      const std::int64_t out0 = spec_out_extent(s, 0), out1 = spec_out_extent(s, 1), out2 = spec_out_extent(s, 2);
      const std::int64_t drop = (s.flags & kShuffleDropFirst) != 0 ? 1 : 0;
      const bool width_first = (s.flags & kShuffleWidthFirst) != 0;
      y.resize(as_size(as_u64(out0 * out1 * out2 * s.cout)));
      for (std::int64_t t = 0; t < out0; ++t) {
        for (std::int64_t h = 0; h < out1; ++h) {
          for (std::int64_t w = 0; w < out2; ++w) {
            const std::int64_t frame = t + drop;
            const std::int64_t i0 = frame / s.stride[0], a = frame % s.stride[0];
            const std::int64_t i1 = h / s.stride[1], b = h % s.stride[1];
            const std::int64_t i2 = w / s.stride[2], g = w % s.stride[2];
            for (std::int64_t c = 0; c < s.cout; ++c) {
              const std::int64_t channel = width_first ? ((c * s.stride[0] + a) * s.stride[2] + g) * s.stride[1] + b
                                                       : ((c * s.stride[0] + a) * s.stride[1] + b) * s.stride[2] + g;
              const std::int64_t from = ((i0 * s.extent[1] + i1) * s.extent[2] + i2) * s.cin + channel;
              y[as_size(as_u64(((t * out1 + h) * out2 + w) * s.cout + c))] = at(0, as_u64(from));
            }
          }
        }
      }
      break;
    }
    case ZETHUS_OP_CONV: {
      const std::int64_t out[3] = {spec_out_extent(s, 0), spec_out_extent(s, 1), spec_out_extent(s, 2)};
      const std::int64_t cin_group = s.cin / s.groups, cout_group = s.cout / s.groups;
      const bool replicate[3] = {(s.flags & kConvReplicate0) != 0, (s.flags & kConvReplicate1) != 0, (s.flags & kConvReplicate2) != 0};
      const bool reflect[3] = {(s.flags & kConvReflect0) != 0, (s.flags & kConvReflect1) != 0, (s.flags & kConvReflect2) != 0};
      const bool has_bias = (s.flags & kConvBias) != 0;
      y.resize(as_size(as_u64(out[0] * out[1] * out[2] * s.cout)));
      for (std::int64_t o0 = 0; o0 < out[0]; ++o0) {
        for (std::int64_t o1 = 0; o1 < out[1]; ++o1) {
          for (std::int64_t o2 = 0; o2 < out[2]; ++o2) {
            for (std::int64_t co = 0; co < s.cout; ++co) {
              const std::int64_t group = co / cout_group;
              double sum = has_bias ? at(3, as_u64(co)) : 0.0;
              for (std::int64_t k0 = 0; k0 < s.kernel[0]; ++k0) {
                for (std::int64_t k1 = 0; k1 < s.kernel[1]; ++k1) {
                  for (std::int64_t k2 = 0; k2 < s.kernel[2]; ++k2) {
                    const std::int64_t position[3] = {o0 * s.stride[0] + k0 * s.dilation[0] - s.pad_before[0],
                                                      o1 * s.stride[1] + k1 * s.dilation[1] - s.pad_before[1],
                                                      o2 * s.stride[2] + k2 * s.dilation[2] - s.pad_before[2]};
                    std::int64_t at_axis[3];
                    bool zero = false;
                    for (int a = 0; a < 3; ++a) {
                      at_axis[a] = position[a];
                      if (position[a] < 0 || position[a] >= s.extent[a]) {
                        if (reflect[a]) {
                          // one mirror lands inside: the runner refuses a reflect pad of extent or more
                          at_axis[a] = position[a] < 0 ? -position[a] : 2 * s.extent[a] - 2 - position[a];
                        } else if (replicate[a]) {
                          at_axis[a] = position[a] < 0 ? 0 : s.extent[a] - 1;
                        } else {
                          zero = true;
                        }
                      }
                    }
                    if (zero) continue;
                    for (std::int64_t ci = 0; ci < cin_group; ++ci) {
                      const std::int64_t x_index = ((at_axis[0] * s.extent[1] + at_axis[1]) * s.extent[2] + at_axis[2]) * s.cin + group * cin_group + ci;
                      const std::int64_t w_index = (((co * s.kernel[0] + k0) * s.kernel[1] + k1) * s.kernel[2] + k2) * cin_group + ci;
                      sum += at(0, as_u64(x_index)) * at(2, as_u64(w_index));
                    }
                  }
                }
              }
              y[as_size(as_u64(((o0 * out[1] + o1) * out[2] + o2) * s.cout + co))] = sum;
            }
          }
        }
      }
      break;
    }
    case ZETHUS_OP_CONV_TRANSPOSE: {
      // A scatter: every input element adds its products into the outputs it lands on (the implementations gather
      // instead, so the two reach the same sums by a different road).
      const std::int64_t out[3] = {spec_out_extent(s, 0), spec_out_extent(s, 1), spec_out_extent(s, 2)};
      const std::int64_t cin_group = s.cin / s.groups, cout_group = s.cout / s.groups;
      const bool replicate[3] = {(s.flags & kTransposeReplicate0) != 0, (s.flags & kTransposeReplicate1) != 0,
                                 (s.flags & kTransposeReplicate2) != 0};
      y.assign(as_size(as_u64(out[0] * out[1] * out[2] * s.cout)), 0.0);
      if ((s.flags & kTransposeBias) != 0) {
        for (std::int64_t i = 0; i < out[0] * out[1] * out[2]; ++i) {
          for (std::int64_t co = 0; co < s.cout; ++co) y[as_size(as_u64(i * s.cout + co))] = at(3, as_u64(co));
        }
      }
      // With replication the input exists past its edges (the edge value repeated): the scatter walks the virtual
      // positions the taps can reach from an output and reads the clamped input there.
      std::int64_t reach[3], first[3], last[3];
      for (int a = 0; a < 3; ++a) {
        reach[a] = replicate[a] ? s.dilation[a] * (s.kernel[a] - 1) + s.pad_before[a] + s.pad_after[a] : 0;
        first[a] = -reach[a];
        last[a] = s.extent[a] - 1 + reach[a];
      }
      for (std::int64_t i0 = first[0]; i0 <= last[0]; ++i0) {
        for (std::int64_t i1 = first[1]; i1 <= last[1]; ++i1) {
          for (std::int64_t i2 = first[2]; i2 <= last[2]; ++i2) {
            const std::int64_t read[3] = {std::clamp<std::int64_t>(i0, 0, s.extent[0] - 1), std::clamp<std::int64_t>(i1, 0, s.extent[1] - 1),
                                          std::clamp<std::int64_t>(i2, 0, s.extent[2] - 1)};
            for (std::int64_t ci = 0; ci < s.cin; ++ci) {
              const std::int64_t group = ci / cin_group;
              const double xv = at(0, as_u64(((read[0] * s.extent[1] + read[1]) * s.extent[2] + read[2]) * s.cin + ci));
              for (std::int64_t k0 = 0; k0 < s.kernel[0]; ++k0) {
                for (std::int64_t k1 = 0; k1 < s.kernel[1]; ++k1) {
                  for (std::int64_t k2 = 0; k2 < s.kernel[2]; ++k2) {
                    const std::int64_t at_in[3] = {i0, i1, i2};
                    const std::int64_t tap_at[3] = {k0, k1, k2};
                    std::int64_t position[3];
                    bool lands = true;
                    for (int a = 0; a < 3; ++a) {
                      position[a] = at_in[a] * s.stride[a] + tap_at[a] * s.dilation[a] - s.pad_before[a];
                      if (position[a] < 0 || position[a] >= out[a]) lands = false;
                    }
                    if (!lands) continue;
                    for (std::int64_t co = 0; co < cout_group; ++co) {
                      const std::int64_t w_index = (((ci * s.kernel[0] + k0) * s.kernel[1] + k1) * s.kernel[2] + k2) * cout_group + co;
                      y[as_size(as_u64(((position[0] * out[1] + position[1]) * out[2] + position[2]) * s.cout + group * cout_group + co))] +=
                          xv * at(2, as_u64(w_index));
                    }
                  }
                }
              }
            }
          }
        }
      }
      break;
    }
    case ZETHUS_OP_SNAKE:
      y.resize(as_size(rows * cols));
      for (std::uint64_t r = 0; r < rows; ++r) {
        for (std::uint64_t c = 0; c < cols; ++c) {
          const double v = at(0, r * cols + c);
          const double sn = std::sin(at(2, c) * v);
          y[as_size(r * cols + c)] = v + sn * sn * at(3, c);
        }
      }
      break;
    case ZETHUS_OP_CLAMP: {
      y.resize(as_size(rows * cols));
      const double lo = static_cast<double>(static_cast<float>(s.eps));
      const double hi = static_cast<double>(static_cast<float>(s.scalar));
      for (std::uint64_t i = 0; i < rows * cols; ++i) {
        const double v = at(0, i);
        y[as_size(i)] = std::isnan(v) ? v : (v < lo ? lo : (v > hi ? hi : v));
      }
      break;
    }
    case ZETHUS_OP_MUL:
      y.resize(as_size(rows * cols));
      for (std::uint64_t i = 0; i < rows * cols; ++i) y[as_size(i)] = at(0, i) * at(1, i);
      break;
    case ZETHUS_OP_SQRT:
      y.resize(as_size(rows * cols));
      for (std::uint64_t i = 0; i < rows * cols; ++i) y[as_size(i)] = std::sqrt(at(0, i));
      break;
    case ZETHUS_OP_LOG:
      y.resize(as_size(rows * cols));
      for (std::uint64_t i = 0; i < rows * cols; ++i) y[as_size(i)] = std::log(at(0, i));
      break;
    case ZETHUS_OP_DEQUANT_INT8:
      // float32(q) * scale, formed in float32 as the ABI says (the double a value is kept in here holds that float exactly): the
      // caller rounds it once more to the type of y. This operation is judged exactly.
      y.resize(as_size(rows * cols));
      for (std::uint64_t r = 0; r < rows; ++r) {
        const float scale = static_cast<float>(at(1, r));
        for (std::uint64_t c = 0; c < cols; ++c) y[as_size(r * cols + c)] = static_cast<double>(static_cast<float>(at(0, r * cols + c)) * scale);
      }
      break;
    default: break;
  }
  return y;
}

// The spacing of type t at the magnitude of v.
inline double ulp_of(DType t, double v) {
  const int mantissa = t == DType::BF16 ? 7 : (t == DType::F16 ? 10 : 23);
  const int smallest = t == DType::F16 ? -14 : -126;
  const double a = std::fabs(v);
  int e = a == 0.0 ? smallest : static_cast<int>(std::floor(std::log2(a)));
  if (e < smallest) e = smallest;
  return std::ldexp(1.0, e - mantissa);
}

// Whether `got` is what a correct implementation may produce for `want`, which is already rounded to t.
// `scale` is the largest magnitude among the outputs (at least 1): the float32 arithmetic of a row has an
// absolute error proportional to it. `terms` is the number of products in one output element (CONV): the float32 sum of that many
// products drifts by about the square root of it, so the noise allowance grows with it past 64 terms.
inline bool op_close(DType t, double got, double want, double scale, double terms = 1.0) {
  if (std::isnan(want)) return std::isnan(got);
  if (std::isnan(got)) return false;
  if (std::isinf(want) || std::isinf(got)) return got == want;
  const double diff = std::fabs(got - want);
  const double noise = 2e-6 * scale * std::max(1.0, std::sqrt(terms / 64.0));
  switch (t) {
    case DType::F32: return diff <= 4e-6 * std::fabs(want) + noise;
    case DType::BF16:
    case DType::F16: return diff <= 1.01 * ulp_of(t, want) + noise;
    default: return got == want;
  }
}

// -------------------------------------------------------------------------------------------- running

struct OpOutcome {
  std::string setup_error;  // non-empty: the operands could not be prepared or read back
  Status status{make_error(Errc::Internal, "not run")};
  std::vector<std::string> problems;
};

inline double draw_value(Rng& rng, double magnitude) {
  return (static_cast<double>(rng.below(2001)) - 1000.0) / 1000.0 * magnitude;
}

inline bool same_value(double a, double b) { return (std::isnan(a) && std::isnan(b)) || a == b; }

// Stages the operands, runs the operation and judges what came back. Never asserts, so a worker thread
// could call it; the caller turns the outcome into checks.
inline OpOutcome run_op(Fixture& f, const OpSpec& s, const std::vector<std::vector<double>>* inputs = nullptr) {
  OpOutcome out;
  const std::vector<OpOperand> ops = op_operands(s);
  if (ops.empty()) {
    out.setup_error = "the spec names no known operation";
    return out;
  }
  if (inputs != nullptr && inputs->size() != ops.size()) {
    out.setup_error = "explicit inputs do not match the operand count";
    return out;
  }
  const std::size_t y_at = op_output_index(s);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  Rng rng(s.seed);

  std::vector<std::vector<double>> host(ops.size());
  for (std::size_t k = 0; k < ops.size(); ++k) {
    // The guards are NaN, which an int8 operand cannot hold: its guards are a value that would show in the result if a kernel read it.
    host[k].assign(as_size(s.offset + ops[k].elements + s.tail), (ops[k].type == DType::I8 || ops[k].type == DType::I32) ? 99.0 : nan);
    if (ops[k].output) continue;
    if (inputs != nullptr && (*inputs)[k].size() != as_size(ops[k].elements)) {
      out.setup_error = std::string("explicit input size does not match ") + ops[k].name;
      return out;
    }
    for (std::uint64_t i = 0; i < ops[k].elements; ++i) {
      const double v = inputs != nullptr ? (*inputs)[k][as_size(i)] : draw_value(rng, s.magnitude);
      host[k][as_size(s.offset + i)] = round_to(ops[k].type, v);
    }
  }
  if (s.in_place) host[y_at] = host[0];

  std::vector<double> want = op_oracle(s, host);
  const DType out_type = ops[y_at].type;  // the activation type, except for SOFTMAX_ROWS with OUTPUT_AUX
  double scale = 1.0;
  for (double& v : want) {
    v = round_to(out_type, v);
    if (!std::isnan(v) && !std::isinf(v)) scale = std::max(scale, std::fabs(v));
  }

  std::vector<std::optional<host::Buffer>> buffers(ops.size());
  for (std::size_t k = 0; k < ops.size(); ++k) {
    if (s.in_place && k == y_at) continue;
    const std::vector<std::byte> bytes = encode(ops[k].type, host[k]);
    auto buffer = f.ctx().allocate(bytes.size());
    if (!buffer.ok()) {
      out.setup_error = std::string("allocate failed: ") + ::zt::error_text(buffer);
      return out;
    }
    const Status stored = f.ctx().upload(buffer.value(), 0, bytes);
    if (!stored.ok()) {
      out.setup_error = std::string("upload failed: ") + ::zt::error_text(stored);
      return out;
    }
    buffers[k].emplace(std::move(buffer).value());
  }

  const zethus_op_desc desc = to_op_desc(s);
  const Status checked = f.plugin.op_check(desc);
  if (!checked.ok()) {
    out.setup_error = std::string("op_check rejected the spec: ") + ::zt::error_text(checked);
    return out;
  }
  std::vector<host::BufferRef> refs;
  for (std::size_t k = 0; k < ops.size(); ++k) {
    const std::size_t holder = (s.in_place && k == y_at) ? 0 : k;
    refs.push_back({&*buffers[holder], s.offset * dtype_size(ops[k].type)});
  }
  out.status = f.ctx().op(desc, refs);
  if (!out.status.ok()) return out;

  // Read everything back: the inputs must be as they were, y must be the result and its guards intact.
  for (std::size_t k = 0; k < ops.size(); ++k) {
    if (s.in_place && k == y_at) continue;
    std::vector<std::byte> raw(host[k].size() * dtype_size(ops[k].type));
    const Status fetched = f.ctx().download(*buffers[k], 0, raw);
    if (!fetched.ok()) {
      out.setup_error = std::string("download failed: ") + ::zt::error_text(fetched);
      return out;
    }
    const std::vector<double> got = decode(ops[k].type, raw);
    const bool is_output = k == y_at || (s.in_place && k == 0);
    int bad = 0;
    auto note = [&](const std::string& text) {
      if (++bad <= 3) out.problems.push_back(text);
    };
    for (std::size_t i = 0; i < got.size(); ++i) {
      const bool inside = i >= s.offset && i < s.offset + ops[k].elements;
      if (is_output && inside) {
        const double expected = want[i - as_size(s.offset)];
        // DEPTH_TO_SPACE only moves elements and DEQUANT_INT8 (ABI 1.6) is one defined product: both are judged exactly.
        const bool exact = s.kind == ZETHUS_OP_DEPTH_TO_SPACE || s.kind == ZETHUS_OP_DEQUANT_INT8;
        const bool sampler = s.kind == ZETHUS_OP_DIV_ROWS || s.kind == ZETHUS_OP_FINITE_ROWS;
        const bool sampler_good = std::isnan(expected) ? std::isnan(got[i]) :
            std::bit_cast<std::uint32_t>(static_cast<float>(got[i])) == std::bit_cast<std::uint32_t>(static_cast<float>(expected));
        const bool good = sampler ? sampler_good : exact ? same_value(got[i], expected) : op_close(out_type, got[i], expected, scale, spec_terms(s));
        if (!good) note(strf("y[%zu] = %.9g, expected %.9g", i - as_size(s.offset), got[i], expected));
      } else if (!same_value(got[i], host[k][i])) {
        note(strf("%s: element %zu (%s) changed from %.9g to %.9g", ops[k].name, i,
                  inside ? "an input" : "outside the operand", host[k][i], got[i]));
      }
    }
    if (bad > 3) out.problems.push_back(strf("... and %d more in %s", bad - 3, ops[k].name));
  }
  return out;
}

inline void check_op(Fixture& f, const OpSpec& s, const std::vector<std::vector<double>>* inputs = nullptr) {
  const OpOutcome r = run_op(f, s, inputs);
  const std::string where = "  [" + describe_op_spec(s) + "]";
  if (!r.setup_error.empty()) {
    ::zt::record_failure(__FILE__, __LINE__, r.setup_error + where);
    return;
  }
  if (!r.status.ok()) {
    ::zt::record_failure(__FILE__, __LINE__, "op failed: " + ::zt::error_text(r.status) + where);
    return;
  }
  for (const std::string& line : r.problems) ::zt::record_failure(__FILE__, __LINE__, line + where);
}

// ------------------------------------------------------------------------------------------ sweeps

struct OpTypes {
  DType act;
  DType aux;
};

inline bool op_f16_supported(Fixture& f) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = ZETHUS_OP_GELU_TANH;
  d.dtype = static_cast<zethus_dtype>(DType::F16);
  d.rows = 1;
  d.cols = 4;
  return f.plugin.op_check(d).ok();
}

// The activation types every plugin must carry, and F16 where the plugin offers it.
inline std::vector<DType> op_act_types(Fixture& f) {
  std::vector<DType> v = {DType::F32, DType::BF16};
  if (op_f16_supported(f)) v.push_back(DType::F16);
  return v;
}

inline std::vector<OpTypes> op_type_pairs(Fixture& f) {
  std::vector<OpTypes> v = {{DType::F32, DType::F32}, {DType::BF16, DType::BF16}, {DType::BF16, DType::F32}, {DType::F32, DType::BF16}};
  if (op_f16_supported(f)) {
    v.push_back({DType::F16, DType::F16});
    v.push_back({DType::F16, DType::F32});
    v.push_back({DType::BF16, DType::F16});
  }
  return v;
}

struct Shape2 {
  std::int64_t rows, cols;
};

inline OpSpec rows_cols(zethus_op_kind kind, DType act, DType aux, const Shape2& shape, std::uint64_t seed) {
  OpSpec s;
  s.kind = kind;
  s.dtype = act;
  s.aux = aux;
  s.rows = shape.rows;
  s.cols = shape.cols;
  s.seed = seed;
  return s;
}

inline const Shape2* op_shapes(std::size_t& count) {
  static const Shape2 shapes[] = {{1, 1}, {3, 7}, {5, 64}, {2, 129}, {3, 1000}, {4, 4096}};
  count = sizeof shapes / sizeof shapes[0];
  return shapes;
}

// ----------------------------------------------------------------------------------- the device cases

inline void op_row_norm(Fixture& f) {
  std::size_t shape_count = 0;
  const Shape2* shapes = op_shapes(shape_count);
  const std::uint32_t combos[] = {kNormRms,
                                  kNormRms | kNormWeight,
                                  kNormWeight,
                                  kNormShift,
                                  kNormScale | kNormShift,
                                  kNormScale | kNormScalePlusOne | kNormShift,
                                  kNormRms | kNormScale | kNormScalePlusOne | kNormShift,
                                  kNormRms | kNormWeight | kNormScale | kNormShift,
                                  kNormRms | kNormWeight | kNormScale | kNormScalePlusOne | kNormShift,
                                  // SILU (ABI 1.2): after the shift, alone or with the rest
                                  kNormSilu,
                                  kNormShift | kNormSilu,
                                  kNormRms | kNormSilu,
                                  kNormRms | kNormWeight | kNormSilu,
                                  kNormRms | kNormScale | kNormScalePlusOne | kNormShift | kNormSilu};
  std::uint64_t seed = 100;
  for (const OpTypes& types : op_type_pairs(f)) {
    for (const std::uint32_t flags : combos) {
      const bool uses_aux = (flags & (kNormWeight | kNormScale | kNormShift)) != 0;
      for (std::size_t i = 0; i < shape_count; ++i) {
        OpSpec s = rows_cols(ZETHUS_OP_ROW_NORM, types.act, uses_aux ? types.aux : DType::Invalid, shapes[i], ++seed);
        s.flags = flags;
        s.eps = (flags & kNormRms) != 0 ? 1e-6 : 0.0;
        check_op(f, s);
        if (i % 2 == 0) {
          s.in_place = true;
          check_op(f, s);
        }
      }
    }
  }
}

// eps is part of the answer: with rows of small values it decides the result.
inline void op_row_norm_eps(Fixture& f) {
  for (const double eps : {0.0, 1e-6, 1e-3, 0.5}) {
    for (const double magnitude : {0.01, 1.0, 30.0}) {
      for (const DType t : {DType::F32, DType::BF16}) {
        OpSpec s = rows_cols(ZETHUS_OP_ROW_NORM, t, DType::Invalid, {3, 97}, 700);
        s.flags = kNormRms;
        s.eps = eps;
        s.magnitude = magnitude;
        check_op(f, s);
      }
    }
  }
}

// ABI 1.17: Wan's denominator floor, not RMS with an additive epsilon. Explicit inputs exercise both sides of the floor.
inline void op_row_norm_l2_clamp(Fixture& f) {
  const std::uint32_t combos[] = {kNormL2Clamp,
                                  kNormL2Clamp | kNormWeight,
                                  kNormL2Clamp | kNormScale,
                                  kNormL2Clamp | kNormShift,
                                  kNormL2Clamp | kNormSilu,
                                  kNormL2Clamp | kNormScale | kNormShift,
                                  kNormL2Clamp | kNormScale | kNormScalePlusOne | kNormShift,
                                  kNormL2Clamp | kNormWeight | kNormScale | kNormShift,
                                  kNormL2Clamp | kNormWeight | kNormScale | kNormScalePlusOne | kNormShift | kNormSilu};
  const OpTypes types[] = {{DType::F32, DType::F32}, {DType::BF16, DType::BF16},
                           {DType::BF16, DType::F32}, {DType::F32, DType::BF16}};
  for (const OpTypes t : types) {
    for (const std::int64_t cols : {1, 3, 96, 384}) {
      // The dyadic eps also gives BF16 an exactly representable boundary input; 1e-12 is Wan's epsilon.
      for (const double eps : {1e-12, std::ldexp(1.0, -40)}) {
        for (const std::uint32_t flags : combos) {
          const bool aux = (flags & (kNormWeight | kNormScale | kNormShift)) != 0;
          OpSpec s = rows_cols(ZETHUS_OP_ROW_NORM, t.act, aux ? t.aux : DType::Invalid, {9, cols}, 832);
          s.flags = flags;
          s.eps = eps;
          s.offset = 3;
          s.tail = 5;
          const auto ops = op_operands(s);
          std::vector<std::vector<double>> inputs(ops.size());
          inputs[0].resize(as_size(as_u64(s.rows * cols)), 0.0);
          const double floor = static_cast<double>(static_cast<float>(eps));
          const double unit = floor / std::sqrt(static_cast<double>(cols));
          for (std::int64_t c = 0; c < cols; ++c) {
            auto put = [&](std::int64_t r, double v) { inputs[0][as_size(as_u64(r * cols + c))] = v; };
            const double sign = c % 2 == 0 ? -1.0 : 1.0;
            put(1, c == 0 ? -floor * 1e-4 : 0.0);           // tiny, well below eps
            put(2, sign * unit * 0.25);                     // mixed signs, below eps
            put(3, c == 0 ? floor : 0.0);                   // exactly at eps
            put(4, c == 0 ? -2.0 * floor : 0.0);            // above eps
            put(5, sign * unit * 0.99);                     // dense rows immediately below/above eps
            put(6, sign * unit * 1.01);
            put(7, 0.375 * (static_cast<double>(c % 11) - 5.0));
            put(8, c % 3 == 0 ? -0.75 : 0.125 * static_cast<double>(c % 7));
          }
          for (std::size_t k = 2; k < ops.size(); ++k) {
            inputs[k].resize(as_size(ops[k].elements));
            for (std::int64_t c = 0; c < cols; ++c) {
              double v = 0.0;
              if (std::strcmp(ops[k].name, "weight") == 0) v = (c % 2 == 0 ? -1.0 : 1.0) * (0.75 + 0.125 * (c % 7));
              if (std::strcmp(ops[k].name, "scale") == 0) v = -0.5 + 0.125 * (c % 9);
              if (std::strcmp(ops[k].name, "shift") == 0) v = 0.375 - 0.125 * (c % 5);
              inputs[k][as_size(as_u64(c))] = v;
            }
          }
          for (const bool in_place : {false, true}) {
            s.in_place = in_place;
            check_op(f, s, &inputs);
          }
        }
      }
    }
  }
}

inline void op_bias_add(Fixture& f) {
  std::size_t shape_count = 0;
  const Shape2* shapes = op_shapes(shape_count);
  std::uint64_t seed = 200;
  for (const OpTypes& types : op_type_pairs(f)) {
    for (std::size_t i = 0; i < shape_count; ++i) {
      OpSpec s = rows_cols(ZETHUS_OP_BIAS_ADD, types.act, types.aux, shapes[i], ++seed);
      check_op(f, s);
      s.in_place = true;
      check_op(f, s);
    }
  }
}

inline void op_gelu_tanh(Fixture& f) {
  std::size_t shape_count = 0;
  const Shape2* shapes = op_shapes(shape_count);
  std::uint64_t seed = 300;
  for (const DType t : op_act_types(f)) {
    for (const double magnitude : {2.0, 8.0, 40.0}) {
      for (std::size_t i = 0; i < shape_count; ++i) {
        OpSpec s = rows_cols(ZETHUS_OP_GELU_TANH, t, DType::Invalid, shapes[i], ++seed);
        s.magnitude = magnitude;
        check_op(f, s);
        s.in_place = true;
        check_op(f, s);
      }
    }
  }
}

inline void op_softmax_rows(Fixture& f) {
  const Shape2 shapes[] = {{1, 1}, {3, 7}, {5, 64}, {4, 129}, {16, 1000}, {2, 4097}};
  std::uint64_t seed = 400;
  for (const DType t : op_act_types(f)) {
    for (const double magnitude : {1.0, 30.0, 1000.0}) {
      for (const Shape2& shape : shapes) {
        OpSpec s = rows_cols(ZETHUS_OP_SOFTMAX_ROWS, t, DType::Invalid, shape, ++seed);
        s.magnitude = magnitude;
        check_op(f, s);
        s.in_place = true;
        check_op(f, s);
      }
    }
  }
}

// SOFTMAX_ROWS with OUTPUT_AUX: the scores keep one type and the probabilities leave in another, each rounded once. (An attention keeps
// its scores in float32 and hands the next product bfloat16.) Here `aux` of the spec is the type of y. In place is only allowed when the
// two types are the same.
inline void op_softmax_rows_output_type(Fixture& f) {
  const Shape2 shapes[] = {{1, 1}, {3, 7}, {5, 64}, {4, 129}, {16, 1000}, {2, 4097}};
  std::uint64_t seed = 450;
  std::vector<OpTypes> pairs = {{DType::F32, DType::BF16}, {DType::BF16, DType::F32}, {DType::F32, DType::F32}, {DType::BF16, DType::BF16}};
  if (op_f16_supported(f)) {
    pairs.push_back({DType::F32, DType::F16});
    pairs.push_back({DType::F16, DType::F32});
  }
  for (const OpTypes& types : pairs) {
    for (const double magnitude : {1.0, 30.0, 1000.0}) {
      for (const Shape2& shape : shapes) {
        OpSpec s = rows_cols(ZETHUS_OP_SOFTMAX_ROWS, types.act, types.aux, shape, ++seed);
        s.flags = kSoftmaxOutputAux;
        s.magnitude = magnitude;
        check_op(f, s);
        if (types.act == types.aux) {
          s.in_place = true;
          check_op(f, s);
        }
      }
    }
  }
}

struct Heads3 {
  std::int64_t tokens, heads, head_dim;
};

inline OpSpec heads_spec(zethus_op_kind kind, DType act, DType aux, const Heads3& g, std::uint64_t seed) {
  OpSpec s;
  s.kind = kind;
  s.dtype = act;
  s.aux = aux;
  s.rows = g.tokens;
  s.heads = g.heads;
  s.head_dim = g.head_dim;
  s.seed = seed;
  return s;
}

inline void op_heads_split(Fixture& f) {
  const Heads3 geometries[] = {{1, 1, 2}, {5, 3, 8}, {3, 4, 6}, {7, 32, 128}, {2, 5, 64}, {64, 2, 32}};
  std::uint64_t seed = 500;
  for (const OpTypes& types : op_type_pairs(f)) {
    for (const Heads3& g : geometries) {
      OpSpec plain = heads_spec(ZETHUS_OP_HEADS_SPLIT, types.act, DType::Invalid, g, ++seed);
      check_op(f, plain);
      OpSpec rope = heads_spec(ZETHUS_OP_HEADS_SPLIT, types.act, types.aux, g, ++seed);
      rope.flags = kSplitRope;
      check_op(f, rope);
    }
    // Without rotation an odd head dimension is fine.
    OpSpec odd = heads_spec(ZETHUS_OP_HEADS_SPLIT, types.act, DType::Invalid, {3, 2, 5}, ++seed);
    check_op(f, odd);
  }
}

inline void op_heads_merge(Fixture& f) {
  const Heads3 geometries[] = {{1, 1, 2}, {5, 3, 8}, {3, 4, 5}, {7, 32, 128}, {2, 5, 64}, {64, 2, 32}};
  std::uint64_t seed = 600;
  for (const OpTypes& types : op_type_pairs(f)) {
    for (const Heads3& g : geometries) {
      OpSpec plain = heads_spec(ZETHUS_OP_HEADS_MERGE, types.act, DType::Invalid, g, ++seed);
      check_op(f, plain);
      for (const double scalar : {1.0, 2.0, 0.37}) {
        OpSpec gated = heads_spec(ZETHUS_OP_HEADS_MERGE, types.act, types.aux, g, ++seed);
        gated.flags = kMergeGate;
        gated.scalar = scalar;
        check_op(f, gated);
      }
      // The per-channel gate (Krea attention): one sigmoid per (token, head, channel). A plugin
      // that only reads the per-head flag silently drops it - the Krea native speckle.
      for (const double scalar : {1.0, 2.0}) {
        OpSpec gated = heads_spec(ZETHUS_OP_HEADS_MERGE, types.act, types.aux, g, ++seed);
        gated.flags = kMergeGateChannel;
        gated.scalar = scalar;
        check_op(f, gated);
      }
    }
  }
}

inline void op_gated_residual(Fixture& f) {
  std::size_t shape_count = 0;
  const Shape2* shapes = op_shapes(shape_count);
  std::uint64_t seed = 800;
  for (const OpTypes& types : op_type_pairs(f)) {
    for (std::size_t i = 0; i < shape_count; ++i) {
      OpSpec s = rows_cols(ZETHUS_OP_GATED_RESIDUAL, types.act, types.aux, shapes[i], ++seed);
      check_op(f, s);
      s.in_place = true;
      check_op(f, s);
    }
  }
}

// ADD: y = x + a, in float32 with one rounding. In place with x is allowed.
inline void op_add(Fixture& f) {
  std::size_t shape_count = 0;
  const Shape2* shapes = op_shapes(shape_count);
  std::uint64_t seed = 1000;
  for (const DType t : op_act_types(f)) {
    for (std::size_t i = 0; i < shape_count; ++i) {
      OpSpec s = rows_cols(ZETHUS_OP_ADD, t, DType::Invalid, shapes[i], ++seed);
      check_op(f, s);
      s.in_place = true;
      check_op(f, s);
    }
  }
}

// ------------------------------------------------------------------------------ DEPTH_TO_SPACE and CONV

struct Triple {
  std::int64_t v[3];
};

inline OpSpec shuffle_spec(DType act, const Triple& extent, std::int64_t cout, const Triple& block, std::uint32_t flags, std::uint64_t seed) {
  OpSpec s;
  s.kind = ZETHUS_OP_DEPTH_TO_SPACE;
  s.flags = flags;
  s.dtype = act;
  s.cout = cout;
  s.cin = cout * block.v[0] * block.v[1] * block.v[2];
  for (int a = 0; a < 3; ++a) {
    s.extent[a] = extent.v[a];
    s.stride[a] = block.v[a];
  }
  s.seed = seed;
  return s;
}

// The elements are only moved, so the check is exact, and every block and both channel orders are covered, with and without the dropped
// first frame the video decoder uses.
inline void op_depth_to_space(Fixture& f) {
  struct Case {
    Triple extent;
    std::int64_t cout;
    Triple block;
  };
  const Case cases[] = {
      {{{1, 1, 1}}, 1, {{2, 2, 2}}},  // one position, every offset of a 2x2x2 block
      {{{2, 3, 2}}, 3, {{2, 2, 2}}},  {{{3, 2, 4}}, 4, {{2, 1, 1}}},  // time only
      {{{2, 3, 3}}, 5, {{1, 2, 2}}},                                  // space only
      {{{2, 2, 2}}, 2, {{2, 1, 2}}},  {{{1, 2, 3}}, 1, {{1, 1, 1}}},  // a block of one: a copy
      {{{2, 4, 3}}, 7, {{3, 2, 2}}},                                  // odd factors, 7 channels
      {{{2, 2, 5}}, 130, {{2, 2, 2}}},                                // channel counts past a tile
  };
  std::uint64_t seed = 1100;
  for (const DType t : op_act_types(f)) {
    for (const Case& c : cases) {
      for (const std::uint32_t order : {0u, kShuffleWidthFirst}) {
        check_op(f, shuffle_spec(t, c.extent, c.cout, c.block, order, ++seed));
        if (c.extent.v[0] * c.block.v[0] >= 2) check_op(f, shuffle_spec(t, c.extent, c.cout, c.block, order | kShuffleDropFirst, ++seed));
      }
    }
  }
}

inline OpSpec conv_spec(DType act, DType aux, const Triple& extent, std::int64_t cin, std::int64_t cout, const Triple& kernel, std::uint32_t flags,
                        std::uint64_t seed) {
  OpSpec s;
  s.kind = ZETHUS_OP_CONV;
  s.flags = flags;
  s.dtype = act;
  s.aux = aux;
  s.cin = cin;
  s.cout = cout;
  s.groups = 1;
  for (int a = 0; a < 3; ++a) {
    s.extent[a] = extent.v[a];
    s.kernel[a] = kernel.v[a];
  }
  s.magnitude = 1.0;
  s.seed = seed;
  return s;
}

// The same padding on both ends of every axis.
inline void pad_all(OpSpec& s, const Triple& pad) {
  for (int a = 0; a < 3; ++a) s.pad_before[a] = s.pad_after[a] = pad.v[a];
}

// CONV through the types a decoder meets, on the layer shape of the video VAE (3x3x3, padding 1 on every axis, the time axis replicated).
inline void op_conv(Fixture& f) {
  std::uint64_t seed = 1200;
  for (const OpTypes& types : op_type_pairs(f)) {
    for (const std::uint32_t flags : {kConvBias, 0u, kConvBias | kConvReplicate0, kConvReplicate0 | kConvReplicate1 | kConvReplicate2 | kConvBias}) {
      OpSpec s = conv_spec(types.act, types.aux, {{3, 4, 5}}, 5, 7, {{3, 3, 3}}, flags, ++seed);
      pad_all(s, {{1, 1, 1}});
      check_op(f, s);
    }
    OpSpec point = conv_spec(types.act, types.aux, {{2, 3, 3}}, 6, 5, {{1, 1, 1}}, kConvBias, ++seed);
    check_op(f, point);
    OpSpec spatial = conv_spec(types.act, types.aux, {{2, 5, 4}}, 3, 8, {{1, 3, 3}}, kConvBias, ++seed);
    pad_all(spatial, {{0, 1, 1}});
    check_op(f, spatial);
    OpSpec temporal = conv_spec(types.act, types.aux, {{6, 2, 3}}, 4, 4, {{3, 1, 1}}, kConvBias | kConvReplicate0, ++seed);
    pad_all(temporal, {{1, 0, 0}});
    check_op(f, temporal);
  }
}

// The rest of the geometry: valid convolutions, strides, dilations, groups, padding that differs on the two sides and padding wider than the
// input (so a replicated edge is read several times).
inline void op_conv_geometry(Fixture& f) {
  std::uint64_t seed = 1300;
  for (const OpTypes& types : {OpTypes{DType::F32, DType::F32}, OpTypes{DType::BF16, DType::BF16}}) {
    auto emit = [&](OpSpec s) {
      s.seed = ++seed;
      check_op(f, s);
    };
    {  // no padding at all: the output shrinks
      OpSpec s = conv_spec(types.act, types.aux, {{4, 5, 6}}, 3, 4, {{3, 3, 3}}, kConvBias, 0);
      emit(s);
    }
    {  // strides
      OpSpec s = conv_spec(types.act, types.aux, {{4, 7, 8}}, 3, 5, {{3, 3, 3}}, kConvBias, 0);
      pad_all(s, {{1, 1, 1}});
      s.stride[0] = 1;
      s.stride[1] = 2;
      s.stride[2] = 3;
      emit(s);
      s.stride[0] = 2;
      s.stride[1] = 2;
      s.stride[2] = 2;
      emit(s);
    }
    {  // dilation
      OpSpec s = conv_spec(types.act, types.aux, {{5, 6, 7}}, 4, 3, {{3, 3, 3}}, kConvBias, 0);
      s.dilation[0] = 2;
      s.dilation[1] = 1;
      s.dilation[2] = 3;
      pad_all(s, {{2, 1, 3}});
      emit(s);
    }
    {  // groups: two of three channels each, and one per channel
      OpSpec s = conv_spec(types.act, types.aux, {{2, 3, 4}}, 6, 4, {{3, 3, 3}}, kConvBias, 0);
      pad_all(s, {{1, 1, 1}});
      s.groups = 2;
      emit(s);
      s = conv_spec(types.act, types.aux, {{2, 3, 4}}, 6, 6, {{3, 3, 3}}, 0, 0);
      pad_all(s, {{1, 1, 1}});
      s.groups = 3;
      emit(s);
      s = conv_spec(types.act, types.aux, {{3, 4, 4}}, 5, 5, {{3, 3, 3}}, kConvBias | kConvReplicate0, 0);
      pad_all(s, {{1, 1, 1}});
      s.groups = 5;  // depthwise
      emit(s);
      s = conv_spec(types.act, types.aux, {{3, 4, 4}}, 4, 8, {{3, 3, 3}}, kConvBias, 0);  // depthwise with a multiplier of 2
      pad_all(s, {{1, 1, 1}});
      s.groups = 4;
      emit(s);
    }
    {  // padding that differs on the two sides, and kernels of other sizes
      OpSpec s = conv_spec(types.act, types.aux, {{4, 4, 4}}, 3, 3, {{2, 3, 1}}, kConvBias | kConvReplicate0 | kConvReplicate2, 0);
      s.pad_before[0] = 1;
      s.pad_after[0] = 0;
      s.pad_before[1] = 0;
      s.pad_after[1] = 2;
      s.pad_before[2] = 2;
      s.pad_after[2] = 1;
      emit(s);
      s = conv_spec(types.act, types.aux, {{9, 2, 2}}, 2, 3, {{5, 1, 1}}, kConvBias | kConvReplicate0, 0);
      pad_all(s, {{2, 0, 0}});
      emit(s);
    }
    {  // ABI 1.19 reflect: the mirror-at-the-edge padding a VAE encoder asks for - one still frame described with the
       // truncated temporal tap (kernel[0]=1), a plain spatial one, asymmetric pads, and a temporal-kernel one with
       // replicate on the frame axis
      OpSpec s = conv_spec(types.act, types.aux, {{1, 6, 5}}, 4, 3, {{1, 3, 3}}, kConvBias | kConvReflect1 | kConvReflect2, 0);
      pad_all(s, {{0, 1, 1}});
      emit(s);
      s = conv_spec(types.act, types.aux, {{2, 4, 4}}, 3, 3, {{2, 3, 1}}, kConvBias | kConvReflect0 | kConvReflect1 | kConvReflect2, 0);
      s.pad_before[0] = 1;
      s.pad_after[0] = 0;
      s.pad_before[1] = 0;
      s.pad_after[1] = 2;
      s.pad_before[2] = 2;
      s.pad_after[2] = 1;
      emit(s);
      s = conv_spec(types.act, types.aux, {{1, 3, 4}}, 2, 5, {{3, 3, 3}},
                    kConvBias | kConvReflect1 | kConvReflect2 | kConvReplicate0, 0);
      pad_all(s, {{2, 1, 1}});
      emit(s);
      s = conv_spec(types.act, types.aux, {{1, 4, 4}}, 3, 8, {{1, 3, 3}}, kConvBias | kConvReflect1 | kConvReflect2, ++seed);
      pad_all(s, {{0, 1, 1}});
      emit(s);
    }
    {  // padding wider than the input, with and without replication
      OpSpec s = conv_spec(types.act, types.aux, {{1, 2, 1}}, 3, 4, {{3, 3, 3}}, kConvBias | kConvReplicate0 | kConvReplicate1 | kConvReplicate2, 0);
      pad_all(s, {{2, 2, 2}});
      emit(s);
      s.flags = kConvBias;
      emit(s);
      s.flags = kConvBias | kConvReplicate1;
      emit(s);
    }
    {  // a single output position
      OpSpec s = conv_spec(types.act, types.aux, {{3, 3, 3}}, 4, 2, {{3, 3, 3}}, kConvBias, 0);
      emit(s);
    }
  }
}

// Sizes that cross every tile of a blocked implementation: channel counts that are not multiples of anything, one that is wide, and a few
// positions more than a tile holds.
inline void op_conv_tiles(Fixture& f) {
  std::uint64_t seed = 1400;
  struct Case {
    Triple extent;
    std::int64_t cin, cout;
    Triple kernel;
  };
  const Case cases[] = {
      {{{3, 5, 5}}, 130, 70, {{3, 3, 3}}}, {{{2, 9, 9}}, 33, 129, {{1, 3, 3}}}, {{{1, 1, 80}}, 257, 3, {{1, 1, 1}}},
      {{{2, 4, 4}}, 1, 130, {{3, 3, 3}}},  {{{4, 3, 3}}, 129, 1, {{3, 1, 1}}},
  };
  for (const OpTypes& types : {OpTypes{DType::BF16, DType::BF16}, OpTypes{DType::F32, DType::F32}, OpTypes{DType::BF16, DType::F32}}) {
    for (const Case& c : cases) {
      OpSpec s = conv_spec(types.act, types.aux, c.extent, c.cin, c.cout, c.kernel, kConvBias | kConvReplicate0, ++seed);
      for (int a = 0; a < 3; ++a) s.pad_before[a] = s.pad_after[a] = (c.kernel.v[a] - 1) / 2;
      check_op(f, s);
    }
  }
}

// The layers of the video decoder at a small size: a wide convolution, a step to four times the channels (the shape in front of a depth
// to space shuffle) and the output convolution with 48 channels, in BF16 as the decoder runs them.
inline void op_conv_block_shapes(Fixture& f) {
  const DType act = DType::BF16, aux = DType::BF16;
  OpSpec wide = conv_spec(act, aux, {{3, 4, 4}}, 128, 128, {{3, 3, 3}}, kConvBias | kConvReplicate0, 31);
  pad_all(wide, {{1, 1, 1}});
  check_op(f, wide);
  OpSpec expand = conv_spec(act, aux, {{2, 4, 4}}, 64, 512, {{3, 3, 3}}, kConvBias | kConvReplicate0, 32);
  pad_all(expand, {{1, 1, 1}});
  check_op(f, expand);
  OpSpec out = conv_spec(act, aux, {{3, 8, 8}}, 128, 48, {{3, 3, 3}}, kConvBias | kConvReplicate0, 33);
  pad_all(out, {{1, 1, 1}});
  check_op(f, out);
  OpSpec add = rows_cols(ZETHUS_OP_ADD, act, DType::Invalid, {64, 4096}, 34);
  add.in_place = true;
  check_op(f, add);
  check_op(f, shuffle_spec(act, {{2, 4, 4}}, 128, {{2, 2, 2}}, kShuffleDropFirst, 35));
}

// The layers of the audio decoder at a small size, in BF16 and F32 as it runs them. A spectrogram is a (time, mel, 1) tensor: the causal 3x3
// convolution pads the time axis on its past side only (two rows before, none after) and the mel axis on both sides; the shortcut is a 1x1
// convolution; the nearest upsample is a 1x1 convolution to four times the channels followed by a 2x2x1 shuffle; and the convolution after
// it pads one row before and none after, which is the engine's causal convolution followed by dropping the first row of its result.
inline void op_conv_audio_shapes(Fixture& f) {
  std::uint64_t seed = 1500;
  for (const OpTypes& types : {OpTypes{DType::BF16, DType::BF16}, OpTypes{DType::F32, DType::F32}}) {
    const auto causal = [&](const Triple& extent, std::int64_t cin, std::int64_t cout) {
      OpSpec s = conv_spec(types.act, types.aux, extent, cin, cout, {{3, 3, 1}}, kConvBias, ++seed);
      s.pad_before[0] = 2;
      s.pad_after[0] = 0;
      s.pad_before[1] = 1;
      s.pad_after[1] = 1;
      check_op(f, s);
    };
    causal({{7, 4, 1}}, 8, 64);     // the first convolution: latent channels to features
    causal({{9, 8, 1}}, 64, 64);    // a residual convolution
    causal({{1, 4, 1}}, 16, 16);    // one time row: only the newest tap reads data
    causal({{2, 3, 1}}, 70, 130);   // channel counts past a tile
    causal({{6, 16, 1}}, 130, 2);   // the last convolution: features to the two output channels

    OpSpec shortcut = conv_spec(types.act, types.aux, {{5, 4, 1}}, 24, 48, {{1, 1, 1}}, kConvBias, ++seed);
    check_op(f, shortcut);
    OpSpec copy_out = conv_spec(types.act, types.aux, {{5, 4, 1}}, 24, 96, {{1, 1, 1}}, 0, ++seed);
    check_op(f, copy_out);
    check_op(f, shuffle_spec(types.act, {{3, 4, 1}}, 24, {{2, 2, 1}}, 0, ++seed));

    OpSpec after_upsample = conv_spec(types.act, types.aux, {{6, 8, 1}}, 32, 32, {{3, 3, 1}}, kConvBias, ++seed);
    after_upsample.pad_before[0] = 1;
    after_upsample.pad_after[0] = 0;
    after_upsample.pad_before[1] = 1;
    after_upsample.pad_after[1] = 1;
    check_op(f, after_upsample);
  }
}

inline OpSpec transpose_spec(DType act, DType aux, const Triple& extent, std::int64_t cin, std::int64_t cout, const Triple& kernel,
                             const Triple& stride, std::uint32_t flags, std::uint64_t seed) {
  OpSpec s;
  s.kind = ZETHUS_OP_CONV_TRANSPOSE;
  s.flags = flags;
  s.dtype = act;
  s.aux = aux;
  s.cin = cin;
  s.cout = cout;
  s.groups = 1;
  for (int a = 0; a < 3; ++a) {
    s.extent[a] = extent.v[a];
    s.kernel[a] = kernel.v[a];
    s.stride[a] = stride.v[a];
  }
  s.magnitude = 1.0;
  s.seed = seed;
  return s;
}

// The layers of a vocoder: the upsampling transposed convolutions (stride 5 with an 11 tap kernel, then stride 2 with 4),
// the depthwise anti-alias filters (one channel per group, stride 2, a 12 tap kernel, replicated edges) and a grouped case.
inline void op_conv_transpose(Fixture& f) {
  std::uint64_t seed = 1600;
  for (const OpTypes& types : {OpTypes{DType::BF16, DType::BF16}, OpTypes{DType::F32, DType::F32}, OpTypes{DType::BF16, DType::F32}}) {
    OpSpec first = transpose_spec(types.act, types.aux, {{1, 1, 9}}, 6, 3, {{1, 1, 11}}, {{1, 1, 5}}, kTransposeBias, ++seed);
    first.pad_before[2] = first.pad_after[2] = 3;  // (kernel - stride) / 2
    check_op(f, first);
    OpSpec second = transpose_spec(types.act, types.aux, {{1, 1, 40}}, 8, 4, {{1, 1, 4}}, {{1, 1, 2}}, kTransposeBias, ++seed);
    second.pad_before[2] = second.pad_after[2] = 1;
    check_op(f, second);
    OpSpec no_bias = transpose_spec(types.act, types.aux, {{1, 1, 7}}, 5, 5, {{1, 1, 4}}, {{1, 1, 2}}, 0, ++seed);
    no_bias.pad_before[2] = no_bias.pad_after[2] = 1;
    check_op(f, no_bias);
    // the anti-alias upsample: depthwise, replicated edges, no crop (pad_before counts the crop of the composition)
    OpSpec depthwise = transpose_spec(types.act, types.aux, {{1, 1, 13}}, 7, 7, {{1, 1, 12}}, {{1, 1, 2}},
                                      kTransposeReplicate2, ++seed);
    depthwise.groups = 7;
    depthwise.pad_before[2] = depthwise.pad_after[2] = 5;
    check_op(f, depthwise);
    // groups of two, dilated, asymmetric crops
    OpSpec grouped = transpose_spec(types.act, types.aux, {{2, 3, 5}}, 6, 10, {{1, 2, 3}}, {{1, 1, 3}}, kTransposeBias, ++seed);
    grouped.groups = 2;
    grouped.dilation[2] = 2;
    grouped.pad_before[2] = 2;
    grouped.pad_after[2] = 0;
    grouped.pad_before[1] = 1;
    check_op(f, grouped);
    // one input position: only the taps that survive the crop land
    OpSpec single = transpose_spec(types.act, types.aux, {{1, 1, 1}}, 4, 3, {{1, 1, 11}}, {{1, 1, 5}}, kTransposeBias, ++seed);
    single.pad_before[2] = single.pad_after[2] = 3;
    check_op(f, single);
  }
}

// SNAKE with the two per-channel vectors, in place and not.
inline void op_snake(Fixture& f) {
  std::size_t shape_count = 0;
  const Shape2* shapes = op_shapes(shape_count);
  std::uint64_t seed = 1700;
  for (const OpTypes& types : op_type_pairs(f)) {
    for (std::size_t i = 0; i < shape_count; ++i) {
      OpSpec s = rows_cols(ZETHUS_OP_SNAKE, types.act, types.aux, shapes[i], ++seed);
      check_op(f, s);
      s.in_place = true;
      check_op(f, s);
    }
  }
}

// CLAMP: the bounds ride in eps and scalar; a case at the bounds and a case of huge values.
inline void op_clamp(Fixture& f) {
  std::uint64_t seed = 1750;
  for (const DType t : op_act_types(f)) {
    for (const auto& bounds : {std::pair{-1.0, 1.0}, std::pair{-0.25, 0.5}, std::pair{0.0, 30.0}}) {
      OpSpec s = rows_cols(ZETHUS_OP_CLAMP, t, DType::Invalid, {3, 129}, ++seed);
      s.eps = bounds.first;
      s.scalar = bounds.second;
      check_op(f, s);
      s.in_place = true;
      check_op(f, s);
    }
    OpSpec wide = rows_cols(ZETHUS_OP_CLAMP, t, DType::Invalid, {2, 65}, ++seed);
    wide.eps = -1.0;
    wide.scalar = 1.0;
    wide.magnitude = 1000.0;
    check_op(f, wide);
  }
}

inline void op_mul(Fixture& f) {
  std::size_t shape_count = 0;
  const Shape2* shapes = op_shapes(shape_count);
  std::uint64_t seed = 1800;
  for (const DType t : op_act_types(f)) {
    for (std::size_t i = 0; i < shape_count; ++i) {
      OpSpec s = rows_cols(ZETHUS_OP_MUL, t, DType::Invalid, shapes[i], ++seed);
      check_op(f, s);
      s.in_place = true;
      check_op(f, s);
    }
  }
}

// SQRT and LOG over the general input range: negative inputs judge the NaN the ABI promises, zero the -infinity of LOG.
inline void op_sqrt_log(Fixture& f) {
  std::uint64_t seed = 1850;
  for (const DType t : op_act_types(f)) {
    for (const zethus_op_kind kind : {ZETHUS_OP_SQRT, ZETHUS_OP_LOG}) {
      OpSpec s = rows_cols(kind, t, DType::Invalid, {3, 129}, ++seed);
      check_op(f, s);
      s.in_place = true;
      check_op(f, s);
      OpSpec big = rows_cols(kind, t, DType::Invalid, {2, 1000}, ++seed);
      big.magnitude = 40.0;
      check_op(f, big);
    }
  }
}

// ABI 1.6: DEQUANT_INT8, a weight of int8 values with one float32 scale per row, decoded to every result type the plugin carries. The result
// is one defined product, so it is judged to the bit. The shapes cover a row shorter than a block, rows of no particular length, a row
// wider than the grid-stride of a block, and the proportions of the layers a transformer streams (many narrow rows, a few wide ones); the
// second pass of each shape starts every operand inside its buffer.
inline void op_dequant_int8(Fixture& f) {
  const Shape2 shapes[] = {{1, 1}, {1, 7}, {3, 7}, {5, 64}, {2, 129}, {7, 1000}, {33, 257}, {64, 4096}, {4096, 64}, {3, 20481}};
  std::uint64_t seed = 2000;
  for (const DType t : op_act_types(f)) {
    for (const Shape2& shape : shapes) {
      OpSpec s = rows_cols(ZETHUS_OP_DEQUANT_INT8, t, DType::F32, shape, ++seed);
      s.magnitude = 127.0;  // the int8 draws span the type; the scales are drawn at the same magnitude
      check_op(f, s);
      s.offset = 3;
      s.tail = 5;
      s.seed = ++seed;
      check_op(f, s);
    }
  }
}

// The values a decode meets at the edges and a random draw rarely hits: every int8 value, -128 included, against scales of very different
// sizes (an underflow, an overflow to infinity, a float32 denormal, signed zeros). Row r of the weight holds -128..127 and scale[r] its
// scale; the answer is the definition's float32 product rounded to the type of the result, and a zero must come back with its sign.
inline void op_dequant_int8_edges(Fixture& f) {
  const float scales[] = {1.0f,        -1.0f,        0.5f,          1.0f / 127.0f, 0.0078125f, 3.0517578125e-05f, 0.123456789f,
                          1e-30f,      1e-40f,       -1e-40f,       3.0e38f,       -3.0e38f,   0.0f,              -0.0f,
                          1.17549435e-38f, 8.5e-3f};
  const std::int64_t rows = static_cast<std::int64_t>(sizeof scales / sizeof scales[0]);
  const std::int64_t cols = 256;
  for (const DType t : op_act_types(f)) {
    std::vector<double> q(as_size(as_u64(rows * cols))), scale(as_size(as_u64(rows))), want(as_size(as_u64(rows * cols)));
    for (std::int64_t r = 0; r < rows; ++r) {
      scale[as_size(as_u64(r))] = static_cast<double>(scales[r]);
      for (std::int64_t c = 0; c < cols; ++c) {
        // the rows start at different phases of the value cycle, so every column meets every value somewhere
        const double value = static_cast<double>(static_cast<int>((c + r * 37) % 256) - 128);
        q[as_size(as_u64(r * cols + c))] = value;
        want[as_size(as_u64(r * cols + c))] = round_to(t, static_cast<double>(static_cast<float>(value) * scales[r]));
      }
    }
    OpSpec s = rows_cols(ZETHUS_OP_DEQUANT_INT8, t, DType::F32, {rows, cols}, 1);
    const std::string where = "  [" + describe_op_spec(s) + ", the edge values]";
    struct StagedOperand {  // not `Staged`: gemm_conformance.hpp has a namespace-level one, which -Wshadow reports
      DType type;
      const std::vector<double>* values;
    };
    const std::vector<double> nan_out(as_size(as_u64(rows * cols)), std::numeric_limits<double>::quiet_NaN());
    const StagedOperand staged[3] = {{DType::I8, &q}, {DType::F32, &scale}, {t, &nan_out}};
    std::optional<host::Buffer> buffers[3];
    bool ready = true;
    for (int k = 0; k < 3 && ready; ++k) {
      const std::vector<std::byte> bytes = encode(staged[k].type, *staged[k].values);
      auto buffer = f.ctx().allocate(bytes.size());
      if (!buffer.ok()) {
        ::zt::record_failure(__FILE__, __LINE__, std::string("allocate failed: ") + ::zt::error_text(buffer) + where);
        ready = false;
        break;
      }
      const Status stored = f.ctx().upload(buffer.value(), 0, bytes);
      if (!stored.ok()) {
        ::zt::record_failure(__FILE__, __LINE__, std::string("upload failed: ") + ::zt::error_text(stored) + where);
        ready = false;
        break;
      }
      buffers[k].emplace(std::move(buffer).value());
    }
    if (!ready) return;
    const zethus_op_desc desc = to_op_desc(s);
    const std::vector<host::BufferRef> refs = {{&*buffers[0], 0}, {&*buffers[1], 0}, {&*buffers[2], 0}};
    const Status ran = f.ctx().op(desc, refs);
    if (!ran.ok()) {
      ::zt::record_failure(__FILE__, __LINE__, "op failed: " + ::zt::error_text(ran) + where);
      return;
    }
    std::vector<std::byte> raw(want.size() * dtype_size(t));
    const Status fetched = f.ctx().download(*buffers[2], 0, raw);
    if (!fetched.ok()) {
      ::zt::record_failure(__FILE__, __LINE__, std::string("download failed: ") + ::zt::error_text(fetched) + where);
      return;
    }
    const std::vector<double> got = decode(t, raw);
    int bad = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      const bool same = same_value(got[i], want[i]) && (want[i] != 0.0 || std::signbit(got[i]) == std::signbit(want[i]));
      if (!same && ++bad <= 3) {
        ::zt::record_failure(__FILE__, __LINE__, strf("out[%zu] (row %zu, scale %.9g) = %.9g, expected %.9g", i, i / as_size(as_u64(cols)),
                                                       scales[i / as_size(as_u64(cols))], got[i], want[i]) + where);
      }
    }
    if (bad > 3) ::zt::record_failure(__FILE__, __LINE__, strf("... and %d more", bad - 3) + where);
  }
}

// Operands that start inside their buffer and end before it does: the element offsets and the guards.
inline void op_offsets_and_guards(Fixture& f) {
  std::uint64_t seed = 900;
  for (const std::uint64_t offset : {1ull, 3ull, 5ull, 13ull}) {
    for (const std::uint64_t tail : {0ull, 7ull}) {
      for (const OpTypes& types : {OpTypes{DType::F32, DType::F32}, OpTypes{DType::BF16, DType::F32}, OpTypes{DType::BF16, DType::BF16}}) {
        auto place = [&](OpSpec s) {
          s.offset = offset;
          s.tail = tail;
          s.seed = ++seed;
          check_op(f, s);
        };
        OpSpec norm = rows_cols(ZETHUS_OP_ROW_NORM, types.act, types.aux, {3, 33}, 1);
        norm.flags = kNormRms | kNormWeight | kNormScale | kNormScalePlusOne | kNormShift;
        norm.eps = 1e-6;
        place(norm);
        norm.in_place = true;
        place(norm);
        place(rows_cols(ZETHUS_OP_BIAS_ADD, types.act, types.aux, {3, 33}, 1));
        place(rows_cols(ZETHUS_OP_GELU_TANH, types.act, DType::Invalid, {3, 33}, 1));
        place(rows_cols(ZETHUS_OP_SOFTMAX_ROWS, types.act, DType::Invalid, {3, 33}, 1));
        OpSpec residual = rows_cols(ZETHUS_OP_GATED_RESIDUAL, types.act, types.aux, {3, 33}, 1);
        place(residual);
        residual.in_place = true;
        place(residual);
        OpSpec split = heads_spec(ZETHUS_OP_HEADS_SPLIT, types.act, types.aux, {5, 3, 8}, 1);
        split.flags = kSplitRope;
        place(split);
        OpSpec merge = heads_spec(ZETHUS_OP_HEADS_MERGE, types.act, types.aux, {5, 3, 8}, 1);
        merge.flags = kMergeGate;
        merge.scalar = 2.0;
        place(merge);
        OpSpec add = rows_cols(ZETHUS_OP_ADD, types.act, DType::Invalid, {3, 33}, 1);
        place(add);
        add.in_place = true;
        place(add);
        place(shuffle_spec(types.act, {{2, 2, 3}}, 3, {{2, 2, 2}}, kShuffleDropFirst, 1));
        OpSpec conv = conv_spec(types.act, types.aux, {{3, 3, 3}}, 4, 5, {{3, 3, 3}}, kConvBias | kConvReplicate0, 1);
        pad_all(conv, {{1, 1, 1}});
        place(conv);
        OpSpec transpose = transpose_spec(types.act, types.aux, {{1, 2, 6}}, 4, 6, {{1, 1, 4}}, {{1, 1, 2}}, kTransposeBias, 1);
        transpose.pad_before[2] = transpose.pad_after[2] = 1;
        place(transpose);
        place(rows_cols(ZETHUS_OP_SNAKE, types.act, types.aux, {3, 33}, 1));
        OpSpec clamp = rows_cols(ZETHUS_OP_CLAMP, types.act, DType::Invalid, {3, 33}, 1);
        clamp.eps = -0.5;
        clamp.scalar = 0.75;
        place(clamp);
        place(rows_cols(ZETHUS_OP_MUL, types.act, DType::Invalid, {3, 33}, 1));
        place(rows_cols(ZETHUS_OP_SQRT, types.act, DType::Invalid, {3, 33}, 1));
        place(rows_cols(ZETHUS_OP_LOG, types.act, DType::Invalid, {3, 33}, 1));
      }
    }
  }
}

// The shapes of one LTX 2.5 video-stream block at a 64-token run: every operation once, in BF16 with float32
// vectors, which is what the block runs. Indexing and launch-geometry mistakes that small shapes hide show here.
inline void op_block_shapes(Fixture& f) {
  const DType act = DType::BF16, aux = DType::F32;
  OpSpec norm = rows_cols(ZETHUS_OP_ROW_NORM, act, aux, {64, 4096}, 11);
  norm.flags = kNormRms | kNormScale | kNormScalePlusOne | kNormShift;
  norm.eps = 1e-6;
  check_op(f, norm);
  OpSpec qk = rows_cols(ZETHUS_OP_ROW_NORM, act, aux, {64, 4096}, 12);
  qk.flags = kNormRms | kNormWeight;
  qk.eps = 1e-6;
  check_op(f, qk);
  check_op(f, rows_cols(ZETHUS_OP_BIAS_ADD, act, aux, {64, 4096}, 13));
  OpSpec gelu = rows_cols(ZETHUS_OP_GELU_TANH, act, DType::Invalid, {64, 16384}, 14);
  gelu.magnitude = 6.0;
  check_op(f, gelu);
  OpSpec soft = rows_cols(ZETHUS_OP_SOFTMAX_ROWS, act, DType::Invalid, {2048, 64}, 15);
  soft.magnitude = 12.0;
  check_op(f, soft);
  OpSpec split = heads_spec(ZETHUS_OP_HEADS_SPLIT, act, aux, {64, 32, 128}, 16);
  split.flags = kSplitRope;
  check_op(f, split);
  OpSpec merge = heads_spec(ZETHUS_OP_HEADS_MERGE, act, aux, {64, 32, 128}, 17);
  merge.flags = kMergeGate;
  merge.scalar = 2.0;
  check_op(f, merge);
  OpSpec residual = rows_cols(ZETHUS_OP_GATED_RESIDUAL, act, aux, {64, 4096}, 18);
  residual.in_place = true;
  check_op(f, residual);
}

// ---------------------------------------------------------------------------- rejection, with a device

namespace op_detail {

// A GELU problem on F32, rows=4, cols=8, with its two buffers: the smallest thing op_run can be asked to do.
struct Scratch {
  static constexpr std::int64_t kRows = 4, kCols = 8;
  static constexpr std::uint64_t kElements = 32;
  std::optional<host::Buffer> x, y;
  std::vector<float> x_values;
  zethus_op_desc desc{};

  static Scratch make(Fixture& f) {
    Scratch s;
    s.desc = host::make_op_desc();
    s.desc.kind = ZETHUS_OP_GELU_TANH;
    s.desc.dtype = ZETHUS_DTYPE_F32;
    s.desc.rows = kRows;
    s.desc.cols = kCols;
    s.x_values.resize(kElements);
    for (std::size_t i = 0; i < s.x_values.size(); ++i) s.x_values[i] = 0.25f * static_cast<float>(i) - 4.0f;
    std::vector<float> y_values(kElements, std::numeric_limits<float>::quiet_NaN());
    auto upload = [&](const std::vector<float>& values, std::optional<host::Buffer>& slot) {
      auto buffer = f.ctx().allocate(values.size() * sizeof(float));
      ZT_REQUIRE_OK(buffer);
      ZT_REQUIRE_OK(f.ctx().upload(buffer.value(), 0, std::as_bytes(std::span<const float>(values))));
      slot.emplace(std::move(buffer).value());
    };
    upload(s.x_values, s.x);
    upload(y_values, s.y);
    return s;
  }

  // y still holds only the NaN it started with, and x is unchanged.
  void expect_untouched(Fixture& f, const char* what) {
    std::vector<float> y_now(kElements), x_now(kElements);
    ZT_REQUIRE_OK(f.ctx().download(*y, 0, std::as_writable_bytes(std::span<float>(y_now))));
    ZT_REQUIRE_OK(f.ctx().download(*x, 0, std::as_writable_bytes(std::span<float>(x_now))));
    bool y_clean = true, x_clean = true;
    for (float v : y_now) y_clean = y_clean && std::isnan(v);
    for (std::size_t i = 0; i < x_now.size(); ++i) x_clean = x_clean && x_now[i] == x_values[i];
    if (!y_clean) ::zt::record_failure(__FILE__, __LINE__, std::string(what) + ": a rejected call wrote into y");
    if (!x_clean) ::zt::record_failure(__FILE__, __LINE__, std::string(what) + ": a rejected call modified x");
  }
};

inline void expect_op_rejected(Fixture& f, const zethus_op_desc& desc, std::span<const host::BufferRef> refs, Errc code,
                               const char* what, const char* message_part) {
  const Status r = f.ctx().op(desc, refs);
  if (r.ok()) {
    ::zt::record_failure(__FILE__, __LINE__, strf("%s: the call succeeded, expected %s", what, errc_name(code)));
  } else if (r.error().code != code) {
    ::zt::record_failure(__FILE__, __LINE__, strf("%s: expected %s, got %s", what, errc_name(code), ::zt::error_text(r).c_str()));
  } else if (message_part != nullptr && r.error().message.find(message_part) == std::string::npos) {
    ::zt::record_failure(__FILE__, __LINE__, strf("%s: the message does not mention '%s': %s", what, message_part, r.error().message.c_str()));
  }
}

}  // namespace op_detail

inline void op_row_norm_l2_rejects_invalid(Fixture& f) {
  op_detail::Scratch s = op_detail::Scratch::make(f);
  zethus_op_desc d = s.desc;
  d.kind = ZETHUS_OP_ROW_NORM;
  d.rows = 2;
  d.cols = 3;
  d.flags = kNormL2Clamp;
  d.eps = 1e-12;
  // Interior spans leave canaries on both sides. Every refusal must leave the entire x and y buffers untouched.
  const host::BufferRef apart[] = {{&*s.x, sizeof(float)}, {&*s.y, sizeof(float)}};
  const host::BufferRef in_place[] = {{&*s.x, sizeof(float)}, {&*s.x, sizeof(float)}};
  auto reject = [&](const zethus_op_desc& bad, const char* what, const char* mentions) {
    op_detail::expect_op_rejected(f, bad, apart, Errc::InvalidArgument, what, mentions);
    s.expect_untouched(f, what);
    op_detail::expect_op_rejected(f, bad, in_place, Errc::InvalidArgument, what, mentions);
    s.expect_untouched(f, what);
  };
  for (const double eps : {0.0, -0.0, -1e-12, 1e-300, -1e-300,
                           std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity(), 1e300}) {
    zethus_op_desc bad = d;
    bad.eps = eps;
    reject(bad, "L2_CLAMP invalid eps", "eps");
  }
  zethus_op_desc bad = d;
  bad.flags |= kNormRms;
  reject(bad, "L2_CLAMP combined with RMS", "RMS");
  bad = d;
  bad.flags |= ZETHUS_ROWNORM_LAYERNORM;  // bit 7: defined since ABI 1.2x, exclusive with L2_CLAMP
  reject(bad, "L2_CLAMP combined with LAYERNORM", "LAYERNORM");
  bad = d;
  bad.flags |= kNormScalePlusOne;
  reject(bad, "L2_CLAMP SCALE_PLUS_ONE without SCALE", "SCALE");
  bad = d;
  bad.aux_dtype = ZETHUS_DTYPE_F32;
  reject(bad, "L2_CLAMP alone with unused aux dtype", "aux_dtype");
}

inline void op_run_rejects_invalid(Fixture& f) {
  using op_detail::expect_op_rejected;
  using op_detail::Scratch;
  const std::uint64_t full = Scratch::kElements * sizeof(float);

  // The right call first, so the rejections below are rejections of one thing at a time.
  {
    Scratch warm = Scratch::make(f);
    const host::BufferRef good[] = {{&*warm.x, 0}, {&*warm.y, 0}};
    ZT_CHECK_OK(f.ctx().op(warm.desc, good));
  }

  Scratch s = Scratch::make(f);
  const host::BufferRef x{&*s.x, 0}, y{&*s.y, 0};

  {
    const host::BufferRef one[] = {x};
    expect_op_rejected(f, s.desc, one, Errc::InvalidArgument, "one buffer for two", "takes");
    s.expect_untouched(f, "one buffer for two");
    const host::BufferRef three[] = {x, y, y};
    expect_op_rejected(f, s.desc, three, Errc::InvalidArgument, "three buffers for two", "takes");
    expect_op_rejected(f, s.desc, std::span<const host::BufferRef>{}, Errc::InvalidArgument, "no buffers", "takes");
    s.expect_untouched(f, "wrong buffer counts");
  }
  {
    // y's extent runs past its buffer by one element.
    const host::BufferRef late_y[] = {x, {&*s.y, sizeof(float)}};
    expect_op_rejected(f, s.desc, late_y, Errc::InvalidArgument, "y one element past its buffer", "needs bytes");
    const host::BufferRef late_x[] = {{&*s.x, full}, y};
    expect_op_rejected(f, s.desc, late_x, Errc::InvalidArgument, "x at the end of its buffer", "needs bytes");
    const host::BufferRef distant[] = {{&*s.x, std::uint64_t{1} << 40}, y};
    expect_op_rejected(f, s.desc, distant, Errc::InvalidArgument, "x at a huge offset", "needs bytes");
    const host::BufferRef wrap[] = {{&*s.x, ~std::uint64_t{0} - 3}, y};
    expect_op_rejected(f, s.desc, wrap, Errc::InvalidArgument, "x at an offset that wraps", "needs bytes");
    s.expect_untouched(f, "operand bounds");
  }
  {
    const host::BufferRef crooked[] = {{&*s.x, 2}, y};
    expect_op_rejected(f, s.desc, crooked, Errc::InvalidArgument, "x at a byte offset of 2 for F32", "multiple");
    s.expect_untouched(f, "misaligned offset");
  }
  {
    // y must be exactly x or entirely apart from it: a shifted overlap is rejected, in either direction.
    // Both live in one big buffer for this.
    auto big = f.ctx().allocate(4 * full);
    ZT_REQUIRE_OK(big);
    std::vector<float> fill(4 * Scratch::kElements, 1.0f);
    ZT_REQUIRE_OK(f.ctx().upload(big.value(), 0, std::as_bytes(std::span<const float>(fill))));
    const host::Buffer& whole = big.value();
    const host::BufferRef x_at_0{&whole, 0};
    const host::BufferRef shifted[] = {x_at_0, {&whole, sizeof(float)}};
    expect_op_rejected(f, s.desc, shifted, Errc::InvalidArgument, "y shifted one element into x", "overlap");
    const host::BufferRef shifted_back[] = {{&whole, 2 * sizeof(float)}, {&whole, sizeof(float)}};
    expect_op_rejected(f, s.desc, shifted_back, Errc::InvalidArgument, "y one element before x, overlapping", "overlap");
    const host::BufferRef same[] = {x_at_0, x_at_0};
    ZT_CHECK_OK(f.ctx().op(s.desc, same));  // in place is allowed for GELU
    const host::BufferRef apart[] = {x_at_0, {&whole, full}};
    ZT_CHECK_OK(f.ctx().op(s.desc, apart));  // the same buffer, disjoint ranges, is allowed
    const host::BufferRef touching[] = {x_at_0, {&whole, full - sizeof(float)}};
    expect_op_rejected(f, s.desc, touching, Errc::InvalidArgument, "y starting on x's last element", "overlap");
    ZT_CHECK_OK(big.value().free());
  }
  {
    // Where an operation says y may not be x, it may not be.
    // Every buffer here is a full 128 bytes, so the bounds pass and it is the aliasing rule that answers.
    OpSpec residual = rows_cols(ZETHUS_OP_GATED_RESIDUAL, DType::F32, DType::F32, {4, 8}, 1);
    const zethus_op_desc d = to_op_desc(residual);
    auto a = f.ctx().allocate(full);
    auto gate = f.ctx().allocate(full);
    auto out = f.ctx().allocate(full);
    ZT_REQUIRE_OK(a);
    ZT_REQUIRE_OK(gate);
    ZT_REQUIRE_OK(out);
    const host::BufferRef ra{&a.value(), 0}, rg{&gate.value(), 0}, ry{&out.value(), 0};
    const host::BufferRef y_is_a[] = {x, ra, rg, ra};
    expect_op_rejected(f, d, y_is_a, Errc::InvalidArgument, "GATED_RESIDUAL with y == a", "overlap");
    const host::BufferRef y_is_gate[] = {x, ra, rg, rg};
    expect_op_rejected(f, d, y_is_gate, Errc::InvalidArgument, "GATED_RESIDUAL with y == gate", "overlap");
    const host::BufferRef fine[] = {x, ra, rg, ry};
    ZT_CHECK_OK(f.ctx().op(d, fine));
    OpSpec split = heads_spec(ZETHUS_OP_HEADS_SPLIT, DType::F32, DType::Invalid, {4, 2, 4}, 1);
    const zethus_op_desc ds = to_op_desc(split);
    const host::BufferRef same_buffer[] = {x, x};
    expect_op_rejected(f, ds, same_buffer, Errc::InvalidArgument, "HEADS_SPLIT with y == x", "overlap");
    OpSpec merge = heads_spec(ZETHUS_OP_HEADS_MERGE, DType::F32, DType::Invalid, {4, 2, 4}, 1);
    const zethus_op_desc dm = to_op_desc(merge);
    expect_op_rejected(f, dm, same_buffer, Errc::InvalidArgument, "HEADS_MERGE with y == x", "overlap");
    // SOFTMAX_ROWS may be in place only while y has x's type: with OUTPUT_AUX to another type y is a buffer of its own.
    OpSpec narrowing = rows_cols(ZETHUS_OP_SOFTMAX_ROWS, DType::F32, DType::BF16, {4, 8}, 1);
    narrowing.flags = kSoftmaxOutputAux;
    expect_op_rejected(f, to_op_desc(narrowing), same_buffer, Errc::InvalidArgument, "SOFTMAX_ROWS to another type with y == x", "overlap");
    OpSpec same_type = rows_cols(ZETHUS_OP_SOFTMAX_ROWS, DType::F32, DType::F32, {4, 8}, 1);
    same_type.flags = kSoftmaxOutputAux;
    const host::BufferRef a_twice[] = {ra, ra};
    ZT_CHECK_OK(f.ctx().op(to_op_desc(same_type), a_twice));
    OpSpec norm = rows_cols(ZETHUS_OP_ROW_NORM, DType::F32, DType::F32, {4, 8}, 1);
    norm.flags = kNormRms | kNormWeight;
    norm.eps = 1e-6;
    const zethus_op_desc dn = to_op_desc(norm);
    const host::BufferRef y_is_weight[] = {x, rg, rg};
    expect_op_rejected(f, dn, y_is_weight, Errc::InvalidArgument, "ROW_NORM with y == weight", "overlap");
    ZT_CHECK_OK(a.value().free());
    ZT_CHECK_OK(gate.value().free());
    ZT_CHECK_OK(out.value().free());
  }
  {
    // The 1.2 operations: ADD may be in place with x only, DEPTH_TO_SPACE and CONV never are. One buffer of 1024 floats holds every
    // operand, so the bounds pass and it is the aliasing rule that answers.
    auto big = f.ctx().allocate(4096);
    ZT_REQUIRE_OK(big);
    const std::vector<float> fill(1024, 1.0f);
    ZT_REQUIRE_OK(f.ctx().upload(big.value(), 0, std::as_bytes(std::span<const float>(fill))));
    const host::Buffer& whole = big.value();
    const auto at = [&](std::size_t element) { return host::BufferRef{&whole, element * sizeof(float)}; };

    const zethus_op_desc d_add = to_op_desc(rows_cols(ZETHUS_OP_ADD, DType::F32, DType::Invalid, {4, 8}, 1));
    const host::BufferRef add_y_is_a[] = {at(0), at(64), at(64)};
    expect_op_rejected(f, d_add, add_y_is_a, Errc::InvalidArgument, "ADD with y == a", "overlap");
    const host::BufferRef add_in_place[] = {at(0), at(64), at(0)};
    ZT_CHECK_OK(f.ctx().op(d_add, add_in_place));
    const host::BufferRef add_apart[] = {at(0), at(64), at(128)};
    ZT_CHECK_OK(f.ctx().op(d_add, add_apart));

    // x holds 8 elements and so does y.
    const zethus_op_desc d_shuffle = to_op_desc(shuffle_spec(DType::F32, {{1, 1, 1}}, 2, {{2, 2, 1}}, 0, 1));
    const host::BufferRef shuffle_in_place[] = {at(0), at(0)};
    expect_op_rejected(f, d_shuffle, shuffle_in_place, Errc::InvalidArgument, "DEPTH_TO_SPACE with y == x", "overlap");
    const host::BufferRef shuffle_shifted[] = {at(0), at(4)};
    expect_op_rejected(f, d_shuffle, shuffle_shifted, Errc::InvalidArgument, "DEPTH_TO_SPACE with y overlapping x", "overlap");
    const host::BufferRef shuffle_apart[] = {at(0), at(8)};
    ZT_CHECK_OK(f.ctx().op(d_shuffle, shuffle_apart));

    // x holds 2 elements, y 2, the weight 4 and the bias 2.
    const zethus_op_desc d_conv = to_op_desc(conv_spec(DType::F32, DType::F32, {{1, 1, 1}}, 2, 2, {{1, 1, 1}}, kConvBias, 1));
    const host::BufferRef conv_in_place[] = {at(0), at(0), at(16), at(32)};
    expect_op_rejected(f, d_conv, conv_in_place, Errc::InvalidArgument, "CONV with y == x", "overlap");
    const host::BufferRef conv_y_is_weight[] = {at(0), at(16), at(16), at(32)};
    expect_op_rejected(f, d_conv, conv_y_is_weight, Errc::InvalidArgument, "CONV with y == weight", "overlap");
    const host::BufferRef conv_y_is_bias[] = {at(0), at(32), at(16), at(32)};
    expect_op_rejected(f, d_conv, conv_y_is_bias, Errc::InvalidArgument, "CONV with y == bias", "overlap");
    const host::BufferRef conv_fine[] = {at(0), at(8), at(16), at(32)};
    ZT_CHECK_OK(f.ctx().op(d_conv, conv_fine));
    // Three buffers where CONV with a bias takes four, and four where it takes three.
    const host::BufferRef conv_short[] = {at(0), at(8), at(16)};
    expect_op_rejected(f, d_conv, conv_short, Errc::InvalidArgument, "CONV with a bias given three buffers", "takes");
    const zethus_op_desc d_conv_plain = to_op_desc(conv_spec(DType::F32, DType::F32, {{1, 1, 1}}, 2, 2, {{1, 1, 1}}, 0, 1));
    expect_op_rejected(f, d_conv_plain, conv_fine, Errc::InvalidArgument, "CONV without a bias given four buffers", "takes");
    ZT_CHECK_OK(big.value().free());
  }
  {
    // A freed buffer is a dead handle, and the call says so.
    auto doomed = f.ctx().allocate(full);
    ZT_REQUIRE_OK(doomed);
    host::Buffer stale = std::move(doomed).value();
    const zethus_buffer dead = stale.raw();
    ZT_REQUIRE_OK(stale.free());
    const zethus_backend_api& api = f.ctx().api();
    const zethus_buffer_ref refs[2] = {{dead, 0}, {s.y->raw(), 0}};
    expect_status(ZC_CALL(api.op_run(f.ctx().raw(), &s.desc, refs, 2, err_)), kInvalidHandle, "op_run on a freed buffer");
    const zethus_buffer_ref nothing[2] = {{0, 0}, {s.y->raw(), 0}};
    expect_status(ZC_CALL(api.op_run(f.ctx().raw(), &s.desc, nothing, 2, err_)), kInvalidHandle, "op_run on buffer 0");
    expect_status(ZC_CALL(api.op_run(f.ctx().raw(), nullptr, refs, 2, err_)), kInvalidArg, "op_run with a null descriptor");
    expect_status(ZC_CALL(api.op_run(f.ctx().raw(), &s.desc, nullptr, 2, err_)), kInvalidArg, "op_run with a null buffer list");
    s.expect_untouched(f, "dead handles");
  }
  {
    // The descriptor is judged again by op_run, not only by op_check.
    zethus_op_desc bad = s.desc;
    bad.rows = 0;
    const host::BufferRef pair[] = {x, y};
    expect_op_rejected(f, bad, pair, Errc::InvalidArgument, "zero rows", "rows");
    bad = s.desc;
    bad.kind = 99;
    expect_op_rejected(f, bad, pair, Errc::Unsupported, "an unknown kind", "kind");
    bad = s.desc;
    bad.dtype = static_cast<zethus_dtype>(DType::F64);
    expect_op_rejected(f, bad, pair, Errc::Unsupported, "F64 activations", nullptr);
    s.expect_untouched(f, "bad descriptors");
  }
}

// ----------------------------------------------------------------------------------- the static cases

namespace op_detail {

inline zethus_op_desc valid_desc(zethus_op_kind kind) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = kind;
  d.dtype = static_cast<zethus_dtype>(DType::BF16);
  d.rows = 2;
  d.cols = 8;
  switch (kind) {
    case ZETHUS_OP_ROW_NORM:
      d.flags = kNormRms | kNormWeight;
      d.aux_dtype = static_cast<zethus_dtype>(DType::F32);
      d.eps = 1e-6;
      break;
    case ZETHUS_OP_BIAS_ADD:
    case ZETHUS_OP_GATED_RESIDUAL: d.aux_dtype = static_cast<zethus_dtype>(DType::F32); break;
    case ZETHUS_OP_HEADS_SPLIT:
    case ZETHUS_OP_HEADS_MERGE:
      d.flags = kind == ZETHUS_OP_HEADS_SPLIT ? kSplitRope : kMergeGate;
      d.aux_dtype = static_cast<zethus_dtype>(DType::F32);
      d.rows = 3;
      d.cols = 0;
      d.heads = 2;
      d.head_dim = 8;
      d.scalar = kind == ZETHUS_OP_HEADS_MERGE ? 2.0 : 0.0;
      break;
    case ZETHUS_OP_DEPTH_TO_SPACE:
      d.rows = 0;
      d.cols = 0;
      d.dtype = static_cast<zethus_dtype>(DType::BF16);
      d.channels_out = 3;
      d.channels_in = 24;
      for (int a = 0; a < 3; ++a) {
        d.extent[a] = 2;
        d.stride[a] = 2;
      }
      break;
    case ZETHUS_OP_CONV:
      d.rows = 0;
      d.cols = 0;
      d.flags = kConvBias;
      d.aux_dtype = static_cast<zethus_dtype>(DType::F32);
      d.channels_in = 4;
      d.channels_out = 6;
      d.groups = 1;
      d.extent[0] = 3;
      d.extent[1] = 4;
      d.extent[2] = 5;
      for (int a = 0; a < 3; ++a) {
        d.kernel[a] = 3;
        d.stride[a] = 1;
        d.dilation[a] = 1;
        d.pad_before[a] = 1;
        d.pad_after[a] = 1;
      }
      break;
    case ZETHUS_OP_CONV_TRANSPOSE:
      d.rows = 0;
      d.cols = 0;
      d.flags = kTransposeBias;
      d.aux_dtype = static_cast<zethus_dtype>(DType::F32);
      d.channels_in = 4;
      d.channels_out = 6;
      d.groups = 1;
      d.extent[0] = 3;
      d.extent[1] = 4;
      d.extent[2] = 5;
      for (int a = 0; a < 3; ++a) {
        d.kernel[a] = 3;
        d.stride[a] = 2;
        d.dilation[a] = 1;
        d.pad_before[a] = 1;
        d.pad_after[a] = 1;
      }
      break;
    case ZETHUS_OP_SNAKE: d.aux_dtype = static_cast<zethus_dtype>(DType::F32); break;
    case ZETHUS_OP_DEQUANT_INT8: d.aux_dtype = static_cast<zethus_dtype>(DType::F32); break;  // the row scales; dtype is the result
    case ZETHUS_OP_DEQUANT_ACC: d.aux_dtype = static_cast<zethus_dtype>(DType::F32); break;   // ABI 1.9: the two scale vectors; dtype is the result
    case ZETHUS_OP_SWIGLU_ACC: d.aux_dtype = static_cast<zethus_dtype>(DType::F32); break;    // ABI 1.12: the scales of the two products; dtype is the result
    case ZETHUS_OP_ROTATE_QUANT_INT8:  // ABI 1.9: a bf16 activation, F32 scales, whole groups of 256 columns, the group in scalar
      d.aux_dtype = static_cast<zethus_dtype>(DType::F32);
      d.cols = 512;
      d.scalar = 256.0;
      break;
    case ZETHUS_OP_HEAD_ROPE:  // ABI 1.11: bf16 heads (rows are tokens, cols the rotated pairs), the norm's weight over F32 and its eps
      d.flags = kHeadRopeNorm;
      d.aux_dtype = static_cast<zethus_dtype>(DType::F32);
      d.rows = 3;
      d.cols = 2;
      d.heads = 2;
      d.head_dim = 8;
      d.eps = 1e-6;
      break;
    case ZETHUS_OP_TILE_SCORES:  // ABI 1.7: F32 features over bf16 weights; heads, head_dim 128, cols 384, the rotation group in scalar
      d.dtype = static_cast<zethus_dtype>(DType::F32);
      d.rows = 0;
      d.cols = 384;
      d.heads = 2;
      d.head_dim = 128;
      d.scalar = 64.0;
      d.veda_video_tiles = 3;
      break;
    case ZETHUS_OP_SCATTER_GATED:  // ABI 1.8: bf16 tensors over an I32 permutation; rows, heads, head_dim 128, one tile of slots
      d.aux_dtype = static_cast<zethus_dtype>(DType::I32);
      d.rows = 3;
      d.cols = 0;
      d.heads = 2;
      d.head_dim = 128;
      d.veda_tile_slots = 128;
      break;
    case ZETHUS_OP_VSA_SELECT:  // ABI 1.13: F32 scores over I32 tables; heads, the tiles in cols, the video's tiles (the last ones) in veda_video_tiles
      d.dtype = static_cast<zethus_dtype>(DType::F32);
      d.aux_dtype = static_cast<zethus_dtype>(DType::I32);
      d.rows = 0;
      d.cols = 16;
      d.heads = 2;
      d.veda_video_tiles = 12;
      break;
    case ZETHUS_OP_CONVERT_ROWS:  // ABI 1.14: dtype the result's type, aux_dtype the source's; rows and cols, nothing else
      d.aux_dtype = static_cast<zethus_dtype>(DType::F32);
      break;
    case ZETHUS_OP_CLAMP:
      d.eps = -1.0;
      d.scalar = 1.0;
      break;
    default: break;  // GELU_TANH, SOFTMAX_ROWS, ADD, MUL, SQRT, LOG: nothing more
  }
  return d;
}

inline const zethus_op_kind kAllKinds[] = {ZETHUS_OP_ROW_NORM,     ZETHUS_OP_BIAS_ADD,   ZETHUS_OP_GELU_TANH,     ZETHUS_OP_SOFTMAX_ROWS,
                                           ZETHUS_OP_HEADS_SPLIT,   ZETHUS_OP_HEADS_MERGE, ZETHUS_OP_GATED_RESIDUAL, ZETHUS_OP_ADD,
                                           ZETHUS_OP_DEPTH_TO_SPACE, ZETHUS_OP_CONV,       ZETHUS_OP_CONV_TRANSPOSE, ZETHUS_OP_SNAKE,
                                           ZETHUS_OP_CLAMP,        ZETHUS_OP_MUL,        ZETHUS_OP_SQRT,         ZETHUS_OP_LOG};

inline void expect_check(Fixture& f, const zethus_op_desc& d, zethus_status want, const char* what, const char* mentions = nullptr) {
  const zethus_backend_api& api = f.plugin.api();
  const RawResult r = ZC_CALL(api.op_check(&d, err_));
  expect_status(r, want, what);
  if (mentions != nullptr && want != ZETHUS_OK && r.status == want && std::strstr(r.error.message, mentions) == nullptr) {
    ::zt::record_failure(__FILE__, __LINE__, strf("%s: the message does not mention '%s': %s", what, mentions, r.error.message));
  }
}

}  // namespace op_detail

// op_check never needs a context, and it tells a malformed descriptor from one the backend does not do.
inline void op_check_rules(Fixture& f) {
  using op_detail::expect_check;
  using op_detail::valid_desc;
  const zethus_dtype f32 = static_cast<zethus_dtype>(DType::F32), bf16 = static_cast<zethus_dtype>(DType::BF16);

  for (const zethus_op_kind kind : op_detail::kAllKinds) expect_check(f, valid_desc(kind), kOk, op_label(kind));

  // The table entries exist whatever the backend implements.
  ZT_CHECK(f.plugin.api().op_check != nullptr);
  ZT_CHECK(f.plugin.api().op_run != nullptr);

  // ---- malformed: InvalidArgument, with the field named
  {
    const RawResult null_desc = ZC_CALL(f.plugin.api().op_check(nullptr, err_));
    expect_status(null_desc, kInvalidArg, "a null descriptor");
  }
  auto bad = [&](zethus_op_kind kind, const char* what, const char* mentions, const std::function<void(zethus_op_desc&)>& edit) {
    zethus_op_desc d = valid_desc(kind);
    edit(d);
    expect_check(f, d, kInvalidArg, what, mentions);
  };
  bad(ZETHUS_OP_GELU_TANH, "struct_size below the 1.1 layout", "struct_size", [](zethus_op_desc& d) { d.struct_size = 16; });
  bad(ZETHUS_OP_GELU_TANH, "reserved set", "reserved", [](zethus_op_desc& d) { d.reserved = 1; });
  bad(ZETHUS_OP_GELU_TANH, "kind 0", "kind", [](zethus_op_desc& d) { d.kind = ZETHUS_OP_INVALID; });
  bad(ZETHUS_OP_GELU_TANH, "negative kind", "kind", [](zethus_op_desc& d) { d.kind = -1; });

  bad(ZETHUS_OP_ROW_NORM, "ROW_NORM flag bit 9", "flag", [](zethus_op_desc& d) { d.flags |= 1u << 9; });
  bad(ZETHUS_OP_ROW_NORM, "ROW_NORM with no flag", "flag", [](zethus_op_desc& d) { d.flags = 0; d.aux_dtype = 0; d.eps = 0.0; });
  bad(ZETHUS_OP_ROW_NORM, "SCALE_PLUS_ONE without SCALE", "SCALE",
      [](zethus_op_desc& d) { d.flags = kNormRms | kNormShift | kNormScalePlusOne; });
  bad(ZETHUS_OP_GELU_TANH, "GELU_TANH with a flag", "flag", [](zethus_op_desc& d) { d.flags = 1; });
  bad(ZETHUS_OP_SOFTMAX_ROWS, "SOFTMAX_ROWS flag bit 1", "flag", [](zethus_op_desc& d) { d.flags = 2; });
  bad(ZETHUS_OP_BIAS_ADD, "BIAS_ADD with a flag", "flag", [](zethus_op_desc& d) { d.flags = 1; });
  bad(ZETHUS_OP_HEADS_SPLIT, "HEADS_SPLIT flag bit 1", "flag", [](zethus_op_desc& d) { d.flags |= 2; });
  bad(ZETHUS_OP_HEADS_MERGE, "HEADS_MERGE flag bit 2", "flag", [](zethus_op_desc& d) { d.flags |= 4; });
  bad(ZETHUS_OP_HEADS_MERGE, "HEADS_MERGE both gates", "GATE",
      [](zethus_op_desc& d) { d.flags = ZETHUS_HEADS_MERGE_GATE | ZETHUS_HEADS_MERGE_GATE_CHANNEL; });
  bad(ZETHUS_OP_GATED_RESIDUAL, "GATED_RESIDUAL with a flag", "flag", [](zethus_op_desc& d) { d.flags = 1; });

  bad(ZETHUS_OP_GELU_TANH, "dtype 0", "dtype", [](zethus_op_desc& d) { d.dtype = 0; });
  bad(ZETHUS_OP_GELU_TANH, "dtype 99", "dtype", [](zethus_op_desc& d) { d.dtype = 99; });
  bad(ZETHUS_OP_GELU_TANH, "negative dtype", "dtype", [](zethus_op_desc& d) { d.dtype = -3; });
  bad(ZETHUS_OP_BIAS_ADD, "BIAS_ADD with no aux_dtype", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = 0; });
  bad(ZETHUS_OP_BIAS_ADD, "BIAS_ADD with aux_dtype 99", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = 99; });
  bad(ZETHUS_OP_GATED_RESIDUAL, "GATED_RESIDUAL with no aux_dtype", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = 0; });
  bad(ZETHUS_OP_ROW_NORM, "ROW_NORM WEIGHT with no aux_dtype", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = 0; });
  bad(ZETHUS_OP_HEADS_SPLIT, "HEADS_SPLIT ROPE with no aux_dtype", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = 0; });
  bad(ZETHUS_OP_HEADS_MERGE, "HEADS_MERGE GATE with no aux_dtype", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = 0; });
  bad(ZETHUS_OP_SOFTMAX_ROWS, "SOFTMAX_ROWS OUTPUT_AUX with no aux_dtype", "aux_dtype",
      [](zethus_op_desc& d) { d.flags = kSoftmaxOutputAux; d.aux_dtype = 0; });
  bad(ZETHUS_OP_SOFTMAX_ROWS, "SOFTMAX_ROWS OUTPUT_AUX with aux_dtype 99", "aux_dtype",
      [](zethus_op_desc& d) { d.flags = kSoftmaxOutputAux; d.aux_dtype = 99; });
  // An aux_dtype where the operation has no vectors is an error too: unused fields are zero.
  bad(ZETHUS_OP_GELU_TANH, "GELU_TANH with an aux_dtype", "aux_dtype", [&](zethus_op_desc& d) { d.aux_dtype = f32; });
  bad(ZETHUS_OP_SOFTMAX_ROWS, "SOFTMAX_ROWS with an aux_dtype", "aux_dtype", [&](zethus_op_desc& d) { d.aux_dtype = f32; });
  bad(ZETHUS_OP_ROW_NORM, "ROW_NORM RMS only, with an aux_dtype", "aux_dtype",
      [&](zethus_op_desc& d) { d.flags = kNormRms; d.aux_dtype = f32; });
  bad(ZETHUS_OP_HEADS_SPLIT, "HEADS_SPLIT without ROPE, with an aux_dtype", "aux_dtype", [&](zethus_op_desc& d) { d.flags = 0; d.aux_dtype = f32; });
  bad(ZETHUS_OP_HEADS_MERGE, "HEADS_MERGE without GATE, with an aux_dtype", "aux_dtype",
      [&](zethus_op_desc& d) { d.flags = 0; d.scalar = 0.0; d.aux_dtype = f32; });

  bad(ZETHUS_OP_GELU_TANH, "zero rows", "rows", [](zethus_op_desc& d) { d.rows = 0; });
  bad(ZETHUS_OP_GELU_TANH, "negative rows", "rows", [](zethus_op_desc& d) { d.rows = -1; });
  bad(ZETHUS_OP_GELU_TANH, "zero cols", "cols", [](zethus_op_desc& d) { d.cols = 0; });
  bad(ZETHUS_OP_GELU_TANH, "negative cols", "cols", [](zethus_op_desc& d) { d.cols = -8; });
  bad(ZETHUS_OP_GELU_TANH, "heads set on a rows x cols operation", "heads", [](zethus_op_desc& d) { d.heads = 1; });
  bad(ZETHUS_OP_GELU_TANH, "head_dim set on a rows x cols operation", "head_dim", [](zethus_op_desc& d) { d.head_dim = 1; });
  bad(ZETHUS_OP_HEADS_SPLIT, "cols set on a heads operation", "cols", [](zethus_op_desc& d) { d.cols = 8; });
  bad(ZETHUS_OP_HEADS_MERGE, "cols set on a heads operation", "cols", [](zethus_op_desc& d) { d.cols = 8; });
  bad(ZETHUS_OP_HEADS_SPLIT, "zero heads", "heads", [](zethus_op_desc& d) { d.heads = 0; });
  bad(ZETHUS_OP_HEADS_SPLIT, "zero head_dim", "head_dim", [](zethus_op_desc& d) { d.head_dim = 0; });
  bad(ZETHUS_OP_HEADS_MERGE, "negative heads", "heads", [](zethus_op_desc& d) { d.heads = -2; });
  bad(ZETHUS_OP_HEADS_SPLIT, "odd head_dim with ROPE", "head_dim", [](zethus_op_desc& d) { d.head_dim = 7; });
  bad(ZETHUS_OP_GELU_TANH, "an extent that overflows 64 bits", "overflow", [](zethus_op_desc& d) {
    d.rows = std::int64_t{1} << 62;
    d.cols = 1 << 20;
  });
  bad(ZETHUS_OP_HEADS_SPLIT, "heads x head_dim x rows overflows", "overflow", [](zethus_op_desc& d) {
    d.rows = std::int64_t{1} << 40;
    d.heads = std::int64_t{1} << 20;
    d.head_dim = std::int64_t{1} << 10;
  });

  bad(ZETHUS_OP_ROW_NORM, "negative eps", "eps", [](zethus_op_desc& d) { d.eps = -1e-6; });
  bad(ZETHUS_OP_ROW_NORM, "NaN eps", "eps", [](zethus_op_desc& d) { d.eps = std::numeric_limits<double>::quiet_NaN(); });
  bad(ZETHUS_OP_ROW_NORM, "infinite eps", "eps", [](zethus_op_desc& d) { d.eps = std::numeric_limits<double>::infinity(); });
  bad(ZETHUS_OP_ROW_NORM, "eps beyond float32", "eps", [](zethus_op_desc& d) { d.eps = 1e300; });
  bad(ZETHUS_OP_ROW_NORM, "eps without RMS or L2_CLAMP", "eps", [](zethus_op_desc& d) { d.flags = kNormWeight; d.eps = 1e-6; });
  bad(ZETHUS_OP_ROW_NORM, "RMS with L2_CLAMP", "RMS", [](zethus_op_desc& d) { d.flags |= kNormL2Clamp; });
  for (const double eps : {0.0, -0.0, -1e-12, 1e-300, -1e-300,
                           std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity(), 1e300}) {
    bad(ZETHUS_OP_ROW_NORM, "L2_CLAMP invalid eps", "eps", [=](zethus_op_desc& d) {
      d.flags = kNormL2Clamp;
      d.aux_dtype = 0;
      d.eps = eps;
    });
  }
  bad(ZETHUS_OP_ROW_NORM, "L2_CLAMP unused aux dtype", "aux_dtype", [](zethus_op_desc& d) { d.flags = kNormL2Clamp; });
  bad(ZETHUS_OP_ROW_NORM, "L2_CLAMP SCALE_PLUS_ONE without SCALE", "SCALE", [](zethus_op_desc& d) {
    d.flags = kNormL2Clamp | kNormScalePlusOne;
    d.aux_dtype = 0;
  });
  bad(ZETHUS_OP_GELU_TANH, "eps on GELU_TANH", "eps", [](zethus_op_desc& d) { d.eps = 1e-6; });
  bad(ZETHUS_OP_HEADS_MERGE, "NaN scalar", "scalar", [](zethus_op_desc& d) { d.scalar = std::numeric_limits<double>::quiet_NaN(); });
  bad(ZETHUS_OP_HEADS_MERGE, "scalar beyond float32", "scalar", [](zethus_op_desc& d) { d.scalar = -1e300; });
  bad(ZETHUS_OP_HEADS_MERGE, "scalar without GATE", "scalar", [](zethus_op_desc& d) { d.flags = 0; d.aux_dtype = 0; d.scalar = 2.0; });
  bad(ZETHUS_OP_GELU_TANH, "scalar on GELU_TANH", "scalar", [](zethus_op_desc& d) { d.scalar = 2.0; });

  // ---- ABI 1.2: ADD, DEPTH_TO_SPACE, CONV and the geometry fields
  bad(ZETHUS_OP_ADD, "ADD with a flag", "flag", [](zethus_op_desc& d) { d.flags = 1; });
  bad(ZETHUS_OP_ADD, "ADD with an aux_dtype", "aux_dtype", [&](zethus_op_desc& d) { d.aux_dtype = f32; });
  bad(ZETHUS_OP_ADD, "ADD with zero rows", "rows", [](zethus_op_desc& d) { d.rows = 0; });
  bad(ZETHUS_OP_ADD, "ADD with zero cols", "cols", [](zethus_op_desc& d) { d.cols = 0; });
  bad(ZETHUS_OP_ROW_NORM, "ROW_NORM LAYERNORM with RMS", "LAYERNORM", [](zethus_op_desc& d) { d.flags |= ZETHUS_ROWNORM_LAYERNORM; });

  // The geometry fields belong to CONV and DEPTH_TO_SPACE; any other operation leaves them 0.
  bad(ZETHUS_OP_GELU_TANH, "extent set on GELU_TANH", "geometry", [](zethus_op_desc& d) { d.extent[1] = 4; });
  bad(ZETHUS_OP_GELU_TANH, "channels_in set on GELU_TANH", "geometry", [](zethus_op_desc& d) { d.channels_in = 4; });
  bad(ZETHUS_OP_ROW_NORM, "groups set on ROW_NORM", "geometry", [](zethus_op_desc& d) { d.groups = 1; });
  bad(ZETHUS_OP_HEADS_SPLIT, "pad_after set on HEADS_SPLIT", "geometry", [](zethus_op_desc& d) { d.pad_after[2] = 1; });
  bad(ZETHUS_OP_ADD, "stride set on ADD", "geometry", [](zethus_op_desc& d) { d.stride[0] = 1; });
  // The attention fields of 1.4 belong to the two attention operations; every operation above leaves them 0.
  bad(ZETHUS_OP_GELU_TANH, "attn_batch set on GELU_TANH", "attention", [](zethus_op_desc& d) { d.attn_batch = 1; });
  bad(ZETHUS_OP_ROW_NORM, "attn_key_rows set on ROW_NORM", "attention", [](zethus_op_desc& d) { d.attn_key_rows = 128; });
  bad(ZETHUS_OP_CONV, "attn_row_stride set on CONV", "attention", [](zethus_op_desc& d) { d.attn_row_stride = 128; });
  bad(ZETHUS_OP_HEADS_SPLIT, "attn_index_head_stride set on HEADS_SPLIT", "attention",
      [](zethus_op_desc& d) { d.attn_index_head_stride = 1; });
  bad(ZETHUS_OP_ADD, "attn_index_query_stride set on ADD", "attention", [](zethus_op_desc& d) { d.attn_index_query_stride = 1; });
  bad(ZETHUS_OP_DEPTH_TO_SPACE, "attn_head_group set on DEPTH_TO_SPACE", "attention", [](zethus_op_desc& d) { d.attn_head_group = 2; });
  // The Veda fields of 1.5 belong to the three tile-order operations; every operation above leaves them 0.
  bad(ZETHUS_OP_GELU_TANH, "veda_head_first set on GELU_TANH", "Veda", [](zethus_op_desc& d) { d.veda_head_first = 1; });
  bad(ZETHUS_OP_ROW_NORM, "veda_tile_slots set on ROW_NORM", "Veda", [](zethus_op_desc& d) { d.veda_tile_slots = 128; });
  bad(ZETHUS_OP_CONV, "veda_row_stride set on CONV", "Veda", [](zethus_op_desc& d) { d.veda_row_stride = 128; });
  bad(ZETHUS_OP_HEADS_SPLIT, "veda_out_stride set on HEADS_SPLIT", "Veda", [](zethus_op_desc& d) { d.veda_out_stride = 128; });
  bad(ZETHUS_OP_ADD, "veda_video_tiles set on ADD", "Veda", [](zethus_op_desc& d) { d.veda_video_tiles = 1; });
  // The tile-order kinds (and SCATTER_GATED of 1.8) take their geometry in the 1.5 fields: a descriptor that ends before them cannot
  // ask for one.
  for (const zethus_op_kind kind :
       {ZETHUS_OP_GATHER_TILES, ZETHUS_OP_SCATTER_TILES, ZETHUS_OP_TRIP_POOL, ZETHUS_OP_TILE_SCORES, ZETHUS_OP_SCATTER_GATED}) {
    const std::string name = kind == ZETHUS_OP_GATHER_TILES    ? "GATHER_TILES"
                             : kind == ZETHUS_OP_SCATTER_TILES ? "SCATTER_TILES"
                             : kind == ZETHUS_OP_TILE_SCORES   ? "TILE_SCORES"
                             : kind == ZETHUS_OP_SCATTER_GATED ? "SCATTER_GATED"
                                                               : "TRIP_POOL";
    zethus_op_desc d = valid_desc(ZETHUS_OP_GELU_TANH);  // the dtype and the extents of a plain descriptor: the kind is what is tested
    d.kind = kind;
    d.struct_size = ZETHUS_OP_DESC_SIZE_1_4;
    expect_check(f, d, kInvalidArg, (name + " with a 1.4 sized descriptor").c_str(), "1.5");
    d.struct_size = ZETHUS_OP_DESC_SIZE_1_1;
    expect_check(f, d, kInvalidArg, (name + " with a 1.1 sized descriptor").c_str(), "1.5");
  }
  // ABI 1.7: TILE_SCORES uses cols, heads, head_dim, dtype, scalar and veda_video_tiles of the 1.5 fields; every other field is 0. These
  // are rules of the descriptor, so every backend answers them the same way; whether a backend carries the kernel (the mock does, a
  // device plugin does once it has one) is the separate question that only the well formed descriptor raises.
  bad(ZETHUS_OP_TILE_SCORES, "TILE_SCORES with a flag", "flag", [](zethus_op_desc& d) { d.flags = 1; });
  bad(ZETHUS_OP_TILE_SCORES, "TILE_SCORES with an aux_dtype", "aux_dtype", [&](zethus_op_desc& d) { d.aux_dtype = bf16; });
  bad(ZETHUS_OP_TILE_SCORES, "TILE_SCORES with rows", "rows", [](zethus_op_desc& d) { d.rows = 1; });
  bad(ZETHUS_OP_TILE_SCORES, "TILE_SCORES with zero heads", "heads", [](zethus_op_desc& d) { d.heads = 0; });
  bad(ZETHUS_OP_TILE_SCORES, "TILE_SCORES with zero cols", "cols", [](zethus_op_desc& d) { d.cols = 0; });
  bad(ZETHUS_OP_TILE_SCORES, "TILE_SCORES with zero head_dim", "head_dim", [](zethus_op_desc& d) { d.head_dim = 0; });
  bad(ZETHUS_OP_TILE_SCORES, "TILE_SCORES with eps", "eps", [](zethus_op_desc& d) { d.eps = 1e-6; });
  bad(ZETHUS_OP_TILE_SCORES, "TILE_SCORES with no tiles", "veda_video_tiles", [](zethus_op_desc& d) { d.veda_video_tiles = 0; });
  bad(ZETHUS_OP_TILE_SCORES, "veda_tile_slots set on TILE_SCORES", "Veda", [](zethus_op_desc& d) { d.veda_tile_slots = 128; });
  bad(ZETHUS_OP_TILE_SCORES, "veda_head_first set on TILE_SCORES", "Veda", [](zethus_op_desc& d) { d.veda_head_first = 1; });
  bad(ZETHUS_OP_TILE_SCORES, "veda_row_stride set on TILE_SCORES", "Veda", [](zethus_op_desc& d) { d.veda_row_stride = 256; });
  bad(ZETHUS_OP_TILE_SCORES, "veda_out_stride set on TILE_SCORES", "Veda", [](zethus_op_desc& d) { d.veda_out_stride = 256; });
  bad(ZETHUS_OP_TILE_SCORES, "attn_batch set on TILE_SCORES", "attention", [](zethus_op_desc& d) { d.attn_batch = 1; });
  bad(ZETHUS_OP_TILE_SCORES, "channels_in set on TILE_SCORES", "geometry", [](zethus_op_desc& d) { d.channels_in = 4; });
  bad(ZETHUS_OP_TILE_SCORES, "TILE_SCORES with a NaN rotation group", "scalar",
      [](zethus_op_desc& d) { d.scalar = std::numeric_limits<double>::quiet_NaN(); });
  bad(ZETHUS_OP_TILE_SCORES, "TILE_SCORES whose extents overflow 64 bits", "overflow", [](zethus_op_desc& d) {
    d.heads = std::int64_t{1} << 40;
    d.veda_video_tiles = std::int64_t{1} << 40;
  });
  // ABI 1.8: SCATTER_GATED reads the fields SCATTER_TILES reads (rows, heads, head_dim, dtype, aux_dtype, veda_head_first,
  // veda_tile_slots, veda_row_stride, veda_out_stride) and nothing else. Rules of the descriptor, so every backend answers them the same.
  bad(ZETHUS_OP_SCATTER_GATED, "SCATTER_GATED with a flag", "flag", [](zethus_op_desc& d) { d.flags = 1; });
  bad(ZETHUS_OP_SCATTER_GATED, "SCATTER_GATED with no aux_dtype", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = 0; });
  bad(ZETHUS_OP_SCATTER_GATED, "SCATTER_GATED with no rows", "rows", [](zethus_op_desc& d) { d.rows = 0; });
  bad(ZETHUS_OP_SCATTER_GATED, "SCATTER_GATED with cols", "cols", [](zethus_op_desc& d) { d.cols = 8; });
  bad(ZETHUS_OP_SCATTER_GATED, "SCATTER_GATED with zero heads", "heads", [](zethus_op_desc& d) { d.heads = 0; });
  bad(ZETHUS_OP_SCATTER_GATED, "SCATTER_GATED with zero head_dim", "head_dim", [](zethus_op_desc& d) { d.head_dim = 0; });
  bad(ZETHUS_OP_SCATTER_GATED, "SCATTER_GATED with eps", "eps", [](zethus_op_desc& d) { d.eps = 1e-6; });
  bad(ZETHUS_OP_SCATTER_GATED, "SCATTER_GATED with scalar", "scalar", [](zethus_op_desc& d) { d.scalar = 1.0; });
  bad(ZETHUS_OP_SCATTER_GATED, "SCATTER_GATED with no slots", "veda_tile_slots", [](zethus_op_desc& d) { d.veda_tile_slots = 0; });
  bad(ZETHUS_OP_SCATTER_GATED, "SCATTER_GATED with a part tile of slots", "veda_tile_slots", [](zethus_op_desc& d) { d.veda_tile_slots = 200; });
  bad(ZETHUS_OP_SCATTER_GATED, "SCATTER_GATED pooling video tiles", "veda_video_tiles", [](zethus_op_desc& d) { d.veda_video_tiles = 1; });
  bad(ZETHUS_OP_SCATTER_GATED, "SCATTER_GATED with a negative first head", "veda_head_first", [](zethus_op_desc& d) { d.veda_head_first = -1; });
  bad(ZETHUS_OP_SCATTER_GATED, "SCATTER_GATED with a row stride that does not cover its heads", "veda_row_stride",
      [](zethus_op_desc& d) { d.veda_head_first = 1; d.veda_row_stride = 256; });
  bad(ZETHUS_OP_SCATTER_GATED, "SCATTER_GATED with a tiled stride below its heads", "veda_out_stride", [](zethus_op_desc& d) { d.veda_out_stride = 128; });
  bad(ZETHUS_OP_SCATTER_GATED, "attn_batch set on SCATTER_GATED", "attention", [](zethus_op_desc& d) { d.attn_batch = 1; });
  bad(ZETHUS_OP_SCATTER_GATED, "channels_in set on SCATTER_GATED", "geometry", [](zethus_op_desc& d) { d.channels_in = 4; });
  // ABI 1.6: DEQUANT_INT8 uses rows, cols, dtype and aux_dtype and nothing else, and every unused field is 0.
  expect_check(f, valid_desc(ZETHUS_OP_DEQUANT_INT8), kOk, "DEQUANT_INT8");
  bad(ZETHUS_OP_DEQUANT_INT8, "DEQUANT_INT8 with a flag", "flag", [](zethus_op_desc& d) { d.flags = 1; });
  bad(ZETHUS_OP_DEQUANT_INT8, "DEQUANT_INT8 with no aux_dtype", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = 0; });
  bad(ZETHUS_OP_DEQUANT_INT8, "DEQUANT_INT8 with aux_dtype 99", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = 99; });
  bad(ZETHUS_OP_DEQUANT_INT8, "DEQUANT_INT8 with zero rows", "rows", [](zethus_op_desc& d) { d.rows = 0; });
  bad(ZETHUS_OP_DEQUANT_INT8, "DEQUANT_INT8 with zero cols", "cols", [](zethus_op_desc& d) { d.cols = 0; });
  bad(ZETHUS_OP_DEQUANT_INT8, "heads set on DEQUANT_INT8", "heads", [](zethus_op_desc& d) { d.heads = 1; });
  bad(ZETHUS_OP_DEQUANT_INT8, "eps set on DEQUANT_INT8", "eps", [](zethus_op_desc& d) { d.eps = 1e-6; });
  bad(ZETHUS_OP_DEQUANT_INT8, "scalar set on DEQUANT_INT8", "scalar", [](zethus_op_desc& d) { d.scalar = 2.0; });
  bad(ZETHUS_OP_DEQUANT_INT8, "channels_in set on DEQUANT_INT8", "geometry", [](zethus_op_desc& d) { d.channels_in = 4; });
  bad(ZETHUS_OP_DEQUANT_INT8, "attn_batch set on DEQUANT_INT8", "attention", [](zethus_op_desc& d) { d.attn_batch = 1; });
  bad(ZETHUS_OP_DEQUANT_INT8, "veda_tile_slots set on DEQUANT_INT8", "Veda", [](zethus_op_desc& d) { d.veda_tile_slots = 128; });
  bad(ZETHUS_OP_DEQUANT_INT8, "a weight whose extent overflows 64 bits", "overflow", [](zethus_op_desc& d) {
    d.rows = std::int64_t{1} << 62;
    d.cols = 1 << 20;
  });
  // ABI 1.9: ROTATE_QUANT_INT8 uses rows, cols, dtype, aux_dtype and scalar (the rotation group) of the 1.1 layout, DEQUANT_ACC the same but
  // scalar; every unused field is 0.
  expect_check(f, valid_desc(ZETHUS_OP_ROTATE_QUANT_INT8), kOk, "ROTATE_QUANT_INT8");
  expect_check(f, valid_desc(ZETHUS_OP_DEQUANT_ACC), kOk, "DEQUANT_ACC");
  bad(ZETHUS_OP_ROTATE_QUANT_INT8, "ROTATE_QUANT_INT8 with a flag", "flag", [](zethus_op_desc& d) { d.flags = 1; });
  bad(ZETHUS_OP_ROTATE_QUANT_INT8, "ROTATE_QUANT_INT8 with no aux_dtype", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = 0; });
  bad(ZETHUS_OP_ROTATE_QUANT_INT8, "ROTATE_QUANT_INT8 with aux_dtype 99", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = 99; });
  bad(ZETHUS_OP_ROTATE_QUANT_INT8, "ROTATE_QUANT_INT8 with zero rows", "rows", [](zethus_op_desc& d) { d.rows = 0; });
  bad(ZETHUS_OP_ROTATE_QUANT_INT8, "ROTATE_QUANT_INT8 with zero cols", "cols", [](zethus_op_desc& d) { d.cols = 0; });
  bad(ZETHUS_OP_ROTATE_QUANT_INT8, "ROTATE_QUANT_INT8 over part of a group", "multiple of 256", [](zethus_op_desc& d) { d.cols = 300; });
  bad(ZETHUS_OP_ROTATE_QUANT_INT8, "heads set on ROTATE_QUANT_INT8", "heads", [](zethus_op_desc& d) { d.heads = 1; });
  bad(ZETHUS_OP_ROTATE_QUANT_INT8, "eps set on ROTATE_QUANT_INT8", "eps", [](zethus_op_desc& d) { d.eps = 1e-6; });
  bad(ZETHUS_OP_ROTATE_QUANT_INT8, "a NaN rotation group", "scalar", [](zethus_op_desc& d) { d.scalar = std::nan(""); });
  bad(ZETHUS_OP_ROTATE_QUANT_INT8, "channels_in set on ROTATE_QUANT_INT8", "geometry", [](zethus_op_desc& d) { d.channels_in = 4; });
  bad(ZETHUS_OP_ROTATE_QUANT_INT8, "attn_batch set on ROTATE_QUANT_INT8", "attention", [](zethus_op_desc& d) { d.attn_batch = 1; });
  bad(ZETHUS_OP_ROTATE_QUANT_INT8, "veda_tile_slots set on ROTATE_QUANT_INT8", "Veda", [](zethus_op_desc& d) { d.veda_tile_slots = 128; });
  bad(ZETHUS_OP_ROTATE_QUANT_INT8, "an activation whose extent overflows 64 bits", "overflow", [](zethus_op_desc& d) {
    d.rows = std::int64_t{1} << 62;
    d.cols = 1 << 20;
  });
  bad(ZETHUS_OP_DEQUANT_ACC, "DEQUANT_ACC with a flag", "flag", [](zethus_op_desc& d) { d.flags = 1; });
  bad(ZETHUS_OP_DEQUANT_ACC, "DEQUANT_ACC with no aux_dtype", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = 0; });
  bad(ZETHUS_OP_DEQUANT_ACC, "DEQUANT_ACC with aux_dtype 99", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = 99; });
  bad(ZETHUS_OP_DEQUANT_ACC, "DEQUANT_ACC with zero rows", "rows", [](zethus_op_desc& d) { d.rows = 0; });
  bad(ZETHUS_OP_DEQUANT_ACC, "DEQUANT_ACC with zero cols", "cols", [](zethus_op_desc& d) { d.cols = 0; });
  bad(ZETHUS_OP_DEQUANT_ACC, "heads set on DEQUANT_ACC", "heads", [](zethus_op_desc& d) { d.heads = 1; });
  bad(ZETHUS_OP_DEQUANT_ACC, "eps set on DEQUANT_ACC", "eps", [](zethus_op_desc& d) { d.eps = 1e-6; });
  bad(ZETHUS_OP_DEQUANT_ACC, "scalar set on DEQUANT_ACC", "scalar", [](zethus_op_desc& d) { d.scalar = 2.0; });
  bad(ZETHUS_OP_DEQUANT_ACC, "channels_in set on DEQUANT_ACC", "geometry", [](zethus_op_desc& d) { d.channels_in = 4; });
  bad(ZETHUS_OP_DEQUANT_ACC, "attn_batch set on DEQUANT_ACC", "attention", [](zethus_op_desc& d) { d.attn_batch = 1; });
  bad(ZETHUS_OP_DEQUANT_ACC, "veda_tile_slots set on DEQUANT_ACC", "Veda", [](zethus_op_desc& d) { d.veda_tile_slots = 128; });
  bad(ZETHUS_OP_DEQUANT_ACC, "an accumulator matrix whose extent overflows 64 bits", "overflow", [](zethus_op_desc& d) {
    d.rows = std::int64_t{1} << 62;
    d.cols = 1 << 20;
  });
  // ABI 1.11: HEAD_ROPE uses rows (the tokens), cols (the rotated pairs), heads, head_dim, dtype and, with NORM, aux_dtype (the norm's weight) and eps
  // of the 1.1 layout; scalar and every field past it are 0.
  expect_check(f, valid_desc(ZETHUS_OP_HEAD_ROPE), kOk, "HEAD_ROPE");
  {
    zethus_op_desc d = valid_desc(ZETHUS_OP_HEAD_ROPE);
    d.flags = 0;
    d.aux_dtype = 0;
    d.eps = 0.0;
    expect_check(f, d, kOk, "HEAD_ROPE without the norm");
    d.cols = d.head_dim / 2;
    expect_check(f, d, kOk, "HEAD_ROPE rotating every channel of the head");
  }
  bad(ZETHUS_OP_HEAD_ROPE, "HEAD_ROPE flag bit 1", "flag", [](zethus_op_desc& d) { d.flags |= 1u << 1; });
  bad(ZETHUS_OP_HEAD_ROPE, "HEAD_ROPE with NORM and no aux_dtype", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = 0; });
  bad(ZETHUS_OP_HEAD_ROPE, "HEAD_ROPE with NORM and aux_dtype 99", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = 99; });
  bad(ZETHUS_OP_HEAD_ROPE, "HEAD_ROPE without NORM and with an aux_dtype", "aux_dtype", [](zethus_op_desc& d) {
    d.flags = 0;
    d.eps = 0.0;
  });
  bad(ZETHUS_OP_HEAD_ROPE, "HEAD_ROPE without NORM and with an eps", "eps", [](zethus_op_desc& d) {
    d.flags = 0;
    d.aux_dtype = 0;
  });
  bad(ZETHUS_OP_HEAD_ROPE, "HEAD_ROPE with a negative eps", "eps", [](zethus_op_desc& d) { d.eps = -1e-6; });
  bad(ZETHUS_OP_HEAD_ROPE, "HEAD_ROPE with a NaN eps", "eps", [](zethus_op_desc& d) { d.eps = std::nan(""); });
  bad(ZETHUS_OP_HEAD_ROPE, "HEAD_ROPE with zero rows", "rows", [](zethus_op_desc& d) { d.rows = 0; });
  bad(ZETHUS_OP_HEAD_ROPE, "HEAD_ROPE with zero pairs", "cols", [](zethus_op_desc& d) { d.cols = 0; });
  bad(ZETHUS_OP_HEAD_ROPE, "HEAD_ROPE with zero heads", "heads", [](zethus_op_desc& d) { d.heads = 0; });
  bad(ZETHUS_OP_HEAD_ROPE, "HEAD_ROPE with zero head_dim", "head_dim", [](zethus_op_desc& d) { d.head_dim = 0; });
  bad(ZETHUS_OP_HEAD_ROPE, "HEAD_ROPE with more pairs than half a head", "pairs", [](zethus_op_desc& d) { d.cols = d.head_dim / 2 + 1; });
  bad(ZETHUS_OP_HEAD_ROPE, "HEAD_ROPE with a head of one channel", "pairs", [](zethus_op_desc& d) { d.head_dim = 1; });
  bad(ZETHUS_OP_HEAD_ROPE, "scalar set on HEAD_ROPE", "scalar", [](zethus_op_desc& d) { d.scalar = 2.0; });
  bad(ZETHUS_OP_HEAD_ROPE, "channels_in set on HEAD_ROPE", "geometry", [](zethus_op_desc& d) { d.channels_in = 4; });
  bad(ZETHUS_OP_HEAD_ROPE, "attn_batch set on HEAD_ROPE", "attention", [](zethus_op_desc& d) { d.attn_batch = 1; });
  bad(ZETHUS_OP_HEAD_ROPE, "veda_tile_slots set on HEAD_ROPE", "Veda", [](zethus_op_desc& d) { d.veda_tile_slots = 128; });
  bad(ZETHUS_OP_HEAD_ROPE, "heads whose extent overflows 64 bits", "overflow", [](zethus_op_desc& d) {
    d.rows = std::int64_t{1} << 40;
    d.heads = std::int64_t{1} << 20;
    d.head_dim = std::int64_t{1} << 10;
    d.cols = 2;
  });
  // ABI 1.12: SWIGLU_ACC uses rows, cols, dtype and aux_dtype (the scales) of the 1.1 layout; flags, scalar, heads, head_dim, eps and every field
  // past them are 0.
  expect_check(f, valid_desc(ZETHUS_OP_SWIGLU_ACC), kOk, "SWIGLU_ACC");
  bad(ZETHUS_OP_SWIGLU_ACC, "SWIGLU_ACC with a flag", "flag", [](zethus_op_desc& d) { d.flags = 1; });
  bad(ZETHUS_OP_SWIGLU_ACC, "SWIGLU_ACC with no aux_dtype", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = 0; });
  bad(ZETHUS_OP_SWIGLU_ACC, "SWIGLU_ACC with aux_dtype 99", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = 99; });
  bad(ZETHUS_OP_SWIGLU_ACC, "SWIGLU_ACC with zero rows", "rows", [](zethus_op_desc& d) { d.rows = 0; });
  bad(ZETHUS_OP_SWIGLU_ACC, "SWIGLU_ACC with zero cols", "cols", [](zethus_op_desc& d) { d.cols = 0; });
  bad(ZETHUS_OP_SWIGLU_ACC, "heads set on SWIGLU_ACC", "heads", [](zethus_op_desc& d) { d.heads = 1; });
  bad(ZETHUS_OP_SWIGLU_ACC, "eps set on SWIGLU_ACC", "eps", [](zethus_op_desc& d) { d.eps = 1e-6; });
  bad(ZETHUS_OP_SWIGLU_ACC, "scalar set on SWIGLU_ACC", "scalar", [](zethus_op_desc& d) { d.scalar = 2.0; });
  bad(ZETHUS_OP_SWIGLU_ACC, "channels_in set on SWIGLU_ACC", "geometry", [](zethus_op_desc& d) { d.channels_in = 4; });
  bad(ZETHUS_OP_SWIGLU_ACC, "attn_batch set on SWIGLU_ACC", "attention", [](zethus_op_desc& d) { d.attn_batch = 1; });
  bad(ZETHUS_OP_SWIGLU_ACC, "veda_tile_slots set on SWIGLU_ACC", "Veda", [](zethus_op_desc& d) { d.veda_tile_slots = 128; });
  bad(ZETHUS_OP_SWIGLU_ACC, "an accumulator matrix whose extent overflows 64 bits", "overflow", [](zethus_op_desc& d) {
    d.rows = std::int64_t{1} << 62;
    d.cols = 1 << 20;
  });
  // ABI 1.13: VSA_SELECT uses heads, cols (the tiles), dtype, aux_dtype and veda_video_tiles of the 1.5 fields; flags, rows, head_dim, eps, scalar
  // and every other field are 0. A descriptor that ends before the 1.5 fields cannot ask for it.
  expect_check(f, valid_desc(ZETHUS_OP_VSA_SELECT), kOk, "VSA_SELECT");
  bad(ZETHUS_OP_VSA_SELECT, "VSA_SELECT with a flag", "flag", [](zethus_op_desc& d) { d.flags = 1; });
  bad(ZETHUS_OP_VSA_SELECT, "VSA_SELECT with no aux_dtype", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = 0; });
  bad(ZETHUS_OP_VSA_SELECT, "VSA_SELECT with aux_dtype 99", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = 99; });
  bad(ZETHUS_OP_VSA_SELECT, "rows set on VSA_SELECT", "rows", [](zethus_op_desc& d) { d.rows = 1; });
  bad(ZETHUS_OP_VSA_SELECT, "VSA_SELECT with zero tiles", "cols", [](zethus_op_desc& d) { d.cols = 0; });
  bad(ZETHUS_OP_VSA_SELECT, "VSA_SELECT with zero heads", "heads", [](zethus_op_desc& d) { d.heads = 0; });
  bad(ZETHUS_OP_VSA_SELECT, "head_dim set on VSA_SELECT", "head_dim", [](zethus_op_desc& d) { d.head_dim = 128; });
  bad(ZETHUS_OP_VSA_SELECT, "eps set on VSA_SELECT", "eps", [](zethus_op_desc& d) { d.eps = 1e-6; });
  bad(ZETHUS_OP_VSA_SELECT, "scalar set on VSA_SELECT", "scalar", [](zethus_op_desc& d) { d.scalar = 2.0; });
  bad(ZETHUS_OP_VSA_SELECT, "channels_in set on VSA_SELECT", "geometry", [](zethus_op_desc& d) { d.channels_in = 4; });
  bad(ZETHUS_OP_VSA_SELECT, "attn_batch set on VSA_SELECT", "attention", [](zethus_op_desc& d) { d.attn_batch = 1; });
  bad(ZETHUS_OP_VSA_SELECT, "veda_tile_slots set on VSA_SELECT", "Veda", [](zethus_op_desc& d) { d.veda_tile_slots = 128; });
  bad(ZETHUS_OP_VSA_SELECT, "veda_row_stride set on VSA_SELECT", "Veda", [](zethus_op_desc& d) { d.veda_row_stride = 128; });
  bad(ZETHUS_OP_VSA_SELECT, "VSA_SELECT with no video tiles", "veda_video_tiles", [](zethus_op_desc& d) { d.veda_video_tiles = 0; });
  bad(ZETHUS_OP_VSA_SELECT, "VSA_SELECT with more video tiles than tiles", "veda_video_tiles", [](zethus_op_desc& d) { d.veda_video_tiles = 17; });
  bad(ZETHUS_OP_VSA_SELECT, "VSA_SELECT with a 1.1 sized descriptor", "1.5", [](zethus_op_desc& d) { d.struct_size = ZETHUS_OP_DESC_SIZE_1_1; });
  bad(ZETHUS_OP_VSA_SELECT, "VSA_SELECT with a 1.4 sized descriptor", "1.5", [](zethus_op_desc& d) { d.struct_size = ZETHUS_OP_DESC_SIZE_1_4; });
  bad(ZETHUS_OP_VSA_SELECT, "VSA_SELECT scores whose extent overflows 64 bits", "overflow", [](zethus_op_desc& d) {
    d.heads = std::int64_t{1} << 50;
    d.cols = 1000;
    d.veda_video_tiles = 1;
  });
  // ABI 1.14: CONVERT_ROWS uses rows, cols, dtype (the result) and aux_dtype (the source) of the 1.1 layout and the one flag AFFINE; scalar,
  // heads, head_dim, eps and every field past them are 0.
  expect_check(f, valid_desc(ZETHUS_OP_CONVERT_ROWS), kOk, "CONVERT_ROWS");
  {
    zethus_op_desc affine = valid_desc(ZETHUS_OP_CONVERT_ROWS);
    affine.flags = ZETHUS_CONVERT_AFFINE;
    expect_check(f, affine, kOk, "CONVERT_ROWS with AFFINE");
  }
  bad(ZETHUS_OP_CONVERT_ROWS, "CONVERT_ROWS flag bit 1", "flag", [](zethus_op_desc& d) { d.flags = 1u << 1; });
  bad(ZETHUS_OP_CONVERT_ROWS, "CONVERT_ROWS flag bit 1 next to AFFINE", "flag", [](zethus_op_desc& d) { d.flags = ZETHUS_CONVERT_AFFINE | (1u << 1); });
  bad(ZETHUS_OP_CONVERT_ROWS, "CONVERT_ROWS with no aux_dtype", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = 0; });
  bad(ZETHUS_OP_CONVERT_ROWS, "CONVERT_ROWS with aux_dtype 99", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = 99; });
  bad(ZETHUS_OP_CONVERT_ROWS, "CONVERT_ROWS with zero rows", "rows", [](zethus_op_desc& d) { d.rows = 0; });
  bad(ZETHUS_OP_CONVERT_ROWS, "CONVERT_ROWS with zero cols", "cols", [](zethus_op_desc& d) { d.cols = 0; });
  bad(ZETHUS_OP_CONVERT_ROWS, "heads set on CONVERT_ROWS", "heads", [](zethus_op_desc& d) { d.heads = 1; });
  bad(ZETHUS_OP_CONVERT_ROWS, "head_dim set on CONVERT_ROWS", "head_dim", [](zethus_op_desc& d) { d.head_dim = 128; });
  bad(ZETHUS_OP_CONVERT_ROWS, "eps set on CONVERT_ROWS", "eps", [](zethus_op_desc& d) { d.eps = 1e-6; });
  bad(ZETHUS_OP_CONVERT_ROWS, "scalar set on CONVERT_ROWS", "scalar", [](zethus_op_desc& d) { d.scalar = 2.0; });
  bad(ZETHUS_OP_CONVERT_ROWS, "channels_in set on CONVERT_ROWS", "geometry", [](zethus_op_desc& d) { d.channels_in = 4; });
  bad(ZETHUS_OP_CONVERT_ROWS, "attn_batch set on CONVERT_ROWS", "attention", [](zethus_op_desc& d) { d.attn_batch = 1; });
  bad(ZETHUS_OP_CONVERT_ROWS, "veda_tile_slots set on CONVERT_ROWS", "Veda", [](zethus_op_desc& d) { d.veda_tile_slots = 128; });
  bad(ZETHUS_OP_CONVERT_ROWS, "a matrix whose extent overflows 64 bits", "overflow", [](zethus_op_desc& d) {
    d.rows = std::int64_t{1} << 62;
    d.cols = 1 << 20;
  });
  // A descriptor that stops at the 1.1 layout cannot carry the geometry that CONV and DEPTH_TO_SPACE need.
  bad(ZETHUS_OP_CONV, "CONV with a 1.1 sized descriptor", "1.2", [](zethus_op_desc& d) { d.struct_size = ZETHUS_OP_DESC_SIZE_1_1; });
  bad(ZETHUS_OP_DEPTH_TO_SPACE, "DEPTH_TO_SPACE with a 1.1 sized descriptor", "1.2",
      [](zethus_op_desc& d) { d.struct_size = ZETHUS_OP_DESC_SIZE_1_1; });
  bad(ZETHUS_OP_CONV, "CONV with a descriptor that ends inside the geometry", "1.2",
      [](zethus_op_desc& d) { d.struct_size = ZETHUS_OP_DESC_SIZE_1_1 + 16; });

  // ABI 1.19 moved bit 4 into the defined set (REFLECT_AXIS0), so the first undefined bit is 7. The reflect rules:
  // a reflect flag alone is fine, both modes on one axis are refused, and a reflect pad of extent or more is refused.
  bad(ZETHUS_OP_CONV, "CONV flag bit 7", "flag", [](zethus_op_desc& d) { d.flags |= 1u << 7; });
  bad(ZETHUS_OP_CONV, "CONV reflect and replicate on one axis", "flag",
      [](zethus_op_desc& d) { d.flags |= ZETHUS_CONV_REFLECT_AXIS1 | ZETHUS_CONV_REPLICATE_AXIS1; });
  bad(ZETHUS_OP_CONV, "CONV reflect pad of extent", "flag", [](zethus_op_desc& d) {
    d.flags |= ZETHUS_CONV_REFLECT_AXIS1;
    d.pad_before[1] = d.extent[1];
  });
  bad(ZETHUS_OP_CONV, "CONV reflect on an axis of extent 1", "flag", [](zethus_op_desc& d) {
    d.flags |= ZETHUS_CONV_REFLECT_AXIS1;
    d.extent[1] = 1;
    d.pad_before[1] = 1;
  });
  bad(ZETHUS_OP_CONV, "CONV with no aux_dtype", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = 0; });
  bad(ZETHUS_OP_CONV, "CONV with aux_dtype 99", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = 99; });
  bad(ZETHUS_OP_CONV, "rows set on CONV", "rows", [](zethus_op_desc& d) { d.rows = 1; });
  bad(ZETHUS_OP_CONV, "cols set on CONV", "cols", [](zethus_op_desc& d) { d.cols = 1; });
  bad(ZETHUS_OP_CONV, "heads set on CONV", "heads", [](zethus_op_desc& d) { d.heads = 1; });
  bad(ZETHUS_OP_CONV, "zero extent[0]", "extent", [](zethus_op_desc& d) { d.extent[0] = 0; });
  bad(ZETHUS_OP_CONV, "negative extent[2]", "extent", [](zethus_op_desc& d) { d.extent[2] = -1; });
  bad(ZETHUS_OP_CONV, "zero channels_in", "channels_in", [](zethus_op_desc& d) { d.channels_in = 0; });
  bad(ZETHUS_OP_CONV, "negative channels_out", "channels_out", [](zethus_op_desc& d) { d.channels_out = -6; });
  bad(ZETHUS_OP_CONV, "zero groups", "groups", [](zethus_op_desc& d) { d.groups = 0; });
  bad(ZETHUS_OP_CONV, "channels_in not a multiple of groups", "multiple", [](zethus_op_desc& d) { d.groups = 3; });
  bad(ZETHUS_OP_CONV, "channels_out not a multiple of groups", "multiple", [](zethus_op_desc& d) { d.groups = 4; });  // 4 in, 6 out
  bad(ZETHUS_OP_CONV, "zero kernel[1]", "kernel", [](zethus_op_desc& d) { d.kernel[1] = 0; });
  bad(ZETHUS_OP_CONV, "zero stride[0]", "stride", [](zethus_op_desc& d) { d.stride[0] = 0; });
  bad(ZETHUS_OP_CONV, "negative stride[2]", "stride", [](zethus_op_desc& d) { d.stride[2] = -1; });
  bad(ZETHUS_OP_CONV, "zero dilation[2]", "dilation", [](zethus_op_desc& d) { d.dilation[2] = 0; });
  bad(ZETHUS_OP_CONV, "negative pad_before[0]", "pad_before", [](zethus_op_desc& d) { d.pad_before[0] = -1; });
  bad(ZETHUS_OP_CONV, "negative pad_after[1]", "pad_after", [](zethus_op_desc& d) { d.pad_after[1] = -1; });
  bad(ZETHUS_OP_CONV, "a dilated kernel wider than the padded input", "spans", [](zethus_op_desc& d) {
    d.dilation[0] = 2;
    d.pad_before[0] = 0;
    d.pad_after[0] = 0;
    d.extent[0] = 4;  // spans 5 elements, the input has 4
  });
  bad(ZETHUS_OP_CONV, "an extent that overflows 64 bits", "overflow", [](zethus_op_desc& d) {
    d.extent[0] = std::int64_t{1} << 40;
    d.extent[1] = std::int64_t{1} << 40;
    d.channels_in = 1 << 20;
  });
  bad(ZETHUS_OP_CONV, "a kernel and dilation whose product overflows", "overflow", [](zethus_op_desc& d) {
    d.kernel[0] = std::int64_t{1} << 40;
    d.dilation[0] = std::int64_t{1} << 40;
  });

  bad(ZETHUS_OP_CONV_TRANSPOSE, "CONV_TRANSPOSE with a 1.1 sized descriptor", "1.2", [](zethus_op_desc& d) { d.struct_size = ZETHUS_OP_DESC_SIZE_1_1; });
  bad(ZETHUS_OP_CONV_TRANSPOSE, "CONV_TRANSPOSE flag bit 4", "flag", [](zethus_op_desc& d) { d.flags |= 1u << 4; });
  bad(ZETHUS_OP_CONV_TRANSPOSE, "rows set on CONV_TRANSPOSE", "rows", [](zethus_op_desc& d) { d.rows = 1; });
  bad(ZETHUS_OP_CONV_TRANSPOSE, "channels_in not a multiple of groups", "multiple", [](zethus_op_desc& d) { d.groups = 3; });
  bad(ZETHUS_OP_CONV_TRANSPOSE, "zero stride[1]", "stride", [](zethus_op_desc& d) { d.stride[1] = 0; });
  bad(ZETHUS_OP_CONV_TRANSPOSE, "crops that leave nothing", "crops", [](zethus_op_desc& d) {
    d.pad_before[0] = 40;
    d.pad_after[0] = 40;
  });
  bad(ZETHUS_OP_CLAMP, "CLAMP with eps above scalar", "CLAMP", [](zethus_op_desc& d) {
    d.eps = 2.0;
    d.scalar = -2.0;
  });
  bad(ZETHUS_OP_CLAMP, "CLAMP with an aux_dtype", "aux_dtype", [&](zethus_op_desc& d) { d.aux_dtype = f32; });
  bad(ZETHUS_OP_SNAKE, "SNAKE flag bit 0", "flag", [](zethus_op_desc& d) { d.flags |= 1u << 0; });
  bad(ZETHUS_OP_SNAKE, "SNAKE with eps set", "eps", [](zethus_op_desc& d) { d.eps = 1e-6; });
  bad(ZETHUS_OP_MUL, "MUL with scalar set", "scalar", [](zethus_op_desc& d) { d.scalar = 2.0; });

  bad(ZETHUS_OP_DEPTH_TO_SPACE, "DEPTH_TO_SPACE flag bit 2", "flag", [](zethus_op_desc& d) { d.flags |= 1u << 2; });
  bad(ZETHUS_OP_DEPTH_TO_SPACE, "DEPTH_TO_SPACE with an aux_dtype", "aux_dtype", [&](zethus_op_desc& d) { d.aux_dtype = f32; });
  bad(ZETHUS_OP_DEPTH_TO_SPACE, "rows set on DEPTH_TO_SPACE", "rows", [](zethus_op_desc& d) { d.rows = 1; });
  bad(ZETHUS_OP_DEPTH_TO_SPACE, "channels_in that is not channels_out times the block", "channels_in", [](zethus_op_desc& d) { d.channels_in = 25; });
  bad(ZETHUS_OP_DEPTH_TO_SPACE, "zero block", "stride", [](zethus_op_desc& d) { d.stride[1] = 0; });
  bad(ZETHUS_OP_DEPTH_TO_SPACE, "groups set on DEPTH_TO_SPACE", "groups", [](zethus_op_desc& d) { d.groups = 1; });
  bad(ZETHUS_OP_DEPTH_TO_SPACE, "kernel set on DEPTH_TO_SPACE", "kernel", [](zethus_op_desc& d) { d.kernel[0] = 1; });
  bad(ZETHUS_OP_DEPTH_TO_SPACE, "dilation set on DEPTH_TO_SPACE", "dilation", [](zethus_op_desc& d) { d.dilation[2] = 1; });
  bad(ZETHUS_OP_DEPTH_TO_SPACE, "pad_before set on DEPTH_TO_SPACE", "pad_before", [](zethus_op_desc& d) { d.pad_before[1] = 1; });
  bad(ZETHUS_OP_DEPTH_TO_SPACE, "pad_after set on DEPTH_TO_SPACE", "pad_after", [](zethus_op_desc& d) { d.pad_after[0] = 1; });
  bad(ZETHUS_OP_DEPTH_TO_SPACE, "DROP_FIRST that leaves no frame", "DROP_FIRST", [](zethus_op_desc& d) {
    d.flags = kShuffleDropFirst;
    d.extent[0] = 1;
    d.stride[0] = 1;
    d.channels_in = 12;  // 3 * 1 * 2 * 2
  });

  // ---- well formed, not this backend's to run: Unsupported
  {
    zethus_op_desc d = valid_desc(ZETHUS_OP_GELU_TANH);
    d.kind = 99;
    expect_check(f, d, kUnsupportedStatus, "an unknown kind", "kind");
    // 1.4 assigned 17 and 18 (the attention operations) and left 19, which 1.8 gave to SCATTER_GATED; 1.5 assigned 20 to 22, 1.6 took 24
    // and left 23, which 1.7 gave to TILE_SCORES; 1.9 took 25 and 26, 1.11 took 27, 1.12 took 28, 1.13 took 29, 1.14 took 30, 1.15 took 31,
    // 1.18 took 32, 1.19 took 33 and 34, 1.20 took 35, 1.22 took 36 and 37, 1.24 took 38, 1.25 took 39, and 1.26 took 40 to 49. Nothing
    // above 49 is assigned, so the first kind nothing owns is 50.
    d.kind = ZETHUS_OP_Q6_K_GEMV_SPLIT + 1;
    expect_check(f, d, kUnsupportedStatus, "the kind past the last assigned one", "kind");
    d.kind = ZETHUS_OP_FINITE_ROWS + 1000;
    expect_check(f, d, kUnsupportedStatus, "a kind far past the last assigned one", "kind");
    // VSA_SELECT reads F32 scores and I32 tables, among at most ZETHUS_VSA_SELECT_MAX_TILES tiles: a well formed descriptor with another type
    // or more tiles is not malformed, only not done.
    d = valid_desc(ZETHUS_OP_VSA_SELECT);
    d.dtype = static_cast<zethus_dtype>(DType::BF16);
    expect_check(f, d, kUnsupportedStatus, "VSA_SELECT over BF16 scores", "VSA_SELECT");
    d.dtype = static_cast<zethus_dtype>(DType::F16);
    expect_check(f, d, kUnsupportedStatus, "VSA_SELECT over F16 scores", "VSA_SELECT");
    d = valid_desc(ZETHUS_OP_VSA_SELECT);
    d.aux_dtype = f32;
    expect_check(f, d, kUnsupportedStatus, "VSA_SELECT with F32 tables", "I32");
    d.aux_dtype = static_cast<zethus_dtype>(DType::I8);
    expect_check(f, d, kUnsupportedStatus, "VSA_SELECT with I8 tables", "I32");
    d = valid_desc(ZETHUS_OP_VSA_SELECT);
    d.cols = static_cast<std::int64_t>(ZETHUS_VSA_SELECT_MAX_TILES) + 1;
    expect_check(f, d, kUnsupportedStatus, "VSA_SELECT of more tiles than the kernels hold", "tiles");
    d.cols = static_cast<std::int64_t>(ZETHUS_VSA_SELECT_MAX_TILES);
    d.veda_video_tiles = static_cast<std::int64_t>(ZETHUS_VSA_SELECT_MAX_TILES);
    d.heads = 1;
    expect_check(f, d, kOk, "VSA_SELECT of the most tiles the kernels hold");
    // SWIGLU_ACC reads F32 scales and writes F32 or BF16: a well formed descriptor with another type is not malformed, only not done.
    d = valid_desc(ZETHUS_OP_SWIGLU_ACC);
    d.dtype = static_cast<zethus_dtype>(DType::F16);
    expect_check(f, d, kUnsupportedStatus, "SWIGLU_ACC into F16", "SWIGLU_ACC");
    d.dtype = static_cast<zethus_dtype>(DType::I8);
    expect_check(f, d, kUnsupportedStatus, "SWIGLU_ACC into I8", "SWIGLU_ACC");
    d = valid_desc(ZETHUS_OP_SWIGLU_ACC);
    d.aux_dtype = static_cast<zethus_dtype>(DType::BF16);
    expect_check(f, d, kUnsupportedStatus, "SWIGLU_ACC with BF16 scales", "F32");
    // CONVERT_ROWS reads and writes F32 or BF16: a well formed descriptor with another type is not malformed, only not done.
    d = valid_desc(ZETHUS_OP_CONVERT_ROWS);
    d.dtype = static_cast<zethus_dtype>(DType::F16);
    expect_check(f, d, kUnsupportedStatus, "CONVERT_ROWS into F16", "CONVERT_ROWS");
    d.dtype = static_cast<zethus_dtype>(DType::I8);
    expect_check(f, d, kUnsupportedStatus, "CONVERT_ROWS into I8", "CONVERT_ROWS");
    d = valid_desc(ZETHUS_OP_CONVERT_ROWS);
    d.aux_dtype = static_cast<zethus_dtype>(DType::F16);
    expect_check(f, d, kUnsupportedStatus, "CONVERT_ROWS from F16", "CONVERT_ROWS");
    d.aux_dtype = static_cast<zethus_dtype>(DType::I32);
    expect_check(f, d, kUnsupportedStatus, "CONVERT_ROWS from I32", "CONVERT_ROWS");
    // HEAD_ROPE computes F32 or BF16 heads and takes an F32 or BF16 weight for the norm: a well formed descriptor with another type is not
    // malformed, only not done.
    d = valid_desc(ZETHUS_OP_HEAD_ROPE);
    d.dtype = static_cast<zethus_dtype>(DType::F16);
    expect_check(f, d, kUnsupportedStatus, "HEAD_ROPE over F16", "HEAD_ROPE");
    d.dtype = static_cast<zethus_dtype>(DType::I8);
    expect_check(f, d, kUnsupportedStatus, "HEAD_ROPE over I8", "HEAD_ROPE");
    d = valid_desc(ZETHUS_OP_HEAD_ROPE);
    d.aux_dtype = static_cast<zethus_dtype>(DType::F16);
    expect_check(f, d, kUnsupportedStatus, "HEAD_ROPE with an F16 weight", "HEAD_ROPE");
    d.aux_dtype = static_cast<zethus_dtype>(DType::I32);
    expect_check(f, d, kUnsupportedStatus, "HEAD_ROPE with an I32 weight", "HEAD_ROPE");
    // ROTATE_QUANT_INT8 rotates a bf16 activation in groups of 256 over F32 scales, DEQUANT_ACC writes F32, BF16 or F16 over F32 scales: a
    // well formed descriptor with another type or group is not malformed, only not done. (Every backend says so from the descriptor alone.)
    d = valid_desc(ZETHUS_OP_ROTATE_QUANT_INT8);
    d.dtype = f32;
    expect_check(f, d, kUnsupportedStatus, "ROTATE_QUANT_INT8 over F32", "ROTATE_QUANT_INT8");
    d = valid_desc(ZETHUS_OP_ROTATE_QUANT_INT8);
    d.aux_dtype = bf16;
    expect_check(f, d, kUnsupportedStatus, "ROTATE_QUANT_INT8 with BF16 scales", "F32");
    d = valid_desc(ZETHUS_OP_ROTATE_QUANT_INT8);
    d.scalar = 128.0;
    expect_check(f, d, kUnsupportedStatus, "ROTATE_QUANT_INT8 with a group of 128", "scalar");
    d.scalar = 0.0;
    d.cols = 300;  // identity quantization (ABI 1.28) does not require whole groups
    expect_check(f, d, kOk, "ROTATE_QUANT_INT8 identity with scalar 0");
    d = valid_desc(ZETHUS_OP_DEQUANT_ACC);
    d.dtype = static_cast<zethus_dtype>(DType::F64);
    expect_check(f, d, kUnsupportedStatus, "DEQUANT_ACC into F64", "DEQUANT_ACC");
    d.dtype = static_cast<zethus_dtype>(DType::I8);
    expect_check(f, d, kUnsupportedStatus, "DEQUANT_ACC into I8", "DEQUANT_ACC");
    d = valid_desc(ZETHUS_OP_DEQUANT_ACC);
    d.aux_dtype = bf16;
    expect_check(f, d, kUnsupportedStatus, "DEQUANT_ACC with BF16 scales", "F32");
    // SCATTER_GATED is bf16 over an I32 permutation on heads of 128: a well formed descriptor with another type or head size is not
    // malformed, only not done. (Every backend says so from the descriptor alone.)
    d = valid_desc(ZETHUS_OP_SCATTER_GATED);
    d.dtype = f32;
    expect_check(f, d, kUnsupportedStatus, "SCATTER_GATED in F32", "SCATTER_GATED");
    d = valid_desc(ZETHUS_OP_SCATTER_GATED);
    d.aux_dtype = bf16;
    expect_check(f, d, kUnsupportedStatus, "SCATTER_GATED over a bf16 permutation", "SCATTER_GATED");
    d = valid_desc(ZETHUS_OP_SCATTER_GATED);
    d.head_dim = 64;
    expect_check(f, d, kUnsupportedStatus, "SCATTER_GATED with heads of 64", "head_dim");
    // TILE_SCORES is a F32 operation over 128-wide heads, 384 features and a rotation group of 64 or none: a well formed descriptor with
    // another type or extent is not malformed, only not done. (Every backend says so from the descriptor alone.)
    d = valid_desc(ZETHUS_OP_TILE_SCORES);
    d.dtype = bf16;
    expect_check(f, d, kUnsupportedStatus, "TILE_SCORES in BF16", "TILE_SCORES");
    d = valid_desc(ZETHUS_OP_TILE_SCORES);
    d.head_dim = 64;
    expect_check(f, d, kUnsupportedStatus, "TILE_SCORES with heads of 64", "head_dim");
    d = valid_desc(ZETHUS_OP_TILE_SCORES);
    d.cols = 256;
    expect_check(f, d, kUnsupportedStatus, "TILE_SCORES over 256 features", "cols");
    d = valid_desc(ZETHUS_OP_TILE_SCORES);
    d.scalar = 32.0;
    expect_check(f, d, kUnsupportedStatus, "TILE_SCORES with a rotation group of 32", "scalar");
    // DEQUANT_INT8 reads F32 row scales and writes F32, BF16 or F16: a well formed descriptor with another type is not malformed, only not done.
    d = valid_desc(ZETHUS_OP_DEQUANT_INT8);
    d.dtype = static_cast<zethus_dtype>(DType::F64);
    expect_check(f, d, kUnsupportedStatus, "DEQUANT_INT8 into F64", "DEQUANT_INT8");
    d.dtype = static_cast<zethus_dtype>(DType::I8);
    expect_check(f, d, kUnsupportedStatus, "DEQUANT_INT8 into I8", "DEQUANT_INT8");
    d = valid_desc(ZETHUS_OP_DEQUANT_INT8);
    d.aux_dtype = static_cast<zethus_dtype>(DType::BF16);
    expect_check(f, d, kUnsupportedStatus, "DEQUANT_INT8 with BF16 scales", "F32");
    d.aux_dtype = static_cast<zethus_dtype>(DType::F64);
    expect_check(f, d, kUnsupportedStatus, "DEQUANT_INT8 with F64 scales", "F32");
    d = valid_desc(ZETHUS_OP_GELU_TANH);
    d.dtype = static_cast<zethus_dtype>(DType::F64);
    expect_check(f, d, kUnsupportedStatus, "F64 activations");
    d.dtype = static_cast<zethus_dtype>(DType::I8);
    expect_check(f, d, kUnsupportedStatus, "I8 activations");
    d = valid_desc(ZETHUS_OP_BIAS_ADD);
    d.aux_dtype = static_cast<zethus_dtype>(DType::F64);
    expect_check(f, d, kUnsupportedStatus, "an F64 bias");
    d.aux_dtype = static_cast<zethus_dtype>(DType::U8);
    expect_check(f, d, kUnsupportedStatus, "a U8 bias");
    d = valid_desc(ZETHUS_OP_SOFTMAX_ROWS);
    d.flags = kSoftmaxOutputAux;
    d.aux_dtype = static_cast<zethus_dtype>(DType::F64);
    expect_check(f, d, kUnsupportedStatus, "SOFTMAX_ROWS with F64 probabilities");
  }

  // ---- accepted
  {
    // F32 and BF16 in every combination are the floor for every operation.
    for (const zethus_op_kind kind : op_detail::kAllKinds) {
      for (const zethus_dtype act : {f32, bf16}) {
        for (const zethus_dtype aux : {f32, bf16}) {
          zethus_op_desc d = valid_desc(kind);
          d.dtype = act;
          if (d.aux_dtype != 0) d.aux_dtype = aux;
          expect_check(f, d, kOk, op_label(kind));
        }
      }
    }
    // Softmax with its output in the other floor type, in every combination.
    for (const zethus_dtype act : {f32, bf16}) {
      for (const zethus_dtype out : {f32, bf16}) {
        zethus_op_desc soft = valid_desc(ZETHUS_OP_SOFTMAX_ROWS);
        soft.flags = kSoftmaxOutputAux;
        soft.dtype = act;
        soft.aux_dtype = out;
        expect_check(f, soft, kOk, "SOFTMAX_ROWS with OUTPUT_AUX");
      }
    }
    // Row norm with every flag.
    zethus_op_desc d = valid_desc(ZETHUS_OP_ROW_NORM);
    d.flags = kNormRms | kNormWeight | kNormScale | kNormScalePlusOne | kNormShift;
    expect_check(f, d, kOk, "ROW_NORM with all five flags");
    d.flags = kNormShift;
    d.eps = 0.0;
    expect_check(f, d, kOk, "ROW_NORM SHIFT alone");
    d = valid_desc(ZETHUS_OP_ROW_NORM);
    d.flags = kNormRms;
    d.aux_dtype = 0;
    expect_check(f, d, kOk, "ROW_NORM RMS alone (no aux)");
    d.eps = 0.0;
    expect_check(f, d, kOk, "RMS with eps 0");
    d.flags = kNormL2Clamp;
    d.eps = 1e-12;
    expect_check(f, d, kOk, "ROW_NORM L2_CLAMP alone (no aux)");
    d.struct_size = ZETHUS_OP_DESC_SIZE_1_1;
    expect_check(f, d, kOk, "L2_CLAMP with a 1.1 sized descriptor");
    d.eps = static_cast<double>(std::numeric_limits<float>::denorm_min());
    expect_check(f, d, kOk, "L2_CLAMP with smallest positive float32 eps");
    d.eps = 1e-12;
    d.flags |= kNormWeight | kNormScale | kNormScalePlusOne | kNormShift | kNormSilu;
    d.aux_dtype = f32;
    expect_check(f, d, kOk, "ROW_NORM L2_CLAMP with all affine flags and SILU");
    // Odd head_dim is fine without rotation.
    d = valid_desc(ZETHUS_OP_HEADS_SPLIT);
    d.flags = 0;
    d.aux_dtype = 0;
    d.head_dim = 7;
    expect_check(f, d, kOk, "HEADS_SPLIT without rope, odd head_dim");
    d = valid_desc(ZETHUS_OP_HEADS_MERGE);
    d.flags = 0;
    d.aux_dtype = 0;
    d.scalar = 0.0;
    expect_check(f, d, kOk, "HEADS_MERGE without a gate");
    // The scalar may be anything finite, including zero and negative.
    d = valid_desc(ZETHUS_OP_HEADS_MERGE);
    d.scalar = -3.5;
    expect_check(f, d, kOk, "negative scalar");
    d.scalar = 0.0;
    expect_check(f, d, kOk, "scalar 0 with a gate");

    // ABI 1.2: SILU alone is a SiLU activation; a descriptor that stops at the 1.1 layout still serves every 1.1 operation.
    d = valid_desc(ZETHUS_OP_ROW_NORM);
    d.flags = kNormSilu;
    d.aux_dtype = 0;
    d.eps = 0.0;
    expect_check(f, d, kOk, "ROW_NORM SILU alone");
    for (const zethus_op_kind kind : {ZETHUS_OP_ROW_NORM, ZETHUS_OP_BIAS_ADD, ZETHUS_OP_GELU_TANH, ZETHUS_OP_SOFTMAX_ROWS, ZETHUS_OP_HEADS_SPLIT,
                                      ZETHUS_OP_HEADS_MERGE, ZETHUS_OP_GATED_RESIDUAL}) {
      d = valid_desc(kind);
      d.struct_size = ZETHUS_OP_DESC_SIZE_1_1;
      expect_check(f, d, kOk, op_label(kind));
    }
    d = valid_desc(ZETHUS_OP_ADD);
    d.struct_size = ZETHUS_OP_DESC_SIZE_1_1;
    expect_check(f, d, kOk, "ADD with a 1.1 sized descriptor");
    // ABI 1.6: DEQUANT_INT8 needs nothing past the 1.1 fields, so a host built against any revision from 1.1 up can ask for it; F32 and BF16
    // results are the floor.
    for (const zethus_dtype out : {f32, bf16}) {
      d = valid_desc(ZETHUS_OP_DEQUANT_INT8);
      d.dtype = out;
      d.struct_size = ZETHUS_OP_DESC_SIZE_1_1;
      expect_check(f, d, kOk, "DEQUANT_INT8 with a 1.1 sized descriptor");
      d = valid_desc(ZETHUS_OP_DEQUANT_ACC);
      d.dtype = out;
      d.struct_size = ZETHUS_OP_DESC_SIZE_1_1;
      expect_check(f, d, kOk, "DEQUANT_ACC with a 1.1 sized descriptor");
    }
    // ABI 1.9: ROTATE_QUANT_INT8 needs nothing past the 1.1 fields either.
    d = valid_desc(ZETHUS_OP_ROTATE_QUANT_INT8);
    d.struct_size = ZETHUS_OP_DESC_SIZE_1_1;
    expect_check(f, d, kOk, "ROTATE_QUANT_INT8 with a 1.1 sized descriptor");
    // ABI 1.11: HEAD_ROPE needs nothing past the 1.1 fields either.
    d = valid_desc(ZETHUS_OP_HEAD_ROPE);
    d.struct_size = ZETHUS_OP_DESC_SIZE_1_1;
    expect_check(f, d, kOk, "HEAD_ROPE with a 1.1 sized descriptor");
    // ABI 1.12: SWIGLU_ACC needs nothing past the 1.1 fields either.
    d = valid_desc(ZETHUS_OP_SWIGLU_ACC);
    d.struct_size = ZETHUS_OP_DESC_SIZE_1_1;
    expect_check(f, d, kOk, "SWIGLU_ACC with a 1.1 sized descriptor");
    // ABI 1.14: CONVERT_ROWS needs nothing past the 1.1 fields either, in every pair of the two types it converts between.
    for (const DType from : {DType::F32, DType::BF16}) {
      for (const DType to : {DType::F32, DType::BF16}) {
        for (const std::uint32_t flags : {0u, static_cast<std::uint32_t>(ZETHUS_CONVERT_AFFINE)}) {
          d = valid_desc(ZETHUS_OP_CONVERT_ROWS);
          d.aux_dtype = static_cast<zethus_dtype>(from);
          d.dtype = static_cast<zethus_dtype>(to);
          d.flags = flags;
          d.struct_size = ZETHUS_OP_DESC_SIZE_1_1;
          expect_check(f, d, kOk, strf("CONVERT_ROWS %s to %s%s with a 1.1 sized descriptor", dtype_name(from), dtype_name(to), flags != 0 ? " AFFINE" : "").c_str());
        }
      }
    }

    // ABI 1.4 grew the struct, and a host built against 1.2 or 1.3 still sends the 1.2 layout: the geometry it carries is read.
    for (const zethus_op_kind kind : {ZETHUS_OP_CONV, ZETHUS_OP_DEPTH_TO_SPACE, ZETHUS_OP_CONV_TRANSPOSE}) {
      d = valid_desc(kind);
      d.struct_size = ZETHUS_OP_DESC_SIZE_1_2;
      expect_check(f, d, kOk, (std::string(op_label(kind)) + " with a 1.2 sized descriptor").c_str());
    }

    d = valid_desc(ZETHUS_OP_DEPTH_TO_SPACE);
    d.flags = kShuffleDropFirst | kShuffleWidthFirst;
    expect_check(f, d, kOk, "DEPTH_TO_SPACE with both flags");
    d = valid_desc(ZETHUS_OP_DEPTH_TO_SPACE);
    d.extent[0] = 1;
    d.extent[1] = 1;
    d.extent[2] = 1;
    d.stride[0] = d.stride[1] = d.stride[2] = 1;
    d.channels_in = d.channels_out;
    expect_check(f, d, kOk, "DEPTH_TO_SPACE with a block of one");

    d = valid_desc(ZETHUS_OP_CONV);
    d.flags = kConvReplicate0 | kConvReplicate1 | kConvReplicate2;  // no bias
    d.aux_dtype = static_cast<zethus_dtype>(DType::BF16);
    expect_check(f, d, kOk, "CONV without a bias, every axis replicated");
    d = valid_desc(ZETHUS_OP_CONV);
    d.groups = 2;
    d.channels_in = 4;
    d.channels_out = 6;
    d.stride[1] = 2;
    d.stride[2] = 3;
    d.dilation[0] = 2;
    d.pad_before[0] = 2;
    d.pad_after[0] = 2;
    expect_check(f, d, kOk, "CONV with groups, strides and a dilation");
    d = valid_desc(ZETHUS_OP_CONV);
    for (int a = 0; a < 3; ++a) {
      d.kernel[a] = 1;
      d.pad_before[a] = 0;
      d.pad_after[a] = 0;
    }
    expect_check(f, d, kOk, "CONV with a 1x1x1 kernel");
    d = valid_desc(ZETHUS_OP_CONV);
    d.pad_before[0] = 5;  // padding wider than the input is fine
    d.pad_after[2] = 7;
    expect_check(f, d, kOk, "CONV with padding wider than the input");
  }

  // ---- a descriptor from a later revision: a larger struct_size, extra bytes left alone
  {
    Oversized<zethus_op_desc> big(24, valid_desc(ZETHUS_OP_ROW_NORM));
    const RawResult r = ZC_CALL(f.plugin.api().op_check(big.get(), err_));
    expect_status(r, kOk, "an op descriptor with 24 extra bytes");
    ZT_CHECK(big.tail_intact());
  }
}

// op_run needs a context. Without a valid one it must say so, whatever the pointer is, and not crash.
inline void op_run_without_a_context(Fixture& f) {
  const zethus_backend_api& api = f.plugin.api();
  const zethus_op_desc d = op_detail::valid_desc(ZETHUS_OP_GELU_TANH);
  const zethus_buffer_ref refs[2] = {{1, 0}, {2, 0}};
  struct BadContext {
    const char* name;
    zethus_context* handle;
  };
  const BadContext bad_contexts[] = {
      {"null", nullptr},
      {"0x1", reinterpret_cast<zethus_context*>(std::uintptr_t{0x1})},
      {"wild", reinterpret_cast<zethus_context*>(std::uintptr_t{0xdeadbeefcafe})},
  };
  for (const BadContext& bad : bad_contexts) {
    const std::string label = strf("op_run(%s context)", bad.name);
    expect_status(ZC_CALL(api.op_run(bad.handle, &d, refs, 2, err_)), kInvalidHandle, label.c_str());
  }
}

// ABI 1.22 (renumbered from 1.18's 32/33 in the merge: the NVFP4/W4A8 series took 32-35): exact division (including the rounding boundary a reciprocal removes) and row metadata.
static_assert(ZETHUS_OP_DIV_ROWS == 36 && ZETHUS_OP_FINITE_ROWS == 37);
// ABI 1.24: the fused matvec over a GGUF Q4_K weight is the kind after FINITE_ROWS.
static_assert(ZETHUS_OP_Q4_K_GEMV == 38 && ZETHUS_OP_Q4_K_GEMV == ZETHUS_OP_FINITE_ROWS + 1);
// ABI 1.25: the fused matvec over a GGUF Q6_K weight (the Prompt+ output head) is the kind after Q4_K_GEMV.
static_assert(ZETHUS_OP_Q6_K_GEMV == 39 && ZETHUS_OP_Q6_K_GEMV == ZETHUS_OP_Q4_K_GEMV + 1);
// ABI 1.26: the Prompt+ batch matvecs (heads is the batch of vectors) and the MLP's SILU_MUL follow.
static_assert(ZETHUS_OP_Q4_K_GEMM == 40 && ZETHUS_OP_Q6_K_GEMM == 41 && ZETHUS_OP_SILU_MUL == 42 && ZETHUS_OP_SILU_MUL == ZETHUS_OP_Q6_K_GEMV + 3);

inline void op_div_rows(Fixture& f) {
  const float tiny = std::numeric_limits<float>::denorm_min();
  const float big = std::numeric_limits<float>::max();
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float values[] = {7.0f, -7.0f, 0.0f, -0.0f, tiny, -tiny, 3 * tiny, -3 * tiny,
                          std::numeric_limits<float>::min(), big, -big, 1e-30f, -1e30f, inf, -inf, nan};
  const float divisors[] = {3.0f, -3.0f, 7.0f, -0.7f, 1.25f, -2.0f, 0.0f, -0.0f, tiny, big, inf, -inf, nan};
  volatile float seven = 7.0f, three = 3.0f;
  volatile float inverse = 1.0f / three;
  ZT_CHECK(std::bit_cast<std::uint32_t>(seven / three) != std::bit_cast<std::uint32_t>(seven * inverse));
  for (const std::int64_t cols : {1, 3, 127, 128, 129, 255, 256, 257, 4096, 4097}) {
    for (const bool in_place : {false, true}) {
      OpSpec s = rows_cols(ZETHUS_OP_DIV_ROWS, DType::F32, DType::F32, {17, cols}, 1);
      s.offset = 3;
      s.tail = 5;
      s.in_place = in_place;
      std::vector<std::vector<double>> in(3);
      in[0].resize(as_size(as_u64(s.rows * cols)));
      in[2].resize(as_size(as_u64(cols)));
      for (std::int64_t c = 0; c < cols; ++c) {
        in[2][as_size(as_u64(c))] = divisors[c % 13];
        for (std::int64_t r = 0; r < s.rows; ++r) in[0][as_size(as_u64(r * cols + c))] = values[(r + c) % 16];
      }
      check_op(f, s, &in);
      // All-finite operands with variable non-power-of-two divisors; exercises finite bits independently of classifications.
      for (std::int64_t c = 0; c < cols; ++c) {
        in[2][as_size(as_u64(c))] = c % 2 == 0 ? 3.0f + static_cast<float>(c % 11) * 0.1f : -0.7f;
        for (std::int64_t r = 0; r < s.rows; ++r) in[0][as_size(as_u64(r * cols + c))] = values[(r + c) % 13];
      }
      check_op(f, s, &in);
    }
  }
}

inline void op_finite_rows(Fixture& f) {
  const double tiny = std::numeric_limits<float>::denorm_min();
  const double finite[] = {0.0, -0.0, tiny, -tiny, std::numeric_limits<float>::max(), -1.0};
  for (const std::int64_t cols : {1, 3, 127, 128, 129, 255, 256, 257, 4096, 4097}) {
    // At most 66 rows per call: one bad value at EVERY column, including strided reads and tails,
    // plus one all-finite and one all-nonfinite row in each batch. No quadratic-sized live allocation.
    for (std::int64_t first = 0; first < cols; first += 64) {
      const std::int64_t count = std::min<std::int64_t>(64, cols - first);
      OpSpec s = rows_cols(ZETHUS_OP_FINITE_ROWS, DType::F32, DType::I32, {count + 2, cols}, 1);
      s.offset = 3;
      s.tail = 5;
      std::vector<std::vector<double>> in(2);
      in[0].resize(as_size(as_u64(s.rows * cols)));
      for (std::size_t i = 0; i < in[0].size(); ++i) in[0][i] = finite[i % 6];
      for (std::int64_t r = 1; r <= count; ++r) {
        in[0][as_size(as_u64(r * cols + first + r - 1))] = r % 3 == 0 ? std::numeric_limits<double>::quiet_NaN() :
            r % 3 == 1 ? std::numeric_limits<double>::infinity() : -std::numeric_limits<double>::infinity();
      }
      for (std::int64_t c = 0; c < cols; ++c) in[0][as_size(as_u64((count + 1) * cols + c))] = std::numeric_limits<double>::quiet_NaN();
      check_op(f, s, &in);
      // Reverse the pattern so no row can pass by retaining an initialized or previous flag.
      for (std::int64_t r = 0; r < s.rows; ++r) {
        for (std::int64_t c = 0; c < cols; ++c) in[0][as_size(as_u64(r * cols + c))] = finite[c % 6];
        if (r == 0 || r == s.rows - 1) in[0][as_size(as_u64(r * cols + cols - 1))] = std::numeric_limits<double>::infinity();
      }
      check_op(f, s, &in);
    }
  }
}

inline void op_sampler_check_rules(Fixture& f) {
  using op_detail::expect_check;
  for (const zethus_op_kind kind : {ZETHUS_OP_DIV_ROWS, ZETHUS_OP_FINITE_ROWS}) {
    zethus_op_desc d = host::make_op_desc();
    d.kind = kind;
    d.dtype = ZETHUS_DTYPE_F32;
    d.aux_dtype = kind == ZETHUS_OP_DIV_ROWS ? ZETHUS_DTYPE_F32 : ZETHUS_DTYPE_I32;
    d.rows = 2;
    d.cols = 3;
    expect_check(f, d, kOk, op_label(kind));
    auto short_desc = d;
    short_desc.struct_size = ZETHUS_OP_DESC_SIZE_1_1;
    expect_check(f, short_desc, kOk, "sampler op in the frozen 1.1 layout");
    for (const zethus_dtype type : {ZETHUS_DTYPE_F16, ZETHUS_DTYPE_BF16, ZETHUS_DTYPE_F64, ZETHUS_DTYPE_I32}) {
      auto bad = d;
      bad.dtype = type;
      expect_check(f, bad, kUnsupportedStatus, "sampler activation type");
      if (type != d.aux_dtype) {
        bad = d;
        bad.aux_dtype = type;
        expect_check(f, bad, kUnsupportedStatus, "sampler auxiliary type");
      }
    }
    const auto reject = [&](const std::function<void(zethus_op_desc&)>& edit) {
      auto bad = d;
      edit(bad);
      expect_check(f, bad, kInvalidArg, "sampler malformed descriptor");
    };
    for (const int type : {0, -1, 99}) {
      reject([=](zethus_op_desc& b) { b.dtype = type; });
      reject([=](zethus_op_desc& b) { b.aux_dtype = type; });
    }
    for (const std::uint32_t flag : {1u, 64u, 0x80000000u}) reject([=](zethus_op_desc& b) { b.flags = flag; });
    for (const double value : {1.0, -1.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
      reject([=](zethus_op_desc& b) { b.eps = value; });
      reject([=](zethus_op_desc& b) { b.scalar = value; });
    }
    for (const std::int64_t value : {0, -1}) {
      reject([=](zethus_op_desc& b) { b.rows = value; });
      reject([=](zethus_op_desc& b) { b.cols = value; });
    }
    reject([](zethus_op_desc& b) { b.heads = 1; });
    reject([](zethus_op_desc& b) { b.head_dim = 1; });
    reject([](zethus_op_desc& b) { b.reserved = 1; });
    reject([](zethus_op_desc& b) { b.struct_size = ZETHUS_OP_DESC_SIZE_1_1 - 1; });
    const std::size_t fields[] = {offsetof(zethus_op_desc, channels_in), offsetof(zethus_op_desc, channels_out), offsetof(zethus_op_desc, groups),
        offsetof(zethus_op_desc, attn_batch), offsetof(zethus_op_desc, attn_key_rows), offsetof(zethus_op_desc, attn_row_stride),
        offsetof(zethus_op_desc, attn_index_head_stride), offsetof(zethus_op_desc, attn_index_query_stride), offsetof(zethus_op_desc, attn_head_group),
        offsetof(zethus_op_desc, veda_head_first), offsetof(zethus_op_desc, veda_tile_slots), offsetof(zethus_op_desc, veda_row_stride),
        offsetof(zethus_op_desc, veda_out_stride), offsetof(zethus_op_desc, veda_video_tiles)};
    for (const std::size_t offset : fields) reject([=](zethus_op_desc& b) {
      const std::int64_t one = 1;
      std::memcpy(reinterpret_cast<std::byte*>(&b) + offset, &one, sizeof(one));
    });
    for (int axis = 0; axis < 3; ++axis) {
      reject([=](zethus_op_desc& b) { b.extent[axis] = 1; });
      reject([=](zethus_op_desc& b) { b.kernel[axis] = 1; });
      reject([=](zethus_op_desc& b) { b.stride[axis] = 1; });
      reject([=](zethus_op_desc& b) { b.dilation[axis] = 1; });
      reject([=](zethus_op_desc& b) { b.pad_before[axis] = 1; });
      reject([=](zethus_op_desc& b) { b.pad_after[axis] = 1; });
    }
    auto huge = d;
    huge.rows = 1;
    huge.cols = 0x80000000ll;
    expect_check(f, huge, kUnsupportedStatus, "sampler 32-bit indexing limit");
    reject([](zethus_op_desc& b) { b.rows = std::numeric_limits<std::int64_t>::max(); b.cols = 3; });
    reject([](zethus_op_desc& b) { b.rows = std::numeric_limits<std::int64_t>::max(); b.cols = 1; });
  }
  auto unknown = host::make_op_desc();
  unknown.kind = ZETHUS_OP_Q6_K_GEMV_SPLIT + 1;
  expect_check(f, unknown, kUnsupportedStatus, "first unassigned sampler opcode");
}

inline void op_sampler_rejects_aliases(Fixture& f) {
  op_detail::Scratch s = op_detail::Scratch::make(f);
  for (const zethus_op_kind kind : {ZETHUS_OP_DIV_ROWS, ZETHUS_OP_FINITE_ROWS}) {
    auto d = host::make_op_desc();
    d.kind = kind;
    d.dtype = ZETHUS_DTYPE_F32;
    d.aux_dtype = kind == ZETHUS_OP_DIV_ROWS ? ZETHUS_DTYPE_F32 : ZETHUS_DTYPE_I32;
    d.rows = 2;
    d.cols = 3;
    const bool divide = kind == ZETHUS_OP_DIV_ROWS;
    const auto reject = [&](std::vector<host::BufferRef> refs, Errc code = Errc::InvalidArgument) {
      op_detail::expect_op_rejected(f, d, refs, code, "sampler refused operands", nullptr);
      s.expect_untouched(f, "sampler refused operands");
    };
    std::vector<host::BufferRef> refs = {{&*s.x, 4}, {&*s.x, divide ? 8u : 4u}};
    if (divide) refs.push_back({&*s.y, 4});
    reject(refs);  // partial DIV y/x or exact FINITE flags/x
    refs[1] = {&*s.x, 8};
    reject(refs);  // partial overlap
    if (divide) {
      refs[1] = {&*s.y, 4};
      reject(refs);  // output/divisor overlap
      refs[1] = {&*s.y, 8};
      reject(refs);  // partial output/divisor overlap
    }
    refs = {{&*s.x, 4}, {&*s.y, 4}};
    if (divide) refs.push_back({&*s.x, 4});  // read/read alias is legal, only the bad offsets below are rejected
    auto bad = refs;
    bad[0].offset_bytes = 2;
    reject(bad);
    bad = refs;
    bad[1].offset_bytes = 2;
    reject(bad);
    bad = refs;
    bad[0].offset_bytes = op_detail::Scratch::kElements * 4 - 4;
    reject(bad);
    bad = refs;
    bad[1].offset_bytes = op_detail::Scratch::kElements * 4 - 4;
    reject(bad);
    if (divide) {
      bad = refs;
      bad[2].offset_bytes = op_detail::Scratch::kElements * 4 - 4;
      reject(bad);
    }
    bad = refs;
    bad.pop_back();
    reject(bad);
    bad = refs;
    bad.push_back({&*s.x, 4});
    reject(bad);
  }
}

// ---------------------------------------------------------------------------------------------- lists

#define ZT_CONFORMANCE_OP_STATIC_CASES(X) \
  X(op_check_rules)                       \
  X(op_run_without_a_context)             \
  X(op_sampler_check_rules)

#define ZT_CONFORMANCE_OP_DEVICE_CASES(X) \
  X(op_row_norm)                          \
  X(op_row_norm_eps)                      \
  X(op_row_norm_l2_clamp)                 \
  X(op_row_norm_l2_rejects_invalid)       \
  X(op_bias_add)                          \
  X(op_gelu_tanh)                         \
  X(op_softmax_rows)                      \
  X(op_softmax_rows_output_type)          \
  X(op_heads_split)                       \
  X(op_heads_merge)                       \
  X(op_gated_residual)                    \
  X(op_add)                               \
  X(op_depth_to_space)                    \
  X(op_conv)                              \
  X(op_conv_geometry)                     \
  X(op_conv_tiles)                        \
  X(op_conv_block_shapes)                 \
  X(op_conv_audio_shapes)                 \
  X(op_conv_transpose)                    \
  X(op_snake)                             \
  X(op_clamp)                             \
  X(op_mul)                               \
  X(op_sqrt_log)                          \
  X(op_dequant_int8)                      \
  X(op_dequant_int8_edges)                \
  X(op_offsets_and_guards)                \
  X(op_block_shapes)                      \
  X(op_run_rejects_invalid)               \
  X(op_div_rows)                          \
  X(op_finite_rows)                       \
  X(op_sampler_rejects_aliases)

}  // namespace zethus::conformance
