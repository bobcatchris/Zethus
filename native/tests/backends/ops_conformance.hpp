// The operation cases of the backend conformance suite (ABI 1.1): ROW_NORM, BIAS_ADD, GELU_TANH,
// SOFTMAX_ROWS, HEADS_SPLIT, HEADS_MERGE and GATED_RESIDUAL.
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
inline constexpr std::uint32_t kSplitRope = ZETHUS_HEADS_SPLIT_ROPE;
inline constexpr std::uint32_t kMergeGate = ZETHUS_HEADS_MERGE_GATE;
inline constexpr std::uint32_t kSoftmaxOutputAux = ZETHUS_SOFTMAX_OUTPUT_AUX;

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
  bool in_place{false};     // y is x: the same buffer at the same offset
  std::uint64_t offset{0};  // guard elements before every operand
  std::uint64_t tail{0};    // guard elements after every operand
  double magnitude{2.0};    // inputs are uniform in [-magnitude, magnitude]
  std::uint64_t seed{1};
};

inline const char* op_label(zethus_op_kind kind) {
  switch (kind) {
    case ZETHUS_OP_ROW_NORM: return "ROW_NORM";
    case ZETHUS_OP_BIAS_ADD: return "BIAS_ADD";
    case ZETHUS_OP_GELU_TANH: return "GELU_TANH";
    case ZETHUS_OP_SOFTMAX_ROWS: return "SOFTMAX_ROWS";
    case ZETHUS_OP_HEADS_SPLIT: return "HEADS_SPLIT";
    case ZETHUS_OP_HEADS_MERGE: return "HEADS_MERGE";
    case ZETHUS_OP_GATED_RESIDUAL: return "GATED_RESIDUAL";
    default: return "?";
  }
}

inline std::string describe_op_spec(const OpSpec& s) {
  return strf("%s flags=0x%x %s/aux %s rows=%lld cols=%lld heads=%lld head_dim=%lld eps=%g scalar=%g in_place=%d offset=%llu "
              "tail=%llu magnitude=%g",
              op_label(s.kind), static_cast<unsigned>(s.flags), dtype_name(s.dtype), dtype_name(s.aux),
              static_cast<long long>(s.rows), static_cast<long long>(s.cols), static_cast<long long>(s.heads),
              static_cast<long long>(s.head_dim), s.eps, s.scalar, s.in_place ? 1 : 0, static_cast<unsigned long long>(s.offset),
              static_cast<unsigned long long>(s.tail), s.magnitude);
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
      if ((s.flags & kMergeGate) != 0) aux("gate", rows * heads);
      break;
    case ZETHUS_OP_GATED_RESIDUAL:
      act("x", rows * cols, false);
      act("a", rows * cols, false);
      aux("gate", cols);
      act("y", rows * cols, true);
      break;
    default: break;
  }
  return v;
}

inline std::size_t op_output_index(const OpSpec& s) { return s.kind == ZETHUS_OP_GATED_RESIDUAL ? 3u : 1u; }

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
    case ZETHUS_OP_ROW_NORM: {
      y.resize(as_size(rows * cols));
      std::size_t next = 2, weight = 0, scale = 0, shift = 0;
      if ((s.flags & kNormWeight) != 0) weight = next++;
      if ((s.flags & kNormScale) != 0) scale = next++;
      if ((s.flags & kNormShift) != 0) shift = next++;
      const bool rms = (s.flags & kNormRms) != 0;
      const bool plus_one = (s.flags & kNormScalePlusOne) != 0;
      const double eps = static_cast<double>(static_cast<float>(s.eps));  // the ABI rounds eps to float32
      for (std::uint64_t r = 0; r < rows; ++r) {
        double inv = 1.0;
        if (rms) {
          double sum = 0.0;
          for (std::uint64_t c = 0; c < cols; ++c) {
            const double v = at(0, r * cols + c);
            sum += v * v;
          }
          inv = 1.0 / std::sqrt(sum / static_cast<double>(cols) + eps);
        }
        for (std::uint64_t c = 0; c < cols; ++c) {
          double v = at(0, r * cols + c);
          if (rms) v *= inv;
          if (weight != 0) v *= at(weight, c);
          if (scale != 0) v *= plus_one ? 1.0 + at(scale, c) : at(scale, c);
          if (shift != 0) v += at(shift, c);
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
      const double scalar = static_cast<double>(static_cast<float>(s.scalar));
      for (std::uint64_t t = 0; t < rows; ++t) {
        for (std::uint64_t h = 0; h < heads; ++h) {
          const double factor = gate ? scalar * sigmoid_reference(at(2, t * heads + h)) : 1.0;
          for (std::uint64_t i = 0; i < d; ++i) y[as_size(t * heads * d + h * d + i)] = at(0, (h * rows + t) * d + i) * factor;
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
// absolute error proportional to it.
inline bool op_close(DType t, double got, double want, double scale) {
  if (std::isnan(want)) return std::isnan(got);
  if (std::isnan(got)) return false;
  if (std::isinf(want) || std::isinf(got)) return got == want;
  const double diff = std::fabs(got - want);
  const double noise = 2e-6 * scale;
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
inline OpOutcome run_op(Fixture& f, const OpSpec& s) {
  OpOutcome out;
  const std::vector<OpOperand> ops = op_operands(s);
  if (ops.empty()) {
    out.setup_error = "the spec names no known operation";
    return out;
  }
  const std::size_t y_at = op_output_index(s);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  Rng rng(s.seed);

  std::vector<std::vector<double>> host(ops.size());
  for (std::size_t k = 0; k < ops.size(); ++k) {
    host[k].assign(as_size(s.offset + ops[k].elements + s.tail), nan);
    if (ops[k].output) continue;
    for (std::uint64_t i = 0; i < ops[k].elements; ++i) host[k][as_size(s.offset + i)] = round_to(ops[k].type, draw_value(rng, s.magnitude));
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
        if (!op_close(out_type, got[i], expected, scale)) {
          note(strf("y[%zu] = %.9g, expected %.9g", i - as_size(s.offset), got[i], expected));
        }
      } else if (!same_value(got[i], host[k][i])) {
        note(strf("%s: element %zu (%s) changed from %.9g to %.9g", ops[k].name, i,
                  inside ? "an input" : "outside the operand", host[k][i], got[i]));
      }
    }
    if (bad > 3) out.problems.push_back(strf("... and %d more in %s", bad - 3, ops[k].name));
  }
  return out;
}

inline void check_op(Fixture& f, const OpSpec& s) {
  const OpOutcome r = run_op(f, s);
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
                                  kNormRms | kNormWeight | kNormScale | kNormScalePlusOne | kNormShift};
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
    default: break;  // GELU_TANH, SOFTMAX_ROWS: nothing more
  }
  return d;
}

inline const zethus_op_kind kAllKinds[] = {ZETHUS_OP_ROW_NORM,   ZETHUS_OP_BIAS_ADD,   ZETHUS_OP_GELU_TANH,     ZETHUS_OP_SOFTMAX_ROWS,
                                           ZETHUS_OP_HEADS_SPLIT, ZETHUS_OP_HEADS_MERGE, ZETHUS_OP_GATED_RESIDUAL};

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
  bad(ZETHUS_OP_HEADS_MERGE, "HEADS_MERGE flag bit 1", "flag", [](zethus_op_desc& d) { d.flags |= 2; });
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
  bad(ZETHUS_OP_ROW_NORM, "eps without RMS", "eps", [](zethus_op_desc& d) { d.flags = kNormWeight; d.eps = 1e-6; });
  bad(ZETHUS_OP_GELU_TANH, "eps on GELU_TANH", "eps", [](zethus_op_desc& d) { d.eps = 1e-6; });
  bad(ZETHUS_OP_HEADS_MERGE, "NaN scalar", "scalar", [](zethus_op_desc& d) { d.scalar = std::numeric_limits<double>::quiet_NaN(); });
  bad(ZETHUS_OP_HEADS_MERGE, "scalar beyond float32", "scalar", [](zethus_op_desc& d) { d.scalar = -1e300; });
  bad(ZETHUS_OP_HEADS_MERGE, "scalar without GATE", "scalar", [](zethus_op_desc& d) { d.flags = 0; d.aux_dtype = 0; d.scalar = 2.0; });
  bad(ZETHUS_OP_GELU_TANH, "scalar on GELU_TANH", "scalar", [](zethus_op_desc& d) { d.scalar = 2.0; });

  // ---- well formed, not this backend's to run: Unsupported
  {
    zethus_op_desc d = valid_desc(ZETHUS_OP_GELU_TANH);
    d.kind = 99;
    expect_check(f, d, kUnsupportedStatus, "an unknown kind", "kind");
    d.kind = ZETHUS_OP_GATED_RESIDUAL + 1;
    expect_check(f, d, kUnsupportedStatus, "the first unassigned kind", "kind");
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

// ---------------------------------------------------------------------------------------------- lists

#define ZT_CONFORMANCE_OP_STATIC_CASES(X) \
  X(op_check_rules)                       \
  X(op_run_without_a_context)

#define ZT_CONFORMANCE_OP_DEVICE_CASES(X) \
  X(op_row_norm)                          \
  X(op_row_norm_eps)                      \
  X(op_bias_add)                          \
  X(op_gelu_tanh)                         \
  X(op_softmax_rows)                      \
  X(op_softmax_rows_output_type)          \
  X(op_heads_split)                       \
  X(op_heads_merge)                       \
  X(op_gated_residual)                    \
  X(op_offsets_and_guards)                \
  X(op_block_shapes)                      \
  X(op_run_rejects_invalid)

}  // namespace zethus::conformance
