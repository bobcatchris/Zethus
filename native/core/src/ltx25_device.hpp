// What the LTX 2.5 block runner and the model runner share: how activations and tables are laid out on a device and how a
// product is described to the plugin. Internal to zethus_ltx25; it is not installed and not part of the library's interface.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::ltx25::detail {

// Vectors and tables (norm weights, modulation, RoPE tables, biases) are float32 whatever the activations are.
inline constexpr DType kAux = DType::F32;
inline constexpr std::size_t kAuxBytes = sizeof(float);

inline zethus_dtype code(DType t) noexcept { return static_cast<zethus_dtype>(t); }

// float32 values stored as `type` (float32, bfloat16 or float16, one round to nearest even), and back. The `_into` forms write where the caller
// says (`out` holds exactly the values' share of bytes, or the bytes' share of values) and allocate nothing; the others are the same loops.
inline void encode_into(DType type, std::span<const float> values, std::span<std::byte> out) {
  switch (type) {
    case DType::F32: std::memcpy(out.data(), values.data(), values.size() * sizeof(float)); break;
    case DType::BF16:
      for (std::size_t i = 0; i < values.size(); ++i) {
        const std::uint16_t h = f32_to_bf16(values[i]);
        std::memcpy(out.data() + 2 * i, &h, sizeof h);
      }
      break;
    default:  // F16; the runners refuse every other type
      for (std::size_t i = 0; i < values.size(); ++i) {
        const std::uint16_t h = f32_to_f16(values[i]);
        std::memcpy(out.data() + 2 * i, &h, sizeof h);
      }
      break;
  }
}

inline std::vector<std::byte> encode(DType type, std::span<const float> values) {
  std::vector<std::byte> out(values.size() * dtype_size(type));
  encode_into(type, values, out);
  return out;
}

inline void decode_into(DType type, std::span<const std::byte> bytes, std::span<float> out) {
  switch (type) {
    case DType::F32: std::memcpy(out.data(), bytes.data(), out.size() * sizeof(float)); break;
    case DType::BF16:
      for (std::size_t i = 0; i < out.size(); ++i) {
        std::uint16_t h;
        std::memcpy(&h, bytes.data() + 2 * i, sizeof h);
        out[i] = bf16_to_f32(h);
      }
      break;
    default:
      for (std::size_t i = 0; i < out.size(); ++i) {
        std::uint16_t h;
        std::memcpy(&h, bytes.data() + 2 * i, sizeof h);
        out[i] = f16_to_f32(h);
      }
      break;
  }
}

inline std::vector<float> decode(DType type, std::span<const std::byte> bytes) {
  std::vector<float> out(bytes.size() / dtype_size(type));
  decode_into(type, bytes, out);
  return out;
}

// One product, C = alpha * A . B + beta * C (B transposed or not), in the plugin's terms. With beta 0 (the default) C is only written;
// with beta 1 the product accumulates onto what C holds, in the arithmetic type, with one rounding to C's type.
struct GemmShape {
  std::int64_t m{0}, n{0}, k{0}, batch{1};
  bool trans_b{false};
  DType a{DType::F32}, b{DType::F32}, c{DType::F32};
  DType compute{DType::F32};  // the arithmetic type: F32 for the floating products, I32 for I8 x I8 -> I32 (exact sums)
  std::int64_t lda{0}, ldb{0}, ldc{0};
  std::int64_t stride_a{0}, stride_b{0}, stride_c{0};
  double alpha{1.0};
  double beta{0.0};
};

// `implementation` names one of the backend's GEMM implementations; empty takes the first that fits.
inline Status run_gemm(host::Context& ctx, const std::string& implementation, const GemmShape& g, const host::BufferRef& a,
                       const host::BufferRef& b, const host::BufferRef& c) {
  zethus_gemm_desc d = host::make_gemm_desc();
  d.m = g.m;
  d.n = g.n;
  d.k = g.k;
  d.batch = g.batch;
  d.trans_b = g.trans_b ? ZETHUS_TRANS_TRANSPOSE : ZETHUS_TRANS_NONE;
  d.a_type = code(g.a);
  d.b_type = code(g.b);
  d.c_type = code(g.c);
  d.compute_type = code(g.compute);
  d.lda = g.lda;
  d.ldb = g.ldb;
  d.ldc = g.ldc;
  if (g.batch > 1) {
    d.stride_a = g.stride_a;
    d.stride_b = g.stride_b;
    d.stride_c = g.stride_c;
  }
  d.alpha = g.alpha;
  d.beta = g.beta;
  d.implementation = implementation.empty() ? nullptr : implementation.c_str();
  Result<host::GemmRunReport> report = ctx.gemm(d, a, b, c);
  if (!report) return std::move(report).take_error();
  return {};
}

// c[m, n] = a . b (b transposed or not, as `g` says) + bias, with ONE rounding to the type of c, which is the type of the operands. A product
// stores its result in that type, and adding the bias to the stored result afterwards rounds the sum a second time; the engine's biased
// layers (a fused add-matrix-multiply) round once, and the difference is a noise of its own at every layer. So c is first filled with the
// bias rows (a rank-1 product of a column of ones and the bias row: exact, the bias is already stored in the operand type) and the product
// then accumulates onto them, beta = 1, summing in the arithmetic type before it rounds. `ones` holds at least `g.m` ones and `bias_row`
// the `g.n` biases, both in the type of c; `g` describes the main product (batch 1, beta 0).
inline Status run_biased_gemm(host::Context& ctx, const std::string& implementation, const GemmShape& g, const host::BufferRef& a,
                              const host::BufferRef& b, const host::BufferRef& c, const host::Buffer& ones, const host::Buffer& bias_row) {
  GemmShape fill;
  fill.m = g.m;
  fill.n = g.n;
  fill.k = 1;
  fill.a = fill.b = fill.c = g.c;
  fill.lda = 1;
  fill.ldb = g.n;
  fill.ldc = g.ldc;
  if (Status s = run_gemm(ctx, implementation, fill, {&ones, 0}, {&bias_row, 0}, c); !s.ok()) return s;
  GemmShape product = g;
  product.beta = 1.0;
  return run_gemm(ctx, implementation, product, a, b, c);
}

inline zethus_op_desc op_desc(zethus_op_kind kind, DType type, std::uint64_t rows, std::uint64_t cols) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = kind;
  d.dtype = code(type);
  d.rows = static_cast<std::int64_t>(rows);
  d.cols = static_cast<std::int64_t>(cols);
  return d;
}

}  // namespace zethus::ltx25::detail
