#include "zethus/backend/host_gemm.hpp"

#include <cstdint>
#include <cstring>

#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::backend {
namespace {

constexpr GemmCombo kCombos[] = {
    {DType::F32, DType::F32, DType::F32, DType::F32},      {DType::F64, DType::F64, DType::F64, DType::F64},
    {DType::F16, DType::F16, DType::F16, DType::F32},      {DType::F16, DType::F16, DType::F32, DType::F32},
    {DType::BF16, DType::BF16, DType::BF16, DType::F32},   {DType::BF16, DType::BF16, DType::F32, DType::F32},
    {DType::I8, DType::I8, DType::I32, DType::I32},
};

using LoadFn = double (*)(const void*, std::int64_t) noexcept;
using StoreFn = void (*)(void*, std::int64_t, double) noexcept;

double load_f32(const void* p, std::int64_t i) noexcept { return static_cast<const float*>(p)[i]; }
double load_f64(const void* p, std::int64_t i) noexcept { return static_cast<const double*>(p)[i]; }
double load_f16(const void* p, std::int64_t i) noexcept { return static_cast<double>(f16_to_f32(static_cast<const std::uint16_t*>(p)[i])); }
double load_bf16(const void* p, std::int64_t i) noexcept { return static_cast<double>(bf16_to_f32(static_cast<const std::uint16_t*>(p)[i])); }
double load_i8(const void* p, std::int64_t i) noexcept { return static_cast<double>(static_cast<const std::int8_t*>(p)[i]); }
double load_i32(const void* p, std::int64_t i) noexcept { return static_cast<double>(static_cast<const std::int32_t*>(p)[i]); }

void store_f32(void* p, std::int64_t i, double v) noexcept { static_cast<float*>(p)[i] = static_cast<float>(v); }
void store_f64(void* p, std::int64_t i, double v) noexcept { static_cast<double*>(p)[i] = v; }
void store_f16(void* p, std::int64_t i, double v) noexcept { static_cast<std::uint16_t*>(p)[i] = f32_to_f16(static_cast<float>(v)); }
void store_bf16(void* p, std::int64_t i, double v) noexcept { static_cast<std::uint16_t*>(p)[i] = f32_to_bf16(static_cast<float>(v)); }

LoadFn loader_for(DType t) noexcept {
  switch (t) {
    case DType::F32: return &load_f32;
    case DType::F64: return &load_f64;
    case DType::F16: return &load_f16;
    case DType::BF16: return &load_bf16;
    case DType::I8: return &load_i8;
    case DType::I32: return &load_i32;
    default: return nullptr;
  }
}

StoreFn storer_for(DType t) noexcept {
  switch (t) {
    case DType::F32: return &store_f32;
    case DType::F64: return &store_f64;
    case DType::F16: return &store_f16;
    case DType::BF16: return &store_bf16;
    default: return nullptr;
  }
}

// Column-major element addressing of op(X): X is stored with leading dimension ld; op(X)(row, col) is
// X[row + col * ld] untransposed, X[col + row * ld] transposed.
inline std::int64_t at(bool transposed, std::int64_t row, std::int64_t col, std::int64_t ld) noexcept {
  return transposed ? col + row * ld : row + col * ld;
}

Status run_float(const ColumnMajorGemm& g, const ColumnMajorOperands& ops) {
  const LoadFn load_first = loader_for(g.first_type);
  const LoadFn load_second = loader_for(g.second_type);
  const LoadFn load_c = loader_for(g.c_type);
  const StoreFn store_c = storer_for(g.c_type);
  for (std::int64_t b = 0; b < g.batch; ++b) {
    const std::int64_t first_base = b * g.stride_first;
    const std::int64_t second_base = b * g.stride_second;
    const std::int64_t c_base = b * g.stride_c;
    for (std::int64_t j = 0; j < g.n; ++j) {
      for (std::int64_t i = 0; i < g.m; ++i) {
        double acc = 0.0;
        for (std::int64_t l = 0; l < g.k; ++l) {
          acc += load_first(ops.first, first_base + at(g.trans_first, i, l, g.ld_first)) *
                 load_second(ops.second, second_base + at(g.trans_second, l, j, g.ld_second));
        }
        const std::int64_t c_index = c_base + i + j * g.ldc;
        // beta == 0 means C is write-only: its old contents (NaN included) are never read.
        const double old = g.beta == 0.0 ? 0.0 : load_c(ops.c, c_index);
        const double value = g.beta == 0.0 ? g.alpha * acc : g.alpha * acc + g.beta * old;
        store_c(ops.c, c_index, value);
      }
    }
  }
  return {};
}

// int8 x int8 -> int32. Arithmetic is exact in 64 bits and the result wraps to 32 bits, which is what a
// 32-bit integer accumulator does.
Status run_int8(const ColumnMajorGemm& g, const ColumnMajorOperands& ops) {
  const auto* first = static_cast<const std::int8_t*>(ops.first);
  const auto* second = static_cast<const std::int8_t*>(ops.second);
  auto* c = static_cast<std::int32_t*>(ops.c);
  const std::uint64_t alpha = static_cast<std::uint64_t>(static_cast<std::int64_t>(g.alpha));
  const std::uint64_t beta = static_cast<std::uint64_t>(static_cast<std::int64_t>(g.beta));
  for (std::int64_t b = 0; b < g.batch; ++b) {
    const std::int64_t first_base = b * g.stride_first;
    const std::int64_t second_base = b * g.stride_second;
    const std::int64_t c_base = b * g.stride_c;
    for (std::int64_t j = 0; j < g.n; ++j) {
      for (std::int64_t i = 0; i < g.m; ++i) {
        std::int64_t acc = 0;
        for (std::int64_t l = 0; l < g.k; ++l) {
          acc += static_cast<std::int64_t>(first[first_base + at(g.trans_first, i, l, g.ld_first)]) *
                 static_cast<std::int64_t>(second[second_base + at(g.trans_second, l, j, g.ld_second)]);
        }
        const std::int64_t c_index = c_base + i + j * g.ldc;
        std::uint64_t value = alpha * static_cast<std::uint64_t>(acc);
        if (g.beta != 0.0) value += beta * static_cast<std::uint64_t>(static_cast<std::int64_t>(c[c_index]));
        c[c_index] = static_cast<std::int32_t>(static_cast<std::uint32_t>(value & 0xffffffffu));
      }
    }
  }
  return {};
}

}  // namespace

std::span<const GemmCombo> host_gemm_combos() noexcept { return std::span<const GemmCombo>(kCombos); }

bool host_gemm_supports(const GemmCombo& combo) noexcept {
  for (const GemmCombo& c : kCombos) {
    if (c == combo) return true;
  }
  return false;
}

Status host_gemm_colmajor(const ColumnMajorGemm& g, const ColumnMajorOperands& ops) {
  const GemmCombo combo{g.first_type, g.second_type, g.c_type, g.compute_type};
  if (!host_gemm_supports(combo)) {
    return make_error(Errc::Unsupported,
                      strf("the host reference GEMM does not implement %s x %s -> %s with %s compute", dtype_name(combo.a),
                           dtype_name(combo.b), dtype_name(combo.c), dtype_name(combo.compute)));
  }
  if (ops.first == nullptr || ops.second == nullptr || ops.c == nullptr) {
    return make_error(Errc::InvalidArgument, "the host reference GEMM was given a null operand");
  }
  if (g.compute_type == DType::I32) return run_int8(g, ops);
  return run_float(g, ops);
}

}  // namespace zethus::backend
