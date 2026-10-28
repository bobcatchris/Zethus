#include "zethus/backend/gemm.hpp"

#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>

#include "zethus/runtime/checked.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::backend {
namespace {

constexpr std::int64_t kInt32Max = std::numeric_limits<std::int32_t>::max();
constexpr std::int64_t kInt32Min = std::numeric_limits<std::int32_t>::min();

Error invalid(std::string message) { return make_error(Errc::InvalidArgument, std::move(message)); }

Result<DType> dtype_from_code(const char* field, std::int32_t code) {
  if (code < static_cast<std::int32_t>(DType::F32) || code > static_cast<std::int32_t>(DType::F8E5M2)) {
    return invalid(strf("gemm: %s is not a known dtype code (got %d)", field, code));
  }
  return static_cast<DType>(code);
}

// Elements from the first to one past the last of a rows x cols row-major matrix with leading
// dimension ld: (rows - 1) * ld + cols.
std::optional<std::uint64_t> matrix_span(std::int64_t rows, std::int64_t cols, std::int64_t ld) noexcept {
  const auto r = checked::to_u64(rows);
  const auto c = checked::to_u64(cols);
  const auto l = checked::to_u64(ld);
  if (!r || !c || !l || *r == 0 || *c == 0) return std::nullopt;
  const auto body = checked::mul(*r - 1, *l);
  if (!body) return std::nullopt;
  return checked::add(*body, *c);
}

Result<Extent> operand_extent(const char* name, std::int64_t rows, std::int64_t cols, std::int64_t ld,
                              std::int64_t batch, std::int64_t stride, DType type) {
  const auto one = matrix_span(rows, cols, ld);
  if (!one) return invalid(strf("gemm: the extent of %s overflows 64 bits", name));
  std::uint64_t elements = *one;
  if (batch > 1) {
    const auto b = checked::to_u64(batch - 1);
    const auto s = checked::to_u64(stride);
    if (!b || !s) return invalid(strf("gemm: stride of %s is negative", name));
    const auto skipped = checked::mul(*b, *s);
    const auto total = skipped ? checked::add(*skipped, elements) : std::nullopt;
    if (!total) return invalid(strf("gemm: the batched extent of %s overflows 64 bits", name));
    elements = *total;
  }
  const auto bytes = checked::mul(elements, static_cast<std::uint64_t>(dtype_size(type)));
  if (!bytes) return invalid(strf("gemm: the byte extent of %s overflows 64 bits", name));
  return Extent{elements, *bytes};
}

bool integral_int32(double v) noexcept {
  return v == std::trunc(v) && v >= static_cast<double>(kInt32Min) && v <= static_cast<double>(kInt32Max);
}

}  // namespace

bool is_integer_dtype(DType t) noexcept {
  switch (t) {
    case DType::I8:
    case DType::U8:
    case DType::I16:
    case DType::U16:
    case DType::I32:
    case DType::U32:
    case DType::I64:
    case DType::U64: return true;
    default: return false;
  }
}

bool is_floating_dtype(DType t) noexcept {
  switch (t) {
    case DType::F32:
    case DType::F16:
    case DType::BF16:
    case DType::F64:
    case DType::F8E4M3:
    case DType::F8E5M2: return true;
    default: return false;
  }
}

Result<GemmProblem> validate_gemm_desc(const zethus_gemm_desc* desc) {
  if (desc == nullptr) return invalid("gemm: the descriptor is null");
  if (desc->struct_size < sizeof(zethus_gemm_desc)) {
    return invalid(strf("gemm: descriptor struct_size %u is smaller than the 1.0 layout (%zu bytes)",
                        static_cast<unsigned>(desc->struct_size), sizeof(zethus_gemm_desc)));
  }
  if (desc->flags != 0) {
    return invalid(strf("gemm: descriptor flags are reserved and must be 0 (got 0x%x)", static_cast<unsigned>(desc->flags)));
  }
  if (desc->m < 1) return invalid(strf("gemm: m must be at least 1 (got %lld); a zero-sized product is rejected", static_cast<long long>(desc->m)));
  if (desc->n < 1) return invalid(strf("gemm: n must be at least 1 (got %lld); a zero-sized product is rejected", static_cast<long long>(desc->n)));
  if (desc->k < 1) return invalid(strf("gemm: k must be at least 1 (got %lld); a zero-sized product is rejected", static_cast<long long>(desc->k)));
  if (desc->batch < 1) return invalid(strf("gemm: batch must be at least 1 (got %lld)", static_cast<long long>(desc->batch)));
  if (desc->trans_a > ZETHUS_TRANS_TRANSPOSE) return invalid(strf("gemm: trans_a must be 0 or 1 (got %u)", static_cast<unsigned>(desc->trans_a)));
  if (desc->trans_b > ZETHUS_TRANS_TRANSPOSE) return invalid(strf("gemm: trans_b must be 0 or 1 (got %u)", static_cast<unsigned>(desc->trans_b)));

  GemmProblem p;
  p.m = desc->m;
  p.n = desc->n;
  p.k = desc->k;
  p.batch = desc->batch;
  p.trans_a = desc->trans_a != 0;
  p.trans_b = desc->trans_b != 0;

  auto a_type = dtype_from_code("a_type", desc->a_type);
  if (!a_type) return std::move(a_type).take_error();
  auto b_type = dtype_from_code("b_type", desc->b_type);
  if (!b_type) return std::move(b_type).take_error();
  auto c_type = dtype_from_code("c_type", desc->c_type);
  if (!c_type) return std::move(c_type).take_error();
  auto compute = dtype_from_code("compute_type", desc->compute_type);
  if (!compute) return std::move(compute).take_error();
  p.a_type = a_type.value();
  p.b_type = b_type.value();
  p.c_type = c_type.value();
  p.compute_type = compute.value();

  // Leading dimensions: the stored row length of each operand.
  const std::int64_t a_cols = p.trans_a ? p.m : p.k;
  const std::int64_t b_cols = p.trans_b ? p.k : p.n;
  if (desc->lda < a_cols) {
    return invalid(strf("gemm: lda %lld is smaller than the stored row length %lld of A (trans_a=%d)",
                        static_cast<long long>(desc->lda), static_cast<long long>(a_cols), p.trans_a ? 1 : 0));
  }
  if (desc->ldb < b_cols) {
    return invalid(strf("gemm: ldb %lld is smaller than the stored row length %lld of B (trans_b=%d)",
                        static_cast<long long>(desc->ldb), static_cast<long long>(b_cols), p.trans_b ? 1 : 0));
  }
  if (desc->ldc < p.n) {
    return invalid(strf("gemm: ldc %lld is smaller than n %lld", static_cast<long long>(desc->ldc), static_cast<long long>(p.n)));
  }
  p.lda = desc->lda;
  p.ldb = desc->ldb;
  p.ldc = desc->ldc;

  if (p.batch > 1) {
    // Members of a batch never overlap: a stride has to clear the whole span of one member.
    struct Member {
      const char* name;
      std::int64_t rows, cols, ld, stride;
    };
    const Member members[3] = {
        {"A", p.trans_a ? p.k : p.m, a_cols, p.lda, desc->stride_a},
        {"B", p.trans_b ? p.n : p.k, b_cols, p.ldb, desc->stride_b},
        {"C", p.m, p.n, p.ldc, desc->stride_c},
    };
    for (const Member& mem : members) {
      const auto span = matrix_span(mem.rows, mem.cols, mem.ld);
      if (!span) return invalid(strf("gemm: the extent of one member of %s overflows 64 bits", mem.name));
      if (mem.stride < 0 || static_cast<std::uint64_t>(mem.stride) < *span) {
        return invalid(strf("gemm: stride_%c %lld is smaller than the %llu elements one member of %s spans; "
                            "batch members may not overlap",
                            mem.name[0] == 'A' ? 'a' : (mem.name[0] == 'B' ? 'b' : 'c'),
                            static_cast<long long>(mem.stride), static_cast<unsigned long long>(*span), mem.name));
      }
    }
    p.stride_a = desc->stride_a;
    p.stride_b = desc->stride_b;
    p.stride_c = desc->stride_c;
  }

  if (!std::isfinite(desc->alpha)) return invalid("gemm: alpha must be finite");
  if (!std::isfinite(desc->beta)) return invalid("gemm: beta must be finite");
  if (is_integer_dtype(p.compute_type)) {
    if (!integral_int32(desc->alpha)) {
      return invalid(strf("gemm: alpha %g is not an integer in the int32 range, which an integer compute type requires", desc->alpha));
    }
    if (!integral_int32(desc->beta)) {
      return invalid(strf("gemm: beta %g is not an integer in the int32 range, which an integer compute type requires", desc->beta));
    }
  }
  p.alpha = desc->alpha;
  p.beta = desc->beta;

  if (desc->implementation != nullptr) {
    // A name longer than any implementation's cannot match one; keep enough of it to say so.
    const std::size_t len = strnlen(desc->implementation, 64);
    p.implementation.assign(desc->implementation, len);
  }
  return p;
}

Result<GemmExtents> gemm_extents(const GemmProblem& p) {
  GemmExtents out;
  auto a = operand_extent("A", p.trans_a ? p.k : p.m, p.trans_a ? p.m : p.k, p.lda, p.batch, p.stride_a, p.a_type);
  if (!a) return std::move(a).take_error();
  auto b = operand_extent("B", p.trans_b ? p.n : p.k, p.trans_b ? p.k : p.n, p.ldb, p.batch, p.stride_b, p.b_type);
  if (!b) return std::move(b).take_error();
  auto c = operand_extent("C", p.m, p.n, p.ldc, p.batch, p.stride_c, p.c_type);
  if (!c) return std::move(c).take_error();
  out.a = a.value();
  out.b = b.value();
  out.c = c.value();
  return out;
}

std::string describe_problem(const GemmProblem& p) {
  return strf("%s x %s -> %s (compute %s), m=%lld n=%lld k=%lld batch=%lld, transA=%d transB=%d", dtype_name(p.a_type),
              dtype_name(p.b_type), dtype_name(p.c_type), dtype_name(p.compute_type), static_cast<long long>(p.m),
              static_cast<long long>(p.n), static_cast<long long>(p.k), static_cast<long long>(p.batch),
              p.trans_a ? 1 : 0, p.trans_b ? 1 : 0);
}

bool combo_listed(const GemmImplInfo& info, const GemmProblem& p) noexcept {
  const GemmCombo want{p.a_type, p.b_type, p.c_type, p.compute_type};
  for (const GemmCombo& combo : info.combos) {
    if (combo == want) return true;
  }
  return false;
}

Status check_combo(const GemmImplInfo& info, const GemmProblem& p) {
  if (combo_listed(info, p)) return {};
  return make_error(Errc::Unsupported,
                    strf("%s does not implement %s x %s -> %s with %s compute", info.name.c_str(), dtype_name(p.a_type),
                         dtype_name(p.b_type), dtype_name(p.c_type), dtype_name(p.compute_type)));
}

Status check_int32_dimensions(const GemmProblem& p, const char* api) {
  struct Dim {
    const char* name;
    std::int64_t value;
  };
  const Dim dims[] = {{"m", p.m}, {"n", p.n}, {"k", p.k}, {"batch", p.batch}, {"lda", p.lda}, {"ldb", p.ldb}, {"ldc", p.ldc}};
  for (const Dim& d : dims) {
    if (d.value > kInt32Max) {
      return make_error(Errc::Unsupported,
                        strf("%s takes 32-bit dimensions; %s = %lld does not fit (the problem is not split or truncated)",
                             api, d.name, static_cast<long long>(d.value)));
    }
  }
  return {};
}

ColumnMajorGemm to_column_major(const GemmProblem& p) noexcept {
  ColumnMajorGemm g;
  g.trans_first = p.trans_b;
  g.trans_second = p.trans_a;
  g.m = p.n;
  g.n = p.m;
  g.k = p.k;
  g.batch = p.batch;
  g.first_type = p.b_type;
  g.second_type = p.a_type;
  g.c_type = p.c_type;
  g.compute_type = p.compute_type;
  g.ld_first = p.ldb;
  g.ld_second = p.lda;
  g.ldc = p.ldc;
  g.stride_first = p.stride_b;
  g.stride_second = p.stride_a;
  g.stride_c = p.stride_c;
  g.alpha = p.alpha;
  g.beta = p.beta;
  return g;
}

ColumnMajorOperands to_column_major(const GemmOperands& ops) noexcept {
  return ColumnMajorOperands{ops.b, ops.a, ops.c};
}

Result<ScalarBlob> encode_scalar(double value, DType compute_type) {
  ScalarBlob blob;
  switch (compute_type) {
    case DType::F32: {
      if (std::fabs(value) > static_cast<double>(FLT_MAX)) {
        return invalid(strf("gemm: scalar %g does not fit in a 32-bit float", value));
      }
      const float f = static_cast<float>(value);
      std::memcpy(blob.bytes, &f, sizeof f);
      blob.size = sizeof f;
      return blob;
    }
    case DType::F64: {
      std::memcpy(blob.bytes, &value, sizeof value);
      blob.size = sizeof value;
      return blob;
    }
    case DType::F16: {
      if (std::fabs(value) > 65504.0) return invalid(strf("gemm: scalar %g does not fit in a 16-bit float", value));
      const std::uint16_t h = f32_to_f16(static_cast<float>(value));
      std::memcpy(blob.bytes, &h, sizeof h);
      blob.size = sizeof h;
      return blob;
    }
    case DType::I32: {
      if (!integral_int32(value)) return invalid(strf("gemm: scalar %g is not an int32", value));
      const std::int32_t i = static_cast<std::int32_t>(value);
      std::memcpy(blob.bytes, &i, sizeof i);
      blob.size = sizeof i;
      return blob;
    }
    default:
      return make_error(Errc::Unsupported, strf("gemm: no BLAS scalar representation for compute type %s", dtype_name(compute_type)));
  }
}

}  // namespace zethus::backend
