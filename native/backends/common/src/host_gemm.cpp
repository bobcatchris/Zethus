#include "zethus/backend/host_gemm.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

#if defined(__SSE2__) || defined(_M_X64) || defined(_M_AMD64)
#include <emmintrin.h>
#define ZETHUS_HOST_GEMM_SSE2 1
#endif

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

// The definition of the floating product: every element is a sequential sum in double, from l = 0 up, of
// the exact products of the loaded operands, scaled and stored once. The fast path below computes exactly
// this, element by element, only faster; host_gemm_colmajor_naive exists so that a test can hold it to that.
Status run_float_naive(const ColumnMajorGemm& g, const ColumnMajorOperands& ops) {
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

// ------------------------------------------------------------------------------------------ fast path
//
// F32, F16 and BF16 storage, accumulated in double. The product of two such values is exact in a double, so
// a sum of them is the same whether the multiply and the add are fused or not, and the only thing that can
// change a result is the order of the additions into one element. That order is kept: each element is one
// accumulator that runs over l = 0, 1, 2, ... in sequence. What is reordered is the work between elements:
// several elements advance together (the lanes of an SSE2 register and a few registers side by side), and
// the rows of the first operand are packed into a [l][8] panel so the lanes are contiguous. A thread owns a
// whole panel, so the result does not depend on the thread count either.
//
// The first operand is packed one 8-row panel at a time (it is the weight matrix in practice, too large to
// copy whole). The second is converted once to double, column by column, in chunks that stay under 64 MiB.

constexpr std::int64_t kPanelRows = 8;
constexpr std::int64_t kTileColumns = 2;
constexpr std::int64_t kParallelMinMacs = std::int64_t{1} << 21;
constexpr std::int64_t kSecondPackBytes = std::int64_t{64} << 20;

struct LoadF32 {
  static double get(const void* p, std::int64_t i) noexcept { return static_cast<const float*>(p)[i]; }
};
struct LoadF16 {
  static double get(const void* p, std::int64_t i) noexcept {
    return static_cast<double>(f16_to_f32(static_cast<const std::uint16_t*>(p)[i]));
  }
};
struct LoadBF16 {
  static double get(const void* p, std::int64_t i) noexcept {
    return static_cast<double>(bf16_to_f32(static_cast<const std::uint16_t*>(p)[i]));
  }
};

// Calls fn(LoadX{}) for the storage type, which must be one fast_path_applies() admitted.
template <class Fn>
void with_loader(DType type, Fn&& fn) {
  switch (type) {
    case DType::F32: fn(LoadF32{}); break;
    case DType::F16: fn(LoadF16{}); break;
    case DType::BF16: fn(LoadBF16{}); break;
    default: break;
  }
}

bool fast_path_applies(const ColumnMajorGemm& g) noexcept {
  const auto storage = [](DType t) noexcept { return t == DType::F32 || t == DType::F16 || t == DType::BF16; };
  return storage(g.first_type) && storage(g.second_type) && storage(g.c_type) && g.m >= 1 && g.n >= 1 && g.k >= 1;
}

unsigned host_gemm_threads() noexcept {
  static const unsigned count = [] {
    // ZETHUS_HOST_GEMM_THREADS pins the count for diagnostics; the results do not depend on it.
    if (const char* text = std::getenv("ZETHUS_HOST_GEMM_THREADS")) {
      char* end = nullptr;
      const unsigned long value = std::strtoul(text, &end, 10);
      if (end != text && value >= 1 && value <= 256) return static_cast<unsigned>(value);
    }
    const unsigned hardware = std::thread::hardware_concurrency();
    return std::clamp(hardware == 0 ? 1u : hardware, 1u, 16u);
  }();
  return count;
}

// second_pack[jj * k + l] = op(second)(l, j0 + jj) as a double, for jj < cols.
template <class Load>
void pack_second_columns(const ColumnMajorGemm& g, const void* second, std::int64_t base, std::int64_t j0, std::int64_t cols,
                         double* out) {
  for (std::int64_t jj = 0; jj < cols; ++jj) {
    double* dst = out + jj * g.k;
    for (std::int64_t l = 0; l < g.k; ++l) dst[l] = Load::get(second, base + at(g.trans_second, l, j0 + jj, g.ld_second));
  }
}

// panel[l * 8 + u] = op(first)(i0 + u, l) as a double for u < rows; the lanes past `rows` are zero.
template <class Load>
void pack_first_panel(const ColumnMajorGemm& g, const void* first, std::int64_t base, std::int64_t i0, std::int64_t rows,
                      double* panel) {
  if (rows < kPanelRows) std::fill(panel, panel + g.k * kPanelRows, 0.0);
  if (!g.trans_first) {
    // op(first)(i, l) = first[i + l * ld]: contiguous across the lanes.
    for (std::int64_t l = 0; l < g.k; ++l) {
      for (std::int64_t u = 0; u < rows; ++u) panel[l * kPanelRows + u] = Load::get(first, base + (i0 + u) + l * g.ld_first);
    }
  } else {
    // op(first)(i, l) = first[l + i * ld]: contiguous along l for one lane.
    for (std::int64_t u = 0; u < rows; ++u) {
      for (std::int64_t l = 0; l < g.k; ++l) panel[l * kPanelRows + u] = Load::get(first, base + l + (i0 + u) * g.ld_first);
    }
  }
}

// out[v][u] = sum over l, in order, of panel[l][u] * col_v[l] for two columns v and eight lanes u.
void tile_2x8(const double* panel, const double* col0, const double* col1, std::int64_t k, double out[2][kPanelRows]) noexcept {
#if defined(ZETHUS_HOST_GEMM_SSE2)
  __m128d a00 = _mm_setzero_pd(), a01 = _mm_setzero_pd(), a02 = _mm_setzero_pd(), a03 = _mm_setzero_pd();
  __m128d a10 = _mm_setzero_pd(), a11 = _mm_setzero_pd(), a12 = _mm_setzero_pd(), a13 = _mm_setzero_pd();
  for (std::int64_t l = 0; l < k; ++l) {
    const double* p = panel + l * kPanelRows;
    const __m128d p0 = _mm_loadu_pd(p), p1 = _mm_loadu_pd(p + 2), p2 = _mm_loadu_pd(p + 4), p3 = _mm_loadu_pd(p + 6);
    const __m128d b0 = _mm_set1_pd(col0[l]);
    a00 = _mm_add_pd(a00, _mm_mul_pd(p0, b0));
    a01 = _mm_add_pd(a01, _mm_mul_pd(p1, b0));
    a02 = _mm_add_pd(a02, _mm_mul_pd(p2, b0));
    a03 = _mm_add_pd(a03, _mm_mul_pd(p3, b0));
    const __m128d b1 = _mm_set1_pd(col1[l]);
    a10 = _mm_add_pd(a10, _mm_mul_pd(p0, b1));
    a11 = _mm_add_pd(a11, _mm_mul_pd(p1, b1));
    a12 = _mm_add_pd(a12, _mm_mul_pd(p2, b1));
    a13 = _mm_add_pd(a13, _mm_mul_pd(p3, b1));
  }
  _mm_storeu_pd(&out[0][0], a00);
  _mm_storeu_pd(&out[0][2], a01);
  _mm_storeu_pd(&out[0][4], a02);
  _mm_storeu_pd(&out[0][6], a03);
  _mm_storeu_pd(&out[1][0], a10);
  _mm_storeu_pd(&out[1][2], a11);
  _mm_storeu_pd(&out[1][4], a12);
  _mm_storeu_pd(&out[1][6], a13);
#else
  double acc0[kPanelRows] = {}, acc1[kPanelRows] = {};
  for (std::int64_t l = 0; l < k; ++l) {
    const double* p = panel + l * kPanelRows;
    for (std::int64_t u = 0; u < kPanelRows; ++u) {
      acc0[u] += p[u] * col0[l];
      acc1[u] += p[u] * col1[l];
    }
  }
  for (std::int64_t u = 0; u < kPanelRows; ++u) {
    out[0][u] = acc0[u];
    out[1][u] = acc1[u];
  }
#endif
}

Status run_float_fast(const ColumnMajorGemm& g, const ColumnMajorOperands& ops) {
  const LoadFn load_c = loader_for(g.c_type);
  const StoreFn store_c = storer_for(g.c_type);
  const std::int64_t panels = (g.m + kPanelRows - 1) / kPanelRows;
  const std::int64_t column_chunk =
      std::min(g.n, std::max(kTileColumns, kSecondPackBytes / static_cast<std::int64_t>(sizeof(double)) / g.k));
  std::vector<double> second_pack(static_cast<std::size_t>(column_chunk * g.k));

  // Every buffer a worker needs is allocated here, on the calling thread: a worker never allocates, so
  // nothing can throw on a thread the adapter's exception barrier does not cover.
  const std::int64_t macs_per_chunk_step = g.m * std::min(column_chunk, g.n) * g.k;
  unsigned workers = host_gemm_threads();
  if (macs_per_chunk_step < kParallelMinMacs || panels < 2) workers = 1;
  workers = static_cast<unsigned>(std::min<std::int64_t>(workers, panels));
  std::vector<std::vector<double>> panel_buffers(workers);
  for (std::vector<double>& buffer : panel_buffers) buffer.resize(static_cast<std::size_t>(g.k * kPanelRows));

  for (std::int64_t b = 0; b < g.batch; ++b) {
    const std::int64_t first_base = b * g.stride_first;
    const std::int64_t second_base = b * g.stride_second;
    const std::int64_t c_base = b * g.stride_c;
    for (std::int64_t j0 = 0; j0 < g.n; j0 += column_chunk) {
      const std::int64_t cols = std::min(column_chunk, g.n - j0);
      with_loader(g.second_type, [&](auto tag) {
        pack_second_columns<decltype(tag)>(g, ops.second, second_base, j0, cols, second_pack.data());
      });

      std::atomic<std::int64_t> next_panel{0};
      auto worker = [&](std::vector<double>& buffer) noexcept {
        double* panel = buffer.data();
        for (;;) {
          const std::int64_t index = next_panel.fetch_add(1, std::memory_order_relaxed);
          if (index >= panels) break;
          const std::int64_t i0 = index * kPanelRows;
          const std::int64_t rows = std::min(kPanelRows, g.m - i0);
          with_loader(g.first_type, [&](auto tag) { pack_first_panel<decltype(tag)>(g, ops.first, first_base, i0, rows, panel); });
          for (std::int64_t jj = 0; jj < cols; jj += kTileColumns) {
            const std::int64_t width = std::min(kTileColumns, cols - jj);
            const double* col0 = second_pack.data() + jj * g.k;
            const double* col1 = width > 1 ? col0 + g.k : col0;
            double acc[2][kPanelRows];
            tile_2x8(panel, col0, col1, g.k, acc);
            for (std::int64_t v = 0; v < width; ++v) {
              for (std::int64_t u = 0; u < rows; ++u) {
                const std::int64_t c_index = c_base + (i0 + u) + (j0 + jj + v) * g.ldc;
                const double sum = acc[v][u];
                // beta == 0 means C is write-only: its old contents (NaN included) are never read.
                const double old = g.beta == 0.0 ? 0.0 : load_c(ops.c, c_index);
                const double value = g.beta == 0.0 ? g.alpha * sum : g.alpha * sum + g.beta * old;
                store_c(ops.c, c_index, value);
              }
            }
          }
        }
      };

      std::vector<std::thread> helpers;
      helpers.reserve(workers > 1 ? workers - 1 : 0);
      for (unsigned t = 1; t < workers; ++t) {
        try {
          helpers.emplace_back(worker, std::ref(panel_buffers[t]));
        } catch (...) {
          break;  // no thread to be had: the ones that started and this one finish the panels between them
        }
      }
      worker(panel_buffers[0]);
      for (std::thread& helper : helpers) helper.join();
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

namespace {

Status host_gemm_dispatch(const ColumnMajorGemm& g, const ColumnMajorOperands& ops, bool allow_fast) {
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
  if (allow_fast && fast_path_applies(g)) return run_float_fast(g, ops);
  return run_float_naive(g, ops);
}

}  // namespace

Status host_gemm_colmajor(const ColumnMajorGemm& g, const ColumnMajorOperands& ops) {
  return host_gemm_dispatch(g, ops, true);
}

Status host_gemm_colmajor_naive(const ColumnMajorGemm& g, const ColumnMajorOperands& ops) {
  return host_gemm_dispatch(g, ops, false);
}

}  // namespace zethus::backend
