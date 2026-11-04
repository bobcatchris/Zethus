// The CUDA runner of the ABI 1.4 attention operations, launched from the plugin's own device image zethus_attn_kernels.cu.
//
// Two layers live here, as in the HIP plugin (zethus_attn_hip.cpp, separate code with the same ABI and the same host reference):
//   - CudaAttnRunner launches the kernel for a geometry the caller has already validated (the tests use it directly);
//   - CudaAttentionOpRunner is the ABI 1.4 operation runner: it maps a validated OpProblem/OpOperands (zethus/abi/backend.h) onto that
//     geometry and enqueues the same launch. It is composed with the ABI 1.1-1.3 operation runner in make_cuda_op_runner_with_attention().
//
// One launch, no host synchronisation: the work is enqueued on the context's stream, as every other runner in this plugin does, so a
// failure of the work itself is reported by the next synchronize or download.
//
// WHAT THIS PLUGIN CARRIES. FLASH_ATTN (zethus_flash_fwd_bf16 for heads of 128, zethus_flash_fwd_d64_bf16 for heads of 64) and VEDA_SPARSE_ATTN
// (zethus_veda_fwd_bf16). The second is defined by the ABI
// bit for bit (the committed Triton kernel's bf16 matrix-core products, one separately rounded float32 scale, exp2, the bf16 probability
// matrix and the division): a device backend answers with that reference's own bits on the same matrix hardware, or answers Unsupported.
// The kernel is written to the arithmetic Triton emits for sm_120 (the comment in zethus_attn_kernels.cu lists every rounding point), and
// cuda_veda_oracle_test launches the cubin Triton emits next to it on the same inputs and compares every output byte.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>

#include "zethus/backend/attn.hpp"
#include "zethus/backend/attn_bind.hpp"
#include "zethus/backend/ops.hpp"
#include "zethus/cuda/attn.hpp"
#include "zethus/cuda/cuda_context.hpp"
#include "zethus/cuda/runners.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::cuda {
namespace {

using backend::AttnGeometry;
using backend::AttnTensors;

// The launch contract of zethus_flash_fwd_bf16 (zethus_attn_kernels.cu): 8 warps of 16 query rows, 128 query rows a block, two double-buffered
// 64-key tiles of K and of V in dynamic shared memory (64 KiB, above the 48 KiB a launch may take by default: the context opts the function in).
constexpr std::uint32_t kFlashThreads = 256;
constexpr std::int64_t kFlashQueryTile = 128;
constexpr std::uint32_t kFlashSharedBytes = 65536;
// The launch contract of zethus_flash_fwd_d64_bf16 (ABI 1.17, heads of 64): the same threads and tiles, rows of half the bytes, so the same two
// double-buffered 64-key tiles of K and of V take 32 KiB, which is within the 48 KiB a launch takes as it is.
constexpr std::uint32_t kFlashSharedBytes64 = 32768;
// The launch contract of zethus_veda_fwd_bf16: the same 8 warps, one block per (query tile, head), two double-buffered 32-key blocks of K and of V
// (32 KiB).
constexpr std::uint32_t kVedaThreads = 256;
constexpr std::uint32_t kVedaSharedBytes = 32768;
// The widest a grid's y and z extents may be on this hardware: one block row per head and one block layer per sequence.
constexpr std::int64_t kGridYZMax = 65535;
// A 16-byte piece of a row, whole and aligned: the rows are 16-byte aligned when the stride is a multiple of 8 elements and the base is.
constexpr std::int64_t kPieceElements = 8;

// Every argument the kernel takes is passed by value; the launch API wants the address of each.
template <class... Args>
Status enqueue(CudaContext& ctx, CUfunction function, std::uint32_t blocks_x, std::uint32_t blocks_y, std::uint32_t blocks_z,
               std::uint32_t threads, std::uint32_t shared_bytes, Args... args) {
  void* params[] = {static_cast<void*>(&args)...};
  return ctx.launch(function, blocks_x, blocks_y, blocks_z, threads, shared_bytes, params);
}

// The 32-bit fields of the kernel (row counts, the head and the batch of the grid) are checked here once, so a geometry the kernel cannot
// index is refused with a message rather than launched with a truncated value.
Status flash_ranges(const AttnGeometry& g) {
  constexpr std::int64_t kIntMax = std::numeric_limits<std::int32_t>::max();
  const std::int64_t key_rows = backend::attn_key_rows(g);
  if (g.query_rows > kIntMax || key_rows > kIntMax || g.slot_stride > kIntMax) {
    return make_error(Errc::Unsupported, "attention: a row count or stride does not fit the CUDA flash kernel's 32-bit fields");
  }
  if (g.heads > kGridYZMax || g.batch > kGridYZMax) {
    return make_error(Errc::Unsupported,
                      strf("attention: the CUDA flash kernel launches one block row per head and one block layer per sequence, and a grid extent is at most 65535 (heads %lld, batch %lld)",
                           static_cast<long long>(g.heads), static_cast<long long>(g.batch)));
  }
  if (g.slot_stride % kPieceElements != 0) {
    return make_error(Errc::Unsupported,
                      strf("attention: the CUDA flash kernel moves 16-byte pieces of a row, so the row stride must be a multiple of 8 elements (it is %lld)",
                           static_cast<long long>(g.slot_stride)));
  }
  return {};
}

// The same for the Veda kernel: one block column per query tile and one block row per head. The row counts and the row stride are 32-bit fields
// of the kernel; the table's strides are 64-bit (it takes them as such), and a row must hold whole 16-byte pieces.
Status veda_ranges(const AttnGeometry& g) {
  constexpr std::int64_t kIntMax = std::numeric_limits<std::int32_t>::max();
  if (g.query_rows > kIntMax || g.slot_stride > kIntMax || g.query_tiles > kIntMax) {
    return make_error(Errc::Unsupported, "attention: a row count or stride does not fit the CUDA Veda kernel's 32-bit fields");
  }
  if (g.heads > kGridYZMax) {
    return make_error(Errc::Unsupported,
                      strf("attention: the CUDA Veda kernel launches one block row per head, and a grid extent is at most 65535 (heads %lld)",
                           static_cast<long long>(g.heads)));
  }
  if (g.slot_stride % kPieceElements != 0) {
    return make_error(Errc::Unsupported,
                      strf("attention: the CUDA Veda kernel moves 16-byte pieces of a row, so the row stride must be a multiple of 8 elements (it is %lld)",
                           static_cast<long long>(g.slot_stride)));
  }
  return {};
}

bool aligned16(const void* pointer) noexcept { return reinterpret_cast<std::uintptr_t>(pointer) % 16 == 0; }
bool aligned4(const void* pointer) noexcept { return reinterpret_cast<std::uintptr_t>(pointer) % 4 == 0; }

// The ABI 1.4 attention operations, as the plugin runs them.
class CudaAttentionOpRunner final : public backend::OpRunner {
 public:
  Status supports(const backend::OpProblem& p) const override {
    auto planned = plan(p);
    if (!planned) return std::move(planned).take_error();
    return {};
  }

  Status run(backend::DeviceContext& base, const backend::OpProblem& p, const backend::OpOperands& o) override {
    auto planned = plan(p);  // the adapter asked already; a direct caller might not have
    if (!planned) return std::move(planned).take_error();
    if (o.count != planned.value()) {
      return make_error(Errc::Internal, strf("%s: %zu operands were passed, the operation takes %zu", describe(p).c_str(), o.count, planned.value()));
    }
    auto& ctx = static_cast<CudaContext&>(base);
    const AttnGeometry geometry = backend::attn_geometry_of(p);
    const AttnTensors tensors = backend::attn_tensors_of(o);
    if (p.kind == backend::OpKind::FlashAttn) return runner_.flash(ctx, geometry, tensors, o.ptr[4]);
    return runner_.veda_sparse(ctx, geometry, tensors, o.ptr[4]);
  }

 private:
  static std::string describe(const backend::OpProblem& p) { return backend::describe_op(p); }

  // The number of buffers the operation takes, and the rules the kernels add to the ABI's (bf16 tensors, int32 tables, heads of 128 (64 for the dense forward), a geometry the
  // launch can address).
  static zethus::Result<std::size_t> plan(const backend::OpProblem& p) {
    if (!backend::op_is_attention(p.kind)) {
      return make_error(Errc::Unsupported, strf("%s is not an attention operation", describe(p).c_str()));
    }
    if (p.dtype != DType::BF16) {
      return make_error(Errc::Unsupported, strf("the CUDA attention kernels are written for bf16 tensors; %s is not one of them (%s)", dtype_name(p.dtype),
                                                describe(p).c_str()));
    }
    if (p.kind == backend::OpKind::VedaSparseAttn && p.aux_dtype != DType::I32) {
      return make_error(Errc::Unsupported, strf("VEDA_SPARSE_ATTN reads I32 selection tables; %s is not one of them (%s)", dtype_name(p.aux_dtype),
                                                describe(p).c_str()));
    }
    const bool narrow_flash = p.kind == backend::OpKind::FlashAttn && p.head_dim == backend::kAttnFlashNarrowHeadDim;
    if (p.head_dim != backend::kAttnHeadDim && !narrow_flash) {
      return make_error(Errc::Unsupported, strf("the CUDA attention kernels are written for heads of %lld%s; head_dim %lld is not (%s)",
                                                static_cast<long long>(backend::kAttnHeadDim), p.kind == backend::OpKind::FlashAttn ? " or 64" : "",
                                                static_cast<long long>(p.head_dim), describe(p).c_str()));
    }
    const AttnGeometry geometry = backend::attn_geometry_of(p);
    if (Status checked = backend::attn_geometry_check(geometry, p.kind == backend::OpKind::FlashAttn); !checked.ok()) return std::move(checked).take_error();
    const bool veda = p.kind == backend::OpKind::VedaSparseAttn;
    if (Status ranges = veda ? veda_ranges(geometry) : flash_ranges(geometry); !ranges.ok()) return std::move(ranges).take_error();
    return veda ? std::size_t{8} : std::size_t{5};
  }

  CudaAttnRunner runner_;
};

// The plugin's runner of the attention operations in front of the ABI 1.1-1.3 operation runner: the two attention kinds go to the first, everything
// else to the second, and a kind the first claims is never offered to the second.
class CudaOpRunnerWithAttention final : public backend::OpRunner {
 public:
  explicit CudaOpRunnerWithAttention(std::unique_ptr<backend::OpRunner> ops) : ops_(std::move(ops)) {}

  Status supports(const backend::OpProblem& p) const override {
    if (backend::op_is_attention(p.kind)) return attention_.supports(p);
    return ops_->supports(p);
  }

  Status run(backend::DeviceContext& base, const backend::OpProblem& p, const backend::OpOperands& o) override {
    if (backend::op_is_attention(p.kind)) return attention_.run(base, p, o);
    return ops_->run(base, p, o);
  }

 private:
  std::unique_ptr<backend::OpRunner> ops_;
  CudaAttentionOpRunner attention_;
};

}  // namespace

Status CudaAttnRunner::flash(CudaContext& ctx, const AttnGeometry& g, const AttnTensors& t, const void* vt_scratch) {
  if (Status checked = backend::attn_geometry_check(g, /*narrow_heads_ok=*/true); !checked.ok()) return checked;
  if (Status ranges = flash_ranges(g); !ranges.ok()) return ranges;
  if (t.q == nullptr || t.k == nullptr || t.v == nullptr || t.out == nullptr) {
    return make_error(Errc::InvalidArgument, "attention: a tensor pointer is null");
  }
  if (vt_scratch == nullptr) return make_error(Errc::InvalidArgument, "attention: the V^T scratch pointer is null");
  if (!aligned16(t.q) || !aligned16(t.k) || !aligned16(t.v) || !aligned16(t.out)) {
    return make_error(Errc::Unsupported, "attention: the CUDA flash kernel moves 16-byte pieces, so q, k, v and out must be 16-byte aligned");
  }
  const bool narrow = g.head_dim == backend::kAttnFlashNarrowHeadDim;
  if (!narrow && g.head_dim != backend::kAttnHeadDim) {
    return make_error(Errc::Unsupported, strf("attention: the CUDA flash kernels are written for heads of 128 or 64; head_dim %lld is not", static_cast<long long>(g.head_dim)));
  }
  auto kernel = ctx.kernel(attn_device_images(), narrow ? "zethus_flash_fwd_d64_bf16" : "zethus_flash_fwd_bf16");
  if (!kernel) return std::move(kernel).take_error();

  const std::int64_t key_rows = backend::attn_key_rows(g);
  const std::uint32_t query_tiles = static_cast<std::uint32_t>((g.query_rows + kFlashQueryTile - 1) / kFlashQueryTile);
  const int query_rows = static_cast<int>(g.query_rows);
  const int key_rows_i = static_cast<int>(key_rows);
  const std::int64_t row_stride = g.slot_stride;
  const std::int64_t query_batch_stride = g.query_rows * row_stride;
  const std::int64_t key_batch_stride = key_rows * row_stride;
  return enqueue(ctx, kernel.value(), query_tiles, static_cast<std::uint32_t>(g.heads), static_cast<std::uint32_t>(g.batch), kFlashThreads,
                 narrow ? kFlashSharedBytes64 : kFlashSharedBytes, static_cast<const std::uint16_t*>(t.q), static_cast<const std::uint16_t*>(t.k),
                 static_cast<const std::uint16_t*>(t.v), static_cast<std::uint16_t*>(t.out), query_rows, key_rows_i, row_stride, query_batch_stride,
                 key_batch_stride, g.scale_log2e);
}

Status CudaAttnRunner::veda_sparse(CudaContext& ctx, const AttnGeometry& g, const AttnTensors& t, const void* vt_scratch) {
  if (Status checked = backend::attn_geometry_check(g); !checked.ok()) return checked;
  if (Status ranges = veda_ranges(g); !ranges.ok()) return ranges;
  if (g.batch != 1 || backend::attn_key_rows(g) != g.query_rows) {
    return make_error(Errc::Unsupported, "attention: the Veda forward is self attention over one sequence");
  }
  if (t.q == nullptr || t.k == nullptr || t.v == nullptr || t.out == nullptr) {
    return make_error(Errc::InvalidArgument, "attention: a tensor pointer is null");
  }
  if (t.index == nullptr || t.count == nullptr || t.valid == nullptr) {
    return make_error(Errc::InvalidArgument, "attention: the Veda selection table pointer is null");
  }
  if (vt_scratch == nullptr) return make_error(Errc::InvalidArgument, "attention: the V^T scratch pointer is null");
  if (!aligned16(t.q) || !aligned16(t.k) || !aligned16(t.v) || !aligned16(t.out)) {
    return make_error(Errc::Unsupported, "attention: the CUDA Veda kernel moves 16-byte pieces, so q, k, v and out must be 16-byte aligned");
  }
  if (!aligned4(t.index) || !aligned4(t.count) || !aligned4(t.valid)) {
    return make_error(Errc::Unsupported, "attention: the selection tables are int32 and must be 4-byte aligned");
  }
  auto kernel = ctx.kernel(attn_device_images(), "zethus_veda_fwd_bf16");
  if (!kernel) return std::move(kernel).take_error();

  const int tiles = static_cast<int>(g.query_tiles);
  // A row of the table holds at most min(its stride, the tiles) entries: a count above that is clamped by the kernel, never read through.
  const int row_length = static_cast<int>(std::min<std::int64_t>(g.index_query_stride, g.query_tiles));
  return enqueue(ctx, kernel.value(), static_cast<std::uint32_t>(g.query_tiles), static_cast<std::uint32_t>(g.heads), 1u, kVedaThreads,
                 kVedaSharedBytes, static_cast<const std::uint16_t*>(t.q), static_cast<const std::uint16_t*>(t.k),
                 static_cast<const std::uint16_t*>(t.v), static_cast<std::uint16_t*>(t.out), static_cast<const std::int32_t*>(t.index),
                 static_cast<const std::int32_t*>(t.count), static_cast<const std::int32_t*>(t.valid), tiles, row_length, g.slot_stride,
                 g.index_head_stride, g.index_query_stride, g.scale_log2e);
}

std::unique_ptr<backend::OpRunner> make_cuda_op_runner_with_attention() {
  return std::make_unique<CudaOpRunnerWithAttention>(make_cuda_op_runner());
}

}  // namespace zethus::cuda
