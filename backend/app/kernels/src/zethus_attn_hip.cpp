// The HIP runner of the two attention kernels (native/backends/hip, zethus_attn_entry.hip).
//
// Two layers live here:
//   - HipAttnRunner launches the kernels for a geometry the caller has already validated (the tests use it directly,
//     and the H3 pipeline will once Z-146 lands);
//   - HipAttentionOpRunner is the ABI 1.4 operation runner: it maps a validated OpProblem/OpOperands
//     (zethus/abi/backend.h) onto that geometry and enqueues the same launches. It is composed with the ABI 1.1-1.3
//     operation runner in make_hip_op_runner_with_attention(), which is what the plugin advertises.
//
// One launch per kernel, no host synchronisation: the work is enqueued on the context's stream, as every other runner
// in this plugin does, so a failure of the work itself is reported by the next synchronize or download.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>

#include "zethus/backend/attn.hpp"
#include "zethus/backend/attn_bind.hpp"
#include "zethus/backend/ops.hpp"
#include "zethus/hip/attn.hpp"
#include "zethus/hip/hip_context.hpp"
#include "zethus/hip/runners.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zethus_attn_args.h"

namespace zethus::hip {
namespace {

using backend::AttnGeometry;
using backend::AttnTensors;

// Heads of 64 for the dense forward (ABI 1.17). Only an image built from flash_rdna4.hip has the kernel (zethus_attn_entry.hip defines
// ZETHUS_ATTN_FLASH_NARROW for gfx12 alone), and the operation check has no device to ask which image a context will load, so the plugin
// advertises the width only when every attention image it embeds is a gfx12 one (native/backends/hip/CMakeLists.txt defines ZETHUS_HIP_FLASH_NARROW
// then). A plugin that also embeds the gfx11 image answers heads of 64 as unsupported, as it always did.
#if defined(ZETHUS_HIP_FLASH_NARROW)
constexpr bool kFlashNarrowBuilt = true;
#else
constexpr bool kFlashNarrowBuilt = false;
#endif

// Every argument the kernels take is passed by value; the launch API wants the address of each.
template <class... Args>
Status enqueue(HipContext& ctx, hipFunction_t function, const attn::LaunchPlan& plan, Args... args) {
  void* params[] = {static_cast<void*>(&args)...};
  return ctx.launch(function, plan.blocks_x, plan.blocks_y, 1, plan.threads, plan.shared_bytes, params);
}

// The 32-bit fields of the kernels (rows, tiles, strides and the grid) are checked here once, so a geometry the
// kernels cannot index is refused with a message rather than launched with a truncated value.
Status kernel_ranges(const AttnGeometry& g) {
  constexpr std::int64_t kIntMax = std::numeric_limits<std::int32_t>::max();
  if (g.heads > kIntMax || g.query_tiles > kIntMax || g.slot_stride > kIntMax || g.index_head_stride > kIntMax ||
      g.index_query_stride > kIntMax || g.query_rows > kIntMax || g.batch > kIntMax) {
    return make_error(Errc::Unsupported, "attention: a shape or stride does not fit the kernels' 32-bit fields");
  }
  const std::uint64_t blocks = static_cast<std::uint64_t>(g.query_tiles) * static_cast<std::uint64_t>(g.heads);
  if (blocks > std::numeric_limits<std::uint32_t>::max()) {
    return make_error(Errc::Unsupported, strf("attention: %llu blocks is more than one launch may hold",
                                              static_cast<unsigned long long>(blocks)));
  }
  return {};
}

Status check_call(const AttnGeometry& g, const AttnTensors& t, const void* vt_scratch, bool flash) {
  if (Status checked = backend::attn_geometry_check(g, flash && kFlashNarrowBuilt); !checked.ok()) return checked;
  if (Status ranges = kernel_ranges(g); !ranges.ok()) return ranges;
  if (t.q == nullptr || t.k == nullptr || t.v == nullptr || t.out == nullptr) {
    return make_error(Errc::InvalidArgument, "attention: a tensor pointer is null");
  }
  if (vt_scratch == nullptr) return make_error(Errc::InvalidArgument, "attention: the V^T scratch pointer is null");
  return {};
}

// The ABI 1.4 attention operations, as the plugin runs them.
class HipAttentionOpRunner final : public backend::OpRunner {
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
      return make_error(Errc::Internal, strf("%s: %zu operands were passed, the operation takes %zu", describe(p).c_str(), o.count,
                                             planned.value()));
    }
    auto& ctx = static_cast<HipContext&>(base);
    const AttnGeometry geometry = backend::attn_geometry_of(p);
    const AttnTensors tensors = backend::attn_tensors_of(o);
    if (p.kind == backend::OpKind::FlashAttn) return runner_.flash(ctx, geometry, tensors, o.ptr[4]);
    return runner_.veda_sparse(ctx, geometry, tensors, o.ptr[4]);
  }

 private:
  static std::string describe(const backend::OpProblem& p) { return backend::describe_op(p); }

  // The number of buffers the operation takes, and the rules the kernels add to the ABI's (bf16 tensors, int32 tables,
  // heads of 128 (the dense forward also heads of 64, where the plugin has the kernel), a geometry the launches can address).
  static zethus::Result<std::size_t> plan(const backend::OpProblem& p) {
    if (!backend::op_is_attention(p.kind)) {
      return make_error(Errc::Unsupported, strf("%s is not an attention operation", describe(p).c_str()));
    }
    if (p.dtype != DType::BF16) {
      return make_error(Errc::Unsupported, strf("the HIP attention kernels are written for bf16 tensors; %s is not one of them (%s)",
                                                dtype_name(p.dtype), describe(p).c_str()));
    }
    if (p.kind == backend::OpKind::VedaSparseAttn && p.aux_dtype != DType::I32) {
      return make_error(Errc::Unsupported, strf("VEDA_SPARSE_ATTN reads I32 selection tables; %s is not one of them (%s)",
                                                dtype_name(p.aux_dtype), describe(p).c_str()));
    }
    const bool narrow_flash = kFlashNarrowBuilt && p.kind == backend::OpKind::FlashAttn && p.head_dim == backend::kAttnFlashNarrowHeadDim;
    if (p.head_dim != backend::kAttnHeadDim && !narrow_flash) {
      return make_error(Errc::Unsupported, strf("the HIP attention kernels are written for heads of %lld; head_dim %lld is not (%s)",
                                                static_cast<long long>(backend::kAttnHeadDim), static_cast<long long>(p.head_dim),
                                                describe(p).c_str()));
    }
    const AttnGeometry geometry = backend::attn_geometry_of(p);
    if (Status checked = backend::attn_geometry_check(geometry, narrow_flash); !checked.ok()) return std::move(checked).take_error();
    if (Status ranges = kernel_ranges(geometry); !ranges.ok()) return std::move(ranges).take_error();
    return p.kind == backend::OpKind::FlashAttn ? std::size_t{5} : std::size_t{8};
  }

  HipAttnRunner runner_;
};

// The plugin's one operation runner: the attention operations of ABI 1.4 first, everything else to the runner the
// operation code object backs.
class HipOpRunnerWithAttention final : public backend::OpRunner {
 public:
  explicit HipOpRunnerWithAttention(std::unique_ptr<backend::OpRunner> ops) : ops_(std::move(ops)) {}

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
  HipAttentionOpRunner attention_;
};

}  // namespace

Status HipAttnRunner::veda_sparse(HipContext& ctx, const AttnGeometry& g, const AttnTensors& t, void* vt_scratch) {
  if (Status checked = check_call(g, t, vt_scratch, false); !checked.ok()) return checked;
  if (g.batch != 1 || backend::attn_key_rows(g) != g.query_rows) {
    return make_error(Errc::Unsupported, "attention: the Veda forward is self attention over one sequence");
  }
  if (t.index == nullptr || t.count == nullptr || t.valid == nullptr) {
    return make_error(Errc::InvalidArgument, "attention: the Veda selection table pointer is null");
  }

  auto transpose = ctx.kernel(attn_device_images(), "zethus_veda_v_transpose_bf16");
  if (!transpose) return std::move(transpose).take_error();
  auto forward = ctx.kernel(attn_device_images(), "zethus_veda_fwd_bf16");
  if (!forward) return std::move(forward).take_error();

  const std::int64_t rows = g.query_rows;
  const int heads = static_cast<int>(g.heads);
  const int tiles = static_cast<int>(g.query_tiles);
  const int rows_i = static_cast<int>(rows);
  const int head_group = static_cast<int>(g.head_group);
  const std::int64_t slot_stride = g.slot_stride;
  const std::int64_t index_head_stride = g.index_head_stride;
  const std::int64_t index_query_stride = g.index_query_stride;
  const float scale = g.scale_log2e;
  const auto* v = static_cast<const std::uint16_t*>(t.v);
  auto* scratch = static_cast<std::uint16_t*>(vt_scratch);
  const auto* q = static_cast<const std::uint16_t*>(t.q);
  const auto* k = static_cast<const std::uint16_t*>(t.k);
  auto* out = static_cast<std::uint16_t*>(t.out);
  const auto* index = static_cast<const std::int32_t*>(t.index);
  const auto* count = static_cast<const std::int32_t*>(t.count);
  const auto* valid = static_cast<const std::int32_t*>(t.valid);
  const std::int64_t v_head_stride = backend::kAttnHeadDim;

  if (Status queued = enqueue(ctx, transpose.value(), attn::veda_transpose_plan(rows, g.heads), v, scratch, heads, rows_i, rows_i,
                              slot_stride, v_head_stride);
      !queued.ok()) {
    return queued;
  }
  return enqueue(ctx, forward.value(), attn::veda_forward_plan(g.query_tiles, g.heads), q, k, scratch, out, index, count, valid, heads,
                 tiles, rows_i, head_group, slot_stride, index_head_stride, index_query_stride, scale);
}

Status HipAttnRunner::flash(HipContext& ctx, const AttnGeometry& g, const AttnTensors& t, void* vt_scratch) {
  if (Status checked = check_call(g, t, vt_scratch, true); !checked.ok()) return checked;

  // Heads of 64 run the same kernels at half the width (flash_rdna4.hip, entry points named _d64); the strides and the scratch are in the width's own elements.
  const bool narrow = g.head_dim == backend::kAttnFlashNarrowHeadDim;
  auto transpose = ctx.kernel(attn_device_images(), narrow ? "zethus_flash_v_transpose_d64_bf16" : "zethus_flash_v_transpose_bf16");
  if (!transpose) return std::move(transpose).take_error();
  auto forward = ctx.kernel(attn_device_images(), narrow ? "zethus_flash_fwd_d64_bf16" : "zethus_flash_fwd_bf16");
  if (!forward) return std::move(forward).take_error();

  const std::int64_t query_rows = g.query_rows;
  const std::int64_t key_rows = backend::attn_key_rows(g);
  const int heads = static_cast<int>(g.heads);
  const int query_rows_i = static_cast<int>(query_rows);
  const int key_rows_i = static_cast<int>(key_rows);
  const int key_rows_pad = static_cast<int>((key_rows + 63) / 64 * 64);
  const int head_group = static_cast<int>(g.head_group);
  const std::int64_t row_stride = g.slot_stride;
  const std::int64_t head_stride = g.head_dim;
  const std::int64_t query_batch_stride = query_rows * row_stride;  // sequence b starts at row b * query_rows
  const std::int64_t key_batch_stride = key_rows * row_stride;
  const float scale = g.scale_log2e;
  const auto* v = static_cast<const std::uint16_t*>(t.v);
  auto* scratch = static_cast<std::uint16_t*>(vt_scratch);
  const auto* q = static_cast<const std::uint16_t*>(t.q);
  const auto* k = static_cast<const std::uint16_t*>(t.k);
  auto* out = static_cast<std::uint16_t*>(t.out);

  if (Status queued = enqueue(ctx, transpose.value(), attn::flash_transpose_plan(key_rows, g.heads, g.batch), v, scratch, heads,
                              key_rows_i, key_rows_pad, key_batch_stride, row_stride, head_stride);
      !queued.ok()) {
    return queued;
  }
  return enqueue(ctx, forward.value(), attn::flash_forward_plan(g.query_tiles, g.heads, g.batch, g.head_dim), q, k, scratch, out, heads,
                 query_rows_i, key_rows_i, key_rows_pad, head_group, query_batch_stride, row_stride, head_stride, key_batch_stride,
                 row_stride, head_stride, query_batch_stride, row_stride, head_stride, scale);
}

std::unique_ptr<backend::OpRunner> make_hip_op_runner_with_attention() {
  return std::make_unique<HipOpRunnerWithAttention>(make_hip_op_runner());
}

}  // namespace zethus::hip
