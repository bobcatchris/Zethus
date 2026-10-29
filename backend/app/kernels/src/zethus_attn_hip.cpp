// The HIP runner of the two attention kernels (native/backends/hip, zethus_attn_entry.hip).
//
// Why this is not an ABI operation runner yet: the attention operations are ABI 1.4 (ZETHUS_OP_VEDA_SPARSE_ATTN and
// ZETHUS_OP_FLASH_ATTN, with the attn_* geometry fields at the end of zethus_op_desc). This file is written against
// the repository's own contract (zethus/backend/attn.hpp), which the ABI 1.4 adapter maps a descriptor onto; the
// kernels, the code object, the embedding, the host reference and the tests do not wait for that header.
//
// One launch per kernel, no host synchronisation: the work is enqueued on the context's stream, as every other
// runner in this plugin does, so a failure of the work itself is reported by the next synchronize or download.
#include <cstdint>
#include <limits>

#include "zethus/backend/attn.hpp"
#include "zethus/hip/attn.hpp"
#include "zethus/hip/hip_context.hpp"
#include "zethus/hip/runners.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zethus_attn_args.h"

namespace zethus::hip {
namespace {

using backend::AttnGeometry;
using backend::AttnTensors;

// Every argument the kernels take is passed by value; the launch API wants the address of each.
template <class... Args>
Status enqueue(HipContext& ctx, hipFunction_t function, const attn::LaunchPlan& plan, Args... args) {
  void* params[] = {static_cast<void*>(&args)...};
  return ctx.launch(function, plan.blocks_x, plan.blocks_y, 1, plan.threads, plan.shared_bytes, params);
}

// The 32-bit fields of the kernels (heads, tiles, strides and the grid) are checked here once, so a geometry the
// kernels cannot index is refused with a message rather than launched with a truncated value.
Status kernel_ranges(const AttnGeometry& g) {
  constexpr std::int64_t kIntMax = std::numeric_limits<std::int32_t>::max();
  if (g.heads > kIntMax || g.query_tiles > kIntMax || g.slot_stride > kIntMax || g.index_head_stride > kIntMax ||
      g.index_query_stride > kIntMax) {
    return make_error(Errc::Unsupported, "attention: a shape or stride does not fit the kernels' 32-bit fields");
  }
  const std::uint64_t blocks = static_cast<std::uint64_t>(g.query_tiles) * static_cast<std::uint64_t>(g.heads);
  if (blocks > std::numeric_limits<std::uint32_t>::max()) {
    return make_error(Errc::Unsupported, strf("attention: %llu blocks is more than one launch may hold",
                                              static_cast<unsigned long long>(blocks)));
  }
  if (backend::attn_slots(g) % 64 != 0) {
    return make_error(Errc::Unsupported, strf("attention: %lld slots is not a whole number of 64-key transpose tiles",
                                              static_cast<long long>(backend::attn_slots(g))));
  }
  return {};
}

Status check_call(const AttnGeometry& g, const AttnTensors& t, const void* vt_scratch) {
  if (Status checked = backend::attn_geometry_check(g); !checked.ok()) return checked;
  if (Status ranges = kernel_ranges(g); !ranges.ok()) return ranges;
  if (t.q == nullptr || t.k == nullptr || t.v == nullptr || t.out == nullptr || t.index == nullptr || t.count == nullptr ||
      t.valid == nullptr) {
    return make_error(Errc::InvalidArgument, "attention: a tensor pointer is null");
  }
  if (vt_scratch == nullptr) return make_error(Errc::InvalidArgument, "attention: the V^T scratch pointer is null");
  return {};
}

}  // namespace

Status HipAttnRunner::veda_sparse(HipContext& ctx, const AttnGeometry& g, const AttnTensors& t, void* vt_scratch) {
  if (Status checked = check_call(g, t, vt_scratch); !checked.ok()) return checked;

  auto transpose = ctx.kernel(attn_device_images(), "zethus_veda_v_transpose_bf16");
  if (!transpose) return std::move(transpose).take_error();
  auto forward = ctx.kernel(attn_device_images(), "zethus_veda_fwd_bf16");
  if (!forward) return std::move(forward).take_error();

  const std::int64_t slots = backend::attn_slots(g);
  const int heads = static_cast<int>(g.heads);
  const int tiles = static_cast<int>(g.query_tiles);
  const int slots_i = static_cast<int>(slots);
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

  if (Status queued = enqueue(ctx, transpose.value(), attn::veda_transpose_plan(slots, g.heads), v, scratch, heads, slots_i, slots_i,
                              slot_stride, v_head_stride);
      !queued.ok()) {
    return queued;
  }
  return enqueue(ctx, forward.value(), attn::veda_forward_plan(g.query_tiles, g.heads), q, k, scratch, out, index, count, valid, heads,
                 tiles, slots_i, head_group, slot_stride, index_head_stride, index_query_stride, scale);
}

Status HipAttnRunner::flash(HipContext& ctx, const AttnGeometry& g, const AttnTensors& t, void* vt_scratch) {
  if (Status checked = check_call(g, t, vt_scratch); !checked.ok()) return checked;

  auto transpose = ctx.kernel(attn_device_images(), "zethus_flash_v_transpose_bf16");
  if (!transpose) return std::move(transpose).take_error();
  auto forward = ctx.kernel(attn_device_images(), "zethus_flash_fwd_bf16");
  if (!forward) return std::move(forward).take_error();

  const std::int64_t slots = backend::attn_slots(g);
  const int heads = static_cast<int>(g.heads);
  const int slots_i = static_cast<int>(slots);
  const int slots_pad = static_cast<int>((slots + 63) / 64 * 64);
  const int head_group = static_cast<int>(g.head_group);
  const std::int64_t slot_stride = g.slot_stride;
  const std::int64_t head_stride = backend::kAttnHeadDim;
  const std::int64_t batch_stride = 0;  // batch 1
  const float scale = g.scale_log2e;
  const auto* v = static_cast<const std::uint16_t*>(t.v);
  auto* scratch = static_cast<std::uint16_t*>(vt_scratch);
  const auto* q = static_cast<const std::uint16_t*>(t.q);
  const auto* k = static_cast<const std::uint16_t*>(t.k);
  auto* out = static_cast<std::uint16_t*>(t.out);

  if (Status queued = enqueue(ctx, transpose.value(), attn::flash_transpose_plan(slots, g.heads), v, scratch, heads, slots_i, slots_pad,
                              batch_stride, slot_stride, head_stride);
      !queued.ok()) {
    return queued;
  }
  // q and k are the same two-dimensional layout as the output here (self attention over one sequence).
  return enqueue(ctx, forward.value(), attn::flash_forward_plan(g.query_tiles, g.heads), q, k, scratch, out, heads, slots_i, slots_i,
                 slots_pad, head_group, batch_stride, slot_stride, head_stride, batch_stride, slot_stride, head_stride, batch_stride,
                 slot_stride, head_stride, scale);
}

}  // namespace zethus::hip
