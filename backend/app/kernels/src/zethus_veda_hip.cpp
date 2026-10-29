// The HIP runner of the Veda tile-order operations (ABI 1.5: GATHER_TILES, SCATTER_TILES, TRIP_POOL), launched from
// the plugin's own code object zethus_veda_<arch>.co.
//
// One launch per operation, no host synchronisation: the work is enqueued on the context's stream, as every other
// runner in this plugin does, so a failure of the work itself is reported by the next synchronize or download.
#include <cstdint>
#include <limits>
#include <memory>

#include "zethus/backend/attn.hpp"
#include "zethus/backend/ops.hpp"
#include "zethus/hip/hip_context.hpp"
#include "zethus/hip/runners.hpp"
#include "zethus/hip/veda.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zethus_veda_args.h"

namespace zethus::hip {
namespace {

using backend::OpKind;
using backend::OpOperands;
using backend::OpProblem;
using backend::TileOrderGeometry;

// Every argument a kernel takes is passed by value; the launch API wants the address of each.
template <class... Args>
Status enqueue(HipContext& ctx, hipFunction_t function, const veda::LaunchPlan& plan, Args... args) {
  void* params[] = {static_cast<void*>(&args)...};
  return ctx.launch(function, plan.blocks_x, plan.blocks_y, 1, plan.threads, 0, params);
}

Status ranges(const OpProblem& p) {
  constexpr std::int64_t kIntMax = std::numeric_limits<std::int32_t>::max();
  const std::uint32_t kLaunchMax = std::numeric_limits<std::uint32_t>::max();
  const TileOrderGeometry& g = p.tiles;
  if (g.slots > kIntMax || p.heads > kIntMax || p.rows > kIntMax || g.slots > kLaunchMax || p.heads > kLaunchMax ||
      g.video_tiles > kLaunchMax) {
    return make_error(Errc::Unsupported, strf("veda tiles: %s does not fit the kernels' 32-bit launch fields (%s)",
                                              backend::op_kind_name(p.kind), backend::describe_op(p).c_str()));
  }
  return {};
}

// The plugin's ABI 1.5 operation runner.
class HipVedaOpRunner final : public backend::OpRunner {
 public:
  Status supports(const OpProblem& p) const override {
    auto planned = plan(p);
    if (!planned) return std::move(planned).take_error();
    return {};
  }

  Status run(backend::DeviceContext& base, const OpProblem& p, const OpOperands& o) override {
    auto planned = plan(p);
    if (!planned) return std::move(planned).take_error();
    if (o.count != planned.value()) {
      return make_error(Errc::Internal, strf("%s: %zu operands were passed, the operation takes %zu", backend::describe_op(p).c_str(),
                                             o.count, planned.value()));
    }
    auto& ctx = static_cast<HipContext&>(base);
    if (p.kind == OpKind::GatherTiles) return runner_.gather(ctx, p.tiles, p.heads, o.ptr[0], o.ptr[1], o.ptr[2]);
    if (p.kind == OpKind::ScatterTiles) return runner_.scatter(ctx, p.rows, p.tiles, p.heads, o.ptr[0], o.ptr[1], o.ptr[2]);
    return runner_.trip_pool(ctx, p.tiles, p.heads, o.ptr[0], o.ptr[1], o.ptr[2]);
  }

 private:
  // The number of buffers, and the rules the kernels add to the ABI's.
  static zethus::Result<std::size_t> plan(const OpProblem& p) {
    if (!backend::op_is_veda_tiles(p.kind)) {
      return make_error(Errc::Unsupported, strf("%s is not a tile-order operation", backend::describe_op(p).c_str()));
    }
    if (p.dtype != DType::BF16 || p.aux_dtype != DType::I32 || p.head_dim != backend::kAttnHeadDim) {
      return make_error(Errc::Unsupported, strf("the HIP tile-order kernels take bf16 tensors, I32 tables and 128-wide heads (%s)",
                                                backend::describe_op(p).c_str()));
    }
    if (Status checked = ranges(p); !checked.ok()) return std::move(checked).take_error();
    return std::size_t{3};
  }

  HipVedaRunner runner_;
};

// The plugin's one operation runner: the ABI 1.5 tile-order operations first, then whatever runner this one wraps (the
// attention operations of ABI 1.4 and the operation code object's runner).
class HipVedaOpRunnerWithAttention final : public backend::OpRunner {
 public:
  explicit HipVedaOpRunnerWithAttention(std::unique_ptr<backend::OpRunner> ops) : ops_(std::move(ops)) {}

  Status supports(const OpProblem& p) const override {
    if (backend::op_is_veda_tiles(p.kind)) return veda_.supports(p);
    return ops_->supports(p);
  }

  Status run(backend::DeviceContext& base, const OpProblem& p, const OpOperands& o) override {
    if (backend::op_is_veda_tiles(p.kind)) return veda_.run(base, p, o);
    return ops_->run(base, p, o);
  }

 private:
  std::unique_ptr<backend::OpRunner> ops_;
  HipVedaOpRunner veda_;
};

}  // namespace

Status HipVedaRunner::gather(HipContext& ctx, const TileOrderGeometry& g, std::int64_t heads, const void* perm, const void* x,
                             void* out) {
  if (perm == nullptr || x == nullptr || out == nullptr) return make_error(Errc::InvalidArgument, "veda tiles: a pointer is null");
  auto kernel = ctx.kernel(veda_device_images(), "zethus_gather_tiles_bf16");
  if (!kernel) return std::move(kernel).take_error();
  const int slots = static_cast<int>(g.slots);
  const int heads_i = static_cast<int>(heads);
  const int head_first = static_cast<int>(g.head_first);
  return enqueue(ctx, kernel.value(), veda::gather_plan(g.slots), static_cast<const std::int32_t*>(perm),
                 static_cast<const std::uint16_t*>(x), static_cast<std::uint16_t*>(out), slots, heads_i, head_first, g.row_stride,
                 g.out_stride);
}

Status HipVedaRunner::scatter(HipContext& ctx, std::int64_t rows, const TileOrderGeometry& g, std::int64_t heads, const void* perm,
                              const void* tiled, void* out) {
  if (perm == nullptr || tiled == nullptr || out == nullptr) return make_error(Errc::InvalidArgument, "veda tiles: a pointer is null");
  auto kernel = ctx.kernel(veda_device_images(), "zethus_scatter_tiles_bf16");
  if (!kernel) return std::move(kernel).take_error();
  const int rows_i = static_cast<int>(rows);
  const int slots = static_cast<int>(g.slots);
  const int heads_i = static_cast<int>(heads);
  const int head_first = static_cast<int>(g.head_first);
  return enqueue(ctx, kernel.value(), veda::scatter_plan(g.slots), static_cast<const std::int32_t*>(perm),
                 static_cast<const std::uint16_t*>(tiled), static_cast<std::uint16_t*>(out), rows_i, slots, heads_i, head_first,
                 g.row_stride, g.out_stride);
}

Status HipVedaRunner::trip_pool(HipContext& ctx, const TileOrderGeometry& g, std::int64_t heads, const void* tiles, const void* valid,
                                void* out) {
  if (tiles == nullptr || valid == nullptr || out == nullptr) return make_error(Errc::InvalidArgument, "veda tiles: a pointer is null");
  auto kernel = ctx.kernel(veda_device_images(), "zethus_trip_pool_bf16");
  if (!kernel) return std::move(kernel).take_error();
  const int heads_i = static_cast<int>(heads);
  const int video_tiles = static_cast<int>(g.video_tiles);
  return enqueue(ctx, kernel.value(), veda::trip_pool_plan(g.video_tiles, heads), static_cast<const std::uint16_t*>(tiles),
                 static_cast<const std::int32_t*>(valid), static_cast<float*>(out), heads_i, video_tiles, g.out_stride);
}

std::unique_ptr<backend::OpRunner> make_hip_op_runner_all() {
  return std::make_unique<HipVedaOpRunnerWithAttention>(make_hip_op_runner_with_attention());
}

}  // namespace zethus::hip
