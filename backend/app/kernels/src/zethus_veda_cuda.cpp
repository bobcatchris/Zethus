// The CUDA runner of the Veda tile-order operations (ABI 1.5: GATHER_TILES, SCATTER_TILES, TRIP_POOL), of the predictor's scores
// (ABI 1.7: TILE_SCORES) and of VSA's gated return (ABI 1.8: SCATTER_GATED), launched from the plugin's own device image
// zethus_veda_kernels.cu.
//
// One launch per operation, no host synchronisation: the work is enqueued on the context's stream, as every other runner in this
// plugin does, so a failure of the work itself is reported by the next synchronize or download. TILE_SCORES is the exception it has
// to make for its own scratch: see tile_scores below.
//
// PROVENANCE. A CUDA port of zethus_veda_hip.cpp, as separate code (the HIP and CUDA plugins share the ABI and the host reference
// they are judged against, and nothing else). What differs is what NVIDIA needs: the copy kernels are told a copy width computed from
// the addresses and strides the call really has (a 16-byte access must be 16-byte aligned on this hardware, and the ABI only promises
// element alignment), and the launch plans live here instead of in a shared header.
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>

#include "zethus/backend/attn.hpp"
#include "zethus/backend/ops.hpp"
#include "zethus/cuda/cuda_context.hpp"
#include "zethus/cuda/runners.hpp"
#include "zethus/cuda/veda.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::cuda {
namespace {

using backend::OpKind;
using backend::OpOperands;
using backend::OpProblem;
using backend::TileOrderGeometry;

// ---------------------------------------------------------------------------------------------- the image's launch contract
// The block sizes the kernels in zethus_veda_kernels.cu are written for. The kernels take no dynamic shared memory; the tile-score
// kernels declare their shared tiles statically, so a launch of them passes zero shared bytes.
constexpr std::uint32_t kCopyThreads = 256;       // gather / scatter / scatter-gated: a block per slot
constexpr std::uint32_t kTileScoreThreads = 256;  // TILE_SCORES' rotate and hat kernels
constexpr std::uint32_t kHeadDimWidth = 128;      // the predictor's head_dim; also the TRIP_POOL and score kernels' block size
constexpr std::uint32_t kFeatureWidth = 384;      // the width TRIP_POOL writes, and TILE_SCORES' cols
constexpr std::uint32_t kOutputChunks = 4;        // the hat kernel: 128 outputs in four chunks of 32, one per blockIdx.y

struct LaunchPlan {
  std::uint32_t blocks_x{1};
  std::uint32_t blocks_y{1};
  std::uint32_t threads{kCopyThreads};
};

// The bytes of scratch a TILE_SCORES call needs, summed over both sides: the rotated operands as bf16 (the exact part, computed once
// instead of once per output chunk) and the two hats as float32. 2560 bytes per row, so heads * tiles * 2560 in all (16.4 MiB at the
// production 56 x 120 tile count).
constexpr std::uint64_t tile_scores_scratch(std::int64_t heads, std::int64_t tiles) noexcept {
  const std::uint64_t rows = static_cast<std::uint64_t>(heads) * static_cast<std::uint64_t>(tiles);
  return rows * (2ull * kFeatureWidth * 2ull + 2ull * kHeadDimWidth * 4ull);
}

// Every argument a kernel takes is passed by value; the launch API wants the address of each.
template <class... Args>
Status enqueue(CudaContext& ctx, CUfunction function, const LaunchPlan& plan, Args... args) {
  void* params[] = {static_cast<void*>(&args)...};
  return ctx.launch(function, plan.blocks_x, plan.blocks_y, 1, plan.threads, 0, params);
}

// The widest access (16, 4 or 2 bytes) every address a copy kernel forms is aligned to. A copy kernel touches
// base_a + i * stride_a + head_first * 128 elements and base_b + j * stride_b elements, in whole rows of heads * 128 elements; with
// both bases, both strides and the head offset multiples of the width, every one of those addresses is.
int copy_width(const void* a, const void* b, std::int64_t stride_a, std::int64_t stride_b, std::int64_t head_first) noexcept {
  const auto aligned_to = [&](std::uint64_t bytes) {
    return reinterpret_cast<std::uintptr_t>(a) % bytes == 0 && reinterpret_cast<std::uintptr_t>(b) % bytes == 0 &&
           static_cast<std::uint64_t>(stride_a) * 2 % bytes == 0 && static_cast<std::uint64_t>(stride_b) * 2 % bytes == 0 &&
           static_cast<std::uint64_t>(head_first) * 256 % bytes == 0;
  };
  if (aligned_to(16)) return 16;
  if (aligned_to(4)) return 4;
  return 2;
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
  // The kernels walk rows with 64-bit offsets, but a grid dimension past 65535 on y or z is not allowed on this hardware: only
  // blocks_y is used, for TRIP_POOL's head count and the hat kernel's chunk count.
  if (p.kind == OpKind::TripPool && p.heads > 65535) {
    return make_error(Errc::Unsupported, strf("veda tiles: TRIP_POOL launches a block row per head and a grid's y extent is at most 65535 (%s)",
                                              backend::describe_op(p).c_str()));
  }
  return {};
}

// The plugin's ABI 1.5 operation runner.
class CudaVedaOpRunner final : public backend::OpRunner {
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
    auto& ctx = static_cast<CudaContext&>(base);
    if (p.kind == OpKind::GatherTiles) return runner_.gather(ctx, p.tiles, p.heads, o.ptr[0], o.ptr[1], o.ptr[2]);
    if (p.kind == OpKind::ScatterTiles) return runner_.scatter(ctx, p.rows, p.tiles, p.heads, o.ptr[0], o.ptr[1], o.ptr[2]);
    if (p.kind == OpKind::ScatterGated) {
      return runner_.scatter_gated(ctx, p.rows, p.tiles, p.heads, o.ptr[0], o.ptr[1], o.ptr[2], o.ptr[3], o.ptr[4]);
    }
    if (p.kind == OpKind::TileScores) {
      // The ABI's validation put the tile count in veda_video_tiles and the rotation group in scalar; 64 rotates, 0 is
      // a bundle whose predictor is not rotated, and nothing else reaches here.
      return runner_.tile_scores(ctx, p.heads, p.tiles.video_tiles, p.scalar != 0.0f, o.ptr[0], o.ptr[1], o.ptr[2], o.ptr[3], o.ptr[4]);
    }
    return runner_.trip_pool(ctx, p.tiles, p.heads, o.ptr[0], o.ptr[1], o.ptr[2]);
  }

 private:
  // The number of buffers, and the rules the kernels add to the ABI's.
  static zethus::Result<std::size_t> plan(const OpProblem& p) {
    if (!backend::op_is_veda_tiles(p.kind) && p.kind != OpKind::TileScores) {
      return make_error(Errc::Unsupported, strf("%s is not a tile-order operation", backend::describe_op(p).c_str()));
    }
    if (p.kind == OpKind::TileScores) {
      // The features TRIP_POOL wrote are float32 and so are the scores; only the projections are bf16, and the kernel
      // reads them as such. 384 is the width TRIP_POOL writes, so the pair is the pipeline's own.
      if (p.dtype != DType::F32 || p.head_dim != backend::kAttnHeadDim || static_cast<std::int64_t>(p.cols) != static_cast<std::int64_t>(kFeatureWidth)) {
        return make_error(Errc::Unsupported, strf("the CUDA tile-score kernels take float32 features and scores of 128-wide heads and 384 columns (%s)",
                                                  backend::describe_op(p).c_str()));
      }
      constexpr std::int64_t kIntMax = std::numeric_limits<std::int32_t>::max();
      const std::int64_t rows = p.heads * p.tiles.video_tiles;
      if (p.heads > kIntMax || p.tiles.video_tiles > kIntMax || rows > kIntMax || p.heads > 65535) {
        return make_error(Errc::Unsupported, strf("tile scores: %s does not fit the kernels' launch fields (%s)", backend::op_kind_name(p.kind),
                                                  backend::describe_op(p).c_str()));
      }
      return std::size_t{5};
    }
    if (p.dtype != DType::BF16 || p.aux_dtype != DType::I32 || p.head_dim != backend::kAttnHeadDim) {
      return make_error(Errc::Unsupported, strf("the CUDA tile-order kernels take bf16 tensors, I32 tables and 128-wide heads (%s)",
                                                backend::describe_op(p).c_str()));
    }
    if (Status checked = ranges(p); !checked.ok()) return std::move(checked).take_error();
    // SCATTER_GATED (ABI 1.8) adds the coarse branch and the gate to SCATTER_TILES' three buffers.
    if (p.kind == OpKind::ScatterGated) return std::size_t{5};
    return std::size_t{3};
  }

  CudaVedaRunner runner_;
};

// The plugin's runner for these kinds, in front of whatever runner it wraps: the ABI 1.5 tile-order operations and ABI 1.7's
// TILE_SCORES first (all of them ride on the same device image), then the wrapped runner (the attention operations of ABI 1.4 and the
// operation image's runner).
class CudaVedaOpRunnerWithAttention final : public backend::OpRunner {
 public:
  explicit CudaVedaOpRunnerWithAttention(std::unique_ptr<backend::OpRunner> ops) : ops_(std::move(ops)) {}

  Status supports(const OpProblem& p) const override {
    if (claims(p.kind)) return veda_.supports(p);
    return ops_->supports(p);
  }

  Status run(backend::DeviceContext& base, const OpProblem& p, const OpOperands& o) override {
    if (claims(p.kind)) return veda_.run(base, p, o);
    return ops_->run(base, p, o);
  }

 private:
  // SCATTER_GATED (ABI 1.8) rides the same device image: the kernel is in zethus_veda_kernels.cu beside the tile-order ones, and it
  // is a tile-order operation for the kit's validation, so this runner takes it before the wrapped runner is asked (the kind is
  // tested here by the group it belongs to rather than by name).
  static bool claims(OpKind kind) noexcept { return backend::op_is_veda_tiles(kind) || kind == OpKind::TileScores; }

  std::unique_ptr<backend::OpRunner> ops_;
  CudaVedaOpRunner veda_;
};

}  // namespace

Status CudaVedaRunner::gather(CudaContext& ctx, const TileOrderGeometry& g, std::int64_t heads, const void* perm, const void* x, void* out) {
  if (perm == nullptr || x == nullptr || out == nullptr) return make_error(Errc::InvalidArgument, "veda tiles: a pointer is null");
  auto kernel = ctx.kernel(veda_device_images(), "zethus_gather_tiles_bf16");
  if (!kernel) return std::move(kernel).take_error();
  const int slots = static_cast<int>(g.slots);
  const int heads_i = static_cast<int>(heads);
  const int head_first = static_cast<int>(g.head_first);
  const int width = copy_width(x, out, g.row_stride, g.out_stride, g.head_first);
  return enqueue(ctx, kernel.value(), LaunchPlan{static_cast<std::uint32_t>(g.slots), 1u, kCopyThreads},
                 static_cast<const std::int32_t*>(perm), static_cast<const std::uint16_t*>(x), static_cast<std::uint16_t*>(out), slots, heads_i,
                 head_first, g.row_stride, g.out_stride, width);
}

Status CudaVedaRunner::scatter(CudaContext& ctx, std::int64_t rows, const TileOrderGeometry& g, std::int64_t heads, const void* perm,
                               const void* tiled, void* out) {
  if (perm == nullptr || tiled == nullptr || out == nullptr) return make_error(Errc::InvalidArgument, "veda tiles: a pointer is null");
  auto kernel = ctx.kernel(veda_device_images(), "zethus_scatter_tiles_bf16");
  if (!kernel) return std::move(kernel).take_error();
  const int rows_i = static_cast<int>(rows);
  const int slots = static_cast<int>(g.slots);
  const int heads_i = static_cast<int>(heads);
  const int head_first = static_cast<int>(g.head_first);
  const int width = copy_width(tiled, out, g.out_stride, g.row_stride, g.head_first);
  return enqueue(ctx, kernel.value(), LaunchPlan{static_cast<std::uint32_t>(g.slots), 1u, kCopyThreads},
                 static_cast<const std::int32_t*>(perm), static_cast<const std::uint16_t*>(tiled), static_cast<std::uint16_t*>(out), rows_i, slots,
                 heads_i, head_first, g.row_stride, g.out_stride, width);
}

Status CudaVedaRunner::scatter_gated(CudaContext& ctx, std::int64_t rows, const TileOrderGeometry& g, std::int64_t heads, const void* perm,
                                     const void* tiled, const void* coarse, const void* gate, void* out) {
  if (perm == nullptr || tiled == nullptr || coarse == nullptr || gate == nullptr || out == nullptr) {
    return make_error(Errc::InvalidArgument, "veda tiles: a pointer is null");
  }
  auto kernel = ctx.kernel(veda_device_images(), "zethus_scatter_gated_bf16");
  if (!kernel) return std::move(kernel).take_error();
  const int rows_i = static_cast<int>(rows);
  const int slots = static_cast<int>(g.slots);
  const int heads_i = static_cast<int>(heads);
  const int head_first = static_cast<int>(g.head_first);
  return enqueue(ctx, kernel.value(), LaunchPlan{static_cast<std::uint32_t>(g.slots), 1u, kCopyThreads},
                 static_cast<const std::int32_t*>(perm), static_cast<const std::uint16_t*>(tiled), static_cast<const float*>(coarse),
                 static_cast<const std::uint16_t*>(gate), static_cast<std::uint16_t*>(out), rows_i, slots, heads_i, head_first, g.row_stride,
                 g.out_stride);
}

Status CudaVedaRunner::trip_pool(CudaContext& ctx, const TileOrderGeometry& g, std::int64_t heads, const void* tiles, const void* valid,
                                 void* out) {
  if (tiles == nullptr || valid == nullptr || out == nullptr) return make_error(Errc::InvalidArgument, "veda tiles: a pointer is null");
  auto kernel = ctx.kernel(veda_device_images(), "zethus_trip_pool_bf16");
  if (!kernel) return std::move(kernel).take_error();
  const int heads_i = static_cast<int>(heads);
  const int video_tiles = static_cast<int>(g.video_tiles);
  return enqueue(ctx, kernel.value(), LaunchPlan{static_cast<std::uint32_t>(g.video_tiles), static_cast<std::uint32_t>(heads), kHeadDimWidth},
                 static_cast<const std::uint16_t*>(tiles), static_cast<const std::int32_t*>(valid), static_cast<float*>(out), heads_i,
                 video_tiles, g.out_stride);
}

// TILE_SCORES (ABI 1.7): the predictor's scores, in five launches.
//
// The five buffers of the call are not enough to hold what the score stage multiplies: q_hat and k_hat are a whole tensor of
// intermediates (2 * heads * tiles * 128 float32) and the ABI names no scratch buffer for this kind the way VEDA_SPARSE_ATTN names
// vt_scratch. So the plugin allocates its own for the call and releases it after the launches are queued. That is the one place this
// operation touches the device synchronously (a release waits for the work already queued on the device), which is why it is written
// here rather than hidden: a runner that would rather keep the stream clean should ask for the ABI to name the scratch, not paper over it.
Status CudaVedaRunner::tile_scores(CudaContext& ctx, std::int64_t heads, std::int64_t tiles, bool rotate, const void* features_q,
                                   const void* features_k, const void* wq, const void* wk, void* scores) {
  if (features_q == nullptr || features_k == nullptr || wq == nullptr || wk == nullptr || scores == nullptr) {
    return make_error(Errc::InvalidArgument, "tile scores: a pointer is null");
  }
  auto rotate_kernel = ctx.kernel(veda_device_images(), "zethus_veda_tile_rotate_f32");
  if (!rotate_kernel) return std::move(rotate_kernel).take_error();
  auto hat_kernel = ctx.kernel(veda_device_images(), "zethus_veda_tile_hat_f32");
  if (!hat_kernel) return std::move(hat_kernel).take_error();
  auto scores_kernel = ctx.kernel(veda_device_images(), "zethus_veda_tile_scores_f32");
  if (!scores_kernel) return std::move(scores_kernel).take_error();

  const std::int64_t rows = heads * tiles;
  auto scratch = ctx.allocate(tile_scores_scratch(heads, tiles));
  if (!scratch) return std::move(scratch).take_error();
  void* handle = scratch.value();
  char* base = static_cast<char*>(handle);
  const std::uint64_t operand_bytes = static_cast<std::uint64_t>(rows) * kFeatureWidth * 2ull;
  std::uint16_t* operand_q = reinterpret_cast<std::uint16_t*>(base);
  std::uint16_t* operand_k = reinterpret_cast<std::uint16_t*>(base + operand_bytes);
  float* hat_q = reinterpret_cast<float*>(base + 2ull * operand_bytes);
  float* hat_k = hat_q + rows * static_cast<std::int64_t>(kHeadDimWidth);

  const int rows_i = static_cast<int>(rows);
  const int heads_i = static_cast<int>(heads);
  const int tiles_i = static_cast<int>(tiles);
  const int group = rotate ? 64 : 0;
  const float divisor = static_cast<float>(std::sqrt(128.0));

  const LaunchPlan rotate_plan{static_cast<std::uint32_t>(rows), 1u, kTileScoreThreads};
  const LaunchPlan hat_plan{static_cast<std::uint32_t>(heads), kOutputChunks, kTileScoreThreads};
  const LaunchPlan scores_plan{static_cast<std::uint32_t>(tiles), static_cast<std::uint32_t>(heads), kHeadDimWidth};

  auto abort = [&ctx, handle](Status failed) -> Status {
    (void)ctx.release(handle);  // the work already queued writes through it, but the call is failing anyway
    return failed;
  };

  Status staged = enqueue(ctx, rotate_kernel.value(), rotate_plan, static_cast<const float*>(features_q), operand_q, rows_i, group);
  if (!staged.ok()) return abort(std::move(staged));
  staged = enqueue(ctx, rotate_kernel.value(), rotate_plan, static_cast<const float*>(features_k), operand_k, rows_i, group);
  if (!staged.ok()) return abort(std::move(staged));
  staged = enqueue(ctx, hat_kernel.value(), hat_plan, operand_q, static_cast<const std::uint16_t*>(wq), static_cast<const float*>(features_q),
                   hat_q, heads_i, tiles_i);
  if (!staged.ok()) return abort(std::move(staged));
  staged = enqueue(ctx, hat_kernel.value(), hat_plan, operand_k, static_cast<const std::uint16_t*>(wk), static_cast<const float*>(features_k),
                   hat_k, heads_i, tiles_i);
  if (!staged.ok()) return abort(std::move(staged));
  staged = enqueue(ctx, scores_kernel.value(), scores_plan, hat_q, hat_k, static_cast<float*>(scores), heads_i, tiles_i, divisor);
  if (!staged.ok()) return abort(std::move(staged));
  return ctx.release(handle);
}

std::unique_ptr<backend::OpRunner> make_cuda_op_runner_all() {
  return make_cuda_op_runner_with_nvfp4_gemm(std::make_unique<CudaVedaOpRunnerWithAttention>(make_cuda_op_runner_with_attention()));
}

}  // namespace zethus::cuda
