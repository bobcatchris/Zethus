// The CUDA plugin's Veda tile-order operations (ABI 1.5: GATHER_TILES, SCATTER_TILES, TRIP_POOL), the predictor's scores
// (ABI 1.7: TILE_SCORES) and VSA's gated return (ABI 1.8: SCATTER_GATED), launched from their own device image
// (zethus_veda_kernels.cu) with the permutation the caller's layout builds (zethus/veda/layout.hpp).
//
// Separate code from the HIP plugin's runner of the same name on purpose: the two plugins share the ABI and the host
// reference both are judged against, and nothing else.
#pragma once

#include <cstdint>

#include "zethus/backend/ops.hpp"
#include "zethus/cuda/cuda_context.hpp"

namespace zethus::cuda {

class CudaVedaRunner final {
 public:
  // GATHER_TILES: perm I32 [slots], x bf16, out bf16. See the ABI for the element mapping.
  Status gather(CudaContext& ctx, const backend::TileOrderGeometry& geometry, std::int64_t heads, const void* perm, const void* x,
                void* out);
  // SCATTER_TILES: the inverse; `out` has rows + 1 rows, the spare one receiving the padding.
  Status scatter(CudaContext& ctx, std::int64_t rows, const backend::TileOrderGeometry& geometry, std::int64_t heads, const void* perm,
                 const void* tiled, void* out);
  // SCATTER_GATED (ABI 1.8): SCATTER_TILES with VSA's coarse branch folded in, out[r] = bf16(fma(coarse, gate, fine)).
  // Held to the bit, so the elementwise form is one fused multiply-add and one rounding, as the host reference is.
  Status scatter_gated(CudaContext& ctx, std::int64_t rows, const backend::TileOrderGeometry& geometry, std::int64_t heads,
                       const void* perm, const void* tiled, const void* coarse, const void* gate, void* out);
  // TRIP_POOL: mean / max / min over the real rows of the leading video tiles, [heads, video tiles, 384] float32.
  Status trip_pool(CudaContext& ctx, const backend::TileOrderGeometry& geometry, std::int64_t heads, const void* tiles,
                   const void* valid, void* out);

  // TILE_SCORES (ABI 1.7): the predictor's scores from TRIP_POOL's features and the bf16 projections DEQUANT_INT8
  // writes. `rotate` is what the descriptor's scalar says: rotate the features in groups of 64, or leave them
  // pre-rotated. The hats the score stage multiplies are the plugin's own device memory, not a buffer of the call.
  Status tile_scores(CudaContext& ctx, std::int64_t heads, std::int64_t tiles, bool rotate, const void* features_q,
                     const void* features_k, const void* wq, const void* wk, void* scores);
};

}  // namespace zethus::cuda
