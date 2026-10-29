// The Veda tile-order operations of the HIP plugin (ABI 1.5): the packed sequence gathered into tile order, scattered
// back, and pooled into the predictor's features. The kernels live in zethus_veda_kernels.hip, compiled into their own
// code object with the permutation the caller's layout builds (zethus/veda/layout.hpp).
#pragma once

#include <cstdint>

#include "zethus/backend/ops.hpp"
#include "zethus/hip/hip_context.hpp"

namespace zethus::hip {

class HipVedaRunner final {
 public:
  // GATHER_TILES: perm I32 [slots], x bf16, out bf16. See the ABI for the element mapping.
  Status gather(HipContext& ctx, const backend::TileOrderGeometry& geometry, std::int64_t heads, const void* perm, const void* x,
                void* out);
  // SCATTER_TILES: the inverse; `out` has rows + 1 rows, the spare one receiving the padding.
  Status scatter(HipContext& ctx, std::int64_t rows, const backend::TileOrderGeometry& geometry, std::int64_t heads, const void* perm,
                 const void* tiled, void* out);
  // TRIP_POOL: mean / max / min over the real rows of the leading video tiles, [heads, video tiles, 384] float32.
  Status trip_pool(HipContext& ctx, const backend::TileOrderGeometry& geometry, std::int64_t heads, const void* tiles,
                   const void* valid, void* out);
};

}  // namespace zethus::hip
