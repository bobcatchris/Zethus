// The attention geometry contract: what both kernels may be asked to do, checked once here so the host reference,
// the HIP runner and the tests refuse the same problems with the same words.
#include "zethus/backend/attn.hpp"

#include <cmath>

#include "zethus/runtime/strutil.hpp"

namespace zethus::backend {
namespace {

// 32-bit indexing is what the kernels use for rows, tiles and the launch grid.
constexpr std::int64_t kAttnInt32Limit = std::int64_t{1} << 31;

}  // namespace

float attn_scale_log2e(std::int64_t head_dim) noexcept {
  return static_cast<float>(1.4426950408889634 / std::sqrt(static_cast<double>(head_dim)));
}

float attn_default_scale_log2e() noexcept { return attn_scale_log2e(kAttnHeadDim); }

Status attn_geometry_check(const AttnGeometry& g, bool narrow_heads_ok) {
  if (g.heads <= 0) return make_error(Errc::InvalidArgument, strf("attention: heads is %lld", static_cast<long long>(g.heads)));
  if (g.query_rows <= 0) {
    return make_error(Errc::InvalidArgument, strf("attention: query_rows is %lld", static_cast<long long>(g.query_rows)));
  }
  if (g.batch < 1) return make_error(Errc::InvalidArgument, strf("attention: batch is %lld", static_cast<long long>(g.batch)));
  if (attn_key_rows(g) < 1) {
    return make_error(Errc::InvalidArgument, strf("attention: key_rows is %lld", static_cast<long long>(attn_key_rows(g))));
  }
  if (g.query_tiles != (g.query_rows + kAttnTile - 1) / kAttnTile) {
    return make_error(Errc::InvalidArgument,
                      strf("attention: %lld query rows is %lld tiles of 128, not the %lld the geometry declares",
                           static_cast<long long>(g.query_rows), static_cast<long long>((g.query_rows + kAttnTile - 1) / kAttnTile),
                           static_cast<long long>(g.query_tiles)));
  }
  if (g.query_tiles > kAttnMaxTiles) {
    return make_error(Errc::Unsupported, strf("attention: %lld query tiles is more than the %lld the Veda list holds",
                                              static_cast<long long>(g.query_tiles), static_cast<long long>(kAttnMaxTiles)));
  }
  if (g.query_rows > kAttnInt32Limit || g.batch > kAttnInt32Limit / g.query_rows) {
    return make_error(Errc::Unsupported, strf("attention: %lld rows of %lld sequences does not fit the kernels' 32-bit rows",
                                              static_cast<long long>(g.query_rows), static_cast<long long>(g.batch)));
  }
  if (g.head_dim != kAttnHeadDim && !(narrow_heads_ok && g.head_dim == kAttnFlashNarrowHeadDim)) {
    return make_error(Errc::Unsupported, strf("attention: the kernels are written for heads of %lld%s; head_dim %lld is not", static_cast<long long>(kAttnHeadDim),
                                              narrow_heads_ok ? strf(" or %lld", static_cast<long long>(kAttnFlashNarrowHeadDim)).c_str() : "",
                                              static_cast<long long>(g.head_dim)));
  }
  if (g.slot_stride < g.heads * g.head_dim) {
    return make_error(Errc::InvalidArgument,
                      strf("attention: the row stride is %lld elements, less than one row of %lld heads x %lld",
                           static_cast<long long>(g.slot_stride), static_cast<long long>(g.heads),
                           static_cast<long long>(g.head_dim)));
  }
  if (g.index_head_stride < 0 || g.index_query_stride < 0) {
    return make_error(Errc::InvalidArgument,
                      strf("attention: the selection strides are negative (%lld, %lld)", static_cast<long long>(g.index_head_stride),
                           static_cast<long long>(g.index_query_stride)));
  }
  if (g.head_group < 1) {
    return make_error(Errc::InvalidArgument, strf("attention: the head group is %d", static_cast<int>(g.head_group)));
  }
  if (!std::isfinite(g.scale_log2e)) {
    return make_error(Errc::InvalidArgument, "attention: the softmax scale is not finite");
  }
  if (g.scale_log2e <= 0.0f) {
    return make_error(Errc::InvalidArgument, strf("attention: the softmax scale is %g, it must be above 0", g.scale_log2e));
  }
  return {};
}

}  // namespace zethus::backend
