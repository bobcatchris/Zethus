// The attention geometry contract: what both kernels may be asked to do, checked once here so the host reference,
// the HIP runner and the tests refuse the same problems with the same words.
#include "zethus/backend/attn.hpp"

#include <cmath>

#include "zethus/runtime/strutil.hpp"

namespace zethus::backend {
namespace {

// 32-bit indexing is what the kernels use for tile slots and rows.
constexpr std::int64_t kAttnInt32Limit = std::int64_t{1} << 31;

}  // namespace

float attn_default_scale_log2e() noexcept {
  return static_cast<float>(1.4426950408889634 / std::sqrt(static_cast<double>(kAttnHeadDim)));
}

Status attn_geometry_check(const AttnGeometry& g) {
  if (g.heads <= 0) return make_error(Errc::InvalidArgument, strf("attention: heads is %lld", static_cast<long long>(g.heads)));
  if (g.query_tiles <= 0) {
    return make_error(Errc::InvalidArgument, strf("attention: query_tiles is %lld", static_cast<long long>(g.query_tiles)));
  }
  if (g.query_tiles > kAttnInt32Limit / kAttnTile) {
    return make_error(Errc::Unsupported, strf("attention: %lld query tiles is more than the kernels' 32-bit slot index holds",
                                              static_cast<long long>(g.query_tiles)));
  }
  if (g.slot_stride < g.heads * kAttnHeadDim) {
    return make_error(Errc::InvalidArgument,
                      strf("attention: the slot stride is %lld elements, less than one row of %lld heads x %lld",
                           static_cast<long long>(g.slot_stride), static_cast<long long>(g.heads),
                           static_cast<long long>(kAttnHeadDim)));
  }
  if (g.index_head_stride < g.query_tiles) {
    return make_error(Errc::InvalidArgument,
                      strf("attention: the index head stride is %lld, less than the %lld query tiles of a row",
                           static_cast<long long>(g.index_head_stride), static_cast<long long>(g.query_tiles)));
  }
  if (g.index_query_stride < 1) {
    return make_error(Errc::InvalidArgument,
                      strf("attention: the index query stride is %lld", static_cast<long long>(g.index_query_stride)));
  }
  if (g.head_group < 1) {
    return make_error(Errc::InvalidArgument, strf("attention: the head group is %d", static_cast<int>(g.head_group)));
  }
  if (!std::isfinite(g.scale_log2e)) {
    return make_error(Errc::InvalidArgument, "attention: the softmax scale is not finite");
  }
  return {};
}

}  // namespace zethus::backend
