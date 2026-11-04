// ABI 1.4 descriptor -> attention contract. See attn_bind.hpp.
#include "zethus/backend/attn_bind.hpp"

namespace zethus::backend {

AttnGeometry attn_geometry_of(const OpProblem& p) {
  AttnGeometry g;
  const bool dense = p.kind == OpKind::FlashAttn;
  g.heads = p.heads;
  g.query_rows = p.rows;
  g.query_tiles = (p.rows + kAttnTile - 1) / kAttnTile;
  g.key_rows = dense ? p.attention.key_rows : p.rows;
  g.batch = dense ? p.attention.batch : 1;
  g.slot_stride = p.attention.row_stride;
  g.index_head_stride = p.attention.index_head_stride;
  g.index_query_stride = p.attention.index_query_stride;
  g.scale_log2e = p.scalar;
  g.head_group = p.attention.head_group > 0 ? static_cast<std::int32_t>(p.attention.head_group) : 1;
  g.head_dim = p.head_dim;  // validated: 128, or 64 for the dense forward
  return g;
}

AttnTensors attn_tensors_of(const OpOperands& o) {
  AttnTensors t;
  if (o.count >= 4) {
    t.q = o.ptr[0];
    t.k = o.ptr[1];
    t.v = o.ptr[2];
    t.out = o.ptr[3];
  }
  if (o.count >= 8) {  // the Veda operation's tables follow the scratch buffer
    t.index = o.ptr[5];
    t.count = o.ptr[6];
    t.valid = o.ptr[7];
  }
  return t;
}

std::uint64_t attn_scratch_elements(const OpProblem& p) {
  const AttnGeometry g = attn_geometry_of(p);
  return static_cast<std::uint64_t>(p.kind == OpKind::FlashAttn ? flash_v_transpose_elements(g) : veda_v_transpose_elements(g));
}

}  // namespace zethus::backend
