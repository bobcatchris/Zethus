// The bf16 round-to-nearest-even host reference of the two attention kernels. See host_attn.hpp for the model.
#include "zethus/backend/host_attn.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>

#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::backend {
namespace {

constexpr float kNegInf = -std::numeric_limits<float>::infinity();

// The finite initial maximum: a block of fully masked keys must not make (-inf) - (-inf) in the exponent.
constexpr float kInitialMax = -1e30f;

inline std::uint64_t row_base(const AttnGeometry& g, std::int64_t row, std::int64_t head) noexcept {
  return static_cast<std::uint64_t>(row * g.slot_stride + head * g.head_dim);
}

// 2^x rounded to float32. The value is computed in double and rounded once, which is what the golden tool does
// (numpy's exp2 on a double, then the float32 conversion), so both sides round the same number.
inline float exp2_f32(float x) noexcept { return static_cast<float>(std::exp2(static_cast<double>(x))); }

// One 32-key block of a selection: the absolute first key row and how many of its keys are real.
struct Chunk {
  std::int64_t key0{0};
  std::int32_t rows{0};
};

// The chunks a call walks, in the kernels' order: the selection list for the Veda forward, every key row of the
// sequence for the dense one. Key rows are absolute in the tensor (the batch's rows start at b * key_rows).
Status expand_chunks(const AttnGeometry& g, const std::int32_t* index, const std::int32_t* count, const std::int32_t* valid,
                     std::int64_t head, std::int64_t query_tile, std::int64_t batch, bool dense, std::vector<Chunk>& chunks) {
  chunks.clear();
  const std::int64_t base = batch * attn_key_rows(g);
  if (dense) {
    const std::int64_t key_rows = attn_key_rows(g);
    for (std::int64_t tile = 0; tile * kAttnTile < key_rows; ++tile) {
      for (std::int64_t sub = 0; sub < kAttnTile / kAttnBlockN; ++sub) {
        const std::int64_t first = tile * kAttnTile + sub * kAttnBlockN;
        const std::int64_t rows = std::min<std::int64_t>(std::max<std::int64_t>(key_rows - first, 0), kAttnBlockN);
        if (rows > 0) chunks.push_back(Chunk{base + first, static_cast<std::int32_t>(rows)});
      }
    }
    return {};
  }
  const std::int64_t tiles = g.query_tiles;
  const std::int64_t listed = std::min<std::int64_t>(count[head * tiles + query_tile], kAttnMaxKeptTiles);
  const std::int32_t* row = index + head * g.index_head_stride + query_tile * g.index_query_stride;
  for (std::int64_t entry = 0; entry < listed; ++entry) {
    const std::int64_t tile = row[entry];
    if (tile < 0 || tile >= tiles) {
      return make_error(Errc::InvalidArgument,
                        strf("attention: head %lld query tile %lld lists key tile %lld, outside 0..%lld", static_cast<long long>(head),
                             static_cast<long long>(query_tile), static_cast<long long>(tile), static_cast<long long>(tiles - 1)));
    }
    const std::int64_t real = std::clamp<std::int64_t>(valid[tile], 0, kAttnTile);
    for (std::int64_t sub = 0; sub < kAttnTile / kAttnBlockN; ++sub) {
      const std::int64_t rows = std::min<std::int64_t>(std::max<std::int64_t>(real - sub * kAttnBlockN, 0), kAttnBlockN);
      if (rows > 0) chunks.push_back(Chunk{tile * kAttnTile + sub * kAttnBlockN, static_cast<std::int32_t>(rows)});
    }
  }
  // An empty list leaves its rows divided by one and an all-zero accumulator, which is what a malformed table gets
  // rather than a crash.
  return {};
}

// One head's query tile of one sequence: the online softmax over the chunks, in the kernels' operation order.
void attend_query_tile(const AttnGeometry& g, const AttnTensors& t, const std::vector<Chunk>& chunks, std::int64_t head,
                       std::int64_t query_tile, std::int64_t batch) {
  const auto* q = static_cast<const std::uint16_t*>(t.q);
  const auto* k = static_cast<const std::uint16_t*>(t.k);
  const auto* v = static_cast<const std::uint16_t*>(t.v);
  auto* out = static_cast<std::uint16_t*>(t.out);

  const std::int64_t first_query = batch * g.query_rows + query_tile * kAttnTile;
  const std::int64_t head_dim = g.head_dim;
  std::vector<float> acc(static_cast<std::size_t>(kAttnTile * head_dim), 0.0f);
  std::vector<float> running_max(static_cast<std::size_t>(kAttnTile), kInitialMax);
  std::vector<float> running_sum(static_cast<std::size_t>(kAttnTile), 0.0f);

  for (const Chunk& chunk : chunks) {
    const std::int64_t rows = chunk.rows;
    for (std::int64_t i = 0; i < kAttnTile; ++i) {
      // The kernel clamps the fragment load of a partial last tile; those rows' results are discarded below.
      const std::int64_t query_row = std::min(first_query + i, batch * g.query_rows + g.query_rows - 1);
      const std::uint64_t qi = row_base(g, query_row, head);
      float scores[kAttnBlockN];
      float best = kNegInf;
      for (std::int64_t j = 0; j < rows; ++j) {
        const std::uint64_t kj = row_base(g, chunk.key0 + j, head);
        double dot = 0.0;
        for (std::int64_t d = 0; d < head_dim; ++d) {
          dot += static_cast<double>(bf16_to_f32(q[qi + static_cast<std::uint64_t>(d)])) *
                 static_cast<double>(bf16_to_f32(k[kj + static_cast<std::uint64_t>(d)]));
        }
        // One rounding: the exact dot, then the separately rounded multiply by the scale (the kernels' order).
        scores[j] = static_cast<float>(dot) * g.scale_log2e;
        best = std::max(best, scores[j]);
      }
      const float m_new = std::max(running_max[static_cast<std::size_t>(i)], best);
      const float alpha = exp2_f32(running_max[static_cast<std::size_t>(i)] - m_new);
      float p[kAttnBlockN];
      float p_bf[kAttnBlockN];
      double psum = 0.0;
      for (std::int64_t j = 0; j < rows; ++j) {
        p[j] = exp2_f32(scores[j] - m_new);
        p_bf[j] = bf16_to_f32(f32_to_bf16(p[j]));  // the operand of the P V product, rounded once to bf16
        psum += static_cast<double>(p[j]);
      }
      running_sum[static_cast<std::size_t>(i)] =
          static_cast<float>(static_cast<double>(running_sum[static_cast<std::size_t>(i)]) * static_cast<double>(alpha) + psum);
      float* row = acc.data() + static_cast<std::size_t>(i * head_dim);
      double value[kAttnHeadDim];  // the widest head; a narrower one uses the first head_dim
      for (std::int64_t d = 0; d < head_dim; ++d) value[d] = static_cast<double>(row[d]) * static_cast<double>(alpha);
      for (std::int64_t j = 0; j < rows; ++j) {
        const std::uint64_t vj = row_base(g, chunk.key0 + j, head);
        const double pj = static_cast<double>(p_bf[j]);
        for (std::int64_t d = 0; d < head_dim; ++d) {
          value[d] += pj * static_cast<double>(bf16_to_f32(v[vj + static_cast<std::uint64_t>(d)]));
        }
      }
      for (std::int64_t d = 0; d < head_dim; ++d) row[d] = static_cast<float>(value[d]);
      running_max[static_cast<std::size_t>(i)] = m_new;
    }
  }

  for (std::int64_t i = 0; i < kAttnTile; ++i) {
    const float l = running_sum[static_cast<std::size_t>(i)];
    const float divisor = l > 0.0f ? l : 1.0f;
    const float* row = acc.data() + static_cast<std::size_t>(i * head_dim);
    const std::uint64_t oi = row_base(g, first_query + i, head);
    if (first_query + i >= batch * g.query_rows + g.query_rows) continue;  // past the sequence: not an output row
    for (std::int64_t d = 0; d < head_dim; ++d) {
      out[oi + static_cast<std::uint64_t>(d)] = f32_to_bf16(row[d] / divisor);  // IEEE division, then bf16 RNE
    }
  }
}

Status run(const AttnGeometry& g, const AttnTensors& t, const AttnExtents& e, bool dense) {
  if (Status checked = attn_geometry_check(g, dense); !checked.ok()) return checked;
  if (!dense && (g.batch != 1 || attn_key_rows(g) != g.query_rows)) {
    return make_error(Errc::Unsupported,
                      strf("attention: the Veda forward is self attention over one sequence; batch %lld with %lld query rows and %lld key rows "
                           "is the dense operation",
                           static_cast<long long>(g.batch), static_cast<long long>(g.query_rows), static_cast<long long>(attn_key_rows(g))));
  }
  const AttnExtents need = attn_extents(g);
  const struct {
    const char* name;
    std::uint64_t have;
    std::uint64_t want;
  } buffers[] = {{"q", e.q, need.q},     {"k", e.k, need.k},         {"v", e.v, need.v},     {"out", e.out, need.out},
                 {"index", e.index, need.index}, {"count", e.count, need.count}, {"valid", e.valid, need.valid}};
  for (const auto& b : buffers) {
    if (b.have < b.want) {
      return make_error(Errc::InvalidArgument, strf("attention: the %s buffer holds %llu elements, the geometry needs %llu", b.name,
                                                    static_cast<unsigned long long>(b.have), static_cast<unsigned long long>(b.want)));
    }
  }
  if (t.q == nullptr || t.k == nullptr || t.v == nullptr || t.out == nullptr) {
    return make_error(Errc::InvalidArgument, "attention: a tensor pointer is null");
  }
  if (!dense && (t.index == nullptr || t.count == nullptr || t.valid == nullptr)) {
    return make_error(Errc::InvalidArgument, "attention: the selection table pointer is null");
  }
  const auto* index = static_cast<const std::int32_t*>(t.index);
  const auto* count = static_cast<const std::int32_t*>(t.count);
  const auto* valid = static_cast<const std::int32_t*>(t.valid);
  std::vector<Chunk> chunks;
  for (std::int64_t batch = 0; batch < g.batch; ++batch) {
    for (std::int64_t head = 0; head < g.heads; ++head) {
      for (std::int64_t query_tile = 0; query_tile < g.query_tiles; ++query_tile) {
        if (Status built = expand_chunks(g, index, count, valid, head, query_tile, batch, dense, chunks); !built.ok()) return built;
        attend_query_tile(g, t, chunks, head, query_tile, batch);
      }
    }
  }
  return {};
}

}  // namespace

AttnExtents attn_extents(const AttnGeometry& g) {
  AttnExtents e;
  e.q = e.out = static_cast<std::uint64_t>(attention_query_elements(g));
  e.k = e.v = static_cast<std::uint64_t>(attention_key_elements(g));
  if (g.index_query_stride > 0) {  // the Veda operation's tables; the dense forward has none
    const std::int64_t row_entries = std::min(g.index_query_stride, g.query_tiles);
    e.index = static_cast<std::uint64_t>((g.heads - 1) * g.index_head_stride + (g.query_tiles - 1) * g.index_query_stride + row_entries);
    e.count = static_cast<std::uint64_t>(g.heads * g.query_tiles);
    e.valid = static_cast<std::uint64_t>(g.query_tiles);
  }
  return e;
}

Status host_veda_sparse_attn(const AttnGeometry& g, const AttnTensors& t, const AttnExtents& e) { return run(g, t, e, false); }

Status host_flash_attn(const AttnGeometry& g, const AttnTensors& t, const AttnExtents& e) { return run(g, t, e, true); }

AttnComparison compare_bf16(const std::uint16_t* got, const std::uint16_t* want, const std::uint8_t* keep, std::size_t count) {
  AttnComparison c;
  double diff = 0.0;
  double norm = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    if (keep != nullptr && keep[i] == 0) continue;
    ++c.elements;
    const float a = bf16_to_f32(got[i]);
    const float b = bf16_to_f32(want[i]);
    if (got[i] != want[i]) ++c.differing_bits;
    const double e = static_cast<double>(a) - static_cast<double>(b);
    diff += e * e;
    norm += static_cast<double>(b) * static_cast<double>(b);
    c.max_abs = std::max(c.max_abs, std::fabs(e));
    c.peak = std::max(c.peak, std::fabs(static_cast<double>(b)));
  }
  c.rel_l2 = norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);
  return c;
}

std::vector<std::uint8_t> attn_output_rows(const AttnGeometry& g, const std::int32_t* valid) {
  std::vector<std::uint8_t> keep(static_cast<std::size_t>(attn_extents(g).out), 0);
  const std::int64_t rows = attn_tensor_rows(g);
  for (std::int64_t row = 0; row < rows; ++row) {
    if (valid != nullptr) {
      const std::int32_t real = valid[(row % g.query_rows) / kAttnTile];
      if (row % g.query_rows % kAttnTile >= real) continue;
    }
    for (std::int64_t h = 0; h < g.heads; ++h) {
      std::memset(keep.data() + static_cast<std::size_t>(row * g.slot_stride + h * g.head_dim), 1,
                  static_cast<std::size_t>(g.head_dim));
    }
  }
  return keep;
}

}  // namespace zethus::backend
