// Synthetic inputs of one VEDA_SPARSE_ATTN call (ABI 1.4), shared by the CUDA plugin's tests: cuda_attn_test (the operation against the host reference
// and an exact softmax) and cuda_veda_oracle_test (the operation against the cubin Triton emits for the card, byte for byte).
//
// What a call is made of (zethus/backend/attn.hpp has the contract): q, k, v and out are (rows, heads, 128) bf16 with `row_stride` elements between two
// rows, `rows` a whole number of 128-row tiles whose real rows are a prefix (the caller has zeroed the rest of q, k and v there); a selection table
// (index, with its two strides, and count) names, for every (head, query tile), the ascending distinct key tiles it keeps; valid gives the real rows of
// every tile. Everything is drawn from a fixed xorshift stream, so a case is the same on every machine and nothing depends on a golden.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "zethus/abi/backend.h"
#include "zethus/backend/attn.hpp"
#include "zethus/core/backend_host.hpp"
#include "zethus/runtime/float_convert.hpp"

namespace veda_case {

namespace backend = ::zethus::backend;
namespace host = ::zethus::host;
using ::zethus::f32_to_bf16;

struct Noise {
  std::uint32_t state;
  std::uint32_t next() {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
  }
  // A value in [-scale, scale] with 2001 distinct steps.
  float value(float scale) { return static_cast<float>(static_cast<std::int32_t>(next() % 2001u) - 1000) / 1000.0f * scale; }
  // An integer in [0, n).
  std::uint32_t below(std::uint32_t n) { return next() % n; }
};

// Where the selection table's rows lie: the dense [H, T, T] table (strides 0 and 0 in the descriptor: the backend reads T and T * T) or the
// interleaved [T, H, T] one (G = T between heads, Q = H * T between query tiles).
enum class Table { Dense, Interleaved };

// How many real rows each tile has.
enum class Rows {
  Whole,   // every tile is 128 real rows
  Ragged,  // tile sizes cycle through 128, 1, 31, 32, 33, 64, 127, 100 and, now and then, 0 (an empty tile appears in no list)
  Random,  // 0 to 128, uniformly
  Tail     // every tile whole but the last, which has 36 real rows: a 124-frame FL2VA clip (14,884 rows = 116 tiles + 36)
};

struct Case {
  const char* name;
  std::int64_t heads;
  std::int64_t tiles;
  std::int64_t row_pad{0};      // elements a row is wider than its heads
  float amplitude{1.0f};        // q, k and v are uniform in [-amplitude, amplitude]
  std::uint32_t seed{1};
  Table table{Table::Dense};
  Rows rows{Rows::Whole};
  int keep_percent{35};         // of the other tiles with real rows, how many a query tile keeps (it always keeps its own, the diagonal)
  bool empty_rows{false};       // about one (head, query tile) row in ten keeps nothing (the kernel's guard against a malformed table)
  bool dirty_tails{true};       // the entries of a row past its count hold values that are not tiles: a kernel must not read them
};

struct Data {
  backend::AttnGeometry g;
  std::vector<std::uint16_t> q, k, v;
  std::vector<std::int32_t> index, count, valid;
  std::int64_t index_head_stride{0};
  std::int64_t index_query_stride{0};
  std::int64_t kept_pairs{0};   // (head, query tile, key tile) triples the table keeps
  std::int64_t possible_pairs{0};
};

inline std::int32_t tile_rows(Rows style, std::int64_t tile, std::int64_t tiles, Noise& noise) {
  static const std::int32_t kCycle[] = {128, 1, 31, 32, 33, 64, 127, 100, 0};
  switch (style) {
    case Rows::Whole: return 128;
    case Rows::Ragged: return kCycle[tile % 9];
    case Rows::Random: return static_cast<std::int32_t>(noise.below(129));
    case Rows::Tail: return tile == tiles - 1 && tiles > 1 ? 36 : 128;
  }
  return 128;
}

inline Data make(const Case& c) {
  Data d;
  Noise noise{c.seed * 2654435761u + 12345u};
  const std::int64_t rows = c.tiles * backend::kAttnTile;
  d.g.heads = c.heads;
  d.g.query_rows = rows;
  d.g.query_tiles = c.tiles;
  d.g.key_rows = 0;
  d.g.batch = 1;
  d.g.slot_stride = c.heads * backend::kAttnHeadDim + c.row_pad;
  d.g.scale_log2e = backend::attn_default_scale_log2e();
  d.g.head_group = 1;
  const std::int64_t T = c.tiles;
  const std::int64_t H = c.heads;
  d.g.index_query_stride = c.table == Table::Dense ? T : H * T;
  d.g.index_head_stride = c.table == Table::Dense ? T * T : T;
  d.index_query_stride = d.g.index_query_stride;
  d.index_head_stride = d.g.index_head_stride;

  d.valid.resize(static_cast<std::size_t>(T));
  for (std::int64_t t = 0; t < T; ++t) d.valid[static_cast<std::size_t>(t)] = tile_rows(c.rows, t, T, noise);
  if (std::all_of(d.valid.begin(), d.valid.end(), [](std::int32_t v) { return v == 0; })) d.valid[0] = 1;

  // q, k, v: noise on the real rows of a tile, zeros on the padding (the caller's part of the contract), and on the gap a wider row leaves.
  const std::size_t elements = static_cast<std::size_t>((rows - 1) * d.g.slot_stride + H * backend::kAttnHeadDim);
  const auto fill = [&]() {
    std::vector<std::uint16_t> x(elements, 0);
    for (std::int64_t r = 0; r < rows; ++r) {
      if (r % backend::kAttnTile >= d.valid[static_cast<std::size_t>(r / backend::kAttnTile)]) continue;
      for (std::int64_t col = 0; col < H * backend::kAttnHeadDim; ++col) {
        x[static_cast<std::size_t>(r * d.g.slot_stride + col)] = zethus::f32_to_bf16(noise.value(c.amplitude));
      }
    }
    return x;
  };
  d.q = fill();
  d.k = fill();
  d.v = fill();

  // The table: a row (h, t) lists the tiles with real rows it keeps, ascending; the tail of the row past its count is dirty.
  const std::size_t table_elements = static_cast<std::size_t>((H - 1) * d.index_head_stride + (T - 1) * d.index_query_stride + T);
  d.index.assign(table_elements, c.dirty_tails ? 0x7f7f7f7f : 0);
  d.count.assign(static_cast<std::size_t>(H * T), 0);
  for (std::int64_t h = 0; h < H; ++h) {
    for (std::int64_t t = 0; t < T; ++t) {
      std::int32_t* row = d.index.data() + h * d.index_head_stride + t * d.index_query_stride;
      std::int32_t n = 0;
      const bool empty = c.empty_rows && noise.below(10) == 0;
      for (std::int64_t k = 0; k < T && !empty; ++k) {
        if (d.valid[static_cast<std::size_t>(k)] == 0) continue;
        d.possible_pairs += 1;
        if (k == t || static_cast<int>(noise.below(100)) < c.keep_percent) {
          row[n++] = static_cast<std::int32_t>(k);
          d.kept_pairs += 1;
        }
      }
      d.count[static_cast<std::size_t>(h * T + t)] = n;
    }
  }
  return d;
}

// The descriptor of the call (the strides are given explicitly, so the dense layout is as much a choice as the interleaved one).
inline zethus_op_desc descriptor(const Data& d) {
  zethus_op_desc desc = zethus::host::make_op_desc();
  desc.kind = ZETHUS_OP_VEDA_SPARSE_ATTN;
  desc.dtype = ZETHUS_DTYPE_BF16;
  desc.aux_dtype = ZETHUS_DTYPE_I32;
  desc.rows = d.g.query_rows;
  desc.heads = d.g.heads;
  desc.head_dim = backend::kAttnHeadDim;
  desc.scalar = static_cast<double>(d.g.scale_log2e);  // the ABI's double holds a float32 exactly
  desc.attn_batch = 0;
  desc.attn_key_rows = 0;
  desc.attn_row_stride = d.g.slot_stride;
  desc.attn_index_head_stride = d.index_head_stride;
  desc.attn_index_query_stride = d.index_query_stride;
  desc.attn_head_group = 0;  // the backend chooses
  return desc;
}

// Exact softmax attention in double precision for one (head, row): the 128 channels of its output row, over the keys the table keeps for the row's query
// tile (the first valid[k] rows of each kept tile k), no bf16 probabilities and no blocking. A row whose list is empty is zeros, as the kernels leave it.
inline void exact_row(const Data& d, std::int64_t head, std::int64_t row, double* out) {
  const std::int64_t stride = d.g.slot_stride;
  const std::int64_t tile = row / backend::kAttnTile;
  const std::int64_t tiles = d.g.query_tiles;
  const std::int32_t kept = d.count[static_cast<std::size_t>(head * tiles + tile)];
  const std::int32_t* list = d.index.data() + head * d.index_head_stride + tile * d.index_query_stride;
  const double scale = static_cast<double>(d.g.scale_log2e);
  const std::uint16_t* qrow = d.q.data() + row * stride + head * backend::kAttnHeadDim;
  std::fill(out, out + backend::kAttnHeadDim, 0.0);
  std::vector<std::int64_t> keys;
  for (std::int32_t e = 0; e < kept; ++e) {
    const std::int64_t k = list[e];
    for (std::int64_t r = 0; r < d.valid[static_cast<std::size_t>(k)]; ++r) keys.push_back(k * backend::kAttnTile + r);
  }
  if (keys.empty()) return;
  std::vector<double> score(keys.size());
  double maximum = -INFINITY;
  for (std::size_t i = 0; i < keys.size(); ++i) {
    const std::uint16_t* krow = d.k.data() + keys[i] * stride + head * backend::kAttnHeadDim;
    double dot = 0.0;
    for (std::int64_t c = 0; c < backend::kAttnHeadDim; ++c) {
      dot += static_cast<double>(::zethus::bf16_to_f32(qrow[c])) * static_cast<double>(::zethus::bf16_to_f32(krow[c]));
    }
    score[i] = dot * scale;
    maximum = std::max(maximum, score[i]);
  }
  double sum = 0.0;
  for (std::size_t i = 0; i < keys.size(); ++i) {
    const double p = std::exp2(score[i] - maximum);
    sum += p;
    const std::uint16_t* vrow = d.v.data() + keys[i] * stride + head * backend::kAttnHeadDim;
    for (std::int64_t c = 0; c < backend::kAttnHeadDim; ++c) out[c] += p * static_cast<double>(::zethus::bf16_to_f32(vrow[c]));
  }
  for (std::int64_t c = 0; c < backend::kAttnHeadDim; ++c) out[c] /= sum;
}

}  // namespace veda_case
