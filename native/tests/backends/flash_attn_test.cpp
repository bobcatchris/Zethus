// FLASH_ATTN on the host: the descriptor rules for the two head widths the dense forward is written for (128, and from ABI 1.17 the video VAE's 64), the
// geometry a descriptor binds, the strictness of the shared geometry check (heads of 64 pass only where a runner says it takes them: the HIP runner does not
// and the sparse operation does not), and the host reference (zethus::backend::host_flash_attn) held to an exact double-precision softmax at both widths.
// None of it touches a plugin, a device or a vendor library, so every build runs it; the CUDA kernels are held to the same two yardsticks on the card by
// cuda_attn_test, and the mock backend runs this reference for the decoder and block tests.
//
// What is held:
//   * a well formed bf16 descriptor with heads of 128 or 64 is accepted and binds the width, the stride (packed when 0) and the scale into the geometry;
//     any other width is Unsupported by name, the sparse operation takes 128 only, and a stride shorter than a row or a scale that is not above 0 is malformed;
//   * attn_geometry_check refuses 64 unless asked (`narrow_heads_ok`), takes it when asked, and refuses every other width either way;
//   * the V^T scratch the ABI asks the caller for is batch * heads * head_dim * keys padded to 64, so a narrower head needs half the scratch;
//   * the reference is the exact softmax attention to the bound the kernels are held to (bf16 probabilities cost about 2^-9), over ragged query and key
//     rows, a batch with different query and key rows, a row stride wider than the heads (the gap is neither read nor written), and a sharply peaked
//     softmax; a scale of another width's gives a visibly different answer, so a kernel that took the wrong constant would not pass.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "zethus/abi/backend.h"
#include "zethus/backend/attn.hpp"
#include "zethus/backend/attn_bind.hpp"
#include "zethus/backend/host_attn.hpp"
#include "zethus/backend/ops.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::backend;

static_assert(ZETHUS_ABI_VERSION_MINOR >= 17u, "FLASH_ATTN on heads of 64 is an ABI 1.17 capability");

namespace {

constexpr double kExactRelL2 = 4e-3;  // the bound cuda_attn_test holds the kernels to

struct Noise {
  std::uint32_t state;
  std::uint32_t next() {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
  }
  float value(float scale) { return static_cast<float>(static_cast<std::int32_t>(next() % 2001u) - 1000) / 1000.0f * scale; }
};

zethus_op_desc flash_desc(std::int64_t heads, std::int64_t rows, std::int64_t key_rows, std::int64_t batch, std::int64_t stride, std::int64_t head_dim) {
  zethus_op_desc d;
  std::memset(&d, 0, sizeof d);
  d.struct_size = sizeof d;
  d.kind = ZETHUS_OP_FLASH_ATTN;
  d.dtype = static_cast<zethus_dtype>(DType::BF16);
  d.rows = rows;
  d.heads = heads;
  d.head_dim = head_dim;
  d.scalar = static_cast<double>(attn_scale_log2e(head_dim));
  d.attn_batch = batch;
  d.attn_key_rows = key_rows;
  d.attn_row_stride = stride;
  return d;
}

AttnGeometry geometry(std::int64_t heads, std::int64_t rows, std::int64_t key_rows, std::int64_t batch, std::int64_t row_pad, std::int64_t head_dim) {
  AttnGeometry g;
  g.heads = heads;
  g.query_rows = rows;
  g.query_tiles = (rows + kAttnTile - 1) / kAttnTile;
  g.key_rows = key_rows;
  g.batch = batch;
  g.slot_stride = heads * head_dim + row_pad;
  g.scale_log2e = attn_scale_log2e(head_dim);
  g.head_group = 1;
  g.head_dim = head_dim;
  return g;
}

// Exact softmax attention in double precision for one (sequence, head, query row): no bf16 probabilities, no blocking.
void exact_row(const AttnGeometry& g, const std::vector<std::uint16_t>& q, const std::vector<std::uint16_t>& k, const std::vector<std::uint16_t>& v,
               std::int64_t b, std::int64_t h, std::int64_t i, double* out) {
  const std::int64_t hd = g.head_dim;
  const std::int64_t key_rows = attn_key_rows(g);
  const double scale = static_cast<double>(g.scale_log2e);
  const std::uint16_t* qrow = q.data() + (b * g.query_rows + i) * g.slot_stride + h * hd;
  std::vector<double> score(static_cast<std::size_t>(key_rows));
  double maximum = -INFINITY;
  for (std::int64_t j = 0; j < key_rows; ++j) {
    const std::uint16_t* krow = k.data() + (b * key_rows + j) * g.slot_stride + h * hd;
    double dot = 0.0;
    for (std::int64_t d = 0; d < hd; ++d) dot += static_cast<double>(bf16_to_f32(qrow[d])) * static_cast<double>(bf16_to_f32(krow[d]));
    score[static_cast<std::size_t>(j)] = dot * scale;
    maximum = std::max(maximum, score[static_cast<std::size_t>(j)]);
  }
  double sum = 0.0;
  std::fill(out, out + hd, 0.0);
  for (std::int64_t j = 0; j < key_rows; ++j) {
    const double p = std::exp2(score[static_cast<std::size_t>(j)] - maximum);
    sum += p;
    const std::uint16_t* vrow = v.data() + (b * key_rows + j) * g.slot_stride + h * hd;
    for (std::int64_t d = 0; d < hd; ++d) out[d] += p * static_cast<double>(bf16_to_f32(vrow[d]));
  }
  for (std::int64_t d = 0; d < hd; ++d) out[d] /= sum;
}

struct Inputs {
  AttnGeometry g;
  AttnExtents e;
  std::vector<std::uint16_t> q, k, v;
};

Inputs make_inputs(const AttnGeometry& g, float amplitude, std::uint32_t seed) {
  Inputs in;
  in.g = g;
  in.e = attn_extents(g);
  Noise noise{seed * 2654435761u + 12345u};
  const auto fill = [&](std::uint64_t count) {
    std::vector<std::uint16_t> out(static_cast<std::size_t>(count));
    for (std::uint16_t& x : out) x = f32_to_bf16(noise.value(amplitude));
    return out;
  };
  in.q = fill(in.e.q);
  in.k = fill(in.e.k);
  in.v = fill(in.e.v);
  return in;
}

struct Outcome {
  double rel_l2{0.0};
  std::size_t covered{0};
  std::size_t disturbed_gap{0};
  std::size_t non_finite{0};
};

// The host reference run with `run_scale` as its softmax scale (the geometry's own, unless a mutation case passes another), judged against the exact softmax
// with the geometry's scale; the gap between the heads and the stride starts as 0xA5A5 and must stay so.
Outcome run_reference(const Inputs& in, float run_scale) {
  AttnGeometry g = in.g;
  g.scale_log2e = run_scale;
  std::vector<std::uint16_t> out(static_cast<std::size_t>(in.e.out), 0xA5A5u);
  AttnTensors t;
  t.q = in.q.data();
  t.k = in.k.data();
  t.v = in.v.data();
  t.out = out.data();
  ZT_REQUIRE_OK(host_flash_attn(g, t, in.e));

  Outcome o;
  double diff = 0.0;
  double norm = 0.0;
  std::vector<double> row(static_cast<std::size_t>(in.g.head_dim));
  for (std::int64_t b = 0; b < in.g.batch; ++b) {
    for (std::int64_t i = 0; i < in.g.query_rows; ++i) {
      const std::int64_t base = (b * in.g.query_rows + i) * in.g.slot_stride;
      for (std::int64_t h = 0; h < in.g.heads; ++h) {
        exact_row(in.g, in.q, in.k, in.v, b, h, i, row.data());
        for (std::int64_t d = 0; d < in.g.head_dim; ++d) {
          const float got = bf16_to_f32(out[static_cast<std::size_t>(base + h * in.g.head_dim + d)]);
          if (!std::isfinite(got)) {
            ++o.non_finite;
            continue;
          }
          const double want = row[static_cast<std::size_t>(d)];
          diff += (static_cast<double>(got) - want) * (static_cast<double>(got) - want);
          norm += want * want;
          ++o.covered;
        }
      }
      for (std::int64_t col = in.g.heads * in.g.head_dim; col < in.g.slot_stride; ++col) {
        const std::size_t at = static_cast<std::size_t>(base + col);
        if (at >= out.size()) break;  // the last row's gap is not part of the buffer: the span ends with its last channel
        if (out[at] != 0xA5A5u) ++o.disturbed_gap;
      }
    }
  }
  o.rel_l2 = norm > 0.0 ? std::sqrt(diff / norm) : (diff > 0.0 ? 1.0 : 0.0);
  return o;
}

struct Case {
  const char* name;
  std::int64_t heads, rows, keys, batch, row_pad;
  float amplitude;
};

}  // namespace

// ------------------------------------------------------------------------------------------------------------------ the descriptor and the geometry

ZT_TEST(flash_attn, the_descriptor_takes_heads_of_128_and_64_and_binds_the_width_the_stride_and_the_scale) {
  for (const std::int64_t width : {std::int64_t{128}, std::int64_t{64}}) {
    const zethus_op_desc packed = flash_desc(3, 300, 77, 2, 0, width);
    Result<OpProblem> p = validate_op_desc(&packed);
    ZT_REQUIRE_OK(p);
    AttnGeometry g = attn_geometry_of(p.value());
    ZT_CHECK_EQ(g.head_dim, width);
    ZT_CHECK_EQ(g.heads, std::int64_t{3});
    ZT_CHECK_EQ(g.query_rows, std::int64_t{300});
    ZT_CHECK_EQ(g.query_tiles, std::int64_t{3});
    ZT_CHECK_EQ(g.key_rows, std::int64_t{77});
    ZT_CHECK_EQ(g.batch, std::int64_t{2});
    ZT_CHECK_EQ(g.slot_stride, 3 * width);  // 0 in the descriptor is a packed row
    ZT_CHECK_EQ(g.scale_log2e, attn_scale_log2e(width));
    ZT_CHECK_OK(attn_geometry_check(g, true));

    const zethus_op_desc wider = flash_desc(3, 300, 77, 2, 3 * width + 8, width);
    Result<OpProblem> q = validate_op_desc(&wider);
    ZT_REQUIRE_OK(q);
    g = attn_geometry_of(q.value());
    ZT_CHECK_EQ(g.slot_stride, 3 * width + 8);
    ZT_CHECK_OK(attn_geometry_check(g, true));
  }
  // the two scales are the two constants the ABI names: LOG2E / sqrt(128) (the default) and LOG2E / sqrt(64), as float32
  ZT_CHECK_EQ(attn_default_scale_log2e(), attn_scale_log2e(128));
  ZT_CHECK_EQ(attn_scale_log2e(64), static_cast<float>(1.4426950408889634 / 8.0));
  ZT_CHECK(attn_scale_log2e(64) > attn_scale_log2e(128));
}

ZT_TEST(flash_attn, every_other_width_is_unsupported_by_name_and_the_sparse_operation_takes_128_only) {
  for (const std::int64_t width : {std::int64_t{16}, std::int64_t{32}, std::int64_t{96}, std::int64_t{192}, std::int64_t{256}}) {
    const zethus_op_desc d = flash_desc(2, 64, 64, 1, 0, width);
    ZT_CHECK_ERR_MSG(validate_op_desc(&d), Errc::Unsupported, "128");
  }
  // the sparse forward over tiles of 128 rows, the dense [H, T, T] table: well formed with heads of 128, Unsupported with heads of 64
  zethus_op_desc sparse;
  std::memset(&sparse, 0, sizeof sparse);
  sparse.struct_size = sizeof sparse;
  sparse.kind = ZETHUS_OP_VEDA_SPARSE_ATTN;
  sparse.dtype = static_cast<zethus_dtype>(DType::BF16);
  sparse.aux_dtype = static_cast<zethus_dtype>(DType::I32);
  sparse.rows = 2 * 128;
  sparse.heads = 2;
  sparse.head_dim = 128;
  sparse.scalar = static_cast<double>(attn_scale_log2e(128));
  ZT_CHECK_OK(validate_op_desc(&sparse));
  sparse.head_dim = 64;
  sparse.scalar = static_cast<double>(attn_scale_log2e(64));
  ZT_CHECK_ERR_MSG(validate_op_desc(&sparse), Errc::Unsupported, "128");
}

ZT_TEST(flash_attn, a_short_stride_or_a_scale_that_is_not_positive_is_malformed_at_both_widths) {
  for (const std::int64_t width : {std::int64_t{128}, std::int64_t{64}}) {
    const zethus_op_desc short_stride = flash_desc(2, 64, 64, 1, 2 * width - 8, width);
    ZT_CHECK_ERR_MSG(validate_op_desc(&short_stride), Errc::InvalidArgument, "attn_row_stride");
    zethus_op_desc flat = flash_desc(2, 64, 64, 1, 0, width);
    flat.scalar = 0.0;
    ZT_CHECK_ERR_MSG(validate_op_desc(&flat), Errc::InvalidArgument, "scalar");
    zethus_op_desc negative = flash_desc(2, 64, 64, 1, 0, width);
    negative.scalar = -1.0;
    ZT_CHECK_ERR_MSG(validate_op_desc(&negative), Errc::InvalidArgument, "scalar");
  }
}

ZT_TEST(flash_attn, the_geometry_check_takes_64_only_when_asked_and_no_other_width_at_all) {
  const AttnGeometry wide = geometry(2, 256, 256, 1, 0, 128);
  const AttnGeometry narrow = geometry(2, 256, 256, 1, 0, 64);
  ZT_CHECK_OK(attn_geometry_check(wide));
  ZT_CHECK_OK(attn_geometry_check(wide, true));
  // the default is the geometry every runner was written for: a runner that never asked for 64 (the HIP one, the sparse forward) refuses it by name
  ZT_CHECK_ERR_MSG(attn_geometry_check(narrow), Errc::Unsupported, "head_dim 64");
  ZT_CHECK_OK(attn_geometry_check(narrow, true));
  for (const std::int64_t width : {std::int64_t{32}, std::int64_t{96}, std::int64_t{256}}) {
    const AttnGeometry other = geometry(2, 256, 256, 1, 0, width);
    ZT_CHECK_ERR(attn_geometry_check(other), Errc::Unsupported);
    ZT_CHECK_ERR(attn_geometry_check(other, true), Errc::Unsupported);
  }
  // a row narrower than its heads is malformed at the width it has, not the other one
  AttnGeometry cut = narrow;
  cut.slot_stride = 2 * 64 - 1;
  ZT_CHECK_ERR_MSG(attn_geometry_check(cut, true), Errc::InvalidArgument, "row stride");
  AttnGeometry also = wide;
  also.slot_stride = 2 * 64;  // enough for heads of 64, not of 128
  ZT_CHECK_ERR_MSG(attn_geometry_check(also, true), Errc::InvalidArgument, "row stride");
}

ZT_TEST(flash_attn, the_value_scratch_is_batch_heads_head_width_and_keys_padded_to_64) {
  const AttnGeometry wide = geometry(3, 200, 333, 2, 0, 128);
  const AttnGeometry narrow = geometry(3, 200, 333, 2, 0, 64);
  ZT_CHECK_EQ(flash_v_transpose_elements(wide), std::int64_t{2} * 3 * 128 * 384);  // 333 keys pad to 384
  ZT_CHECK_EQ(flash_v_transpose_elements(narrow), std::int64_t{2} * 3 * 64 * 384);
  ZT_CHECK_EQ(flash_v_transpose_elements(wide), 2 * flash_v_transpose_elements(narrow));
  // the elements of q, k, v and out follow the width as well
  ZT_CHECK_EQ(attention_query_elements(narrow), (std::int64_t{2} * 200 - 1) * (3 * 64) + 3 * 64);
  ZT_CHECK_EQ(attention_key_elements(narrow), (std::int64_t{2} * 333 - 1) * (3 * 64) + 3 * 64);
  const zethus_op_desc d = flash_desc(3, 200, 333, 2, 0, 64);
  Result<OpProblem> p = validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  ZT_CHECK_EQ(attn_scratch_elements(p.value()), static_cast<std::uint64_t>(flash_v_transpose_elements(narrow)));
}

// ------------------------------------------------------------------------------------------------------------------ the reference

ZT_TEST(flash_attn, the_host_reference_is_the_exact_softmax_at_both_head_widths) {
  const Case cases[] = {
      {"two heads, 256 x 256", 2, 256, 256, 1, 0, 1.0f},
      {"one head, 1 x 1 (the output is v)", 1, 1, 1, 1, 0, 1.0f},
      {"one query, 70 keys", 1, 1, 70, 1, 0, 1.0f},
      {"17 queries, 65 keys (both ragged)", 2, 17, 65, 1, 0, 1.0f},
      {"130 queries, 63 keys", 1, 130, 63, 1, 0, 1.0f},
      {"batch 2, 200 queries, 333 keys", 3, 200, 333, 2, 0, 1.0f},
      {"batch 3, 128 x 64 (no tail at all)", 2, 128, 64, 3, 0, 1.0f},
      {"amplitude 3, 192 x 512 (the maximum moves)", 2, 192, 512, 1, 0, 3.0f},
      {"amplitude 5, 130 x 777, batch 2", 2, 130, 777, 2, 0, 5.0f},
      {"stride + 8", 2, 150, 200, 1, 8, 1.0f},
      {"stride + 2048", 1, 129, 65, 1, 2048, 1.0f},
  };
  std::uint32_t seed = 100;
  for (const std::int64_t width : {std::int64_t{128}, std::int64_t{64}}) {
    for (const Case& c : cases) {
      const Inputs in = make_inputs(geometry(c.heads, c.rows, c.keys, c.batch, c.row_pad, width), c.amplitude, ++seed);
      const Outcome o = run_reference(in, in.g.scale_log2e);
      std::printf("    [host flash d%-3lld %-44s] %zu outputs, vs exact rel L2 %.2e, %zu gap elements disturbed, %zu non-finite\n", static_cast<long long>(width), c.name,
                  o.covered, o.rel_l2, o.disturbed_gap, o.non_finite);
      ZT_CHECK(o.covered > 0);
      ZT_CHECK_EQ(o.non_finite, 0u);
      ZT_CHECK_EQ(o.disturbed_gap, 0u);
      ZT_CHECK(o.rel_l2 <= kExactRelL2);
    }
  }
}

// The scale is part of the answer: a reference (or a kernel) run at heads of 64 with the constant of heads of 128 is wrong by far more than the bound. Held at
// the amplitude the VAE's softmax has, so this is the mutation check of the scale plumbing.
ZT_TEST(flash_attn, a_scale_of_the_other_width_is_far_outside_the_bound) {
  const Inputs in = make_inputs(geometry(2, 192, 192, 1, 0, 64), 2.0f, 77);
  const Outcome right = run_reference(in, attn_scale_log2e(64));
  const Outcome wrong = run_reference(in, attn_scale_log2e(128));
  std::printf("    [host flash scale] right %.2e, the other width's %.2e\n", right.rel_l2, wrong.rel_l2);
  ZT_CHECK(right.rel_l2 <= kExactRelL2);
  ZT_CHECK(wrong.rel_l2 > 10.0 * kExactRelL2);
}
