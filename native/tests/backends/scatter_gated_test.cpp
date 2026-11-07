// SCATTER_GATED (ABI 1.8) on the host: the descriptor rules, the buffer list, and the arithmetic the host reference defines. None of it
// touches a plugin, a device or a vendor library, so every build runs it.
//
// The operation is the return of FastH3 Omni's VSA attention to the packed rows (backend.h has the definition): the fine attention
// output of a slot plus the coarse branch of its tile times the gate of the row, out[r] = bf16(fma(coarse, gate, fine)). What is held:
//   * the descriptor says what the operation is (the fields SCATTER_TILES reads, and the kind 19 that sat unassigned until 1.8), and a
//     request that is not what the kernels compute is Unsupported, not malformed;
//   * the buffer list names the five operands with the extents the header gives them;
//   * the arithmetic is one fused multiply-add and one rounding to bf16, held to the bit: written again here from the definition (the
//     product in double, which holds all of it, then the sum, one rounding to float and one to bf16), and shown to differ from the
//     chain a multiply followed by an add would make, so a device kernel that is not fused cannot pass the test that this passes;
//   * with a zero gate, or a zero coarse branch, the operation is SCATTER_TILES, bit for bit;
//   * the layout: the coarse branch is indexed head major, then tile, then channel; a call over part of the heads touches only those
//     heads of the packed rows; a row that no slot names keeps what it held; a padding slot, and an entry past the packed rows, leave
//     the packed rows alone and write nothing outside the extent the buffer list gives `out`.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "zethus/abi/backend.h"
#include "zethus/backend/host_ops.hpp"
#include "zethus/backend/ops.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::backend;

static_assert(ZETHUS_ABI_VERSION_MINOR >= 8u, "SCATTER_GATED is an ABI 1.8 operation");

namespace {

constexpr std::int64_t kHeadDim = 128;
constexpr std::int64_t kTile = 128;
constexpr std::uint16_t kSentinel = 0x7A5A;  // a large finite bf16 that no result of these tests is

// xorshift64*: the same numbers on every platform and compiler.
class Rng {
 public:
  explicit Rng(std::uint64_t seed) : state_(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
  std::uint64_t next() {
    state_ ^= state_ >> 12;
    state_ ^= state_ << 25;
    state_ ^= state_ >> 27;
    return state_ * 0x2545F4914F6CDD1Dull;
  }
  // Uniform in [-1, 1).
  float unit() { return static_cast<float>(static_cast<double>(next() >> 11) / 4503599627370496.0 - 1.0); }

 private:
  std::uint64_t state_;
};

// bf16 of a float, with the negative zero left out of the inputs: with a zero gate or a zero coarse branch the sum of a zero and a
// negative zero is a positive one, which is right for the operation and not what SCATTER_TILES copies.
std::uint16_t bf16_of(float value) {
  const std::uint16_t bits = f32_to_bf16(value);
  return bits == 0x8000u ? std::uint16_t{0} : bits;
}

// The sizes of one call.
struct Shape {
  std::int64_t rows{0};          // S: the packed rows
  std::int64_t tiles{0};         // N = tiles * 128 slots
  std::int64_t heads{0};         // H': the heads of the call
  std::int64_t head_first{0};    // the first of them in a packed row
  std::int64_t packed_heads{0};  // the heads a packed row holds
  std::int64_t out_extra{0};     // elements a tiled row holds beyond heads * 128 (the tiled side's own stride)

  std::int64_t slots() const { return tiles * kTile; }
  std::int64_t row_stride() const { return packed_heads * kHeadDim; }
  std::int64_t out_stride() const { return heads * kHeadDim + out_extra; }
  std::int64_t covered() const { return (head_first + heads) * kHeadDim; }
};

// A well formed 1.8 descriptor for the shape; the strides are always given, so what the call resolves is what the test computes.
zethus_op_desc gated_desc(const Shape& s) {
  zethus_op_desc d;
  std::memset(&d, 0, sizeof d);
  d.struct_size = sizeof d;
  d.kind = ZETHUS_OP_SCATTER_GATED;
  d.dtype = ZETHUS_DTYPE_BF16;
  d.aux_dtype = ZETHUS_DTYPE_I32;
  d.rows = s.rows;
  d.heads = s.heads;
  d.head_dim = kHeadDim;
  d.veda_head_first = s.head_first;
  d.veda_tile_slots = s.slots();
  d.veda_row_stride = s.row_stride();
  d.veda_out_stride = s.out_stride();
  return d;
}

struct Inputs {
  Shape shape;
  std::vector<std::int32_t> perm;    // [N]: the packed row of every slot, negative for padding
  std::vector<std::uint16_t> tiled;  // bf16 [N, out_stride]: the fine attention output in tile order
  std::vector<float> coarse;         // [H', tiles, 128]
  std::vector<std::uint16_t> gate;   // bf16 [S, row_stride]
};

// Random inputs. The packed rows land in a shuffle of the slots, so the padding lies among the tiles as well as at the end, and the last
// `unnamed` rows are named by no slot.
Inputs make_inputs(const Shape& s, std::uint64_t seed, std::int64_t unnamed = 0) {
  Inputs in;
  in.shape = s;
  Rng rng(seed);
  const std::int64_t n = s.slots();
  ZT_REQUIRE(s.rows - unnamed <= n);
  std::vector<std::int64_t> order(static_cast<std::size_t>(n));
  for (std::int64_t i = 0; i < n; ++i) order[static_cast<std::size_t>(i)] = i;
  for (std::int64_t i = n - 1; i > 0; --i) std::swap(order[static_cast<std::size_t>(i)], order[static_cast<std::size_t>(rng.next() % static_cast<std::uint64_t>(i + 1))]);
  in.perm.assign(static_cast<std::size_t>(n), -1);
  for (std::int64_t r = 0; r < s.rows - unnamed; ++r) in.perm[static_cast<std::size_t>(order[static_cast<std::size_t>(r)])] = static_cast<std::int32_t>(r);
  in.tiled.resize(static_cast<std::size_t>(n * s.out_stride()));
  for (std::uint16_t& v : in.tiled) v = bf16_of(rng.unit() * 2.0f);
  in.coarse.resize(static_cast<std::size_t>(s.heads * s.tiles * kHeadDim));
  for (float& v : in.coarse) v = rng.unit();
  in.gate.resize(static_cast<std::size_t>(s.rows * s.row_stride()));
  for (std::uint16_t& v : in.gate) v = bf16_of(rng.unit() * 1.5f);
  return in;
}

// A packed output with a canary on each side: a write past its extent shows. Every element starts as the sentinel.
class Canvas {
 public:
  explicit Canvas(std::size_t elements) : data_(elements + 2 * kMargin, kCanary), elements_(elements) {
    std::fill_n(data_.begin() + static_cast<std::ptrdiff_t>(kMargin), elements, kSentinel);
  }
  std::uint16_t* get() { return data_.data() + kMargin; }
  const std::uint16_t* get() const { return data_.data() + kMargin; }
  std::size_t size() const { return elements_; }
  bool canaries_intact() const {
    for (std::size_t i = 0; i < kMargin; ++i) {
      if (data_[i] != kCanary || data_[kMargin + elements_ + i] != kCanary) return false;
    }
    return true;
  }

 private:
  static constexpr std::size_t kMargin = 1024;
  static constexpr std::uint16_t kCanary = 0xC0DE;
  std::vector<std::uint16_t> data_;
  std::size_t elements_;
};

// The packed output the descriptor's buffer list gives: rows and a spare row, to the last covered element.
std::size_t out_elements(const Shape& s) {
  return static_cast<std::size_t>(s.rows * s.row_stride() + s.covered());
}

// Validates the descriptor, checks the operand count and the output's extent against its buffer list, and runs the host reference.
Status run_host(const zethus_op_desc& d, const std::vector<void*>& pointers, std::size_t out_size) {
  const auto p = validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  const auto buffers = op_buffers(p.value());
  ZT_REQUIRE_OK(buffers);
  ZT_REQUIRE_EQ(buffers.value().size(), pointers.size());
  ZT_REQUIRE_EQ(buffers.value().back().elements, static_cast<std::uint64_t>(out_size));
  OpOperands operands;
  operands.count = pointers.size();
  for (std::size_t i = 0; i < pointers.size(); ++i) operands.ptr[i] = pointers[i];
  return host_op_run(p.value(), operands);
}

Status run_gated(const Inputs& in, Canvas& out) {
  return run_host(gated_desc(in.shape),
                  {const_cast<std::int32_t*>(in.perm.data()), const_cast<std::uint16_t*>(in.tiled.data()),
                   const_cast<float*>(in.coarse.data()), const_cast<std::uint16_t*>(in.gate.data()), out.get()},
                  out.size());
}

// SCATTER_TILES over the same permutation and tiled rows.
Status run_plain_scatter(const Inputs& in, Canvas& out) {
  zethus_op_desc d = gated_desc(in.shape);
  d.kind = ZETHUS_OP_SCATTER_TILES;
  return run_host(d, {const_cast<std::int32_t*>(in.perm.data()), const_cast<std::uint16_t*>(in.tiled.data()), out.get()}, out.size());
}

// The definition written again. The double product of a float and a bf16 holds all 32 of its bits, and the sum of values of these
// sizes is exact in double as well, so the one rounding to float and the one to bf16 are all the rounding there is: that is what a
// fused multiply-add gives, without the fma the host reference calls.
std::uint16_t fused(float coarse, std::uint16_t gate, std::uint16_t fine) {
  const double product = static_cast<double>(coarse) * static_cast<double>(bf16_to_f32(gate));
  return f32_to_bf16(static_cast<float>(product + static_cast<double>(bf16_to_f32(fine))));
}

// What a multiply followed by an add would make instead: the product rounded to float before the sum. (volatile: no compiler may
// contract the two into the fused instruction here.)
std::uint16_t chained(float coarse, std::uint16_t gate, std::uint16_t fine) {
  volatile float product = coarse * bf16_to_f32(gate);
  volatile float sum = product + bf16_to_f32(fine);
  return f32_to_bf16(sum);
}

// The packed output the definition gives: the sentinel everywhere a slot does not write. A slot whose entry is outside [0, rows) writes
// no packed row (the spare row, which holds what it holds, is not part of the comparison).
std::vector<std::uint16_t> expected_out(const Inputs& in, bool use_chained = false) {
  const Shape& s = in.shape;
  std::vector<std::uint16_t> want(static_cast<std::size_t>(s.rows * s.row_stride()), kSentinel);
  for (std::int64_t slot = 0; slot < s.slots(); ++slot) {
    const std::int32_t row = in.perm[static_cast<std::size_t>(slot)];
    if (row < 0 || row >= s.rows) continue;
    for (std::int64_t h = 0; h < s.heads; ++h) {
      for (std::int64_t d = 0; d < kHeadDim; ++d) {
        const float c = in.coarse[static_cast<std::size_t>((h * s.tiles + slot / kTile) * kHeadDim + d)];
        const std::size_t at = static_cast<std::size_t>(row * s.row_stride() + (s.head_first + h) * kHeadDim + d);
        const std::uint16_t g = in.gate[at];
        const std::uint16_t x = in.tiled[static_cast<std::size_t>(slot * s.out_stride() + h * kHeadDim + d)];
        want[at] = use_chained ? chained(c, g, x) : fused(c, g, x);
      }
    }
  }
  return want;
}

// The elements of the packed rows (not the spare row) that differ between two outputs.
std::size_t differing(const Canvas& got, const std::vector<std::uint16_t>& want) {
  std::size_t count = 0;
  for (std::size_t i = 0; i < want.size() && i < got.size(); ++i) {
    if (got.get()[i] != want[i]) ++count;
  }
  return count;
}

std::size_t bytes_of(DType type) {
  switch (type) {
    case DType::BF16: return 2;
    default: return 4;  // I32 and F32, the other two types of the buffer list
  }
}

}  // namespace

// ------------------------------------------------------------------------------------------ the descriptor

ZT_TEST(scatter_gated, kind_19_sits_between_the_attention_kinds_and_the_tile_order_kinds) {
  ZT_CHECK_EQ(static_cast<int>(ZETHUS_OP_SCATTER_GATED), 19);
  ZT_CHECK_EQ(static_cast<int>(OpKind::ScatterGated), static_cast<int>(ZETHUS_OP_VEDA_SPARSE_ATTN) + 1);
  ZT_CHECK_EQ(static_cast<int>(OpKind::ScatterGated) + 1, static_cast<int>(ZETHUS_OP_GATHER_TILES));
  ZT_CHECK_EQ(std::string(op_kind_name(OpKind::ScatterGated)), std::string("SCATTER_GATED"));
  ZT_CHECK(op_is_veda_tiles(OpKind::ScatterGated));
  ZT_CHECK(!op_is_attention(OpKind::ScatterGated));
  ZT_CHECK(op_uses_aux(OpKind::ScatterGated, 0));
}

ZT_TEST(scatter_gated, a_good_descriptor_becomes_a_problem_with_five_buffers) {
  Shape s;
  s.rows = 300;
  s.tiles = 3;
  s.heads = 2;
  s.head_first = 1;
  s.packed_heads = 4;
  s.out_extra = 128;
  const zethus_op_desc d = gated_desc(s);
  const auto p = validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  const OpProblem& q = p.value();
  ZT_CHECK(q.kind == OpKind::ScatterGated);
  ZT_CHECK(q.dtype == DType::BF16);
  ZT_CHECK(q.aux_dtype == DType::I32);
  ZT_CHECK_EQ(q.rows, 300);
  ZT_CHECK_EQ(q.heads, 2);
  ZT_CHECK_EQ(q.head_dim, 128);
  ZT_CHECK_EQ(q.cols, 0);
  ZT_CHECK_EQ(q.tiles.head_first, 1);
  ZT_CHECK_EQ(q.tiles.slots, 384);
  ZT_CHECK_EQ(q.tiles.row_stride, 512);
  ZT_CHECK_EQ(q.tiles.out_stride, 384);
  ZT_CHECK_EQ(q.tiles.video_tiles, 0);

  const auto b = op_buffers(q);
  ZT_REQUIRE_OK(b);
  ZT_REQUIRE_EQ(b.value().size(), 5u);
  const char* names[] = {"perm", "tiled", "coarse", "gate", "out"};
  const DType types[] = {DType::I32, DType::BF16, DType::F32, DType::BF16, DType::BF16};
  // perm: N. tiled: N rows at 384, 256 of the last one read. coarse: H' x tiles x 128. gate: S rows at 512 up to the last covered head.
  // out: S + 1 rows at 512, the same.
  const std::uint64_t elements[] = {384u, 383u * 384u + 256u, 2u * 3u * 128u, 299u * 512u + 384u, 300u * 512u + 384u};
  for (std::size_t i = 0; i < 5; ++i) {
    ZT_CHECK_EQ(std::string(b.value()[i].name), std::string(names[i]));
    ZT_CHECK(b.value()[i].type == types[i]);
    ZT_CHECK_EQ(b.value()[i].elements, elements[i]);
    ZT_CHECK_EQ(b.value()[i].bytes, elements[i] * bytes_of(types[i]));
    ZT_CHECK_EQ(b.value()[i].written, i == 4);
    ZT_CHECK_EQ(b.value()[i].in_place_with, -1);
  }
  ZT_CHECK_EQ(out_elements(s), static_cast<std::size_t>(elements[4]));

  const std::string text = describe_op(q);
  ZT_CHECK(text.find("SCATTER_GATED") != std::string::npos);
  ZT_CHECK(text.find("heads=2") != std::string::npos);
  ZT_CHECK(text.find("tiles=384") != std::string::npos);
  ZT_CHECK(text.find("head_first=1") != std::string::npos);
}

ZT_TEST(scatter_gated, the_dense_layout_is_what_a_zero_stride_resolves_to) {
  Shape s;
  s.rows = 5;
  s.tiles = 1;
  s.heads = 3;
  s.packed_heads = 3;
  zethus_op_desc d = gated_desc(s);
  d.veda_row_stride = 0;
  d.veda_out_stride = 0;
  const auto p = validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  ZT_CHECK_EQ(p.value().tiles.row_stride, 3 * 128);
  ZT_CHECK_EQ(p.value().tiles.out_stride, 3 * 128);
}

ZT_TEST(scatter_gated, what_the_kernels_do_not_compute_is_unsupported_not_malformed) {
  Shape s;
  s.rows = 5;
  s.tiles = 1;
  s.heads = 2;
  s.packed_heads = 2;
  for (const zethus_dtype type : {ZETHUS_DTYPE_F32, ZETHUS_DTYPE_F16, ZETHUS_DTYPE_F64}) {
    zethus_op_desc d = gated_desc(s);
    d.dtype = type;
    ZT_CHECK_ERR_MSG(validate_op_desc(&d), Errc::Unsupported, "SCATTER_GATED");
  }
  for (const zethus_dtype type : {ZETHUS_DTYPE_BF16, ZETHUS_DTYPE_F32, ZETHUS_DTYPE_I64}) {
    zethus_op_desc d = gated_desc(s);
    d.aux_dtype = type;
    ZT_CHECK_ERR_MSG(validate_op_desc(&d), Errc::Unsupported, "SCATTER_GATED");
  }
  for (const std::int64_t head_dim : {std::int64_t{64}, std::int64_t{256}}) {
    zethus_op_desc d = gated_desc(s);
    d.head_dim = head_dim;
    ZT_CHECK_ERR_MSG(validate_op_desc(&d), Errc::Unsupported, "head_dim");
  }
}

ZT_TEST(scatter_gated, a_malformed_descriptor_is_invalid_and_names_the_field) {
  Shape s;
  s.rows = 5;
  s.tiles = 1;
  s.heads = 2;
  s.packed_heads = 2;
  const auto bad = [&](const char* what, const char* mentions, auto edit) {
    zethus_op_desc d = gated_desc(s);
    edit(d);
    const auto p = validate_op_desc(&d);
    if (p.ok() || p.error().code != Errc::InvalidArgument || p.error().message.find(mentions) == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__, std::string(what) + ": expected InvalidArgument mentioning '" + mentions + "', got " + zt::error_text(p));
    }
  };
  bad("a flag", "flag", [](zethus_op_desc& d) { d.flags = 1; });
  bad("no aux_dtype", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = ZETHUS_DTYPE_INVALID; });
  bad("no rows", "rows", [](zethus_op_desc& d) { d.rows = 0; });
  bad("negative rows", "rows", [](zethus_op_desc& d) { d.rows = -4; });
  bad("cols set", "cols", [](zethus_op_desc& d) { d.cols = 8; });
  bad("zero heads", "heads", [](zethus_op_desc& d) { d.heads = 0; });
  bad("zero head_dim", "head_dim", [](zethus_op_desc& d) { d.head_dim = 0; });
  bad("eps set", "eps", [](zethus_op_desc& d) { d.eps = 1e-6; });
  bad("scalar set", "scalar", [](zethus_op_desc& d) { d.scalar = 1.0; });
  bad("no slots", "veda_tile_slots", [](zethus_op_desc& d) { d.veda_tile_slots = 0; });
  bad("a part tile of slots", "veda_tile_slots", [](zethus_op_desc& d) { d.veda_tile_slots = 200; });
  bad("negative slots", "veda_tile_slots", [](zethus_op_desc& d) { d.veda_tile_slots = -128; });
  bad("video tiles set", "veda_video_tiles", [](zethus_op_desc& d) { d.veda_video_tiles = 1; });
  bad("a negative first head", "veda_head_first", [](zethus_op_desc& d) { d.veda_head_first = -1; });
  bad("a row stride that does not cover the heads", "veda_row_stride", [](zethus_op_desc& d) { d.veda_head_first = 1; d.veda_row_stride = 256; });
  bad("a tiled stride below the heads", "veda_out_stride", [](zethus_op_desc& d) { d.veda_out_stride = 128; });
  bad("an attention field", "attention", [](zethus_op_desc& d) { d.attn_batch = 1; });
  bad("a 1.2 geometry field", "geometry", [](zethus_op_desc& d) { d.channels_in = 4; });
  bad("a descriptor that ends before the 1.5 fields", "1.5", [](zethus_op_desc& d) { d.struct_size = ZETHUS_OP_DESC_SIZE_1_4; });
  bad("a 1.1 sized descriptor", "1.5", [](zethus_op_desc& d) { d.struct_size = ZETHUS_OP_DESC_SIZE_1_1; });
  bad("a reserved field", "reserved", [](zethus_op_desc& d) { d.reserved = 1; });

  // Well formed, but too large to size: the extents are checked for overflow when the buffers are listed.
  Shape huge = s;
  huge.rows = std::int64_t{1} << 40;
  huge.packed_heads = std::int64_t{1} << 30;
  zethus_op_desc d = gated_desc(huge);
  const auto p = validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  ZT_CHECK_ERR_MSG(op_buffers(p.value()), Errc::InvalidArgument, "overflows");
}

ZT_TEST(scatter_gated, the_first_kind_nothing_owns_is_32) {
  // 1.8 took 19 and moved nothing, 1.9 took 25 and 26, 1.11 took 27, 1.12 took 28, 1.13 took 29, 1.14 took 30 and 1.15 took 31
  // (DEQUANT_Q6_K): every kind from 1 to 31 is assigned now, and what is past 31 is still not an operation.
  zethus_op_desc gelu;
  std::memset(&gelu, 0, sizeof gelu);
  gelu.struct_size = sizeof gelu;
  gelu.kind = ZETHUS_OP_GELU_TANH;
  gelu.dtype = ZETHUS_DTYPE_F32;
  gelu.rows = 2;
  gelu.cols = 8;
  ZT_CHECK_OK(validate_op_desc(&gelu));
  gelu.kind = ZETHUS_OP_DEQUANT_NVFP4 + 1;
  ZT_CHECK_ERR_MSG(validate_op_desc(&gelu), Errc::Unsupported, "kind");
  gelu.kind = 99;
  ZT_CHECK_ERR_MSG(validate_op_desc(&gelu), Errc::Unsupported, "kind");
}

// ---------------------------------------------------------------------------------------- the arithmetic

ZT_TEST(scatter_gated, every_element_is_one_fused_multiply_add_and_one_rounding_to_bf16) {
  Shape s;
  s.rows = 300;
  s.tiles = 3;  // 384 slots: 84 of them padding
  s.heads = 2;
  s.head_first = 1;
  s.packed_heads = 4;
  s.out_extra = 128;
  const Inputs in = make_inputs(s, 11);
  Canvas out(out_elements(s));
  ZT_REQUIRE_OK(run_gated(in, out));
  ZT_CHECK(out.canaries_intact());
  ZT_CHECK_EQ(differing(out, expected_out(in)), 0u);
}

ZT_TEST(scatter_gated, a_multiply_followed_by_an_add_is_not_the_same_operation) {
  // The fine output cancels most of the gated branch (x is minus the product, rounded to bf16), so what is left is small next to the
  // product and the one rounding of the fused instruction shows against the two of a multiply and an add: a device kernel that does not
  // fuse fails the comparison with the host reference on exactly these elements.
  Shape s;
  s.rows = 512;
  s.tiles = 4;
  s.heads = 2;
  s.packed_heads = 2;
  Inputs in = make_inputs(s, 23);
  Rng rng(29);
  for (float& c : in.coarse) c = 0.5f + 0.5f * std::fabs(rng.unit());
  for (std::uint16_t& g : in.gate) g = bf16_of(0.5f + 0.5f * std::fabs(rng.unit()));
  for (std::int64_t slot = 0; slot < s.slots(); ++slot) {
    const std::int32_t row = in.perm[static_cast<std::size_t>(slot)];
    if (row < 0) continue;
    for (std::int64_t h = 0; h < s.heads; ++h) {
      for (std::int64_t d = 0; d < kHeadDim; ++d) {
        const float c = in.coarse[static_cast<std::size_t>((h * s.tiles + slot / kTile) * kHeadDim + d)];
        const float g = bf16_to_f32(in.gate[static_cast<std::size_t>(row * s.row_stride() + h * kHeadDim + d)]);
        in.tiled[static_cast<std::size_t>(slot * s.out_stride() + h * kHeadDim + d)] = bf16_of(-(c * g));
      }
    }
  }
  Canvas out(out_elements(s));
  ZT_REQUIRE_OK(run_gated(in, out));
  ZT_CHECK(out.canaries_intact());
  ZT_CHECK_EQ(differing(out, expected_out(in)), 0u);

  const std::size_t unfused = differing(out, expected_out(in, true));
  std::printf("    [scatter_gated] %zu of %lld elements differ between the fused result and a multiply followed by an add\n", unfused,
              static_cast<long long>(s.rows * s.heads * kHeadDim));
  ZT_CHECK(unfused >= 1u);
}

ZT_TEST(scatter_gated, with_a_zero_gate_it_is_scatter_tiles_bit_for_bit) {
  Shape s;
  s.rows = 290;
  s.tiles = 3;
  s.heads = 2;
  s.head_first = 1;
  s.packed_heads = 4;
  s.out_extra = 64;
  Inputs in = make_inputs(s, 31, 7);
  std::fill(in.gate.begin(), in.gate.end(), std::uint16_t{0});
  Canvas gated(out_elements(s)), plain(out_elements(s));
  ZT_REQUIRE_OK(run_gated(in, gated));
  ZT_REQUIRE_OK(run_plain_scatter(in, plain));
  ZT_CHECK(gated.canaries_intact());
  ZT_CHECK_EQ(std::memcmp(gated.get(), plain.get(), static_cast<std::size_t>(s.rows * s.row_stride()) * sizeof(std::uint16_t)), 0);
}

ZT_TEST(scatter_gated, with_a_zero_coarse_branch_it_is_scatter_tiles_bit_for_bit) {
  Shape s;
  s.rows = 290;
  s.tiles = 3;
  s.heads = 2;
  s.head_first = 1;
  s.packed_heads = 4;
  s.out_extra = 64;
  Inputs in = make_inputs(s, 37, 7);
  std::fill(in.coarse.begin(), in.coarse.end(), 0.0f);
  Canvas gated(out_elements(s)), plain(out_elements(s));
  ZT_REQUIRE_OK(run_gated(in, gated));
  ZT_REQUIRE_OK(run_plain_scatter(in, plain));
  ZT_CHECK(gated.canaries_intact());
  ZT_CHECK_EQ(std::memcmp(gated.get(), plain.get(), static_cast<std::size_t>(s.rows * s.row_stride()) * sizeof(std::uint16_t)), 0);
}

// ---------------------------------------------------------------------------------------------- the layout

ZT_TEST(scatter_gated, the_coarse_branch_is_indexed_head_major_then_tile) {
  // gate 1, fine 0: a row comes out as the bf16 of the coarse value of its head and its tile. The values are small integers, exact in
  // bf16, one for every (head, tile).
  Shape s;
  s.rows = 300;
  s.tiles = 3;
  s.heads = 3;
  s.packed_heads = 3;
  Inputs in = make_inputs(s, 41);
  std::fill(in.tiled.begin(), in.tiled.end(), std::uint16_t{0});
  std::fill(in.gate.begin(), in.gate.end(), std::uint16_t{0x3F80});  // 1.0
  for (std::int64_t h = 0; h < s.heads; ++h) {
    for (std::int64_t t = 0; t < s.tiles; ++t) {
      for (std::int64_t d = 0; d < kHeadDim; ++d) in.coarse[static_cast<std::size_t>((h * s.tiles + t) * kHeadDim + d)] = static_cast<float>(h * s.tiles + t + 1);
    }
  }
  Canvas out(out_elements(s));
  ZT_REQUIRE_OK(run_gated(in, out));
  ZT_CHECK(out.canaries_intact());
  std::size_t checked = 0, wrong = 0;
  for (std::int64_t slot = 0; slot < s.slots(); ++slot) {
    const std::int32_t row = in.perm[static_cast<std::size_t>(slot)];
    if (row < 0) continue;
    for (std::int64_t h = 0; h < s.heads; ++h) {
      const std::uint16_t want = f32_to_bf16(static_cast<float>(h * s.tiles + slot / kTile + 1));
      for (std::int64_t d = 0; d < kHeadDim; ++d) {
        ++checked;
        if (out.get()[row * s.row_stride() + h * kHeadDim + d] != want) ++wrong;
      }
    }
  }
  ZT_CHECK_EQ(checked, static_cast<std::size_t>(s.rows * s.heads * kHeadDim));
  ZT_CHECK_EQ(wrong, 0u);
}

ZT_TEST(scatter_gated, a_call_over_part_of_the_heads_touches_only_those_heads) {
  Shape s;
  s.rows = 300;
  s.tiles = 3;
  s.heads = 2;
  s.head_first = 1;
  s.packed_heads = 4;
  const Inputs in = make_inputs(s, 47, 5);  // the last five rows are named by no slot
  Canvas out(out_elements(s));
  ZT_REQUIRE_OK(run_gated(in, out));
  ZT_CHECK(out.canaries_intact());
  std::size_t untouched_wrong = 0, unnamed_wrong = 0;
  for (std::int64_t r = 0; r < s.rows; ++r) {
    for (std::int64_t h = 0; h < s.packed_heads; ++h) {
      const bool covered = h >= s.head_first && h < s.head_first + s.heads;
      const bool named = r < s.rows - 5;
      for (std::int64_t d = 0; d < kHeadDim; ++d) {
        const bool kept = out.get()[r * s.row_stride() + h * kHeadDim + d] == kSentinel;
        if (!covered && !kept) ++untouched_wrong;
        if (!named && !kept) ++unnamed_wrong;
      }
    }
  }
  ZT_CHECK_EQ(untouched_wrong, 0u);
  ZT_CHECK_EQ(unnamed_wrong, 0u);
  // The heads outside the call are not touched in the spare row either (the heads inside it hold whatever the padding slots left there).
  for (const std::int64_t h : {std::int64_t{0}}) {
    for (std::int64_t d = 0; d < kHeadDim; ++d) ZT_CHECK_EQ(out.get()[s.rows * s.row_stride() + h * kHeadDim + d], kSentinel);
  }
  ZT_CHECK_EQ(differing(out, expected_out(in)), 0u);
}

ZT_TEST(scatter_gated, a_head_alone_is_the_same_as_the_head_with_the_others) {
  // The glue calls the operation once per group of heads, whatever the plan puts together: a head must not depend on its neighbours.
  Shape s;
  s.rows = 200;
  s.tiles = 2;
  s.heads = 3;
  s.packed_heads = 3;
  const Inputs in = make_inputs(s, 53, 3);
  Canvas together(out_elements(s));
  ZT_REQUIRE_OK(run_gated(in, together));

  Canvas apart((static_cast<std::size_t>(s.rows + 1) * static_cast<std::size_t>(s.row_stride())));
  for (std::int64_t h = 0; h < s.heads; ++h) {
    Shape one = s;
    one.heads = 1;
    one.head_first = h;
    one.out_extra = 0;
    Inputs part;
    part.shape = one;
    part.perm = in.perm;
    part.gate = in.gate;
    part.coarse.assign(in.coarse.begin() + static_cast<std::ptrdiff_t>(h * s.tiles * kHeadDim),
                       in.coarse.begin() + static_cast<std::ptrdiff_t>((h + 1) * s.tiles * kHeadDim));
    part.tiled.resize(static_cast<std::size_t>(s.slots() * kHeadDim));
    for (std::int64_t slot = 0; slot < s.slots(); ++slot) {
      std::copy_n(in.tiled.begin() + static_cast<std::ptrdiff_t>(slot * s.out_stride() + h * kHeadDim), kHeadDim,
                  part.tiled.begin() + static_cast<std::ptrdiff_t>(slot * kHeadDim));
    }
    const auto desc = gated_desc(one);
    ZT_REQUIRE_OK(run_host(desc,
                           {part.perm.data(), part.tiled.data(), part.coarse.data(), part.gate.data(), apart.get()},
                           static_cast<std::size_t>(s.rows * s.row_stride() + one.covered())));
  }
  ZT_CHECK_EQ(std::memcmp(together.get(), apart.get(), static_cast<std::size_t>(s.rows * s.row_stride()) * sizeof(std::uint16_t)), 0);
}

ZT_TEST(scatter_gated, padding_and_stray_entries_leave_the_packed_rows_alone_and_stay_inside_the_buffer) {
  Shape s;
  s.rows = 200;
  s.tiles = 2;
  s.heads = 2;
  s.packed_heads = 2;
  Inputs in = make_inputs(s, 59, 4);
  // Entries no caller should send, among the slots that are padding: the ABI leaves the result for such a slot unspecified, and lets it
  // reach nothing outside the buffers of the call.
  std::size_t stray = 0;
  for (std::int32_t entry : {std::int32_t{200}, std::int32_t{201}, std::int32_t{1 << 20}, std::numeric_limits<std::int32_t>::max(),
                             std::numeric_limits<std::int32_t>::min()}) {
    while (stray < in.perm.size() && in.perm[stray] >= 0) ++stray;
    ZT_REQUIRE(stray < in.perm.size());
    in.perm[stray++] = entry;
  }
  Canvas out(out_elements(s));
  ZT_REQUIRE_OK(run_gated(in, out));
  ZT_CHECK(out.canaries_intact());
  ZT_CHECK_EQ(differing(out, expected_out(in)), 0u);
}

ZT_TEST(scatter_gated, nothing_reads_or_writes_outside_the_extents_the_buffer_list_gives) {
  // The extents are tight: tiled ends at the last head the call reads of the last tiled row, gate and out at the last covered head of
  // the last row (the spare row for out). Allocating exactly that, with canaries, and running over it is the test.
  Shape s;
  s.rows = 129;
  s.tiles = 2;
  s.heads = 1;
  s.head_first = 2;
  s.packed_heads = 5;
  s.out_extra = 256;
  Inputs in = make_inputs(s, 61);
  in.tiled.resize(static_cast<std::size_t>((s.slots() - 1) * s.out_stride() + s.heads * kHeadDim));
  in.gate.resize(static_cast<std::size_t>((s.rows - 1) * s.row_stride() + s.covered()));
  Canvas out(out_elements(s));
  ZT_REQUIRE_OK(run_gated(in, out));
  ZT_CHECK(out.canaries_intact());
  ZT_CHECK_EQ(differing(out, expected_out(in)), 0u);
}
