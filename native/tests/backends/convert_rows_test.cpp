// CONVERT_ROWS (ABI 1.14) on the host: the descriptor rules, the buffer list, and the arithmetic the host reference defines. None of it touches a
// plugin, a device or a vendor library, so every build runs it. The cards' kernels are held to the same definition by hip_convert_rows_test, and the
// H3 transformer's own use of the operation (the embeddings into the residual stream, the head's rows into float32) by h3_transformer_test.
//
// What is held:
//   * the descriptor says what the operation is (kind 30, the 1.1 fields: dtype the result's type, aux_dtype the source's, F32 or BF16 each; flags 0
//     or AFFINE), and a request that is not what the kernels compute is Unsupported, not malformed;
//   * the buffer list names the operands with the extents the header gives them (the column vectors are F32 whatever the types), and nothing is in
//     place;
//   * the result is the definition of the header written again as a different algorithm (the bf16 rounding done by value, the affine step done in
//     double: convert_rows_cases.hpp), for every pair of types with and without the affine step, for widths a card takes four at a time and ones it
//     does not, over ordinary values and over the ones that give a conversion trouble (zeros, infinities and NaNs of both signs, denormals, the ties of
//     the rounding, the largest finite values);
//   * and the affine step is two roundings, not a fused multiply-add: a case whose two answers differ gives the first.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "convert_rows_cases.hpp"
#include "zethus/abi/backend.h"
#include "zethus/backend/host_ops.hpp"
#include "zethus/backend/ops.hpp"
#include "zethus/formats/dtype.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::backend;
using namespace convert_rows_cases;

static_assert(ZETHUS_ABI_VERSION_MINOR >= 14u, "CONVERT_ROWS is an ABI 1.14 operation");

namespace {

zethus_op_desc convert_desc(const Shape& s) {
  zethus_op_desc d;
  std::memset(&d, 0, sizeof d);
  d.struct_size = sizeof d;
  d.kind = ZETHUS_OP_CONVERT_ROWS;
  d.flags = s.affine ? static_cast<std::uint32_t>(ZETHUS_CONVERT_AFFINE) : 0u;
  d.dtype = static_cast<zethus_dtype>(s.to);
  d.aux_dtype = static_cast<zethus_dtype>(s.from);
  d.rows = s.rows;
  d.cols = s.cols;
  return d;
}

// Validates the descriptor, checks the operand count against its buffer list and runs the host reference.
Status run_host(const zethus_op_desc& d, const std::vector<void*>& pointers) {
  const auto p = validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  const auto buffers = op_buffers(p.value());
  ZT_REQUIRE_OK(buffers);
  ZT_REQUIRE_EQ(buffers.value().size(), pointers.size());
  OpOperands operands;
  operands.count = pointers.size();
  for (std::size_t i = 0; i < pointers.size(); ++i) operands.ptr[i] = pointers[i];
  return host_op_run(p.value(), operands);
}

// The operation on the host reference: the bytes it writes.
std::vector<std::byte> run_convert(const Shape& s, const Inputs& in) {
  std::vector<std::byte> src = in.src;
  std::vector<std::byte> out(static_cast<std::size_t>(s.rows * s.cols) * word_size(s.to), std::byte{0x5a});
  if (s.affine) {
    std::vector<std::byte> factor = encode_f32(in.factor), shift = encode_f32(in.shift);
    ZT_REQUIRE_OK(run_host(convert_desc(s), {src.data(), out.data(), factor.data(), shift.data()}));
  } else {
    ZT_REQUIRE_OK(run_host(convert_desc(s), {src.data(), out.data()}));
  }
  return out;
}

}  // namespace

// ------------------------------------------------------------------------------------------ the descriptor and the buffers

ZT_TEST(convert_rows, the_descriptor_and_the_buffer_list_say_what_the_operation_is) {
  for (const DType from : {DType::F32, DType::BF16}) {
    for (const DType to : {DType::F32, DType::BF16}) {
      for (const bool affine : {false, true}) {
        Shape s;
        s.rows = 6;
        s.cols = 48;
        s.from = from;
        s.to = to;
        s.affine = affine;
        const zethus_op_desc d = convert_desc(s);
        const auto p = validate_op_desc(&d);
        ZT_REQUIRE_OK(p);
        ZT_CHECK(p.value().kind == OpKind::ConvertRows);
        ZT_CHECK(p.value().dtype == to);
        ZT_CHECK(p.value().aux_dtype == from);
        ZT_CHECK_EQ(p.value().rows, 6);
        ZT_CHECK_EQ(p.value().cols, 48);
        ZT_CHECK_EQ(p.value().has(ZETHUS_CONVERT_AFFINE), affine);
        const auto b = op_buffers(p.value());
        ZT_REQUIRE_OK(b);
        ZT_REQUIRE_EQ(b.value().size(), affine ? 4u : 2u);
        const char* names[] = {"src", "dst", "factor", "shift"};
        const DType types[] = {from, to, DType::F32, DType::F32};
        const std::uint64_t elements[] = {6u * 48u, 6u * 48u, 48u, 48u};
        for (std::size_t i = 0; i < b.value().size(); ++i) {
          ZT_CHECK_EQ(std::string(b.value()[i].name), std::string(names[i]));
          ZT_CHECK(b.value()[i].type == types[i]);
          ZT_CHECK_EQ(b.value()[i].elements, elements[i]);
          ZT_CHECK_EQ(b.value()[i].bytes, elements[i] * dtype_size(types[i]));
          ZT_CHECK_EQ(b.value()[i].written, i == 1);
          ZT_CHECK_EQ(b.value()[i].in_place_with, -1);  // nothing is in place: the result may not overlap an operand
        }
        const std::string text = describe_op(p.value());
        ZT_CHECK(text.find("CONVERT_ROWS") != std::string::npos);
        ZT_CHECK(text.find("rows=6") != std::string::npos);
        ZT_CHECK(text.find("cols=48") != std::string::npos);
        ZT_CHECK_EQ(text.find("AFFINE") != std::string::npos, affine);
      }
    }
  }
}

ZT_TEST(convert_rows, what_the_kernels_do_not_compute_is_unsupported_not_malformed) {
  for (const zethus_dtype type : {ZETHUS_DTYPE_F16, ZETHUS_DTYPE_F64, ZETHUS_DTYPE_I8, ZETHUS_DTYPE_I32}) {
    zethus_op_desc d = convert_desc({});
    d.dtype = type;
    ZT_CHECK_ERR_MSG(validate_op_desc(&d), Errc::Unsupported, "CONVERT_ROWS");
    d = convert_desc({});
    d.aux_dtype = type;
    ZT_CHECK_ERR_MSG(validate_op_desc(&d), Errc::Unsupported, "CONVERT_ROWS");
  }
}

ZT_TEST(convert_rows, a_malformed_descriptor_is_invalid_and_names_the_field) {
  const auto bad = [&](const char* what, const char* mentions, auto edit) {
    zethus_op_desc d = convert_desc({});
    edit(d);
    const auto p = validate_op_desc(&d);
    if (p.ok() || p.error().code != Errc::InvalidArgument || p.error().message.find(mentions) == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__, std::string(what) + ": expected InvalidArgument mentioning '" + mentions + "', got " + zt::error_text(p));
    }
  };
  bad("an undefined flag", "flag", [](zethus_op_desc& d) { d.flags = 2; });
  bad("AFFINE with another flag", "flag", [](zethus_op_desc& d) { d.flags = ZETHUS_CONVERT_AFFINE | 4u; });
  bad("no aux_dtype", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = ZETHUS_DTYPE_INVALID; });
  bad("an aux_dtype that is no dtype", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = static_cast<zethus_dtype>(99); });
  bad("no dtype", "dtype", [](zethus_op_desc& d) { d.dtype = ZETHUS_DTYPE_INVALID; });
  bad("no rows", "rows", [](zethus_op_desc& d) { d.rows = 0; });
  bad("no cols", "cols", [](zethus_op_desc& d) { d.cols = 0; });
  bad("negative rows", "rows", [](zethus_op_desc& d) { d.rows = -3; });
  bad("heads", "heads", [](zethus_op_desc& d) { d.heads = 1; });
  bad("head_dim", "head_dim", [](zethus_op_desc& d) { d.head_dim = 16; });
  bad("an eps", "eps", [](zethus_op_desc& d) { d.eps = 1e-6; });
  bad("a scalar", "scalar", [](zethus_op_desc& d) { d.scalar = 2.0; });
  bad("a reserved field", "reserved", [](zethus_op_desc& d) { d.reserved = 1; });
  bad("a 1.2 geometry field", "geometry", [](zethus_op_desc& d) { d.channels_in = 4; });
  bad("an attention field", "attention", [](zethus_op_desc& d) { d.attn_batch = 1; });
  bad("a Veda field", "Veda", [](zethus_op_desc& d) { d.veda_tile_slots = 128; });

  // Well formed, but too large to size: the extents are checked for overflow when the buffers are listed.
  Shape huge;
  huge.rows = std::int64_t{1} << 62;
  huge.cols = std::int64_t{1} << 20;
  const zethus_op_desc huge_desc = convert_desc(huge);
  const auto p = validate_op_desc(&huge_desc);
  ZT_REQUIRE_OK(p);
  ZT_CHECK_ERR_MSG(op_buffers(p.value()), Errc::InvalidArgument, "overflow");
}

ZT_TEST(convert_rows, a_1_1_sized_descriptor_carries_the_operation) {
  // The operation reads the 1.1 fields (rows, cols, dtype, aux_dtype, flags) and nothing past them.
  zethus_op_desc d = convert_desc({});
  d.struct_size = ZETHUS_OP_DESC_SIZE_1_1;
  ZT_CHECK_OK(validate_op_desc(&d));
}

// ------------------------------------------------------------------------------------------ the arithmetic

ZT_TEST(convert_rows, a_few_values_worked_by_hand) {
  // float32 to bf16: 1.0 stays, 1 + 2^-8 is the tie between 0x3f80 and 0x3f81 and goes to the even one (0x3f80), 1 + 2^-7 + 2^-8 is the tie between
  // 0x3f81 and 0x3f82 and goes to the even one (0x3f82), -2.5 is exact (0xc020), 0.1f = 0x3dcccccd rounds up to 0x3dcd
  {
    Shape s;
    s.rows = 1;
    s.cols = 5;
    s.from = DType::F32;
    s.to = DType::BF16;
    Inputs in;
    in.src = encode_f32({1.0f, 1.00390625f, 1.01171875f, -2.5f, 0.1f});
    const std::vector<std::byte> got = run_convert(s, in);
    const std::uint16_t want[] = {0x3f80u, 0x3f80u, 0x3f82u, 0xc020u, 0x3dcdu};
    ZT_REQUIRE_EQ(got.size(), sizeof want);
    for (std::size_t i = 0; i < 5; ++i) ZT_CHECK_EQ(word_bits(s, got, i), static_cast<std::uint32_t>(want[i]));
  }
  // bf16 to float32 is exact: the bits move up sixteen places
  {
    Shape s;
    s.rows = 1;
    s.cols = 3;
    s.from = DType::BF16;
    s.to = DType::F32;
    Inputs in;
    const std::uint16_t halves[] = {0x3f80u, 0xc020u, 0x0001u};
    in.src.resize(sizeof halves);
    std::memcpy(in.src.data(), halves, sizeof halves);
    const std::vector<std::byte> got = run_convert(s, in);
    ZT_CHECK_EQ(word_bits(s, got, 0), 0x3f800000u);
    ZT_CHECK_EQ(word_bits(s, got, 1), 0xc0200000u);
    ZT_CHECK_EQ(word_bits(s, got, 2), 0x00010000u);
  }
  // the affine step is per column: every row of {1, 1, 1, 1} becomes {1 * 1 + 10, 1 * 2 + 20, 1 * 3 + 30, 1 * 4 + 40}
  {
    Shape s;
    s.rows = 3;
    s.cols = 4;
    s.from = DType::F32;
    s.to = DType::F32;
    s.affine = true;
    Inputs in;
    in.src = encode_f32(std::vector<float>(12, 1.0f));
    in.factor = {1.0f, 2.0f, 3.0f, 4.0f};
    in.shift = {10.0f, 20.0f, 30.0f, 40.0f};
    const std::vector<std::byte> got = run_convert(s, in);
    const float want[] = {11.0f, 22.0f, 33.0f, 44.0f};
    for (std::size_t i = 0; i < 12; ++i) ZT_CHECK_EQ(word_bits(s, got, i), bits_of(want[i % 4]));
  }
  // and its result is rounded once, to the type of the destination: 3 * 2 + 1 = 7 is exact in bf16, 3 * 2.001 + 1 is not
  {
    Shape s;
    s.rows = 1;
    s.cols = 2;
    s.from = DType::F32;
    s.to = DType::BF16;
    s.affine = true;
    Inputs in;
    in.src = encode_f32({3.0f, 3.0f});
    in.factor = {2.0f, 2.001f};
    in.shift = {1.0f, 1.0f};
    const std::vector<std::byte> got = run_convert(s, in);
    ZT_CHECK_EQ(word_bits(s, got, 0), 0x40e0u);  // 7.0
    const float second = static_cast<float>(static_cast<double>(3.0f * 2.001f) + 1.0);  // 7.003 as float32, the bf16 of it by value:
    ZT_CHECK_EQ(word_bits(s, got, 1), bits_of(bf16_by_value(second)) >> 16);
  }
}

ZT_TEST(convert_rows, the_result_is_the_definition_of_the_header) {
  std::size_t cases = 0, wrong_words = 0;
  std::uint64_t seed = 1;
  for (const Shape& s : shapes()) {
    for (const bool specials : {false, true}) {
      const Inputs in = make_inputs(s, ++seed, specials);
      const Expected want = definition(s, in);
      const std::vector<std::byte> got = run_convert(s, in);
      std::size_t first = 0;
      const std::size_t wrong = differing_words(s, got, want, &first);
      if (wrong != 0) {
        std::printf("    [convert_rows] %s%s: %zu of %zu words differ from the definition, the first at %zu (host %08x, definition %08x)\n",
                    label(s).c_str(), specials ? " with specials" : "", wrong, want.bits.size(), first, word_bits(s, got, first), want.bits[first]);
      }
      ++cases;
      wrong_words += wrong;
    }
  }
  std::printf("    [convert_rows] %zu cases against the definition: %zu words differ\n", cases, wrong_words);
  ZT_CHECK_EQ(wrong_words, 0u);
}

ZT_TEST(convert_rows, a_conversion_without_the_affine_step_keeps_every_payload_the_type_holds) {
  // float32 to float32 and bf16 to float32 keep the bits of a NaN (a signalling one too); anything to bf16 quiets it, keeping the sign and the high
  // payload bits (a payload that lives only in the low bits becomes the quiet NaN 0x7fc0, never an infinity)
  const std::uint32_t nans[] = {0x7f800001u, 0xff80ffffu, 0x7fc12345u, 0xffc00000u, 0x7fa00000u, 0x7f812345u};
  Shape s;
  s.rows = 1;
  s.cols = 6;
  s.from = DType::F32;
  Inputs in;
  std::vector<float> values;
  for (const std::uint32_t bits : nans) values.push_back(float_from_bits(bits));
  in.src = encode_f32(values);
  s.to = DType::F32;
  const std::vector<std::byte> same = run_convert(s, in);
  for (std::size_t i = 0; i < 6; ++i) ZT_CHECK_EQ(word_bits(s, same, i), nans[i]);
  s.to = DType::BF16;
  const std::vector<std::byte> narrow = run_convert(s, in);
  for (std::size_t i = 0; i < 6; ++i) ZT_CHECK_EQ(word_bits(s, narrow, i), (nans[i] >> 16) | 0x0040u);
  ZT_CHECK_EQ(word_bits(s, narrow, 0), 0x7fc0u);
  ZT_CHECK_EQ(word_bits(s, narrow, 1), 0xffc0u);

  // bf16 sources: a signalling NaN widens as it is, and is quieted when it stays bf16
  const std::uint16_t halves[] = {0x7f81u, 0xff81u, 0x7fc1u};
  s.from = DType::BF16;
  s.cols = 3;
  in.src.resize(sizeof halves);
  std::memcpy(in.src.data(), halves, sizeof halves);
  s.to = DType::F32;
  const std::vector<std::byte> widened = run_convert(s, in);
  for (std::size_t i = 0; i < 3; ++i) ZT_CHECK_EQ(word_bits(s, widened, i), static_cast<std::uint32_t>(halves[i]) << 16);
  s.to = DType::BF16;
  const std::vector<std::byte> kept = run_convert(s, in);
  for (std::size_t i = 0; i < 3; ++i) ZT_CHECK_EQ(word_bits(s, kept, i), static_cast<std::uint32_t>(halves[i] | 0x0040u));
}

ZT_TEST(convert_rows, the_affine_step_is_two_roundings_not_a_fused_multiply_add) {
  // The inputs are chosen so that the product needs one more bit than a float32 has: rounded, it cancels against the shift exactly (a +0), where a
  // fused multiply-add keeps the rounding error (about 6e-8).
  for (const DType from : {DType::F32, DType::BF16}) {
    for (const DType to : {DType::F32, DType::BF16}) {
      Shape s;
      s.rows = 3;
      s.cols = 16;
      s.from = from;
      s.to = to;
      s.affine = true;
      const Inputs in = fused_trap_inputs(s);
      const std::vector<std::byte> got = run_convert(s, in);
      const Expected want = definition(s, in);
      ZT_CHECK_EQ(differing_words(s, got, want), 0u);
      for (std::size_t i = 0; i < static_cast<std::size_t>(s.rows * s.cols); ++i) {
        ZT_CHECK_EQ(want.bits[i], 0u);  // the definition itself says +0: the trap is set
        ZT_CHECK_EQ(word_bits(s, got, i), 0u);
      }
    }
  }
}

ZT_TEST(convert_rows, the_signs_of_zeros_and_the_infinities_survive_the_affine_step_as_ieee_says) {
  // x * factor: -0 * 1 = -0, 0 * -1 = -0, inf * 0 = NaN; + shift: -0 + -0 = -0, -0 + 0 = +0, inf + -inf = NaN
  Shape s;
  s.rows = 1;
  s.cols = 6;
  s.from = DType::F32;
  s.to = DType::F32;
  s.affine = true;
  const float inf = std::numeric_limits<float>::infinity();
  Inputs in;
  in.src = encode_f32({-0.0f, 0.0f, inf, -0.0f, inf, 2.0f});
  in.factor = {1.0f, -1.0f, 0.0f, 1.0f, 1.0f, 0.5f};
  in.shift = {-0.0f, -0.0f, 0.0f, 0.0f, -inf, -1.0f};
  const std::vector<std::byte> got = run_convert(s, in);
  ZT_CHECK_EQ(word_bits(s, got, 0), 0x80000000u);               // -0 * 1 = -0; -0 + -0 = -0
  ZT_CHECK_EQ(word_bits(s, got, 1), 0x80000000u);               // 0 * -1 = -0; -0 + -0 = -0
  ZT_CHECK((word_bits(s, got, 2) & 0x7fffffffu) > 0x7f800000u);  // inf * 0 = NaN
  ZT_CHECK_EQ(word_bits(s, got, 3), 0x00000000u);               // -0 * 1 = -0; -0 + +0 = +0
  ZT_CHECK((word_bits(s, got, 4) & 0x7fffffffu) > 0x7f800000u);  // inf + -inf = NaN
  ZT_CHECK_EQ(word_bits(s, got, 5), 0x00000000u);               // 2 * 0.5 - 1 = +0
}
