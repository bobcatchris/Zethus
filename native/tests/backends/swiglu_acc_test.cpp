// SWIGLU_ACC (ABI 1.12) on the host: the descriptor rules, the buffer list, and the arithmetic the host reference defines, which is the
// arithmetic of the chain it replaces in FastH3's feed-forward (a DEQUANT_ACC over the gate half's int32 sums, one over the value half's, a
// ROW_NORM with SILU over the gate, and a MUL: four operations, each storing its result in the activation type). None of it touches a plugin,
// a device or a vendor library, so every build runs it. The cards' kernel is held to the chain on the card by hip_swiglu_acc_test, and the H3
// block's own use of the operation by h3_w8a8_block_test.
//
// What is held:
//   * the descriptor says what the operation is (kind 28, the 1.1 fields: rows are tokens, cols the width of one half, dtype the result's,
//     aux_dtype the scales' F32), and a request that is not what the kernels compute is Unsupported, not malformed;
//   * the buffer list names the operands with the extents the header gives them, and nothing is in place;
//   * the result is the definition of the header, written again here from its formulas, over F32 and BF16 results, for widths a card takes
//     four at a time and widths it does not, with the sums, the scales and the values that give a kernel trouble (zeros of both signs, a zero
//     row scale, extreme sums, activations far into the saturated tails of the sigmoid);
//   * and the result is the chain's, to the bit, run here operation by operation on the host reference.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string>
#include <vector>

#include "zethus/abi/backend.h"
#include "zethus/backend/host_ops.hpp"
#include "zethus/backend/ops.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::backend;

static_assert(ZETHUS_ABI_VERSION_MINOR >= 12u, "SWIGLU_ACC is an ABI 1.12 operation");

// Where the test writes the arithmetic of the definition it does so with one rounding to the type per formula, as the header says; a compiler
// that contracted a product and a sum into a fused multiply-add would round where the definition does not.
#ifdef _MSC_VER
#pragma fp_contract(off)
#endif

namespace {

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
  // A standard normal (Box-Muller).
  float normal() {
    const double u1 = (static_cast<double>(next() >> 11) + 1.0) / 9007199254740993.0;
    const double u2 = static_cast<double>(next() >> 11) / 9007199254740992.0;
    return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
  }
  // Uniform in [0, 1).
  double unit() { return static_cast<double>(next() >> 11) / 9007199254740992.0; }

 private:
  std::uint64_t state_;
};

float round_to(DType type, float value) { return type == DType::BF16 ? bf16_to_f32(f32_to_bf16(value)) : value; }

std::vector<std::byte> encode_f32(const std::vector<float>& values) {
  std::vector<std::byte> out(values.size() * 4);
  if (!values.empty()) std::memcpy(out.data(), values.data(), out.size());
  return out;
}

std::vector<std::byte> encode_i32(const std::vector<std::int32_t>& values) {
  std::vector<std::byte> out(values.size() * 4);
  if (!values.empty()) std::memcpy(out.data(), values.data(), out.size());
  return out;
}

std::vector<float> decode(DType type, const std::vector<std::byte>& bytes) {
  std::vector<float> out(bytes.size() / dtype_size(type));
  for (std::size_t i = 0; i < out.size(); ++i) {
    if (type == DType::BF16) {
      std::uint16_t bits;
      std::memcpy(&bits, bytes.data() + i * 2, 2);
      out[i] = bf16_to_f32(bits);
    } else {
      std::memcpy(&out[i], bytes.data() + i * 4, 4);
    }
  }
  return out;
}

std::uint32_t bits_of(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof bits);
  return bits;
}

struct Shape {
  std::int64_t rows{4}, cols{16};
  DType type{DType::BF16};
};

std::string label(const Shape& s) { return std::string(dtype_name(s.type)) + " rows=" + std::to_string(s.rows) + " cols=" + std::to_string(s.cols); }

zethus_op_desc plain_desc(zethus_op_kind kind, DType type, std::int64_t rows, std::int64_t cols) {
  zethus_op_desc d;
  std::memset(&d, 0, sizeof d);
  d.struct_size = sizeof d;
  d.kind = kind;
  d.dtype = static_cast<zethus_dtype>(type);
  d.rows = rows;
  d.cols = cols;
  return d;
}

zethus_op_desc swiglu_desc(const Shape& s) {
  zethus_op_desc d = plain_desc(ZETHUS_OP_SWIGLU_ACC, s.type, s.rows, s.cols);
  d.aux_dtype = ZETHUS_DTYPE_F32;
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

// The inputs of a case: the int32 sums of both halves, the activation's row scales and the two halves' column scales. The values are those of
// a W8A8 feed-forward (sums of int8 products over thousands of terms, scales of a few hundredths and a few thousandths, activations of a few units
// with outliers) and, with `specials`, the ones that give a kernel trouble.
struct Inputs {
  std::vector<std::int32_t> gate, value;
  std::vector<float> row, gate_scale, value_scale;
};

Inputs make_inputs(const Shape& s, std::uint64_t seed, bool specials) {
  Rng rng(seed);
  Inputs in;
  const std::size_t rows = static_cast<std::size_t>(s.rows), cols = static_cast<std::size_t>(s.cols), n = rows * cols;
  const auto sum = [&rng](std::size_t i, double spread) {
    double v = static_cast<double>(rng.normal()) * spread;
    if (i % 17 == 3) v *= 40.0;  // outliers
    return static_cast<std::int32_t>(std::clamp(v, -2.0e9, 2.0e9));
  };
  in.gate.resize(n);
  in.value.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    in.gate[i] = sum(i, 4.0e4);
    in.value[i] = sum(i + 5, 3.0e4);
  }
  in.row.resize(rows);
  for (float& r : in.row) r = static_cast<float>(2.0e-3 + 2.0e-2 * rng.unit());
  in.gate_scale.resize(cols);
  in.value_scale.resize(cols);
  for (std::size_t c = 0; c < cols; ++c) {
    in.gate_scale[c] = static_cast<float>(1.0e-4 + 1.0e-2 * rng.unit());
    in.value_scale[c] = static_cast<float>(1.0e-4 + 1.0e-2 * rng.unit());
  }
  if (specials) {
    // sums of zero, of both signs of one, and the extremes of the type (the conversion to float32 rounds them)
    for (std::size_t i = 0; i < n; i += 11) in.gate[i] = 0;
    for (std::size_t i = 1; i < n; i += 13) in.value[i] = i % 2 == 0 ? 1 : -1;
    for (std::size_t i = 2; i < n; i += 29) in.gate[i] = i % 2 == 0 ? std::numeric_limits<std::int32_t>::max() : std::numeric_limits<std::int32_t>::min();
    for (std::size_t i = 4; i < n; i += 31) in.value[i] = i % 2 == 0 ? std::numeric_limits<std::int32_t>::min() : std::numeric_limits<std::int32_t>::max();
    // a row whose scale is zero (an activation row of zeros), and zero scales of both signs in some columns: a zero times a sum is a zero of
    // the product's sign, and the chain keeps it
    if (rows > 1) in.row[1] = 0.0f;
    for (std::size_t c = 0; c < cols; c += 7) in.gate_scale[c] = c % 2 == 0 ? 0.0f : -0.0f;
    for (std::size_t c = 3; c < cols; c += 9) in.value_scale[c] = c % 2 == 0 ? -0.0f : 0.0f;
    // a negative scale, and activations far into the tails of the sigmoid (the exponential overflows or underflows there: the factor is 0 or 1)
    if (cols > 1) in.gate_scale[1] = -in.gate_scale[1];
    if (rows > 2) in.row[2] = 40.0f;  // the activations of this row are in the thousands, positive and negative
  }
  return in;
}

// ---------------------------------------------------------------------------------------- the definition, written again

float definition_one(DType type, std::int32_t gate_sum, std::int32_t value_sum, float row_scale, float gate_scale, float value_scale) {
  const float g = round_to(type, (static_cast<float>(gate_sum) * row_scale) * gate_scale);
  const float u = round_to(type, (static_cast<float>(value_sum) * row_scale) * value_scale);
  float activated = g;
  activated *= 1.0f / (1.0f + std::exp(-activated));
  return round_to(type, round_to(type, activated) * u);
}

std::vector<float> definition(const Shape& s, const Inputs& in) {
  std::vector<float> out(in.gate.size());
  for (std::int64_t r = 0; r < s.rows; ++r) {
    for (std::int64_t c = 0; c < s.cols; ++c) {
      const std::size_t i = static_cast<std::size_t>(r * s.cols + c);
      out[i] = definition_one(s.type, in.gate[i], in.value[i], in.row[static_cast<std::size_t>(r)], in.gate_scale[static_cast<std::size_t>(c)],
                              in.value_scale[static_cast<std::size_t>(c)]);
    }
  }
  return out;
}

// ---------------------------------------------------------------------------------------- the chain, on the host reference

// What the H3 block runs in place of SWIGLU_ACC (h3_block.cpp: int8_product twice, silu, multiply), on the host reference.
std::vector<std::byte> chain(const Shape& s, const Inputs& in) {
  const std::size_t n = in.gate.size();
  const std::vector<std::byte> gate = encode_i32(in.gate), value = encode_i32(in.value), row = encode_f32(in.row), gate_scale = encode_f32(in.gate_scale),
                               value_scale = encode_f32(in.value_scale);
  std::vector<std::byte> g(n * dtype_size(s.type)), u(n * dtype_size(s.type));
  zethus_op_desc dequant = plain_desc(ZETHUS_OP_DEQUANT_ACC, s.type, s.rows, s.cols);
  dequant.aux_dtype = ZETHUS_DTYPE_F32;
  auto as_pointers = [](std::initializer_list<const std::vector<std::byte>*> list, std::vector<std::byte>* out) {
    std::vector<void*> pointers;
    for (const std::vector<std::byte>* v : list) pointers.push_back(const_cast<std::byte*>(v->data()));
    pointers.push_back(out->data());
    return pointers;
  };
  ZT_REQUIRE_OK(run_host(dequant, as_pointers({&gate, &row, &gate_scale}, &g)));
  ZT_REQUIRE_OK(run_host(dequant, as_pointers({&value, &row, &value_scale}, &u)));
  zethus_op_desc silu = plain_desc(ZETHUS_OP_ROW_NORM, s.type, s.rows, s.cols);
  silu.flags = ZETHUS_ROWNORM_SILU;
  ZT_REQUIRE_OK(run_host(silu, {g.data(), g.data()}));
  const zethus_op_desc mul = plain_desc(ZETHUS_OP_MUL, s.type, s.rows, s.cols);
  ZT_REQUIRE_OK(run_host(mul, {g.data(), u.data(), g.data()}));
  return g;
}

// ---------------------------------------------------------------------------------------- the operation, on the host reference

std::vector<std::byte> fused(const Shape& s, const Inputs& in) {
  std::vector<std::byte> gate = encode_i32(in.gate), value = encode_i32(in.value), row = encode_f32(in.row), gate_scale = encode_f32(in.gate_scale),
                         value_scale = encode_f32(in.value_scale), out(in.gate.size() * dtype_size(s.type), std::byte{0x5a});
  ZT_REQUIRE_OK(run_host(swiglu_desc(s), {gate.data(), value.data(), row.data(), gate_scale.data(), value_scale.data(), out.data()}));
  return out;
}

std::size_t differing_words(DType type, const std::vector<std::byte>& a, const std::vector<std::byte>& b, std::size_t* first = nullptr) {
  ZT_REQUIRE_EQ(a.size(), b.size());
  const std::size_t size = dtype_size(type);
  std::size_t wrong = 0;
  for (std::size_t i = 0; i < a.size(); i += size) {
    if (std::memcmp(a.data() + i, b.data() + i, size) != 0) {
      if (wrong == 0 && first != nullptr) *first = i / size;
      ++wrong;
    }
  }
  return wrong;
}

const Shape kShapes[] = {
    {3, 16, DType::BF16},    // a multiple of four, one row of the vector path per row
    {3, 16, DType::F32},     // the same in float32
    {5, 7, DType::BF16},     // a width that is not a multiple of four
    {5, 7, DType::F32},      // the same in float32
    {4, 1, DType::BF16},     // one column
    {1, 64, DType::F32},     // one row
    {33, 48, DType::BF16},   // a few rows of a few quads
    {2, 14336, DType::BF16}, // FastH3's feed-forward width
    {2, 14336, DType::F32},  // the same in float32
    {6, 130, DType::BF16},   // two past a multiple of four
};

}  // namespace

// ------------------------------------------------------------------------------------------ the descriptor and the buffers

ZT_TEST(swiglu_acc, the_descriptor_and_the_buffer_list_say_what_the_operation_is) {
  Shape s;
  s.rows = 6;
  s.cols = 48;
  s.type = DType::BF16;
  const zethus_op_desc d = swiglu_desc(s);
  const auto p = validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  ZT_CHECK(p.value().kind == OpKind::SwigluAcc);
  ZT_CHECK(p.value().dtype == DType::BF16);
  ZT_CHECK(p.value().aux_dtype == DType::F32);
  ZT_CHECK_EQ(p.value().rows, 6);
  ZT_CHECK_EQ(p.value().cols, 48);
  const auto b = op_buffers(p.value());
  ZT_REQUIRE_OK(b);
  ZT_REQUIRE_EQ(b.value().size(), 6u);
  const char* names[] = {"gate_acc", "value_acc", "row_scale", "gate_scale", "value_scale", "out"};
  const DType types[] = {DType::I32, DType::I32, DType::F32, DType::F32, DType::F32, DType::BF16};
  const std::uint64_t elements[] = {6u * 48u, 6u * 48u, 6u, 48u, 48u, 6u * 48u};
  const std::uint64_t sizes[] = {4u, 4u, 4u, 4u, 4u, 2u};
  for (std::size_t i = 0; i < 6; ++i) {
    ZT_CHECK_EQ(std::string(b.value()[i].name), std::string(names[i]));
    ZT_CHECK(b.value()[i].type == types[i]);
    ZT_CHECK_EQ(b.value()[i].elements, elements[i]);
    ZT_CHECK_EQ(b.value()[i].bytes, elements[i] * sizes[i]);
    ZT_CHECK_EQ(b.value()[i].written, i == 5);
    ZT_CHECK_EQ(b.value()[i].in_place_with, -1);  // nothing is in place: the result may not overlap an operand
  }
  const std::string text = describe_op(p.value());
  ZT_CHECK(text.find("SWIGLU_ACC") != std::string::npos);
  ZT_CHECK(text.find("rows=6") != std::string::npos);
  ZT_CHECK(text.find("cols=48") != std::string::npos);

  // a float32 result is 4 bytes a word
  s.type = DType::F32;
  const zethus_op_desc f = swiglu_desc(s);
  const auto pf = validate_op_desc(&f);
  ZT_REQUIRE_OK(pf);
  const auto bf = op_buffers(pf.value());
  ZT_REQUIRE_OK(bf);
  ZT_CHECK(bf.value()[5].type == DType::F32);
  ZT_CHECK_EQ(bf.value()[5].bytes, 6u * 48u * 4u);
}

ZT_TEST(swiglu_acc, what_the_kernels_do_not_compute_is_unsupported_not_malformed) {
  for (const zethus_dtype type : {ZETHUS_DTYPE_F16, ZETHUS_DTYPE_F64, ZETHUS_DTYPE_I8, ZETHUS_DTYPE_I32}) {
    zethus_op_desc d = swiglu_desc({});
    d.dtype = type;
    ZT_CHECK_ERR_MSG(validate_op_desc(&d), Errc::Unsupported, "SWIGLU_ACC");
  }
  for (const zethus_dtype type : {ZETHUS_DTYPE_F16, ZETHUS_DTYPE_BF16, ZETHUS_DTYPE_F64, ZETHUS_DTYPE_I32}) {
    zethus_op_desc d = swiglu_desc({});
    d.aux_dtype = type;
    ZT_CHECK_ERR_MSG(validate_op_desc(&d), Errc::Unsupported, "SWIGLU_ACC");
  }
}

ZT_TEST(swiglu_acc, a_malformed_descriptor_is_invalid_and_names_the_field) {
  const auto bad = [&](const char* what, const char* mentions, auto edit) {
    zethus_op_desc d = swiglu_desc({});
    edit(d);
    const auto p = validate_op_desc(&d);
    if (p.ok() || p.error().code != Errc::InvalidArgument || p.error().message.find(mentions) == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__, std::string(what) + ": expected InvalidArgument mentioning '" + mentions + "', got " + zt::error_text(p));
    }
  };
  bad("a flag", "flag", [](zethus_op_desc& d) { d.flags = 1; });
  bad("no aux_dtype", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = ZETHUS_DTYPE_INVALID; });
  bad("an aux_dtype that is no dtype", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = static_cast<zethus_dtype>(99); });
  bad("no rows", "rows", [](zethus_op_desc& d) { d.rows = 0; });
  bad("no cols", "cols", [](zethus_op_desc& d) { d.cols = 0; });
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
  const zethus_op_desc huge_desc = swiglu_desc(huge);
  const auto p = validate_op_desc(&huge_desc);
  ZT_REQUIRE_OK(p);
  ZT_CHECK_ERR_MSG(op_buffers(p.value()), Errc::InvalidArgument, "overflow");
}

ZT_TEST(swiglu_acc, a_1_1_sized_descriptor_carries_the_operation) {
  // The operation reads the 1.1 fields (rows, cols, dtype, aux_dtype) and nothing past them.
  zethus_op_desc d = swiglu_desc({});
  d.struct_size = ZETHUS_OP_DESC_SIZE_1_1;
  ZT_CHECK_OK(validate_op_desc(&d));
}

// ------------------------------------------------------------------------------------------ the arithmetic

ZT_TEST(swiglu_acc, a_few_values_worked_by_hand) {
  // one row, two columns, float32: the row scale is 1, so the products are the sums times the column scales
  //   gate  = {1 * 1.0, -1 * 1.0} = {1, -1};  value = {1 * 2.0, 4 * 0.5} = {2, 2}
  //   silu(1) = 1 / (1 + e^-1) = 0.7310585786300049, silu(-1) = -1 / (1 + e) = -0.2689414213699951
  Shape s;
  s.rows = 1;
  s.cols = 2;
  s.type = DType::F32;
  Inputs in;
  in.gate = {1, -1};
  in.value = {1, 4};
  in.row = {1.0f};
  in.gate_scale = {1.0f, 1.0f};
  in.value_scale = {2.0f, 0.5f};
  const std::vector<float> got = decode(DType::F32, fused(s, in));
  ZT_REQUIRE_EQ(got.size(), 2u);
  ZT_CHECK(std::fabs(static_cast<double>(got[0]) - 2.0 * 0.7310585786300049) < 1e-6);
  ZT_CHECK(std::fabs(static_cast<double>(got[1]) - 2.0 * -0.2689414213699951) < 1e-6);
  // a zero gate gives a zero (silu(0) = 0 * 1/2), whatever the value is
  in.gate = {0, 0};
  const std::vector<float> zero = decode(DType::F32, fused(s, in));
  ZT_CHECK_EQ(zero[0], 0.0f);
  ZT_CHECK_EQ(zero[1], 0.0f);
}

ZT_TEST(swiglu_acc, the_result_is_the_definition_of_the_header) {
  std::size_t cases = 0, wrong_words = 0;
  std::uint64_t seed = 1;
  for (const Shape& s : kShapes) {
    for (const bool specials : {false, true}) {
      const Inputs in = make_inputs(s, ++seed, specials);
      const std::vector<float> want = definition(s, in);
      const std::vector<float> got = decode(s.type, fused(s, in));
      ZT_REQUIRE_EQ(got.size(), want.size());
      std::size_t wrong = 0, first = 0;
      for (std::size_t i = 0; i < want.size(); ++i) {
        if (bits_of(got[i]) != bits_of(want[i])) {
          if (wrong == 0) first = i;
          ++wrong;
        }
      }
      if (wrong != 0) {
        std::printf("    [swiglu_acc] %s%s: %zu of %zu words differ from the definition, the first at %zu (host %08x = %.9g, definition %08x = %.9g)\n",
                    label(s).c_str(), specials ? " with specials" : "", wrong, want.size(), first, bits_of(got[first]), static_cast<double>(got[first]),
                    bits_of(want[first]), static_cast<double>(want[first]));
      }
      ++cases;
      wrong_words += wrong;
    }
  }
  std::printf("    [swiglu_acc] %zu cases against the definition: %zu words differ\n", cases, wrong_words);
  ZT_CHECK_EQ(wrong_words, 0u);
}

ZT_TEST(swiglu_acc, the_result_is_the_chain_to_the_bit) {
  std::size_t cases = 0, wrong_words = 0;
  std::uint64_t seed = 100;
  for (const Shape& s : kShapes) {
    for (const bool specials : {false, true}) {
      const Inputs in = make_inputs(s, ++seed, specials);
      const std::vector<std::byte> want = chain(s, in), got = fused(s, in);
      std::size_t first = 0;
      const std::size_t wrong = differing_words(s.type, got, want, &first);
      if (wrong != 0) {
        const std::vector<float> g = decode(s.type, got), w = decode(s.type, want);
        std::printf("    [swiglu_acc] %s%s: %zu of %zu words differ from the chain, the first at %zu (fused %08x = %.9g, chain %08x = %.9g)\n",
                    label(s).c_str(), specials ? " with specials" : "", wrong, w.size(), first, bits_of(g[first]), static_cast<double>(g[first]),
                    bits_of(w[first]), static_cast<double>(w[first]));
      }
      ++cases;
      wrong_words += wrong;
    }
  }
  std::printf("    [swiglu_acc] %zu cases against the chain: %zu words differ\n", cases, wrong_words);
  ZT_CHECK_EQ(wrong_words, 0u);
}

ZT_TEST(swiglu_acc, every_result_is_finite_for_finite_inputs_and_the_tails_of_the_sigmoid_are_exact) {
  // far into the tails: the factor is 1 for a large positive gate (the exponential underflows) and 0 for a large negative one (it overflows),
  // so the activation is the gate itself, or a zero of the gate's sign
  Shape s;
  s.rows = 1;
  s.cols = 4;
  s.type = DType::F32;
  Inputs in;
  in.gate = {2000000000, -2000000000, 1000000, -1000000};
  in.value = {1, 1, 1, 1};
  in.row = {1.0f};
  in.gate_scale = {1.0f, 1.0f, 1.0f, 1.0f};
  in.value_scale = {1.0f, 1.0f, 1.0f, 1.0f};
  const std::vector<float> got = decode(DType::F32, fused(s, in));
  ZT_REQUIRE_EQ(got.size(), 4u);
  ZT_CHECK_EQ(got[0], static_cast<float>(2000000000));
  ZT_CHECK_EQ(bits_of(got[1]), bits_of(-0.0f));
  ZT_CHECK_EQ(got[2], 1000000.0f);
  ZT_CHECK_EQ(bits_of(got[3]), bits_of(-0.0f));
  for (const float v : got) ZT_CHECK(std::isfinite(v));
}
