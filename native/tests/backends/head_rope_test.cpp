// HEAD_ROPE (ABI 1.11) on the host: the descriptor rules, the buffer list, and the arithmetic the host reference defines, which is the
// arithmetic of the chain it replaces in FastH3's attention (a weighted RMS norm over every head, a product with the exchange matrix, a
// product with the expanded cos table, one with the expanded sin table, and a sum: five operations, each storing its result in the
// activation type). None of it touches a plugin, a device or a vendor library, so every build runs it. The cards' kernel is held to the
// chain on the card by hip_head_rope_test, and the H3 block's own use of the operation by h3_block_test.
//
// What is held:
//   * the descriptor says what the operation is (kind 27, the 1.1 fields: rows are tokens, cols the rotated pairs, heads, head_dim, aux_dtype
//     the norm's weight, eps the norm's), and a request that is not what the kernels compute is Unsupported, not malformed;
//   * the buffer list names the operands with the extents the header gives them, and y may be x;
//   * the result is the definition of the header, written again here from its formulas, over F32 and BF16 heads, with and without the norm,
//     whole heads (2 * pairs = head_dim) and partly rotated ones (FastH3's 48 pairs of 128), a head wider than any kernel takes;
//   * and the result is the chain's, to the bit, run here operation by operation on the host reference (ROW_NORM, the exchange product
//     through the host GEMM, MUL, MUL, ADD): the same bits in every channel, including the signs of the zeros, which is where a fused
//     operation that only computes "a * cos - b * sin" differs from the chain (the exchange product and the sum with an exact zero turn a
//     negative zero into a positive one, and the header says the operation does too).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "zethus/abi/backend.h"
#include "zethus/backend/gemm.hpp"
#include "zethus/backend/host_gemm.hpp"
#include "zethus/backend/host_ops.hpp"
#include "zethus/backend/ops.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::backend;

static_assert(ZETHUS_ABI_VERSION_MINOR >= 11u, "HEAD_ROPE is an ABI 1.11 operation");

// Where the test writes the arithmetic of the definition it does so with one rounding to the type per formula, as the header says; a compiler
// that fused a * c + b * s into one fused multiply-add would round where the definition does not.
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
  // A standard normal (Box-Muller; the values only need to be spread like a model's activations).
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

std::uint32_t bits_of(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof bits);
  return bits;
}

float round_to(DType type, float value) { return type == DType::BF16 ? bf16_to_f32(f32_to_bf16(value)) : value; }

// Tensors as the operation sees them: bytes of the storage type. `values` are float32 numbers that are already exact in the type.
std::vector<std::byte> encode(DType type, const std::vector<float>& values) {
  std::vector<std::byte> out(values.size() * dtype_size(type));
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (type == DType::BF16) {
      const std::uint16_t bits = f32_to_bf16(values[i]);
      std::memcpy(out.data() + i * 2, &bits, 2);
    } else {
      std::memcpy(out.data() + i * 4, &values[i], 4);
    }
  }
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

struct Shape {
  std::int64_t tokens{1}, heads{1}, head_dim{16}, pairs{4};
  DType type{DType::BF16};
  DType aux{DType::F32};
  bool norm{true};
  float eps{1e-6f};
};

std::string label(const Shape& s) {
  return std::string(dtype_name(s.type)) + (s.norm ? std::string("/") + dtype_name(s.aux) : std::string("/-")) + " tokens=" + std::to_string(s.tokens) +
         " heads=" + std::to_string(s.heads) + " head_dim=" + std::to_string(s.head_dim) + " pairs=" + std::to_string(s.pairs);
}

zethus_op_desc rope_desc(const Shape& s) {
  zethus_op_desc d;
  std::memset(&d, 0, sizeof d);
  d.struct_size = sizeof d;
  d.kind = ZETHUS_OP_HEAD_ROPE;
  d.dtype = static_cast<zethus_dtype>(s.type);
  d.rows = s.tokens;
  d.cols = s.pairs;
  d.heads = s.heads;
  d.head_dim = s.head_dim;
  if (s.norm) {
    d.flags = ZETHUS_HEAD_ROPE_NORM;
    d.aux_dtype = static_cast<zethus_dtype>(s.aux);
    d.eps = static_cast<double>(s.eps);
  }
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

// The inputs of a case, already rounded to their types, with the values a rotary embedding and a transformer's heads give a kernel trouble:
// outliers, tiny values, a head of zeros, zeros of both signs, a cos or a sin that is exactly zero, a weight that is zero.
struct Inputs {
  std::vector<float> x, weight, cos, sin;
};

Inputs make_inputs(const Shape& s, std::uint64_t seed, bool specials) {
  Rng rng(seed);
  Inputs in;
  const std::int64_t rows = s.tokens * s.heads;
  in.x.resize(static_cast<std::size_t>(rows * s.head_dim));
  for (std::int64_t r = 0; r < rows; ++r) {
    for (std::int64_t c = 0; c < s.head_dim; ++c) {
      float v = rng.normal();
      if ((c + r) % 11 == 4) v *= 30.0f;        // outliers
      if ((c * 5 + r) % 13 == 2) v *= 1e-3f;    // small values
      in.x[static_cast<std::size_t>(r * s.head_dim + c)] = round_to(s.type, v);
    }
  }
  in.weight.resize(static_cast<std::size_t>(s.head_dim));
  for (float& w : in.weight) w = round_to(s.aux, 1.0f + 0.25f * rng.normal());
  in.cos.resize(static_cast<std::size_t>(s.tokens * s.pairs));
  in.sin.resize(in.cos.size());
  for (std::size_t i = 0; i < in.cos.size(); ++i) {
    const double angle = rng.unit() * 6.283185307179586;
    in.cos[i] = round_to(s.type, static_cast<float>(std::cos(angle)));
    in.sin[i] = round_to(s.type, static_cast<float>(std::sin(angle)));
  }
  if (specials) {
    // zeros of both signs in the channels the rotation reads and in the ones it leaves alone
    for (std::int64_t r = 0; r < rows; ++r) {
      float* head = in.x.data() + r * s.head_dim;
      head[0] = r % 2 == 0 ? 0.0f : -0.0f;
      head[s.pairs] = r % 3 == 0 ? -0.0f : 0.0f;                        // b of the first pair
      if (s.pairs > 1) head[1] = -0.0f;
      if (s.pairs > 1) head[s.pairs + 1] = 0.0f;
      if (2 * s.pairs < s.head_dim) head[s.head_dim - 1] = r % 2 == 0 ? -0.0f : 0.0f;  // a channel past the rotated ones
    }
    if (rows > 3) std::fill_n(in.x.begin() + 3 * s.head_dim, s.head_dim, 0.0f);  // a head of zeros: the norm's epsilon alone decides its factor
    // angles with an exactly zero cosine or sine, of both signs (the product of a zero and a finite number is a zero of the product's sign)
    for (std::size_t i = 0; i < in.cos.size(); i += 5) in.cos[i] = (i / 5) % 2 == 0 ? 0.0f : -0.0f;
    for (std::size_t i = 1; i < in.sin.size(); i += 5) in.sin[i] = (i / 5) % 2 == 0 ? 0.0f : -0.0f;
    in.weight[0] = 0.0f;
    if (s.head_dim > 2) in.weight[2] = -0.0f;
  }
  return in;
}

// ---------------------------------------------------------------------------------------- the definition, written again

// The operation as the header writes it, in float32 with one rounding to the type at each formula, the exchange product as 0 + (-b) and a + 0.
std::vector<float> definition(const Shape& s, const Inputs& in) {
  const std::int64_t rows = s.tokens * s.heads;
  std::vector<float> y(in.x.size());
  std::vector<float> n(static_cast<std::size_t>(s.head_dim));
  for (std::int64_t r = 0; r < rows; ++r) {
    const std::int64_t token = r / s.heads;
    const float* head = in.x.data() + r * s.head_dim;
    if (s.norm) {
      double sum = 0.0;
      for (std::int64_t c = 0; c < s.head_dim; ++c) sum += static_cast<double>(head[c]) * static_cast<double>(head[c]);
      const float mean = static_cast<float>(sum / static_cast<double>(s.head_dim));
      const float inv = 1.0f / std::sqrt(mean + s.eps);
      for (std::int64_t c = 0; c < s.head_dim; ++c) n[static_cast<std::size_t>(c)] = round_to(s.type, (head[c] * inv) * in.weight[static_cast<std::size_t>(c)]);
    } else {
      for (std::int64_t c = 0; c < s.head_dim; ++c) n[static_cast<std::size_t>(c)] = head[c];
    }
    float* out = y.data() + r * s.head_dim;
    for (std::int64_t c = 0; c < s.head_dim; ++c) out[c] = n[static_cast<std::size_t>(c)] + 0.0f;
    for (std::int64_t i = 0; i < s.pairs; ++i) {
      const float a = n[static_cast<std::size_t>(i)], b = n[static_cast<std::size_t>(i + s.pairs)];
      const float c = in.cos[static_cast<std::size_t>(token * s.pairs + i)], sn = in.sin[static_cast<std::size_t>(token * s.pairs + i)];
      const float e = 0.0f + (-b), f = a + 0.0f;
      out[i] = round_to(s.type, round_to(s.type, a * c) + round_to(s.type, e * sn));
      out[i + s.pairs] = round_to(s.type, round_to(s.type, b * c) + round_to(s.type, f * sn));
    }
  }
  return y;
}

// ---------------------------------------------------------------------------------------- the chain, on the host reference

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

// What the H3 block runs in place of HEAD_ROPE (h3_block.cpp: rms_weighted, apply_rope), on the host reference: a ROW_NORM over tokens * heads
// rows of head_dim, the product of every head's row with the [head_dim, head_dim] exchange matrix (-1 at (i + pairs, i), +1 at (i, i + pairs),
// the host GEMM: row-major, K sums in double), MUL by the expanded cos, MUL of the product by the expanded sin, ADD.
std::vector<std::byte> chain(const Shape& s, const Inputs& in) {
  const std::int64_t rows = s.tokens * s.heads, d = s.head_dim, p = s.pairs, inner = s.heads * d;
  std::vector<std::byte> t = encode(s.type, in.x);

  if (s.norm) {
    std::vector<std::byte> weight = encode(s.aux, in.weight);
    zethus_op_desc norm = plain_desc(ZETHUS_OP_ROW_NORM, s.type, rows, d);
    norm.flags = ZETHUS_ROWNORM_RMS | ZETHUS_ROWNORM_WEIGHT;
    norm.aux_dtype = static_cast<zethus_dtype>(s.aux);
    norm.eps = static_cast<double>(s.eps);
    ZT_REQUIRE_OK(run_host(norm, {t.data(), t.data(), weight.data()}));
  }

  // the exchange matrix and the expanded tables, as RopeTables::create builds them
  std::vector<float> swap(static_cast<std::size_t>(d * d), 0.0f);
  for (std::int64_t i = 0; i < p; ++i) {
    swap[static_cast<std::size_t>((i + p) * d + i)] = -1.0f;
    swap[static_cast<std::size_t>(i * d + (i + p))] = 1.0f;
  }
  std::vector<float> cos_ext(static_cast<std::size_t>(s.tokens * inner), 1.0f), sin_ext(static_cast<std::size_t>(s.tokens * inner), 0.0f);
  for (std::int64_t token = 0; token < s.tokens; ++token) {
    for (std::int64_t h = 0; h < s.heads; ++h) {
      for (std::int64_t i = 0; i < p; ++i) {
        const float c = in.cos[static_cast<std::size_t>(token * p + i)], sn = in.sin[static_cast<std::size_t>(token * p + i)];
        const std::size_t at = static_cast<std::size_t>(token * inner + h * d + i);
        cos_ext[at] = cos_ext[at + static_cast<std::size_t>(p)] = c;
        sin_ext[at] = sin_ext[at + static_cast<std::size_t>(p)] = sn;
      }
    }
  }
  std::vector<std::byte> swap_bytes = encode(s.type, swap), cos_bytes = encode(s.type, cos_ext), sin_bytes = encode(s.type, sin_ext);
  std::vector<std::byte> sw(t.size());

  // sw = t . swap
  {
    zethus_gemm_desc g;
    std::memset(&g, 0, sizeof g);
    g.struct_size = sizeof g;
    g.m = rows;
    g.n = d;
    g.k = d;
    g.batch = 1;
    g.a_type = g.b_type = g.c_type = static_cast<zethus_dtype>(s.type);
    g.compute_type = ZETHUS_DTYPE_F32;
    g.lda = g.ldb = g.ldc = d;
    g.alpha = 1.0;
    g.beta = 0.0;
    const auto problem = validate_gemm_desc(&g);
    ZT_REQUIRE_OK(problem);
    GemmOperands operands;
    operands.a = t.data();
    operands.b = swap_bytes.data();
    operands.c = sw.data();
    ZT_REQUIRE_OK(host_gemm_colmajor_naive(to_column_major(problem.value()), to_column_major(operands)));
  }
  const zethus_op_desc mul = plain_desc(ZETHUS_OP_MUL, s.type, s.tokens, inner), add = plain_desc(ZETHUS_OP_ADD, s.type, s.tokens, inner);
  ZT_REQUIRE_OK(run_host(mul, {t.data(), cos_bytes.data(), t.data()}));    // t = t * cos
  ZT_REQUIRE_OK(run_host(mul, {sw.data(), sin_bytes.data(), sw.data()}));  // sw = sw * sin
  ZT_REQUIRE_OK(run_host(add, {t.data(), sw.data(), t.data()}));           // t = t + sw
  return t;
}

// ---------------------------------------------------------------------------------------- the operation, on the host reference

std::vector<std::byte> fused(const Shape& s, const Inputs& in, bool in_place) {
  std::vector<std::byte> x = encode(s.type, in.x), y(x.size(), std::byte{0x5a}), weight = encode(s.aux, in.weight), cos = encode(s.type, in.cos),
                         sin = encode(s.type, in.sin);
  std::vector<void*> pointers = {x.data(), in_place ? x.data() : y.data()};
  if (s.norm) pointers.push_back(weight.data());
  pointers.push_back(cos.data());
  pointers.push_back(sin.data());
  ZT_REQUIRE_OK(run_host(rope_desc(s), pointers));
  return in_place ? x : y;
}

std::size_t differing_words(const Shape& s, const std::vector<std::byte>& a, const std::vector<std::byte>& b, std::size_t* first = nullptr) {
  ZT_REQUIRE_EQ(a.size(), b.size());
  const std::size_t size = dtype_size(s.type);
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
    {3, 2, 16, 5, DType::F32, DType::F32, true, 1e-5f},          // partly rotated heads, float32
    {4, 3, 16, 8, DType::BF16, DType::BF16, true, 1e-6f},        // every channel of the head rotated, bf16 weight
    {5, 2, 128, 48, DType::BF16, DType::F32, true, 1e-6f},       // FastH3's heads
    {5, 2, 128, 48, DType::F32, DType::F32, true, 1e-6f},        // FastH3's heads in float32
    {2, 1, 2, 1, DType::BF16, DType::F32, true, 1e-6f},          // the smallest head there is
    {7, 2, 64, 20, DType::BF16, DType::F32, false, 0.0f},        // the rotation alone
    {3, 2, 64, 20, DType::F32, DType::F32, false, 0.0f},         // the rotation alone, float32
    {3, 3, 200, 70, DType::BF16, DType::F32, true, 1e-6f},       // a head of 200 channels (a lane holds seven of them on a card)
    {2, 2, 256, 128, DType::BF16, DType::F32, true, 1e-6f},      // the widest head a card takes, all of it rotated
    {2, 2, 300, 100, DType::BF16, DType::F32, true, 1e-6f},      // wider than any card kernel: only the host reference runs it
    {9, 1, 96, 1, DType::F32, DType::BF16, true, 1e-6f},         // one pair of 96 channels
};

}  // namespace

// ------------------------------------------------------------------------------------------ the descriptors

ZT_TEST(head_rope, kind_27_follows_dequant_acc) {
  ZT_CHECK_EQ(static_cast<int>(ZETHUS_OP_HEAD_ROPE), 27);
  ZT_CHECK_EQ(static_cast<int>(OpKind::HeadRope), static_cast<int>(OpKind::DequantAcc) + 1);
  ZT_CHECK_EQ(std::string(op_kind_name(OpKind::HeadRope)), std::string("HEAD_ROPE"));
  ZT_CHECK(op_uses_aux(OpKind::HeadRope, ZETHUS_HEAD_ROPE_NORM));
  ZT_CHECK(!op_uses_aux(OpKind::HeadRope, 0));
  ZT_CHECK(!op_is_attention(OpKind::HeadRope) && !op_is_veda_tiles(OpKind::HeadRope));
  ZT_CHECK_EQ(static_cast<unsigned>(ZETHUS_HEAD_ROPE_NORM), 1u);
}

ZT_TEST(head_rope, a_good_descriptor_becomes_a_problem_with_five_buffers) {
  Shape s;
  s.tokens = 6;
  s.heads = 3;
  s.head_dim = 128;
  s.pairs = 48;
  s.type = DType::BF16;
  s.aux = DType::F32;
  const zethus_op_desc d = rope_desc(s);
  const auto p = validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  ZT_CHECK(p.value().kind == OpKind::HeadRope);
  ZT_CHECK(p.value().dtype == DType::BF16);
  ZT_CHECK(p.value().aux_dtype == DType::F32);
  ZT_CHECK_EQ(p.value().rows, 6);
  ZT_CHECK_EQ(p.value().cols, 48);
  ZT_CHECK_EQ(p.value().heads, 3);
  ZT_CHECK_EQ(p.value().head_dim, 128);
  ZT_CHECK_EQ(p.value().eps, 1e-6f);
  const auto b = op_buffers(p.value());
  ZT_REQUIRE_OK(b);
  ZT_REQUIRE_EQ(b.value().size(), 5u);
  const char* names[] = {"x", "y", "weight", "cos", "sin"};
  const DType types[] = {DType::BF16, DType::BF16, DType::F32, DType::BF16, DType::BF16};
  const std::uint64_t elements[] = {6u * 3u * 128u, 6u * 3u * 128u, 128u, 6u * 48u, 6u * 48u};
  const std::uint64_t sizes[] = {2u, 2u, 4u, 2u, 2u};
  for (std::size_t i = 0; i < 5; ++i) {
    ZT_CHECK_EQ(std::string(b.value()[i].name), std::string(names[i]));
    ZT_CHECK(b.value()[i].type == types[i]);
    ZT_CHECK_EQ(b.value()[i].elements, elements[i]);
    ZT_CHECK_EQ(b.value()[i].bytes, elements[i] * sizes[i]);
    ZT_CHECK_EQ(b.value()[i].written, i == 1);
    ZT_CHECK_EQ(b.value()[i].in_place_with, i == 1 ? 0 : -1);  // y may be x
  }
  const std::string text = describe_op(p.value());
  ZT_CHECK(text.find("HEAD_ROPE") != std::string::npos);
  ZT_CHECK(text.find("NORM") != std::string::npos);
  ZT_CHECK(text.find("heads=3") != std::string::npos);
  ZT_CHECK(text.find("pairs=48") != std::string::npos);
}

ZT_TEST(head_rope, without_the_norm_there_is_no_weight_and_no_eps) {
  Shape s;
  s.norm = false;
  s.tokens = 4;
  s.heads = 2;
  s.head_dim = 32;
  s.pairs = 12;
  const zethus_op_desc d = rope_desc(s);
  const auto p = validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  const auto b = op_buffers(p.value());
  ZT_REQUIRE_OK(b);
  ZT_REQUIRE_EQ(b.value().size(), 4u);
  const char* names[] = {"x", "y", "cos", "sin"};
  for (std::size_t i = 0; i < 4; ++i) ZT_CHECK_EQ(std::string(b.value()[i].name), std::string(names[i]));
  ZT_CHECK_EQ(b.value()[2].elements, 4u * 12u);
  ZT_CHECK(b.value()[2].type == DType::BF16);  // the tables have the type of the heads, not the weight's
}

ZT_TEST(head_rope, what_the_kernels_do_not_compute_is_unsupported_not_malformed) {
  for (const zethus_dtype type : {ZETHUS_DTYPE_F16, ZETHUS_DTYPE_F64, ZETHUS_DTYPE_I8, ZETHUS_DTYPE_I32}) {
    zethus_op_desc d = rope_desc({});
    d.dtype = type;
    ZT_CHECK_ERR_MSG(validate_op_desc(&d), Errc::Unsupported, "HEAD_ROPE");
  }
  for (const zethus_dtype type : {ZETHUS_DTYPE_F16, ZETHUS_DTYPE_F64, ZETHUS_DTYPE_I32}) {
    zethus_op_desc d = rope_desc({});
    d.aux_dtype = type;
    ZT_CHECK_ERR_MSG(validate_op_desc(&d), Errc::Unsupported, "HEAD_ROPE");
  }
}

ZT_TEST(head_rope, a_malformed_descriptor_is_invalid_and_names_the_field) {
  const auto bad = [&](const char* what, const char* mentions, zethus_op_desc d, auto edit) {
    edit(d);
    const auto p = validate_op_desc(&d);
    if (p.ok() || p.error().code != Errc::InvalidArgument || p.error().message.find(mentions) == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__, std::string(what) + ": expected InvalidArgument mentioning '" + mentions + "', got " + zt::error_text(p));
    }
  };
  Shape plain;
  plain.norm = false;
  const zethus_op_desc norm = rope_desc({}), rotation = rope_desc(plain);
  bad("a flag the operation does not define", "flag", norm, [](zethus_op_desc& d) { d.flags |= 2u; });
  bad("NORM without an aux_dtype", "aux_dtype", norm, [](zethus_op_desc& d) { d.aux_dtype = ZETHUS_DTYPE_INVALID; });
  bad("NORM with an aux_dtype that is no dtype", "aux_dtype", norm, [](zethus_op_desc& d) { d.aux_dtype = static_cast<zethus_dtype>(99); });
  bad("an aux_dtype without NORM", "aux_dtype", rotation, [](zethus_op_desc& d) { d.aux_dtype = ZETHUS_DTYPE_F32; });
  bad("an eps without NORM", "eps", rotation, [](zethus_op_desc& d) { d.eps = 1e-6; });
  bad("a negative eps", "eps", norm, [](zethus_op_desc& d) { d.eps = -1e-6; });
  bad("a NaN eps", "eps", norm, [](zethus_op_desc& d) { d.eps = std::numeric_limits<double>::quiet_NaN(); });
  bad("no tokens", "rows", norm, [](zethus_op_desc& d) { d.rows = 0; });
  bad("no pairs", "cols", norm, [](zethus_op_desc& d) { d.cols = 0; });
  bad("no heads", "heads", norm, [](zethus_op_desc& d) { d.heads = 0; });
  bad("no head_dim", "head_dim", norm, [](zethus_op_desc& d) { d.head_dim = 0; });
  bad("more pairs than half a head", "pairs", norm, [](zethus_op_desc& d) { d.cols = d.head_dim / 2 + 1; });
  bad("a head of one channel", "pairs", norm, [](zethus_op_desc& d) { d.head_dim = 1; });
  bad("a scalar", "scalar", norm, [](zethus_op_desc& d) { d.scalar = 2.0; });
  bad("a reserved field", "reserved", norm, [](zethus_op_desc& d) { d.reserved = 1; });
  bad("a 1.2 geometry field", "geometry", norm, [](zethus_op_desc& d) { d.channels_in = 4; });
  bad("an attention field", "attention", norm, [](zethus_op_desc& d) { d.attn_batch = 1; });
  bad("a Veda field", "Veda", norm, [](zethus_op_desc& d) { d.veda_tile_slots = 128; });

  // every channel of the head may be rotated, and a head may be as wide as it likes (a card's kernel is the one with a limit)
  Shape whole;
  whole.head_dim = 16;
  whole.pairs = 8;
  const zethus_op_desc all = rope_desc(whole);
  ZT_CHECK_OK(validate_op_desc(&all));
  Shape wide;
  wide.head_dim = 4096;
  wide.pairs = 64;
  const zethus_op_desc wide_desc = rope_desc(wide);
  ZT_CHECK_OK(validate_op_desc(&wide_desc));

  // Well formed, but too large to size: the extents are checked for overflow when the buffers are listed.
  Shape huge;
  huge.tokens = std::int64_t{1} << 40;
  huge.heads = std::int64_t{1} << 20;
  huge.head_dim = std::int64_t{1} << 10;
  huge.pairs = 2;
  const zethus_op_desc huge_desc = rope_desc(huge);
  const auto p = validate_op_desc(&huge_desc);
  ZT_REQUIRE_OK(p);
  ZT_CHECK_ERR_MSG(op_buffers(p.value()), Errc::InvalidArgument, "overflow");
}

ZT_TEST(head_rope, a_1_1_sized_descriptor_carries_the_operation) {
  // The operation reads the 1.1 fields (rows, cols, heads, head_dim, dtype, aux_dtype, eps, flags) and nothing past them.
  zethus_op_desc d = rope_desc({});
  d.struct_size = ZETHUS_OP_DESC_SIZE_1_1;
  ZT_CHECK_OK(validate_op_desc(&d));
}

// ------------------------------------------------------------------------------------------ the arithmetic

ZT_TEST(head_rope, the_result_is_the_definition_of_the_header) {
  std::size_t cases = 0;
  for (const Shape& s : kShapes) {
    for (const bool specials : {false, true}) {
      const Inputs in = make_inputs(s, 100 + cases, specials);
      const std::vector<float> want = definition(s, in);
      const std::vector<float> got = decode(s.type, fused(s, in, false));
      std::size_t wrong = 0, first = 0;
      for (std::size_t i = 0; i < want.size(); ++i) {
        if (bits_of(want[i]) != bits_of(got[i])) {
          if (wrong == 0) first = i;
          ++wrong;
        }
      }
      if (wrong != 0) {
        std::printf("    [head_rope] %s%s: %zu of %zu values differ from the definition, the first at %zu (got %.9g, want %.9g)\n", label(s).c_str(),
                    specials ? " with specials" : "", wrong, want.size(), first, static_cast<double>(got[first]), static_cast<double>(want[first]));
      }
      ZT_CHECK_EQ(wrong, 0u);
      ++cases;
    }
  }
}

ZT_TEST(head_rope, the_result_is_the_chain_of_five_operations_to_the_bit) {
  std::size_t cases = 0, checked_zero_words = 0;
  for (const Shape& s : kShapes) {
    for (const bool specials : {false, true}) {
      const Inputs in = make_inputs(s, 500 + cases, specials);
      const std::vector<std::byte> want = chain(s, in);
      const std::vector<std::byte> got = fused(s, in, false);
      std::size_t first = 0;
      const std::size_t wrong = differing_words(s, got, want, &first);
      if (wrong != 0) {
        const std::vector<float> g = decode(s.type, got), w = decode(s.type, want);
        std::printf("    [head_rope] %s%s: %zu of %zu words differ from the chain, the first at %zu (got %08x = %.9g, chain %08x = %.9g)\n",
                    label(s).c_str(), specials ? " with specials" : "", wrong, w.size(), first, bits_of(g[first]), static_cast<double>(g[first]),
                    bits_of(w[first]), static_cast<double>(w[first]));
      }
      ZT_CHECK_EQ(wrong, 0u);
      if (specials) {
        for (const float v : decode(s.type, want)) checked_zero_words += v == 0.0f ? 1u : 0u;
      }
      ++cases;
    }
  }
  // the zeros of the cases with specials are what the sign of a zero is judged on: there have to be some
  ZT_CHECK(checked_zero_words > 100u);
}

ZT_TEST(head_rope, the_signs_of_zeros_are_the_chains) {
  // No norm, one token, one head of 8 channels, 2 pairs, so n is x. Worked by hand from the formulas of the header:
  //   pair 0: a = -0, b = 3, c = 1, s = +0:  e = 0 + (-3) = -3, f = -0 + 0 = +0
  //           y[0] = (-0 * 1) + (-3 * +0) = -0 + -0 = -0          (two negative zeros stay negative)
  //           y[2] = (3 * 1) + (+0 * +0) = 3
  //   pair 1: a = +0, b = -3, c = -0, s = -0:  e = 0 + 3 = 3, f = +0 + 0 = +0
  //           y[1] = (+0 * -0) + (3 * -0) = -0 + -0 = -0
  //           y[3] = (-3 * -0) + (+0 * -0) = +0 + -0 = +0
  //   past the pairs: n[j] + 0, so -0 -> +0 and the rest as they were
  Shape s;
  s.norm = false;
  s.tokens = 1;
  s.heads = 1;
  s.head_dim = 8;
  s.pairs = 2;
  s.type = DType::F32;
  Inputs in;
  in.x = {-0.0f, 0.0f, 3.0f, -3.0f, -0.0f, 0.0f, 1.5f, -1.5f};
  in.cos = {1.0f, -0.0f};
  in.sin = {0.0f, -0.0f};
  const std::vector<float> y = decode(s.type, fused(s, in, false));
  const float want[] = {-0.0f, -0.0f, 3.0f, 0.0f, 0.0f, 0.0f, 1.5f, -1.5f};
  for (std::size_t i = 0; i < 8; ++i) ZT_CHECK_EQ(bits_of(y[i]), bits_of(want[i]));
  // and the chain, run operation by operation, gives the same words
  ZT_CHECK_EQ(differing_words(s, fused(s, in, false), chain(s, in)), 0u);
}

ZT_TEST(head_rope, in_place_and_from_one_buffer_to_another_are_the_same) {
  for (const Shape& s : kShapes) {
    const Inputs in = make_inputs(s, 900, true);
    const std::vector<std::byte> apart = fused(s, in, false), inplace = fused(s, in, true);
    ZT_CHECK_EQ(differing_words(s, apart, inplace), 0u);
  }
}

ZT_TEST(head_rope, nothing_is_written_outside_y_and_nothing_else_is_modified) {
  // y, x, the weight and the tables in the middle of larger buffers, with guard bytes around them.
  Shape s;
  s.tokens = 5;
  s.heads = 2;
  s.head_dim = 64;
  s.pairs = 20;
  s.type = DType::BF16;
  const Inputs in = make_inputs(s, 77, true);
  const std::size_t guard = 24;
  const auto padded = [&](const std::vector<std::byte>& body) {
    std::vector<std::byte> out(body.size() + 2 * guard, std::byte{0xC3});
    std::memcpy(out.data() + guard, body.data(), body.size());
    return out;
  };
  std::vector<std::byte> x = padded(encode(s.type, in.x)), y = padded(std::vector<std::byte>(in.x.size() * 2, std::byte{0})),
                         weight = padded(encode(s.aux, in.weight)), cos = padded(encode(s.type, in.cos)), sin = padded(encode(s.type, in.sin));
  const std::vector<std::byte> x_before = x, weight_before = weight, cos_before = cos, sin_before = sin;
  ZT_REQUIRE_OK(run_host(rope_desc(s), {x.data() + guard, y.data() + guard, weight.data() + guard, cos.data() + guard, sin.data() + guard}));
  ZT_CHECK(x == x_before && weight == weight_before && cos == cos_before && sin == sin_before);
  for (std::size_t i = 0; i < guard; ++i) {
    ZT_CHECK(y[i] == std::byte{0xC3});
    ZT_CHECK(y[y.size() - 1 - i] == std::byte{0xC3});
  }
  const std::vector<std::byte> body(y.begin() + static_cast<std::ptrdiff_t>(guard), y.end() - static_cast<std::ptrdiff_t>(guard));
  ZT_CHECK_EQ(differing_words(s, body, chain(s, in)), 0u);
}

ZT_TEST(head_rope, the_unrotated_channels_are_the_normalised_ones_and_the_rotation_does_not_mix_heads_or_tokens) {
  Shape s;
  s.tokens = 4;
  s.heads = 3;
  s.head_dim = 32;
  s.pairs = 10;
  s.type = DType::F32;
  const Inputs in = make_inputs(s, 31, false);
  const std::vector<float> base = decode(s.type, fused(s, in, false));
  // change the angles of token 2 only: every other token's result is unchanged, to the bit, and so is token 2's unrotated tail
  Inputs other = in;
  for (std::int64_t i = 0; i < s.pairs; ++i) {
    other.cos[static_cast<std::size_t>(2 * s.pairs + i)] = 0.25f;
    other.sin[static_cast<std::size_t>(2 * s.pairs + i)] = -0.5f;
  }
  const std::vector<float> changed = decode(s.type, fused(s, other, false));
  for (std::int64_t token = 0; token < s.tokens; ++token) {
    for (std::int64_t h = 0; h < s.heads; ++h) {
      for (std::int64_t c = 0; c < s.head_dim; ++c) {
        const std::size_t at = static_cast<std::size_t>((token * s.heads + h) * s.head_dim + c);
        const bool moves = token == 2 && c < 2 * s.pairs;
        if (!moves) {
          ZT_CHECK_EQ(bits_of(base[at]), bits_of(changed[at]));
        } else if (c == 0 || c == s.pairs) {
          ZT_CHECK(base[at] != changed[at]);
        }
      }
    }
  }
}
