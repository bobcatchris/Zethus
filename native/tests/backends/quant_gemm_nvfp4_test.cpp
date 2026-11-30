// QUANT_NVFP4 and GEMM_NVFP4 (ABI 1.19) on the host: the descriptor rules, the buffer lists, and the arithmetic the host reference defines. None of it
// touches a plugin, a device or a vendor library, so every build runs it. The card's kernels are held to the same definition by
// cuda_gemm_nvfp4_test.
//
// What is held:
//   * the descriptors say what the operations are (kind 33 and 34, the 1.1 fields; GEMM_NVFP4 keeps its output width in heads), and a request the
//     kernels do not compute is Unsupported, not malformed;
//   * the buffer lists name the operands with the extents the header gives them (codes, swizzled scales, alpha, result), and nothing is in place;
//   * the quantizer's two roundings (the E4M3 scale byte and the E2M1 code) are the nearest value with ties to the even code, held to a brute-force
//     search over every code, at every tie and a step either side of it;
//   * a whole activation quantized by the operation is the definition written again from the header's words (amax over the tensor, two divisions for
//     the group scale, the code from the unrounded scale), and its alpha is the tensor scale times the layer's;
//   * the product is the dequantized operands multiplied (summed in double, one rounding) and scaled by alpha, for both result types and for shapes
//     that do not fill a tile; and a call over a tile row of the layer gives exactly those rows of a call over all of it.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "zethus/abi/backend.h"
#include "zethus/backend/host_ops.hpp"
#include "zethus/backend/ops.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/formats/nvfp4.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::backend;

static_assert(ZETHUS_ABI_VERSION_MINOR >= 19u, "QUANT_NVFP4 and GEMM_NVFP4 are ABI 1.19 operations");
static_assert(ZETHUS_OP_QUANT_NVFP4 == 33 && ZETHUS_OP_GEMM_NVFP4 == 34, "QUANT_NVFP4 is kind 33, GEMM_NVFP4 kind 34");

namespace {

zethus_op_desc blank(std::int32_t kind) {
  zethus_op_desc d;
  std::memset(&d, 0, sizeof d);
  d.struct_size = sizeof d;
  d.kind = kind;
  return d;
}

zethus_op_desc quant_desc(std::int64_t rows, std::int64_t cols, DType from, double tensor_scale = 0.75) {
  zethus_op_desc d = blank(ZETHUS_OP_QUANT_NVFP4);
  d.dtype = static_cast<zethus_dtype>(from);
  d.rows = rows;
  d.cols = cols;
  d.scalar = tensor_scale;
  return d;
}

zethus_op_desc gemm_desc(std::int64_t m, std::int64_t k, std::int64_t n, DType to) {
  zethus_op_desc d = blank(ZETHUS_OP_GEMM_NVFP4);
  d.dtype = static_cast<zethus_dtype>(to);
  d.rows = m;
  d.cols = k;
  d.heads = n;
  return d;
}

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

struct XorShift {
  std::uint64_t s;
  std::uint32_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return static_cast<std::uint32_t>(s >> 16);
  }
  // A float in (-1, 1) with a wide spread of magnitudes: the exponent runs over a few decades so scales and codes of every kind occur.
  float next_value() {
    const float mantissa = static_cast<float>(next() % 20001) / 10000.0f - 1.0f;
    const int exponent = static_cast<int>(next() % 7) - 3;
    return mantissa * std::ldexp(1.0f, exponent);
  }
};

std::uint64_t tile_scale_bytes(std::int64_t rows, std::int64_t cols) {
  return static_cast<std::uint64_t>((rows + 127) / 128) * static_cast<std::uint64_t>((cols + 63) / 64) * 512u;
}

std::uint32_t bits_of(float v) {
  std::uint32_t b;
  std::memcpy(&b, &v, 4);
  return b;
}

// ------------------------------------------------------------------------------- the definitions, written again from the header's words

float oracle_e2m1(unsigned code) {
  static const float magnitude[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float m = magnitude[code & 7u];
  return (code & 8u) != 0u && m != 0.0f ? -m : m;
}

double oracle_e4m3(unsigned byte) {  // byte below 127, no sign
  const int exponent = (byte >> 3) & 15;
  const int mantissa = byte & 7;
  return exponent == 0 ? (mantissa / 8.0) * std::ldexp(1.0, -6) : (1.0 + mantissa / 8.0) * std::ldexp(1.0, exponent - 7);
}

// The E4M3 byte nearest to v >= 0 among the finite codes 0..126, a tie to the even code; the search is over every code, nothing clever.
std::uint8_t brute_e4m3(double v) {
  unsigned best = 0;
  double best_distance = std::fabs(v - oracle_e4m3(0));
  for (unsigned code = 1; code <= 126; ++code) {
    const double distance = std::fabs(v - oracle_e4m3(code));
    if (distance < best_distance || (distance == best_distance && code % 2 == 0)) {
      best = code;
      best_distance = distance;
    }
  }
  return static_cast<std::uint8_t>(best);
}

// The E2M1 code of x clamped to [-6, 6]: the nearest of the eight magnitudes, a tie to the even index, the sign of x in bit 3.
unsigned brute_e2m1(float x) {
  static const double magnitude[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
  const double v = std::min(6.0, static_cast<double>(std::fabs(x)));
  unsigned best = 0;
  double best_distance = std::fabs(v - magnitude[0]);
  for (unsigned i = 1; i < 8; ++i) {
    const double distance = std::fabs(v - magnitude[i]);
    if (distance < best_distance || (distance == best_distance && i % 2 == 0)) {
      best = i;
      best_distance = distance;
    }
  }
  return best | (std::signbit(x) ? 8u : 0u);
}

std::uint64_t oracle_scale_index(std::int64_t row, std::int64_t group, std::int64_t k_tiles) {
  const std::int64_t row_tile = row / 128;
  const std::int64_t in_tile = row % 128;
  const std::int64_t k_tile = group / 4;
  const std::int64_t tile = row_tile * k_tiles + k_tile;
  return static_cast<std::uint64_t>(tile * 512 + (in_tile % 32) * 16 + (in_tile / 32) * 4 + group % 4);
}

struct Quantized {
  std::vector<std::uint8_t> packed, scales;
  float tensor_scale{1.0f};
};

// quantize_nvfp4 as QUANT_NVFP4's definition gives it, one float32 operation at a time.
Quantized oracle_quantize(const std::vector<float>& x, std::int64_t rows, std::int64_t cols) {
  Quantized q;
  q.packed.assign(static_cast<std::size_t>(rows * (cols / 2)), 0);
  q.scales.assign(static_cast<std::size_t>(tile_scale_bytes(rows, cols)), 0);
  float amax = 0.0f;
  for (const float v : x) amax = std::max(amax, std::fabs(v));
  const volatile float t_volatile = amax == 0.0f ? 1.0f : amax / 2688.0f;
  const float t = t_volatile;
  q.tensor_scale = t;
  const std::int64_t k_tiles = (cols + 63) / 64;
  for (std::int64_t r = 0; r < rows; ++r) {
    for (std::int64_t g = 0; g < cols / 16; ++g) {
      float b = 0.0f;
      for (int i = 0; i < 16; ++i) b = std::max(b, std::fabs(x[static_cast<std::size_t>(r * cols + g * 16 + i)]));
      const volatile float step1 = b / 6.0f;
      const volatile float step2 = static_cast<float>(step1) / t;
      float v = step2;
      if (v > 448.0f) v = 448.0f;
      const std::uint8_t byte = brute_e4m3(static_cast<double>(v));
      q.scales[oracle_scale_index(r, g, k_tiles)] = byte;
      const volatile float u_volatile = t * static_cast<float>(oracle_e4m3(byte));
      const float u = u_volatile;
      for (int i = 0; i < 16; ++i) {
        const std::int64_t c = g * 16 + i;
        unsigned code = 0;
        if (u != 0.0f) {
          const volatile float scaled = x[static_cast<std::size_t>(r * cols + c)] / u;
          code = brute_e2m1(std::min(6.0f, std::max(-6.0f, static_cast<float>(scaled))));
        }
        std::uint8_t& byte_out = q.packed[static_cast<std::size_t>(r * (cols / 2) + c / 2)];
        byte_out = static_cast<std::uint8_t>(byte_out | (c % 2 == 0 ? code << 4 : code));
      }
    }
  }
  return q;
}

float oracle_value(const std::vector<std::uint8_t>& packed, const std::vector<std::uint8_t>& scales, std::int64_t cols, std::int64_t r, std::int64_t c) {
  const std::uint8_t byte = packed[static_cast<std::size_t>(r * (cols / 2) + c / 2)];
  const unsigned code = (c % 2 == 0) ? (byte >> 4) : (byte & 15u);
  const std::uint8_t sb = scales[oracle_scale_index(r, c / 16, (cols + 63) / 64)];
  const double scale = (sb & 0x80) != 0 ? -oracle_e4m3(sb & 0x7f) : oracle_e4m3(sb & 0x7f);
  return static_cast<float>(oracle_e2m1(code) * scale);  // exact
}

// A deterministic layer: random codes, scale bytes that are finite E4M3 values of a moderate size (so the sums stay finite in bfloat16).
void random_layer(std::vector<std::uint8_t>& packed, std::vector<std::uint8_t>& scales, std::int64_t rows, std::int64_t cols, std::uint32_t seed) {
  XorShift rng{seed * 2654435761ull + 88172645463325252ull};
  packed.resize(static_cast<std::size_t>(rows * (cols / 2)));
  for (std::uint8_t& b : packed) b = static_cast<std::uint8_t>(rng.next());
  scales.assign(static_cast<std::size_t>(tile_scale_bytes(rows, cols)), 0);
  for (std::uint8_t& b : scales) b = static_cast<std::uint8_t>(0x28 + rng.next() % 24);  // exponent 5 to 7: 2^-2 to 2^0 ranges
}

}  // namespace

ZT_TEST(quant_gemm_nvfp4, the_descriptors_and_the_buffer_lists_say_what_the_operations_are) {
  for (const DType from : {DType::F32, DType::BF16}) {
    const zethus_op_desc d = quant_desc(130, 80, from, 0.25);
    const auto p = validate_op_desc(&d);
    ZT_REQUIRE_OK(p);
    ZT_CHECK(p.value().kind == OpKind::QuantNvfp4);
    ZT_CHECK(p.value().dtype == from);
    ZT_CHECK_EQ(p.value().rows, 130);
    ZT_CHECK_EQ(p.value().cols, 80);
    ZT_CHECK_EQ(p.value().scalar, 0.25f);
    const auto b = op_buffers(p.value());
    ZT_REQUIRE_OK(b);
    ZT_REQUIRE_EQ(b.value().size(), 4u);
    ZT_CHECK_EQ(std::string(b.value()[0].name), "in");
    ZT_CHECK(b.value()[0].type == from);
    ZT_CHECK_EQ(b.value()[0].elements, 130u * 80u);
    ZT_CHECK_EQ(b.value()[0].written, false);
    ZT_CHECK_EQ(std::string(b.value()[1].name), "packed");
    ZT_CHECK(b.value()[1].type == DType::U8);
    ZT_CHECK_EQ(b.value()[1].elements, 130u * 40u);
    ZT_CHECK_EQ(b.value()[1].written, true);
    ZT_CHECK_EQ(std::string(b.value()[2].name), "scales");
    ZT_CHECK_EQ(b.value()[2].bytes, 4u * 512u);  // two tile rows, two tiles across
    ZT_CHECK_EQ(b.value()[2].written, true);
    ZT_CHECK_EQ(std::string(b.value()[3].name), "alpha");
    ZT_CHECK(b.value()[3].type == DType::F32);
    ZT_CHECK_EQ(b.value()[3].elements, 1u);
    ZT_CHECK_EQ(b.value()[3].written, true);
    for (const OpBuffer& buffer : b.value()) ZT_CHECK_EQ(buffer.in_place_with, -1);
    const std::string text = describe_op(p.value());
    ZT_CHECK(text.find("QUANT_NVFP4") != std::string::npos);
    ZT_CHECK(text.find("rows=130") != std::string::npos);
    ZT_CHECK(text.find("tensor_scale=0.25") != std::string::npos);
  }
  for (const DType to : {DType::F32, DType::BF16}) {
    const zethus_op_desc d = gemm_desc(130, 192, 144, to);
    const auto p = validate_op_desc(&d);
    ZT_REQUIRE_OK(p);
    ZT_CHECK(p.value().kind == OpKind::GemmNvfp4);
    ZT_CHECK_EQ(p.value().rows, 130);
    ZT_CHECK_EQ(p.value().cols, 192);
    ZT_CHECK_EQ(p.value().heads, 144);
    const auto b = op_buffers(p.value());
    ZT_REQUIRE_OK(b);
    ZT_REQUIRE_EQ(b.value().size(), 6u);
    ZT_CHECK_EQ(std::string(b.value()[0].name), "x");
    ZT_CHECK_EQ(b.value()[0].elements, 130u * 96u);
    ZT_CHECK_EQ(std::string(b.value()[1].name), "x_scales");
    ZT_CHECK_EQ(b.value()[1].bytes, 2u * 3u * 512u);  // 130 rows are two tile rows, 192 values three tiles across
    ZT_CHECK_EQ(std::string(b.value()[2].name), "w");
    ZT_CHECK_EQ(b.value()[2].elements, 144u * 96u);
    ZT_CHECK_EQ(std::string(b.value()[3].name), "w_scales");
    ZT_CHECK_EQ(b.value()[3].bytes, 2u * 3u * 512u);  // 144 rows are two tile rows too
    ZT_CHECK_EQ(std::string(b.value()[4].name), "alpha");
    ZT_CHECK(b.value()[4].type == DType::F32);
    ZT_CHECK_EQ(std::string(b.value()[5].name), "out");
    ZT_CHECK(b.value()[5].type == to);
    ZT_CHECK_EQ(b.value()[5].elements, 130u * 144u);
    ZT_CHECK_EQ(b.value()[5].written, true);
    for (std::size_t i = 0; i < 5; ++i) ZT_CHECK_EQ(b.value()[i].written, false);
    for (const OpBuffer& buffer : b.value()) ZT_CHECK_EQ(buffer.in_place_with, -1);
    const std::string text = describe_op(p.value());
    ZT_CHECK(text.find("GEMM_NVFP4") != std::string::npos);
    ZT_CHECK(text.find("n=144") != std::string::npos);
  }
}

ZT_TEST(quant_gemm_nvfp4, what_the_kernels_do_not_compute_is_unsupported_not_malformed) {
  for (const zethus_dtype type : {ZETHUS_DTYPE_F16, ZETHUS_DTYPE_I8, ZETHUS_DTYPE_I32, ZETHUS_DTYPE_F64, ZETHUS_DTYPE_U8}) {
    zethus_op_desc q = quant_desc(2, 64, DType::F32);
    q.dtype = type;
    ZT_CHECK_ERR_MSG(validate_op_desc(&q), Errc::Unsupported, "QUANT_NVFP4");
    zethus_op_desc g = gemm_desc(2, 64, 16, DType::F32);
    g.dtype = type;
    ZT_CHECK_ERR_MSG(validate_op_desc(&g), Errc::Unsupported, "GEMM_NVFP4");
  }
  // K in multiples of 64 and N in multiples of 16: a whole number of groups of 16 is well formed, the rest is the library's to take or not.
  const auto verdict = [](zethus_op_desc d) { return validate_op_desc(&d); };
  ZT_CHECK_ERR_MSG(verdict(gemm_desc(2, 80, 16, DType::BF16)), Errc::Unsupported, "multiples of 64");
  ZT_CHECK_ERR_MSG(verdict(gemm_desc(2, 64, 24, DType::BF16)), Errc::Unsupported, "multiples of 16");
  ZT_CHECK_OK(verdict(gemm_desc(1, 64, 16, DType::BF16)));
  // Any kind past the last assigned op (ZETHUS_OP_Q6_K_GEMV_SPLIT) is unknown.
  zethus_op_desc d = quant_desc(2, 64, DType::F32);
  d.kind = ZETHUS_OP_Q6_K_GEMV_SPLIT + 1;
  ZT_CHECK_ERR_MSG(validate_op_desc(&d), Errc::Unsupported, "not an operation this backend knows");
}

ZT_TEST(quant_gemm_nvfp4, a_malformed_descriptor_is_invalid_and_names_the_field) {
  const auto bad = [&](const char* what, const char* mentions, zethus_op_desc d, auto edit) {
    edit(d);
    const auto p = validate_op_desc(&d);
    if (p.ok() || p.error().code != Errc::InvalidArgument || p.error().message.find(mentions) == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__,
                         std::string(what) + ": expected InvalidArgument mentioning '" + mentions + "', got " + zt::error_text(p));
    }
  };
  const zethus_op_desc q = quant_desc(2, 64, DType::BF16);
  bad("QUANT an undefined flag", "flag", q, [](zethus_op_desc& d) { d.flags = 1; });
  bad("QUANT an aux_dtype", "aux_dtype", q, [](zethus_op_desc& d) { d.aux_dtype = ZETHUS_DTYPE_F32; });
  bad("QUANT no dtype", "dtype", q, [](zethus_op_desc& d) { d.dtype = ZETHUS_DTYPE_INVALID; });
  bad("QUANT no rows", "rows", q, [](zethus_op_desc& d) { d.rows = 0; });
  bad("QUANT no cols", "cols", q, [](zethus_op_desc& d) { d.cols = 0; });
  bad("QUANT cols not whole groups", "16", q, [](zethus_op_desc& d) { d.cols = 72; });
  bad("QUANT heads", "heads", q, [](zethus_op_desc& d) { d.heads = 1; });
  bad("QUANT head_dim", "head_dim", q, [](zethus_op_desc& d) { d.head_dim = 16; });
  bad("QUANT an eps", "eps", q, [](zethus_op_desc& d) { d.eps = 1e-6; });
  bad("QUANT a reserved field", "reserved", q, [](zethus_op_desc& d) { d.reserved = 1; });
  bad("QUANT a tensor scale that is not a finite float32", "scalar", q, [](zethus_op_desc& d) { d.scalar = 1e300; });
  const zethus_op_desc g = gemm_desc(2, 64, 16, DType::BF16);
  bad("GEMM an undefined flag", "flag", g, [](zethus_op_desc& d) { d.flags = 1; });
  bad("GEMM an aux_dtype", "aux_dtype", g, [](zethus_op_desc& d) { d.aux_dtype = ZETHUS_DTYPE_F32; });
  bad("GEMM no rows", "rows", g, [](zethus_op_desc& d) { d.rows = 0; });
  bad("GEMM no cols", "cols", g, [](zethus_op_desc& d) { d.cols = 0; });
  bad("GEMM no output width", "heads", g, [](zethus_op_desc& d) { d.heads = 0; });
  bad("GEMM cols not whole groups", "16", g, [](zethus_op_desc& d) { d.cols = 72; });
  bad("GEMM head_dim", "head_dim", g, [](zethus_op_desc& d) { d.head_dim = 16; });
  bad("GEMM a scalar", "scalar", g, [](zethus_op_desc& d) { d.scalar = 0.5; });
}

ZT_TEST(quant_gemm_nvfp4, a_1_1_sized_descriptor_carries_the_operations) {
  zethus_op_desc q = quant_desc(2, 64, DType::BF16);
  q.struct_size = ZETHUS_OP_DESC_SIZE_1_1;
  ZT_CHECK_OK(validate_op_desc(&q));
  zethus_op_desc g = gemm_desc(2, 64, 16, DType::BF16);
  g.struct_size = ZETHUS_OP_DESC_SIZE_1_1;
  ZT_CHECK_OK(validate_op_desc(&g));
}

ZT_TEST(quant_gemm_nvfp4, the_scale_byte_is_the_nearest_e4m3_value_with_ties_to_even) {
  std::size_t wrong = 0;
  const auto check = [&](double v) {
    if (v < 0.0 || v > 1000.0) return;
    const float f = static_cast<float>(v);
    if (nvfp4::e4m3_encode(f) != brute_e4m3(static_cast<double>(f))) ++wrong;
  };
  // every code, every midpoint of two neighbours and a step either side of it, and the ends
  for (unsigned code = 0; code <= 126; ++code) {
    const double value = oracle_e4m3(code);
    check(value);
    check(std::nextafter(value, 0.0));
    check(std::nextafter(value, 1e9));
    if (code < 126) {
      const double mid = (value + oracle_e4m3(code + 1)) / 2.0;
      check(mid);
      check(static_cast<double>(std::nextafter(static_cast<float>(mid), 0.0f)));
      check(static_cast<double>(std::nextafter(static_cast<float>(mid), 1e9f)));
    }
  }
  check(0.0);
  check(std::ldexp(1.0, -10));        // below half the smallest subnormal
  check(std::ldexp(1.0, -10) * 1.0000001);
  check(448.0);
  check(463.0);
  check(465.0);
  check(1000.0);
  // a spread of random values over the whole range
  XorShift rng{12345};
  for (int i = 0; i < 200000; ++i) check(static_cast<double>(std::fabs(rng.next_value())) * std::ldexp(1.0, static_cast<int>(rng.next() % 12)));
  ZT_CHECK_EQ(wrong, 0u);
  ZT_CHECK_EQ(static_cast<unsigned>(nvfp4::e4m3_encode(448.0f)), 0x7Eu);
  ZT_CHECK_EQ(static_cast<unsigned>(nvfp4::e4m3_encode(1.0e30f)), 0x7Eu);
  ZT_CHECK_EQ(static_cast<unsigned>(nvfp4::e4m3_encode(0.0f)), 0u);
  ZT_CHECK_EQ(static_cast<unsigned>(nvfp4::e4m3_encode(std::ldexp(1.0f, -10))), 0u);  // exactly half of the smallest subnormal: a tie, to 0
  ZT_CHECK_EQ(static_cast<unsigned>(nvfp4::e4m3_encode(std::ldexp(1.0f, -9))), 1u);
}

ZT_TEST(quant_gemm_nvfp4, the_code_is_the_nearest_e2m1_value_with_ties_to_even) {
  std::size_t wrong = 0;
  const auto check = [&](float x) {
    const float clamped = std::min(6.0f, std::max(-6.0f, x));
    if (nvfp4::e2m1_code(clamped) != brute_e2m1(clamped)) ++wrong;
  };
  static const float thresholds[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
  for (const float t : thresholds) {
    for (const float sign : {1.0f, -1.0f}) {
      check(sign * t);
      check(sign * std::nextafter(t, 0.0f));
      check(sign * std::nextafter(t, 10.0f));
    }
  }
  for (const float v : {0.0f, -0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, 7.0f, -7.0f}) check(v);
  XorShift rng{777};
  for (int i = 0; i < 200000; ++i) check(rng.next_value() * 6.0f);
  ZT_CHECK_EQ(wrong, 0u);
  ZT_CHECK_EQ(nvfp4::e2m1_code(-0.1f), 8u);  // a negative value that rounds to zero is code 8, not 0
  ZT_CHECK_EQ(nvfp4::e2m1_code(0.1f), 0u);
  ZT_CHECK_EQ(nvfp4::e2m1_code(-6.0f), 15u);
}

ZT_TEST(quant_gemm_nvfp4, a_quantized_activation_is_the_definition_written_again) {
  struct Shape {
    std::int64_t rows, cols;
  };
  std::size_t wrong_bytes = 0;
  std::size_t total = 0;
  for (const Shape shape : {Shape{5, 16}, Shape{130, 80}, Shape{3, 64}, Shape{129, 192}, Shape{1, 128}}) {
    for (const DType from : {DType::F32, DType::BF16}) {
      XorShift rng{static_cast<std::uint64_t>(shape.rows * 977 + shape.cols * 13 + 5)};
      std::vector<float> x(static_cast<std::size_t>(shape.rows * shape.cols));
      for (float& v : x) v = rng.next_value() * 3.0f;
      // some groups all zero, one value that dominates its group, one that dominates the tensor
      for (std::int64_t c = 0; c < 16 && c < shape.cols; ++c) x[static_cast<std::size_t>(c)] = 0.0f;
      x[static_cast<std::size_t>(shape.cols + 1 < static_cast<std::int64_t>(x.size()) ? shape.cols + 1 : 0)] = 300.0f;
      std::vector<std::uint16_t> in_bf16(x.size());
      if (from == DType::BF16) {
        for (std::size_t i = 0; i < x.size(); ++i) {
          in_bf16[i] = f32_to_bf16(x[i]);
          x[i] = bf16_to_f32(in_bf16[i]);  // the operation sees the rounded values
        }
      }
      const Quantized want = oracle_quantize(x, shape.rows, shape.cols);
      std::vector<std::uint8_t> packed(want.packed.size(), 0xAA);
      std::vector<std::uint8_t> scales(want.scales.size(), 0xAA);
      float alpha = -1.0f;
      const double tensor_scale = 0.0123;
      void* input = from == DType::F32 ? static_cast<void*>(x.data()) : static_cast<void*>(in_bf16.data());
      ZT_REQUIRE_OK(run_host(quant_desc(shape.rows, shape.cols, from, tensor_scale), {input, packed.data(), scales.data(), &alpha}));
      for (std::size_t i = 0; i < packed.size(); ++i) {
        ++total;
        if (packed[i] != want.packed[i]) ++wrong_bytes;
      }
      for (std::size_t i = 0; i < scales.size(); ++i) {
        ++total;
        if (scales[i] != want.scales[i]) ++wrong_bytes;  // the padding of a tile is 0 on both sides
      }
      const volatile float want_alpha = want.tensor_scale * static_cast<float>(tensor_scale);
      ZT_CHECK_EQ(bits_of(alpha), bits_of(want_alpha));
    }
  }
  ZT_CHECK_EQ(wrong_bytes, 0u);
  ZT_CHECK(total > 30000u);
}

ZT_TEST(quant_gemm_nvfp4, a_zero_activation_has_codes_of_zero_and_a_unit_tensor_scale) {
  std::vector<float> x(4 * 64, 0.0f);
  std::vector<std::uint8_t> packed(4 * 32, 0xAA), scales(tile_scale_bytes(4, 64), 0xAA);
  float alpha = 0.0f;
  ZT_REQUIRE_OK(run_host(quant_desc(4, 64, DType::F32, 0.5), {x.data(), packed.data(), scales.data(), &alpha}));
  ZT_CHECK_EQ(alpha, 0.5f);  // t = 1, times the layer's scale
  for (const std::uint8_t b : packed) ZT_CHECK_EQ(static_cast<unsigned>(b), 0u);
  for (const std::uint8_t b : scales) ZT_CHECK_EQ(static_cast<unsigned>(b), 0u);
}

ZT_TEST(quant_gemm_nvfp4, a_quantized_value_decodes_to_within_the_format_of_the_value_it_came_from) {
  // The point of the quantizer: x ~ code * scale * t. A large random activation round-trips to within half a code step of its group's scale.
  const std::int64_t rows = 7, cols = 256;
  XorShift rng{2024};
  std::vector<float> x(static_cast<std::size_t>(rows * cols));
  for (float& v : x) v = rng.next_value() * 5.0f;
  std::vector<std::uint8_t> packed(static_cast<std::size_t>(rows * cols / 2)), scales(tile_scale_bytes(rows, cols));
  float alpha = 0.0f;
  ZT_REQUIRE_OK(run_host(quant_desc(rows, cols, DType::F32, 1.0), {x.data(), packed.data(), scales.data(), &alpha}));
  const float t = alpha;  // the tensor scale is 1, so alpha is t
  double worst = 0.0;
  for (std::int64_t r = 0; r < rows; ++r) {
    for (std::int64_t g = 0; g < cols / 16; ++g) {
      float b = 0.0f;
      for (int i = 0; i < 16; ++i) b = std::max(b, std::fabs(x[static_cast<std::size_t>(r * cols + g * 16 + i)]));
      for (int i = 0; i < 16; ++i) {
        const std::int64_t c = g * 16 + i;
        const double decoded = static_cast<double>(oracle_value(packed, scales, cols, r, c)) * static_cast<double>(t);
        const double error = std::fabs(decoded - static_cast<double>(x[static_cast<std::size_t>(r * cols + c)]));
        if (b > 0.0f) worst = std::max(worst, error / static_cast<double>(b));
      }
    }
  }
  // A code step is at most one third of the group's maximum (3 to 4 and 4 to 6 give at most 1/3 of 6 for the half step) plus the scale's own rounding
  // (an E4M3 step is 1/16 relative): comfortably under a quarter of the group's maximum.
  ZT_CHECK(worst < 0.25);
}

ZT_TEST(quant_gemm_nvfp4, the_product_is_the_dequantized_operands_multiplied_and_scaled_by_alpha) {
  struct Shape {
    std::int64_t m, k, n;
  };
  std::size_t wrong = 0;
  std::size_t total = 0;
  for (const Shape shape : {Shape{1, 64, 16}, Shape{5, 64, 48}, Shape{130, 192, 144}, Shape{33, 128, 130 - 2}}) {
    std::vector<std::uint8_t> xp, xs, wp, ws;
    random_layer(xp, xs, shape.m, shape.k, static_cast<std::uint32_t>(shape.m * 7 + shape.k));
    random_layer(wp, ws, shape.n, shape.k, static_cast<std::uint32_t>(shape.n * 11 + shape.k + 1));
    const float alpha = 0.0071f;
    for (const DType to : {DType::F32, DType::BF16}) {
      std::vector<std::byte> out(static_cast<std::size_t>(shape.m * shape.n) * dtype_size(to), std::byte{0x5a});
      ZT_REQUIRE_OK(run_host(gemm_desc(shape.m, shape.k, shape.n, to),
                             {xp.data(), xs.data(), wp.data(), ws.data(), const_cast<float*>(&alpha), out.data()}));
      for (std::int64_t r = 0; r < shape.m; ++r) {
        for (std::int64_t c = 0; c < shape.n; ++c) {
          double sum = 0.0;
          for (std::int64_t i = 0; i < shape.k; ++i) {
            sum += static_cast<double>(oracle_value(xp, xs, shape.k, r, i)) * static_cast<double>(oracle_value(wp, ws, shape.k, c, i));
          }
          const float want = static_cast<float>(sum * static_cast<double>(alpha));
          ++total;
          if (to == DType::F32) {
            float v;
            std::memcpy(&v, out.data() + (r * shape.n + c) * 4, 4);
            if (bits_of(v) != bits_of(want)) ++wrong;
          } else {
            std::uint16_t v;
            std::memcpy(&v, out.data() + (r * shape.n + c) * 2, 2);
            if (v != f32_to_bf16(want)) ++wrong;
          }
        }
      }
    }
  }
  ZT_CHECK_EQ(wrong, 0u);
  ZT_CHECK(total > 40000u);
}

ZT_TEST(quant_gemm_nvfp4, a_call_over_a_tile_row_of_the_layer_gives_those_rows_of_a_call_over_all_of_it) {
  const std::int64_t m = 9, k = 128, n = 256;
  std::vector<std::uint8_t> xp, xs, wp, ws;
  random_layer(xp, xs, m, k, 3);
  random_layer(wp, ws, n, k, 4);
  const float alpha = 0.05f;
  std::vector<float> all(static_cast<std::size_t>(m * n));
  ZT_REQUIRE_OK(run_host(gemm_desc(m, k, n, DType::F32), {xp.data(), xs.data(), wp.data(), ws.data(), const_cast<float*>(&alpha), all.data()}));
  // The second tile row of the layer: rows 128..255, codes offset by 128 rows, scales by one tile row (k / 64 tiles of 512 bytes).
  const std::int64_t part_n = 128;
  std::vector<float> part(static_cast<std::size_t>(m * part_n));
  ZT_REQUIRE_OK(run_host(gemm_desc(m, k, part_n, DType::F32),
                         {xp.data(), xs.data(), wp.data() + 128 * (k / 2), ws.data() + (k / 64) * 512, const_cast<float*>(&alpha), part.data()}));
  for (std::int64_t r = 0; r < m; ++r) {
    for (std::int64_t c = 0; c < part_n; ++c) {
      ZT_CHECK_EQ(bits_of(part[static_cast<std::size_t>(r * part_n + c)]), bits_of(all[static_cast<std::size_t>(r * n + 128 + c)]));
    }
  }
}
