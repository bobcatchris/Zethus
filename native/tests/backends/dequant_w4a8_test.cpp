// DEQUANT_W4A8 (ABI 1.20) on the host: the descriptor rules, the buffer list, and the arithmetic the host reference defines. None of it touches a
// plugin, a device or a vendor library, so every build runs it. The card's kernel is held to the same definition by cuda_dequant_w4a8_test.
//
// What is held:
//   * the descriptor says what the operation is (kind 35, the 1.1 fields: rows x cols with cols a multiple of 16, dtype I8, aux_dtype F32 for the
//     codebook, no scalar, no flags), and a request that is not what the kernels compute is Unsupported, not malformed;
//   * the buffer list names the operands with the extents the header gives them (the packed indices, the group scales, the codebook, the int8
//     rows), and nothing is in place;
//   * the result is the definition written again as a per-element oracle (which nibble, which scale byte, one float32 product, a round to nearest
//     even by another function than the code under test, the clamp), over deterministic pseudo-random bytes and over the cases that sit on the
//     rounding ties and the bounds, for shapes that are not a power of two;
//   * the layers cut from a real file (native/tests/data/w4a8_golden.json) decode to the repository's Python reference bytes;
//   * and a call over some rows gives exactly those rows of a call over all of them.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "zethus/abi/backend.h"
#include "zethus/backend/host_ops.hpp"
#include "zethus/backend/ops.hpp"
#include "zethus/formats/base64.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/formats/json.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::backend;

static_assert(ZETHUS_ABI_VERSION_MINOR >= 20u, "DEQUANT_W4A8 is an ABI 1.20 operation");
static_assert(ZETHUS_OP_DEQUANT_W4A8 == 35, "DEQUANT_W4A8 is kind 35");

namespace {

zethus_op_desc w4a8_desc(std::int64_t rows, std::int64_t cols) {
  zethus_op_desc d;
  std::memset(&d, 0, sizeof d);
  d.struct_size = sizeof d;
  d.kind = ZETHUS_OP_DEQUANT_W4A8;
  d.dtype = ZETHUS_DTYPE_I8;
  d.aux_dtype = ZETHUS_DTYPE_F32;
  d.rows = rows;
  d.cols = cols;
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
};

struct Layer {
  std::int64_t rows{0}, cols{0};
  std::vector<std::uint8_t> packed;
  std::vector<std::uint8_t> scales;
  std::vector<float> codebook;
};

// Deterministic indices, group scales (any E4M3 byte but the NaN, S.1111.111) and a codebook that reaches past the int8 range under the large scales.
Layer make_layer(std::int64_t rows, std::int64_t cols, std::uint32_t seed) {
  XorShift rng{seed * 2654435761ull + 88172645463325252ull};
  Layer layer;
  layer.rows = rows;
  layer.cols = cols;
  layer.packed.resize(static_cast<std::size_t>(rows * (cols / 2)));
  for (std::uint8_t& b : layer.packed) b = static_cast<std::uint8_t>(rng.next());
  layer.scales.resize(static_cast<std::size_t>(rows * (cols / 16)));
  for (std::uint8_t& b : layer.scales) {
    std::uint8_t v = static_cast<std::uint8_t>(rng.next());
    if ((v & 0x7f) == 0x7f) v = static_cast<std::uint8_t>(v & 0x80);  // not the NaN
    b = v;
  }
  layer.codebook.resize(16);
  for (std::size_t i = 0; i < 16; ++i) layer.codebook[i] = (static_cast<float>(rng.next() % 4001) - 2000.0f) / 700.0f;
  return layer;
}

// The definition, written again from the header's words and not from the code under test: the E4M3 byte by its fields, the nibble by its position,
// the product in float32, the round by lrintf (which follows the environment's nearest-even mode), the clamp by comparison.
float oracle_e4m3(std::uint8_t byte) {
  const int sign = (byte & 0x80) != 0 ? -1 : 1;
  const int exponent = (byte >> 3) & 15;
  const int mantissa = byte & 7;
  if (exponent == 15 && mantissa == 7) return std::nanf("");
  const double magnitude = exponent == 0 ? (mantissa / 8.0) * std::ldexp(1.0, -6) : (1.0 + mantissa / 8.0) * std::ldexp(1.0, exponent - 7);
  return static_cast<float>(sign * magnitude);
}

std::int8_t oracle_at(const Layer& layer, std::int64_t r, std::int64_t c) {
  const std::uint8_t byte = layer.packed[static_cast<std::size_t>(r * (layer.cols / 2) + c / 2)];
  const unsigned index = (c % 2 == 0) ? (byte & 15u) : (byte >> 4);
  const float scale = oracle_e4m3(layer.scales[static_cast<std::size_t>(r * (layer.cols / 16) + c / 16)]);
  const float product = layer.codebook[index] * scale;
  if (std::isnan(product)) return 0;
  if (product >= 127.5f) return 127;  // the nearest integer of anything from 126.5 up is 127 or past it; 127.5 is already past the bound
  if (product <= -127.5f) return -127;
  const long rounded = std::lrintf(product);
  if (rounded > 127) return 127;
  if (rounded < -127) return -127;
  return static_cast<std::int8_t>(rounded);
}

std::string read_text(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

}  // namespace

ZT_TEST(dequant_w4a8, the_descriptor_and_the_buffer_list_say_what_the_operation_is) {
  const zethus_op_desc d = w4a8_desc(130, 80);
  const auto p = validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  ZT_CHECK(p.value().kind == OpKind::DequantW4a8);
  ZT_CHECK(p.value().dtype == DType::I8);
  ZT_CHECK(p.value().aux_dtype == DType::F32);
  ZT_CHECK_EQ(p.value().rows, 130);
  ZT_CHECK_EQ(p.value().cols, 80);
  const auto b = op_buffers(p.value());
  ZT_REQUIRE_OK(b);
  ZT_REQUIRE_EQ(b.value().size(), 4u);
  ZT_CHECK_EQ(std::string(b.value()[0].name), "packed");
  ZT_CHECK(b.value()[0].type == DType::U8);
  ZT_CHECK_EQ(b.value()[0].elements, 130u * 40u);
  ZT_CHECK_EQ(b.value()[0].written, false);
  ZT_CHECK_EQ(std::string(b.value()[1].name), "scales");
  ZT_CHECK(b.value()[1].type == DType::U8);
  ZT_CHECK_EQ(b.value()[1].elements, 130u * 5u);  // one byte per 16 values of a row, row-major, no tiles
  ZT_CHECK_EQ(b.value()[1].written, false);
  ZT_CHECK_EQ(std::string(b.value()[2].name), "codebook");
  ZT_CHECK(b.value()[2].type == DType::F32);
  ZT_CHECK_EQ(b.value()[2].elements, 16u);
  ZT_CHECK_EQ(b.value()[2].bytes, 64u);
  ZT_CHECK_EQ(b.value()[2].written, false);
  ZT_CHECK_EQ(std::string(b.value()[3].name), "out");
  ZT_CHECK(b.value()[3].type == DType::I8);
  ZT_CHECK_EQ(b.value()[3].elements, 130u * 80u);
  ZT_CHECK_EQ(b.value()[3].bytes, 130u * 80u);
  ZT_CHECK_EQ(b.value()[3].written, true);
  ZT_CHECK_EQ(b.value()[3].in_place_with, -1);
  const std::string text = describe_op(p.value());
  ZT_CHECK(text.find("DEQUANT_W4A8") != std::string::npos);
  ZT_CHECK(text.find("rows=130") != std::string::npos);
  ZT_CHECK(text.find("cols=80") != std::string::npos);
}

ZT_TEST(dequant_w4a8, what_the_kernels_do_not_compute_is_unsupported_not_malformed) {
  for (const zethus_dtype type : {ZETHUS_DTYPE_F32, ZETHUS_DTYPE_BF16, ZETHUS_DTYPE_F16, ZETHUS_DTYPE_I32, ZETHUS_DTYPE_U8}) {
    zethus_op_desc d = w4a8_desc(2, 64);
    d.dtype = type;
    ZT_CHECK_ERR_MSG(validate_op_desc(&d), Errc::Unsupported, "DEQUANT_W4A8");
  }
  for (const zethus_dtype type : {ZETHUS_DTYPE_BF16, ZETHUS_DTYPE_F16, ZETHUS_DTYPE_I8}) {
    zethus_op_desc d = w4a8_desc(2, 64);
    d.aux_dtype = type;
    ZT_CHECK_ERR_MSG(validate_op_desc(&d), Errc::Unsupported, "codebook");
  }
  // Any kind past the last assigned op (ZETHUS_OP_Q6_K_GEMV_SPLIT) is unknown.
  zethus_op_desc d = w4a8_desc(2, 64);
  d.kind = ZETHUS_OP_Q6_K_GEMV_SPLIT + 1;
  ZT_CHECK_ERR_MSG(validate_op_desc(&d), Errc::Unsupported, "not an operation this backend knows");
}

ZT_TEST(dequant_w4a8, a_malformed_descriptor_is_invalid_and_names_the_field) {
  const auto bad = [&](const char* what, const char* mentions, auto edit) {
    zethus_op_desc d = w4a8_desc(2, 64);
    edit(d);
    const auto p = validate_op_desc(&d);
    if (p.ok() || p.error().code != Errc::InvalidArgument || p.error().message.find(mentions) == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__,
                         std::string(what) + ": expected InvalidArgument mentioning '" + mentions + "', got " + zt::error_text(p));
    }
  };
  bad("an undefined flag", "flag", [](zethus_op_desc& d) { d.flags = 1; });
  bad("no aux_dtype", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = ZETHUS_DTYPE_INVALID; });
  bad("no dtype", "dtype", [](zethus_op_desc& d) { d.dtype = ZETHUS_DTYPE_INVALID; });
  bad("no rows", "rows", [](zethus_op_desc& d) { d.rows = 0; });
  bad("no cols", "cols", [](zethus_op_desc& d) { d.cols = 0; });
  bad("cols not whole groups", "16", [](zethus_op_desc& d) { d.cols = 72; });
  bad("heads", "heads", [](zethus_op_desc& d) { d.heads = 1; });
  bad("head_dim", "head_dim", [](zethus_op_desc& d) { d.head_dim = 16; });
  bad("an eps", "eps", [](zethus_op_desc& d) { d.eps = 1e-6; });
  bad("a scalar", "scalar", [](zethus_op_desc& d) { d.scalar = 0.5; });
  bad("a reserved field", "reserved", [](zethus_op_desc& d) { d.reserved = 1; });
}

ZT_TEST(dequant_w4a8, a_1_1_sized_descriptor_carries_the_operation) {
  zethus_op_desc d = w4a8_desc(2, 64);
  d.struct_size = ZETHUS_OP_DESC_SIZE_1_1;
  ZT_CHECK_OK(validate_op_desc(&d));
}

ZT_TEST(dequant_w4a8, the_result_is_the_definition_written_again) {
  std::size_t wrong = 0;
  std::size_t total = 0;
  struct Shape {
    std::int64_t rows, cols;
  };
  for (const Shape shape : {Shape{200, 80}, Shape{5, 16}, Shape{33, 192}, Shape{64, 256}}) {
    const Layer layer = make_layer(shape.rows, shape.cols, static_cast<std::uint32_t>(shape.rows * 31 + shape.cols));
    std::vector<std::int8_t> out(static_cast<std::size_t>(shape.rows * shape.cols), 55);
    std::vector<std::uint8_t> packed = layer.packed, scales = layer.scales;
    std::vector<float> codebook = layer.codebook;
    ZT_REQUIRE_OK(run_host(w4a8_desc(shape.rows, shape.cols), {packed.data(), scales.data(), codebook.data(), out.data()}));
    for (std::int64_t r = 0; r < shape.rows; ++r) {
      for (std::int64_t c = 0; c < shape.cols; ++c) {
        ++total;
        if (out[static_cast<std::size_t>(r * shape.cols + c)] != oracle_at(layer, r, c)) ++wrong;
      }
    }
    for (std::int8_t v : out) ZT_CHECK(v >= -127);  // -128 is never written
  }
  std::printf("    [dequant_w4a8] %zu values against the definition: %zu differ\n", total, wrong);
  ZT_CHECK_EQ(wrong, 0u);
}

ZT_TEST(dequant_w4a8, the_ties_and_the_bounds_are_where_the_definition_says) {
  // One row of 64 values: a half-integer codebook over a scale of 1.0 (every product a tie or exact), then 2.0, 0.25 and a scale that puts the
  // products past the bound (448 over a codebook of up to 4).
  Layer layer;
  layer.rows = 4;
  layer.cols = 64;
  layer.codebook.resize(16);
  for (int i = 0; i < 16; ++i) layer.codebook[static_cast<std::size_t>(i)] = (static_cast<float>(i) - 8.0f) * 0.5f;
  layer.packed.resize(static_cast<std::size_t>(layer.rows * layer.cols / 2));
  XorShift rng{12345};
  for (std::uint8_t& b : layer.packed) b = static_cast<std::uint8_t>(rng.next());
  const std::uint8_t row_scale[4] = {0x38 /* 1.0 */, 0x40 /* 2.0 */, 0x28 /* 0.25 */, 0x7E /* 448 */};
  layer.scales.resize(static_cast<std::size_t>(layer.rows * layer.cols / 16));
  for (std::int64_t r = 0; r < layer.rows; ++r) {
    for (std::int64_t g = 0; g < layer.cols / 16; ++g) layer.scales[static_cast<std::size_t>(r * (layer.cols / 16) + g)] = row_scale[r];
  }
  std::vector<std::int8_t> out(static_cast<std::size_t>(layer.rows * layer.cols));
  ZT_REQUIRE_OK(run_host(w4a8_desc(layer.rows, layer.cols), {layer.packed.data(), layer.scales.data(), layer.codebook.data(), out.data()}));
  for (std::int64_t r = 0; r < layer.rows; ++r) {
    for (std::int64_t c = 0; c < layer.cols; ++c) ZT_CHECK_EQ(static_cast<int>(out[static_cast<std::size_t>(r * layer.cols + c)]), static_cast<int>(oracle_at(layer, r, c)));
  }
  // Hand-checked points: under scale 1.0 the value 0.5 is 0 and 1.5 is 2 (ties to even), -0.5 is 0 and -2.5 is -2; under 448 the smallest nonzero
  // magnitude of the codebook (0.5) is 224 and clamps to 127, and the entry -4 clamps to -127.
  const auto value = [&](std::int64_t r, unsigned index) {
    for (std::int64_t c = 0; c < layer.cols; ++c) {
      const std::uint8_t byte = layer.packed[static_cast<std::size_t>(r * (layer.cols / 2) + c / 2)];
      if (((c % 2 == 0) ? (byte & 15u) : (byte >> 4)) == index) return static_cast<int>(out[static_cast<std::size_t>(r * layer.cols + c)]);
    }
    return 1000;  // the index does not occur in this row (the check below says so)
  };
  ZT_CHECK_EQ(value(0, 9), 0);     // codebook 0.5
  ZT_CHECK_EQ(value(0, 11), 2);    // 1.5
  ZT_CHECK_EQ(value(0, 7), 0);     // -0.5
  ZT_CHECK_EQ(value(0, 3), -2);    // -2.5
  ZT_CHECK_EQ(value(3, 9), 127);   // 0.5 * 448
  ZT_CHECK_EQ(value(3, 0), -127);  // -4 * 448: never -128
}

ZT_TEST(dequant_w4a8, layers_cut_from_a_real_file_decode_to_the_python_reference) {
  const std::filesystem::path path = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native/tests/data/w4a8_golden.json";
  const std::string text = read_text(path);
  ZT_REQUIRE(!text.empty());
  Result<json::Value> doc = json::parse(text);
  ZT_REQUIRE_OK(doc);
  const json::Value* cases = doc->find("cases");
  ZT_REQUIRE(cases != nullptr && cases->is_array());
  std::size_t checked = 0;
  for (const json::Value& c : cases->as_array()) {
    const std::int64_t rows = static_cast<std::int64_t>(c.find("rows")->as_number().u64);
    const std::int64_t cols = static_cast<std::int64_t>(c.find("cols")->as_number().u64);
    Result<std::vector<std::uint8_t>> codebook = base64_decode(c.find("codebook_b64")->as_string());
    Result<std::vector<std::uint8_t>> packed = base64_decode(c.find("packed_b64")->as_string());
    Result<std::vector<std::uint8_t>> scales = base64_decode(c.find("scales_b64")->as_string());
    Result<std::vector<std::uint8_t>> want = base64_decode(c.find("int8_b64")->as_string());
    ZT_REQUIRE_OK(codebook);
    ZT_REQUIRE_OK(packed);
    ZT_REQUIRE_OK(scales);
    ZT_REQUIRE_OK(want);
    ZT_REQUIRE_EQ(want->size(), static_cast<std::size_t>(rows * cols));
    ZT_REQUIRE_EQ(codebook->size(), 64u);
    std::vector<std::uint8_t> out(want->size(), 0xa5);
    ZT_REQUIRE_OK(run_host(w4a8_desc(rows, cols), {packed->data(), scales->data(), codebook->data(), out.data()}));
    ZT_CHECK(out == *want);
    ++checked;
  }
  ZT_CHECK(checked >= 5u);
}

ZT_TEST(dequant_w4a8, a_call_over_some_rows_gives_exactly_those_rows) {
  constexpr std::int64_t kRows = 70, kCols = 144;
  Layer layer = make_layer(kRows, kCols, 17);
  std::vector<std::int8_t> whole(static_cast<std::size_t>(kRows * kCols), 1);
  ZT_REQUIRE_OK(run_host(w4a8_desc(kRows, kCols), {layer.packed.data(), layer.scales.data(), layer.codebook.data(), whole.data()}));
  // rows 21..53 alone: packed, scales and out offset by whole rows
  constexpr std::int64_t kFirst = 21, kCount = 33;
  std::vector<std::int8_t> part(static_cast<std::size_t>(kCount * kCols), 1);
  ZT_REQUIRE_OK(run_host(w4a8_desc(kCount, kCols), {layer.packed.data() + kFirst * (kCols / 2), layer.scales.data() + kFirst * (kCols / 16),
                                                     layer.codebook.data(), part.data()}));
  for (std::size_t i = 0; i < part.size(); ++i) ZT_CHECK_EQ(static_cast<int>(part[i]), static_cast<int>(whole[static_cast<std::size_t>(kFirst * kCols) + i]));
}
