// DEQUANT_NVFP4 (ABI 1.18) on the host: the descriptor rules, the buffer list, and the arithmetic the host reference defines. None of it touches a
// plugin, a device or a vendor library, so every build runs it. The card's kernel is held to the same definition by cuda_dequant_nvfp4_test.
//
// What is held:
//   * the descriptor says what the operation is (kind 32, the 1.1 fields: rows x cols with cols a multiple of 16, dtype the result's type in
//     F32, BF16 or F16, scalar the tensor scale, no aux type, no flags), and a request that is not what the kernels compute is Unsupported, not
//     malformed;
//   * the buffer list names the operands with the extents the header gives them (the packed codes, the swizzled block scales, the result), and
//     nothing is in place;
//   * the result is the definition written again as a per-element oracle (which nibble, which scale byte through the tile formula, the two
//     float32 products, one rounding), over deterministic pseudo-random bytes, for every result type and for shapes that do not fill a tile;
//   * the layers cut from a real ComfyUI file (native/tests/data/nvfp4_golden.json) decode to the repository's Python reference bytes;
//   * and a call over the rows of a tile row gives exactly those rows of a call over all of them.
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
#include "zethus/formats/nvfp4.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::backend;

static_assert(ZETHUS_ABI_VERSION_MINOR >= 18u, "DEQUANT_NVFP4 is an ABI 1.18 operation");
static_assert(ZETHUS_OP_DEQUANT_NVFP4 == 32, "DEQUANT_NVFP4 is kind 32");

namespace {

zethus_op_desc nvfp4_desc(std::int64_t rows, std::int64_t cols, DType to, double tensor_scale = 0.75) {
  zethus_op_desc d;
  std::memset(&d, 0, sizeof d);
  d.struct_size = sizeof d;
  d.kind = ZETHUS_OP_DEQUANT_NVFP4;
  d.dtype = static_cast<zethus_dtype>(to);
  d.rows = rows;
  d.cols = cols;
  d.scalar = tensor_scale;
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

std::uint64_t tile_scale_bytes(std::int64_t rows, std::int64_t cols) {
  return static_cast<std::uint64_t>((rows + 127) / 128) * static_cast<std::uint64_t>((cols + 63) / 64) * 512u;
}

// Deterministic codes and block scales. A scale byte is any E4M3 byte but the NaN (the format's S.1111.111), so the result has no NaN to compare.
void fill_layer(std::vector<std::uint8_t>& packed, std::vector<std::uint8_t>& scales, std::int64_t rows, std::int64_t cols, std::uint32_t seed) {
  XorShift rng{seed * 2654435761ull + 88172645463325252ull};
  packed.resize(static_cast<std::size_t>(rows * (cols / 2)));
  for (std::uint8_t& b : packed) b = static_cast<std::uint8_t>(rng.next());
  scales.resize(static_cast<std::size_t>(tile_scale_bytes(rows, cols)));
  for (std::uint8_t& b : scales) {
    std::uint8_t v = static_cast<std::uint8_t>(rng.next());
    if ((v & 0x7f) == 0x7f) v = static_cast<std::uint8_t>(v & 0x80);  // not the NaN
    b = v;
  }
}

// The definition, written again from the header's words and not from the code under test: the E2M1 table by index, the E4M3 byte by its fields,
// the swizzle by the formula, the two products in float32.
float oracle_e2m1(unsigned code) {
  static const float magnitude[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float m = magnitude[code & 7u];
  return (code & 8u) != 0u && m != 0.0f ? -m : m;
}

float oracle_e4m3(std::uint8_t byte) {
  const int sign = (byte & 0x80) != 0 ? -1 : 1;
  const int exponent = (byte >> 3) & 15;
  const int mantissa = byte & 7;
  const double magnitude = exponent == 0 ? (mantissa / 8.0) * std::ldexp(1.0, -6)          // the subnormals
                                         : (1.0 + mantissa / 8.0) * std::ldexp(1.0, exponent - 7);  // bias 7
  return static_cast<float>(sign * magnitude);
}

std::uint64_t oracle_scale_index(std::int64_t row, std::int64_t group, std::int64_t k_tiles) {
  const std::int64_t row_tile = row / 128;
  const std::int64_t in_tile = row % 128;
  const std::int64_t k_tile = group / 4;
  const std::int64_t tile = row_tile * k_tiles + k_tile;
  return static_cast<std::uint64_t>(tile * 512 + (in_tile % 32) * 16 + (in_tile / 32) * 4 + group % 4);
}

float oracle_at(const std::vector<std::uint8_t>& packed, const std::vector<std::uint8_t>& scales, std::int64_t cols, std::int64_t r, std::int64_t c,
                float tensor_scale) {
  const std::uint8_t byte = packed[static_cast<std::size_t>(r * (cols / 2) + c / 2)];
  const unsigned code = (c % 2 == 0) ? (byte >> 4) : (byte & 15u);
  const std::int64_t k_tiles = (cols + 63) / 64;
  const float scale = oracle_e4m3(scales[oracle_scale_index(r, c / 16, k_tiles)]);
  const float first = oracle_e2m1(code) * scale;  // exact
  return first * tensor_scale;                    // the one rounding
}

std::uint32_t bits_of(float v) {
  std::uint32_t b;
  std::memcpy(&b, &v, 4);
  return b;
}

std::string read_text(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

}  // namespace

ZT_TEST(dequant_nvfp4, the_descriptor_and_the_buffer_list_say_what_the_operation_is) {
  for (const DType to : {DType::F32, DType::BF16, DType::F16}) {
    const zethus_op_desc d = nvfp4_desc(130, 80, to, 0.25);
    const auto p = validate_op_desc(&d);
    ZT_REQUIRE_OK(p);
    ZT_CHECK(p.value().kind == OpKind::DequantNvfp4);
    ZT_CHECK(p.value().dtype == to);
    ZT_CHECK_EQ(p.value().rows, 130);
    ZT_CHECK_EQ(p.value().cols, 80);
    ZT_CHECK_EQ(p.value().scalar, 0.25f);
    const auto b = op_buffers(p.value());
    ZT_REQUIRE_OK(b);
    ZT_REQUIRE_EQ(b.value().size(), 3u);
    ZT_CHECK_EQ(std::string(b.value()[0].name), "packed");
    ZT_CHECK(b.value()[0].type == DType::U8);
    ZT_CHECK_EQ(b.value()[0].elements, 130u * 40u);
    ZT_CHECK_EQ(b.value()[0].written, false);
    ZT_CHECK_EQ(std::string(b.value()[1].name), "scales");
    ZT_CHECK(b.value()[1].type == DType::U8);
    // 130 rows are two tile rows and 80 values are two tiles across: four tiles of 512 bytes
    ZT_CHECK_EQ(b.value()[1].elements, 4u * 512u);
    ZT_CHECK_EQ(b.value()[1].bytes, 4u * 512u);
    ZT_CHECK_EQ(b.value()[1].written, false);
    ZT_CHECK_EQ(std::string(b.value()[2].name), "out");
    ZT_CHECK(b.value()[2].type == to);
    ZT_CHECK_EQ(b.value()[2].elements, 130u * 80u);
    ZT_CHECK_EQ(b.value()[2].bytes, 130u * 80u * dtype_size(to));
    ZT_CHECK_EQ(b.value()[2].written, true);
    ZT_CHECK_EQ(b.value()[2].in_place_with, -1);
    const std::string text = describe_op(p.value());
    ZT_CHECK(text.find("DEQUANT_NVFP4") != std::string::npos);
    ZT_CHECK(text.find("rows=130") != std::string::npos);
    ZT_CHECK(text.find("cols=80") != std::string::npos);
    ZT_CHECK(text.find("tensor_scale=0.25") != std::string::npos);
  }
}

ZT_TEST(dequant_nvfp4, what_the_kernels_do_not_compute_is_unsupported_not_malformed) {
  for (const zethus_dtype type : {ZETHUS_DTYPE_I8, ZETHUS_DTYPE_I32, ZETHUS_DTYPE_F64, ZETHUS_DTYPE_U8}) {
    zethus_op_desc d = nvfp4_desc(2, 64, DType::F32);
    d.dtype = type;
    ZT_CHECK_ERR_MSG(validate_op_desc(&d), Errc::Unsupported, "DEQUANT_NVFP4");
  }
  // Any kind past the last assigned op (ZETHUS_OP_Q6_K_GEMV_SPLIT) is unknown.
  zethus_op_desc d = nvfp4_desc(2, 64, DType::F32);
  d.kind = ZETHUS_OP_Q6_K_GEMV_SPLIT + 1;
  ZT_CHECK_ERR_MSG(validate_op_desc(&d), Errc::Unsupported, "not an operation this backend knows");
}

ZT_TEST(dequant_nvfp4, a_malformed_descriptor_is_invalid_and_names_the_field) {
  const auto bad = [&](const char* what, const char* mentions, auto edit) {
    zethus_op_desc d = nvfp4_desc(2, 64, DType::BF16);
    edit(d);
    const auto p = validate_op_desc(&d);
    if (p.ok() || p.error().code != Errc::InvalidArgument || p.error().message.find(mentions) == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__,
                         std::string(what) + ": expected InvalidArgument mentioning '" + mentions + "', got " + zt::error_text(p));
    }
  };
  bad("an undefined flag", "flag", [](zethus_op_desc& d) { d.flags = 1; });
  bad("an aux_dtype", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = ZETHUS_DTYPE_F32; });
  bad("no dtype", "dtype", [](zethus_op_desc& d) { d.dtype = ZETHUS_DTYPE_INVALID; });
  bad("no rows", "rows", [](zethus_op_desc& d) { d.rows = 0; });
  bad("no cols", "cols", [](zethus_op_desc& d) { d.cols = 0; });
  bad("cols not whole groups", "16", [](zethus_op_desc& d) { d.cols = 72; });
  bad("heads", "heads", [](zethus_op_desc& d) { d.heads = 1; });
  bad("head_dim", "head_dim", [](zethus_op_desc& d) { d.head_dim = 16; });
  bad("an eps", "eps", [](zethus_op_desc& d) { d.eps = 1e-6; });
  bad("a reserved field", "reserved", [](zethus_op_desc& d) { d.reserved = 1; });
  bad("a tensor scale that is not a finite float32", "scalar", [](zethus_op_desc& d) { d.scalar = 1e300; });
}

ZT_TEST(dequant_nvfp4, a_1_1_sized_descriptor_carries_the_operation) {
  zethus_op_desc d = nvfp4_desc(2, 64, DType::BF16);
  d.struct_size = ZETHUS_OP_DESC_SIZE_1_1;
  ZT_CHECK_OK(validate_op_desc(&d));
}

ZT_TEST(dequant_nvfp4, the_result_is_the_definition_written_again) {
  // Shapes that do not fill a tile: 200 rows are two tile rows (the second of 72), 80 and 192 values are two and three tiles across.
  struct Shape {
    std::int64_t rows, cols;
  };
  std::size_t wrong = 0;
  std::size_t total = 0;
  for (const Shape shape : {Shape{200, 80}, Shape{5, 16}, Shape{128, 64}, Shape{129, 192}}) {
    std::vector<std::uint8_t> packed, scales;
    fill_layer(packed, scales, shape.rows, shape.cols, static_cast<std::uint32_t>(shape.rows * 31 + shape.cols));
    const float tensor_scale = 0.0123f;
    for (const DType to : {DType::F32, DType::BF16, DType::F16}) {
      std::vector<std::byte> out(static_cast<std::size_t>(shape.rows * shape.cols) * dtype_size(to), std::byte{0x5a});
      ZT_REQUIRE_OK(run_host(nvfp4_desc(shape.rows, shape.cols, to, static_cast<double>(tensor_scale)), {packed.data(), scales.data(), out.data()}));
      for (std::int64_t r = 0; r < shape.rows; ++r) {
        for (std::int64_t c = 0; c < shape.cols; ++c) {
          const float want = oracle_at(packed, scales, shape.cols, r, c, tensor_scale);
          ++total;
          if (to == DType::F32) {
            float v;
            std::memcpy(&v, out.data() + (r * shape.cols + c) * 4, 4);
            if (bits_of(v) != bits_of(want)) ++wrong;
          } else {
            std::uint16_t v;
            std::memcpy(&v, out.data() + (r * shape.cols + c) * 2, 2);
            if (v != (to == DType::BF16 ? f32_to_bf16(want) : f32_to_f16(want))) ++wrong;
          }
        }
      }
    }
  }
  std::printf("    [dequant_nvfp4] %zu values against the definition: %zu words differ\n", total, wrong);
  ZT_CHECK_EQ(wrong, 0u);
}

ZT_TEST(dequant_nvfp4, layers_cut_from_a_real_file_decode_to_the_python_reference) {
  const std::filesystem::path path = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native/tests/data/nvfp4_golden.json";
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
    const std::uint32_t scale_bits = static_cast<std::uint32_t>(c.find("tensor_scale_bits")->as_number().u64);
    float tensor_scale;
    std::memcpy(&tensor_scale, &scale_bits, 4);
    Result<std::vector<std::uint8_t>> packed = base64_decode(c.find("packed_b64")->as_string());
    Result<std::vector<std::uint8_t>> scales = base64_decode(c.find("scales_b64")->as_string());
    Result<std::vector<std::uint8_t>> want = base64_decode(c.find("bf16_b64")->as_string());
    ZT_REQUIRE_OK(packed);
    ZT_REQUIRE_OK(scales);
    ZT_REQUIRE_OK(want);
    ZT_REQUIRE_EQ(want->size(), static_cast<std::size_t>(rows * cols * 2));
    std::vector<std::uint8_t> out(want->size(), 0xa5);
    ZT_REQUIRE_OK(run_host(nvfp4_desc(rows, cols, DType::BF16, static_cast<double>(tensor_scale)), {packed->data(), scales->data(), out.data()}));
    ZT_CHECK(out == *want);
    ++checked;
  }
  ZT_CHECK(checked >= 3u);
}

ZT_TEST(dequant_nvfp4, a_call_over_a_tile_row_gives_exactly_those_rows) {
  constexpr std::int64_t kRows = 256, kCols = 128;
  std::vector<std::uint8_t> packed, scales;
  fill_layer(packed, scales, kRows, kCols, 17);
  std::vector<float> whole(static_cast<std::size_t>(kRows * kCols), -1.0f);
  ZT_REQUIRE_OK(run_host(nvfp4_desc(kRows, kCols, DType::F32), {packed.data(), scales.data(), whole.data()}));
  // The second tile row alone: rows 128..255, packed and out offset by whole rows, scales by one tile row (2 tiles of 512 bytes).
  std::vector<float> part(static_cast<std::size_t>(128 * kCols), -1.0f);
  ZT_REQUIRE_OK(run_host(nvfp4_desc(128, kCols, DType::F32), {packed.data() + 128 * (kCols / 2), scales.data() + 2 * 512, part.data()}));
  for (std::size_t i = 0; i < part.size(); ++i) ZT_CHECK_EQ(bits_of(part[i]), bits_of(whole[128 * kCols + i]));
}
