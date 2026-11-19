// NVFP4 host decode (native/formats/src/nvfp4.cpp): the E2M1 table, the E4M3 scale byte, the cuBLAS scale swizzle, the
// nibble order, the three output types, the split of rows, the refusals, and a quantize/decode round trip. Host only.
//
// The header this file tests names `native/tests/formats/nvfp4_test.cpp` and a golden fixture cut from a real file
// (`native/tests/data/nvfp4_golden.json`, made by `native/tools/nvfp4_golden.py`); neither was in the tree when this file
// was written, and no Eros checkpoint is here to cut one from. So this file holds the decode to its *documented*
// arithmetic instead: every expected value below is computed by hand from the format's own definition (four 4-bit codes
// per 16 values, one E4M3 scale per group, the tensor scale, the tile order of the swizzle). When the checkpoint and the
// golden fixture land, the real-file case belongs beside these, not instead of them.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <set>
#include <string>
#include <vector>

#include "zethus/formats/base64.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/formats/nvfp4.hpp"
#include "zt_test.hpp"

using namespace zethus;

namespace {

// One layer of `rows` x 16 values: `packed` is one byte per two columns (first value in the high nibble), the swizzled
// scales are 512 bytes for a layer of at most 128 rows and 16 values (one tile of 128 rows x 4 groups), and every
// group's scale byte is `scale_byte` unless the caller wrote its own. `tensor_scale` is the checkpoint's alpha.
struct LayerFixture {
  std::vector<std::uint8_t> packed;
  std::vector<std::uint8_t> scales;

  nvfp4::Layer layer(std::uint32_t rows = 1, std::uint32_t cols = 16, float tensor_scale = 1.0F) {
    nvfp4::Layer l;
    l.out_features = rows;
    l.in_features = cols;
    l.packed = std::span<const std::uint8_t>(packed.data(), packed.size());
    l.scales = std::span<const std::uint8_t>(scales.data(), scales.size());
    l.tensor_scale = tensor_scale;
    return l;
  }
};

// A fixture of `rows` x 16 whose columns carry `codes` (two per byte, high nibble first) at `scale_byte`.
LayerFixture make_fixture(std::uint32_t rows, const std::vector<std::uint8_t>& packed, std::uint8_t scale_byte) {
  LayerFixture f;
  f.packed = packed;
  f.scales.assign(nvfp4::scale_storage_bytes(rows, 16), 0);
  // group 0 of every row: the first group's byte in each row's tile slot
  for (std::uint32_t row = 0; row < rows; ++row) {
    f.scales[nvfp4::scale_offset(row, 0, nvfp4::scale_k_tiles(16))] = scale_byte;
  }
  return f;
}

std::vector<float> decode_f32(LayerFixture& f, std::uint32_t rows, std::uint32_t cols = 16, std::uint32_t begin = 0,
                              std::uint32_t end = 0) {
  nvfp4::Layer l = f.layer(rows, cols);
  const std::uint32_t last = end == 0 ? rows : end;
  std::vector<float> out(static_cast<std::size_t>(last - begin) * cols, -1.0F);
  ZT_REQUIRE_OK(nvfp4::decode_rows(l, begin, last, nvfp4::Output::F32, reinterpret_cast<std::byte*>(out.data())));
  return out;
}

std::string read_text(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::filesystem::path repo_file(const char* relative) { return std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / relative; }

struct Golden {
  std::string name;
  std::uint32_t rows{0};
  std::uint32_t cols{0};
  float tensor_scale{1.0F};
  std::vector<std::uint8_t> packed;
  std::vector<std::uint8_t> scales;
  std::vector<std::uint16_t> bf16;
};

std::vector<Golden> load_golden() {
  const std::string text = read_text(repo_file("native/tests/data/nvfp4_golden.json"));
  ZT_REQUIRE(!text.empty());
  Result<json::Value> doc = json::parse(text);
  ZT_REQUIRE_OK(doc);
  const json::Value* cases = doc->find("cases");
  ZT_REQUIRE(cases != nullptr && cases->is_array());
  std::vector<Golden> out;
  for (const json::Value& c : cases->as_array()) {
    Golden g;
    g.name = c.find("name")->as_string();
    g.rows = static_cast<std::uint32_t>(c.find("rows")->as_number().u64);
    g.cols = static_cast<std::uint32_t>(c.find("cols")->as_number().u64);
    const std::uint32_t bits = static_cast<std::uint32_t>(c.find("tensor_scale_bits")->as_number().u64);
    std::memcpy(&g.tensor_scale, &bits, sizeof(bits));
    Result<std::vector<std::uint8_t>> packed = base64_decode(c.find("packed_b64")->as_string());
    Result<std::vector<std::uint8_t>> scales = base64_decode(c.find("scales_b64")->as_string());
    Result<std::vector<std::uint8_t>> bf16 = base64_decode(c.find("bf16_b64")->as_string());
    ZT_REQUIRE_OK(packed);
    ZT_REQUIRE_OK(scales);
    ZT_REQUIRE_OK(bf16);
    g.packed = std::move(packed).value();
    g.scales = std::move(scales).value();
    ZT_REQUIRE_EQ(bf16->size() % 2, 0u);
    g.bf16.resize(bf16->size() / 2);
    std::memcpy(g.bf16.data(), bf16->data(), bf16->size());
    out.push_back(std::move(g));
  }
  return out;
}

nvfp4::Layer layer_of(const Golden& g) {
  nvfp4::Layer layer;
  layer.out_features = g.rows;
  layer.in_features = g.cols;
  layer.packed = g.packed;
  layer.scales = g.scales;
  layer.tensor_scale = g.tensor_scale;
  return layer;
}

bool same_bf16(std::uint16_t a, std::uint16_t b) {
  const bool a_nan = (a & 0x7F80) == 0x7F80 && (a & 0x7F) != 0;
  const bool b_nan = (b & 0x7F80) == 0x7F80 && (b & 0x7F) != 0;
  return a == b || (a_nan && b_nan);
}


}  // namespace

ZT_TEST(nvfp4, the_code_table_is_the_e2m1_values_and_its_index_eight_is_plus_zero) {
  // The format's 16 codes: magnitudes {0, .5, 1, 1.5, 2, 3, 4, 6} with the sign in bit 3, so 8 is a negative zero the
  // reference (and this table) reads as +0.
  const std::array<float, 16> expected = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F,
                                          0.0F, -0.5F, -1.0F, -1.5F, -2.0F, -3.0F, -4.0F, -6.0F};
  for (unsigned code = 0; code < 16; ++code) {
    ZT_CHECK_EQ(nvfp4::code_value(code), expected[code]);
  }
  ZT_CHECK_EQ(nvfp4::code_value(8), 0.0F);
  ZT_CHECK_EQ(nvfp4::code_value(15), -6.0F);
  // the table is indexed by the low nibble, so a byte's upper bits cannot reach past it
  ZT_CHECK_EQ(nvfp4::code_value(0x18), 0.0F);
}

ZT_TEST(nvfp4, an_e4m3_byte_reads_the_value_the_format_defines) {
  ZT_CHECK_EQ(nvfp4::e4m3_value(0x00), 0.0F);
  ZT_CHECK_EQ(nvfp4::e4m3_value(0x38), 1.0F);          // exponent bias 7, mantissa 0
  ZT_CHECK_EQ(nvfp4::e4m3_value(0x3C), 1.5F);          // mantissa 4 -> 1 + 4/8
  ZT_CHECK_EQ(nvfp4::e4m3_value(0x7E), 448.0F);        // the largest finite value
  ZT_CHECK_EQ(nvfp4::e4m3_value(0x01), 0.001953125F);  // the smallest subnormal, 2^-9
  ZT_CHECK_EQ(nvfp4::e4m3_value(0xB8), -1.0F);         // the sign bit
  ZT_CHECK(std::isnan(nvfp4::e4m3_value(0x7F)));
  ZT_CHECK_EQ(nvfp4::e4m3_value(0x80), 0.0F);  // minus zero, the format's only other zero
}

ZT_TEST(nvfp4, scale_tiles_and_storage_round_up_the_way_the_swizzle_needs) {
  ZT_CHECK_EQ(nvfp4::scale_k_tiles(16), 1U);
  ZT_CHECK_EQ(nvfp4::scale_k_tiles(64), 1U);
  ZT_CHECK_EQ(nvfp4::scale_k_tiles(65), 2U);
  ZT_CHECK_EQ(nvfp4::scale_k_tiles(256), 4U);
  ZT_CHECK_EQ(nvfp4::scale_k_tiles(2048), 32U);
  // rows round up to 128, columns to 64 values, and a tile is 128 rows x 4 groups = 512 bytes
  ZT_CHECK_EQ(nvfp4::scale_storage_bytes(1, 16), 512ULL);
  ZT_CHECK_EQ(nvfp4::scale_storage_bytes(128, 16), 512ULL);
  ZT_CHECK_EQ(nvfp4::scale_storage_bytes(129, 16), 1024ULL);
  ZT_CHECK_EQ(nvfp4::scale_storage_bytes(128, 256), 2048ULL);
  ZT_CHECK_EQ(nvfp4::scale_storage_bytes(256, 256), 4096ULL);
}

ZT_TEST(nvfp4, the_scale_offset_is_tile_row_major_cublas_order) {
  // offset(row, group, k_tiles) = ((row/128 * k_tiles + group/4) * 32 + row%32) * 16 + (row%128/32) * 4 + group%4
  ZT_CHECK_EQ(nvfp4::scale_offset(0, 0, 1), 0ULL);
  ZT_CHECK_EQ(nvfp4::scale_offset(1, 0, 1), 16ULL);
  ZT_CHECK_EQ(nvfp4::scale_offset(1, 4, 1), 528ULL);  // group 4 opens the next 32-row block
  ZT_CHECK_EQ(nvfp4::scale_offset(32, 0, 1), 4ULL);   // row 32 moves into the tile's second 32-row band
  ZT_CHECK_EQ(nvfp4::scale_offset(128, 0, 1), 512ULL);
  // every (row, group) of a tile lands on its own byte
  std::vector<bool> seen(512, false);
  for (std::uint32_t row = 0; row < 128; ++row) {
    for (std::uint32_t group = 0; group < 4; ++group) {
      const std::uint64_t offset = nvfp4::scale_offset(row, group, 1);
      ZT_REQUIRE(offset < 512);
      ZT_CHECK(!seen[offset]);
      seen[offset] = true;
    }
  }
}

ZT_TEST(nvfp4, check_refuses_a_layer_the_decode_cannot_read) {
  LayerFixture f = make_fixture(1, std::vector<std::uint8_t>(8, 0), 0x38);
  ZT_CHECK_OK(nvfp4::check(f.layer()));

  nvfp4::Layer not_a_group = f.layer();
  not_a_group.in_features = 8;  // not a multiple of 16
  ZT_CHECK_ERR(nvfp4::check(not_a_group), Errc::InvalidArgument);

  nvfp4::Layer short_packed = f.layer();
  short_packed.packed = std::span<const std::uint8_t>(f.packed.data(), f.packed.size() - 1);
  ZT_CHECK_ERR(nvfp4::check(short_packed), Errc::InvalidArgument);

  nvfp4::Layer short_scales = f.layer();
  short_scales.scales = std::span<const std::uint8_t>(f.scales.data(), 511);
  ZT_CHECK_ERR(nvfp4::check(short_scales), Errc::InvalidArgument);

  nvfp4::Layer no_rows = f.layer();
  no_rows.out_features = 0;
  ZT_CHECK_ERR(nvfp4::check(no_rows), Errc::InvalidArgument);
}

ZT_TEST(nvfp4, decode_reads_the_first_value_of_a_byte_from_its_high_nibble) {
  // byte 0x01: the first column is code 0 (0.0), the second is code 1 (0.5); scale 1.0, tensor scale 2.0
  LayerFixture f = make_fixture(1, std::vector<std::uint8_t>(8, 0x01), 0x38);
  nvfp4::Layer l = f.layer(1, 16, 2.0F);
  std::array<float, 16> out{};
  ZT_REQUIRE_OK(nvfp4::decode_rows(l, 0, 1, nvfp4::Output::F32, reinterpret_cast<std::byte*>(out.data())));
  ZT_CHECK_EQ(out[0], 0.0F);
  ZT_CHECK_EQ(out[1], 1.0F);
  ZT_CHECK_EQ(out[2], 0.0F);
  ZT_CHECK_EQ(out[15], 1.0F);

  // and the opposite reading (low nibble first) would swap them, so this is the bit that is being pinned
  LayerFixture g = make_fixture(1, std::vector<std::uint8_t>(8, 0x10), 0x38);
  std::array<float, 16> swapped{};
  ZT_REQUIRE_OK(
      nvfp4::decode_rows(g.layer(1, 16, 2.0F), 0, 1, nvfp4::Output::F32, reinterpret_cast<std::byte*>(swapped.data())));
  ZT_CHECK_EQ(swapped[0], 1.0F);
  ZT_CHECK_EQ(swapped[1], 0.0F);
}

ZT_TEST(nvfp4, decode_writes_bf16_and_f16_and_the_split_rows_are_the_whole_decode) {
  LayerFixture f = make_fixture(1, std::vector<std::uint8_t>(8, 0x01), 0x38);
  nvfp4::Layer l = f.layer(1, 16, 2.0F);

  std::array<std::uint16_t, 16> bf16{};
  ZT_REQUIRE_OK(nvfp4::decode_rows(l, 0, 1, nvfp4::Output::BF16, reinterpret_cast<std::byte*>(bf16.data())));
  ZT_CHECK_EQ(bf16[1], static_cast<std::uint16_t>(0x3F80));  // 1.0 in bfloat16

  std::array<std::uint16_t, 16> f16{};
  ZT_REQUIRE_OK(nvfp4::decode_rows(l, 0, 1, nvfp4::Output::F16, reinterpret_cast<std::byte*>(f16.data())));
  ZT_CHECK_EQ(f16[1], static_cast<std::uint16_t>(0x3C00));  // 1.0 in float16

  // two rows with different codes: rows are independent, so rows 1..2 alone must equal row 1 of the whole decode
  std::vector<std::uint8_t> packed(16, 0);
  for (std::size_t i = 0; i < 8; ++i) packed[i] = 0x01;   // row 0: codes 0, 1
  for (std::size_t i = 8; i < 16; ++i) packed[i] = 0x23;  // row 1: codes 2, 3
  LayerFixture two = make_fixture(2, packed, 0x38);
  const std::vector<float> all = decode_f32(two, 2);
  const std::vector<float> second = decode_f32(two, 2, 16, 1, 2);
  ZT_REQUIRE_EQ(second.size(), 16U);
  for (std::size_t i = 0; i < 16; ++i) {
    ZT_CHECK_EQ(second[i], all[16 + i]);
  }
  ZT_CHECK_EQ(all[16], 1.0F);  // row 1, first column: code 2 at scale 1.0
  ZT_CHECK_EQ(all[17], 1.5F);  // code 3
}

ZT_TEST(nvfp4, decode_refuses_rows_outside_the_layer) {
  LayerFixture f = make_fixture(2, std::vector<std::uint8_t>(16, 0x01), 0x38);
  nvfp4::Layer l = f.layer(2);
  std::array<float, 16> out{};
  ZT_CHECK_ERR(nvfp4::decode_rows(l, 0, 3, nvfp4::Output::F32, reinterpret_cast<std::byte*>(out.data())),
               Errc::InvalidArgument);
  ZT_CHECK_ERR(nvfp4::decode_rows(l, 2, 1, nvfp4::Output::F32, reinterpret_cast<std::byte*>(out.data())),
               Errc::InvalidArgument);
}

ZT_TEST(nvfp4, e4m3_encode_rounds_to_the_nearest_code_and_saturates) {
  ZT_CHECK_EQ(nvfp4::e4m3_encode(0.0F), static_cast<std::uint8_t>(0x00));
  ZT_CHECK_EQ(nvfp4::e4m3_encode(1.0F), static_cast<std::uint8_t>(0x38));
  ZT_CHECK_EQ(nvfp4::e4m3_encode(1.5F), static_cast<std::uint8_t>(0x3C));
  ZT_CHECK_EQ(nvfp4::e4m3_encode(448.0F), static_cast<std::uint8_t>(0x7E));
  ZT_CHECK_EQ(nvfp4::e4m3_encode(1000.0F), static_cast<std::uint8_t>(0x7E));
  ZT_CHECK_EQ(nvfp4::e4m3_encode(-1.0F), static_cast<std::uint8_t>(0x00));  // the format's scales are magnitudes
  ZT_CHECK_EQ(nvfp4::e4m3_encode(1e-9F), static_cast<std::uint8_t>(0x00));
  ZT_CHECK_EQ(nvfp4::e4m3_encode(std::numeric_limits<float>::quiet_NaN()), static_cast<std::uint8_t>(0x7F));
  // ties go to the even code: halfway between 0 and 2^-9 is code 0, halfway between 2^-9 and 2^-8 is code 2
  ZT_CHECK_EQ(nvfp4::e4m3_encode(0.0009765625F), static_cast<std::uint8_t>(0x00));
  ZT_CHECK_EQ(nvfp4::e4m3_encode(0.0029296875F), static_cast<std::uint8_t>(0x02));
}

ZT_TEST(nvfp4, e2m1_code_picks_the_thresholds_its_table_names) {
  ZT_CHECK_EQ(nvfp4::e2m1_code(0.0F), 0U);
  ZT_CHECK_EQ(nvfp4::e2m1_code(0.25F), 0U);   // ">" 0.25, so the boundary itself is still 0
  ZT_CHECK_EQ(nvfp4::e2m1_code(0.26F), 1U);
  ZT_CHECK_EQ(nvfp4::e2m1_code(0.75F), 2U);   // ">=" 0.75
  ZT_CHECK_EQ(nvfp4::e2m1_code(1.25F), 2U);   // ">" 1.25
  ZT_CHECK_EQ(nvfp4::e2m1_code(1.26F), 3U);
  ZT_CHECK_EQ(nvfp4::e2m1_code(3.5F), 6U);    // ">=" 3.5
  ZT_CHECK_EQ(nvfp4::e2m1_code(5.0F), 6U);    // ">" 5.0
  ZT_CHECK_EQ(nvfp4::e2m1_code(5.1F), 7U);
  ZT_CHECK_EQ(nvfp4::e2m1_code(-3.0F), 13U);  // the sign is bit 3
  ZT_CHECK_EQ(nvfp4::e2m1_code(-0.0F), 8U);   // a negative zero is code 8, which the table reads as +0
}

ZT_TEST(nvfp4, quantize_then_decode_returns_the_amax_exactly_and_zeros_stay_zero) {
  // amax 2688 makes the tensor scale exactly 1.0 (amax / 2688), the group's E4M3 scale sits at 448 (its largest finite
  // value), so 2688 decodes as code 7 (6.0) * 448 * 1.0 = 2688 with no rounding anywhere.
  std::array<float, 16> x{};
  x[0] = 2688.0F;
  std::vector<std::uint8_t> packed(8, 0xFF);  // garbage in, so the quantizer must overwrite it
  std::vector<std::uint8_t> scales(nvfp4::scale_storage_bytes(1, 16), 0xFF);
  const float t = nvfp4::quantize_rows(x.data(), 1, 16, packed.data(), scales.data());
  ZT_CHECK_EQ(t, 1.0F);

  nvfp4::Layer l;
  l.out_features = 1;
  l.in_features = 16;
  l.packed = std::span<const std::uint8_t>(packed.data(), packed.size());
  l.scales = std::span<const std::uint8_t>(scales.data(), scales.size());
  l.tensor_scale = t;
  ZT_REQUIRE_OK(nvfp4::check(l));
  std::array<float, 16> out{};
  ZT_REQUIRE_OK(nvfp4::decode_rows(l, 0, 1, nvfp4::Output::F32, reinterpret_cast<std::byte*>(out.data())));
  ZT_CHECK_EQ(out[0], 2688.0F);
  for (std::size_t i = 1; i < 16; ++i) ZT_CHECK_EQ(out[i], 0.0F);

  // an all-zero block keeps the neutral tensor scale and decodes as zeros, not as a NaN or a saturated group
  std::array<float, 16> zeros{};
  std::vector<std::uint8_t> zero_packed(8, 0xFF);
  std::vector<std::uint8_t> zero_scales(nvfp4::scale_storage_bytes(1, 16), 0xFF);
  ZT_CHECK_EQ(nvfp4::quantize_rows(zeros.data(), 1, 16, zero_packed.data(), zero_scales.data()), 1.0F);
  for (std::uint8_t byte : zero_packed) ZT_CHECK_EQ(byte, static_cast<std::uint8_t>(0));
  for (std::uint8_t byte : zero_scales) ZT_CHECK_EQ(byte, static_cast<std::uint8_t>(0));
}

// ---- the CUDA line's golden-file tests (nvfp4_golden.json, native/tools/nvfp4_golden.py) ----
ZT_TEST(nvfp4, the_e2m1_table_has_the_sixteen_values_with_the_sign_in_bit_3) {
  const float expected[16] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F, 0.0F, -0.5F, -1.0F, -1.5F, -2.0F, -3.0F, -4.0F, -6.0F};
  for (unsigned code = 0; code < 16; ++code) ZT_CHECK_EQ(nvfp4::code_value(code), expected[code]);
  ZT_CHECK(!std::signbit(nvfp4::code_value(8)));  // the reference's table has +0 at the format's negative zero
}

ZT_TEST(nvfp4, the_e4m3_scale_decodes_normals_subnormals_signs_and_the_nan) {
  ZT_CHECK_EQ(nvfp4::e4m3_value(0x00), 0.0F);
  ZT_CHECK_EQ(nvfp4::e4m3_value(0x01), std::ldexp(1.0F, -9));  // the smallest subnormal
  ZT_CHECK_EQ(nvfp4::e4m3_value(0x07), 7.0F * std::ldexp(1.0F, -9));
  ZT_CHECK_EQ(nvfp4::e4m3_value(0x08), std::ldexp(1.0F, -6));  // the smallest normal
  ZT_CHECK_EQ(nvfp4::e4m3_value(0x38), 1.0F);
  ZT_CHECK_EQ(nvfp4::e4m3_value(0x3C), 1.5F);
  ZT_CHECK_EQ(nvfp4::e4m3_value(0x7E), 448.0F);  // the largest finite
  ZT_CHECK(std::isnan(nvfp4::e4m3_value(0x7F)));
  ZT_CHECK(std::isnan(nvfp4::e4m3_value(0xFF)));
  ZT_CHECK_EQ(nvfp4::e4m3_value(0xB8), -1.0F);
  ZT_CHECK(std::signbit(nvfp4::e4m3_value(0x80)));
}

ZT_TEST(nvfp4, the_scale_swizzle_puts_each_group_in_its_own_place_of_a_128_by_4_tile) {
  // hand-checked points of the layout the reference deswizzles
  ZT_CHECK_EQ(nvfp4::scale_offset(0, 0, 2), 0u);
  ZT_CHECK_EQ(nvfp4::scale_offset(0, 1, 2), 1u);
  ZT_CHECK_EQ(nvfp4::scale_offset(1, 0, 2), 16u);    // the next row of a 32-row quarter is 16 bytes on
  ZT_CHECK_EQ(nvfp4::scale_offset(32, 0, 2), 4u);    // the next quarter of the tile
  ZT_CHECK_EQ(nvfp4::scale_offset(0, 4, 2), 512u);   // the next tile along k
  ZT_CHECK_EQ(nvfp4::scale_offset(128, 0, 2), 1024u);  // the next tile row
  ZT_CHECK_EQ(nvfp4::scale_offset(127, 3, 2), 511u);   // the last byte of the first tile

  // and it is a bijection onto the storage of the layer
  const std::uint32_t rows = 256, groups = 12;  // 3 k tiles
  const std::uint32_t k_tiles = nvfp4::scale_k_tiles(groups * nvfp4::kGroup);
  ZT_CHECK_EQ(k_tiles, 3u);
  const std::uint64_t bytes = nvfp4::scale_storage_bytes(rows, groups * nvfp4::kGroup);
  ZT_CHECK_EQ(bytes, 2u * 3u * 512u);
  std::set<std::uint64_t> seen;
  for (std::uint32_t r = 0; r < rows; ++r) {
    for (std::uint32_t g = 0; g < groups; ++g) {
      const std::uint64_t at = nvfp4::scale_offset(r, g, k_tiles);
      ZT_CHECK(at < bytes);
      seen.insert(at);
    }
  }
  ZT_CHECK_EQ(seen.size(), static_cast<std::size_t>(rows) * groups);
}

ZT_TEST(nvfp4, the_decode_is_the_python_references_bytes_on_layers_cut_from_a_real_file) {
  const std::vector<Golden> cases = load_golden();
  ZT_REQUIRE(cases.size() >= 4);
  for (const Golden& g : cases) {
    const nvfp4::Layer layer = layer_of(g);
    ZT_REQUIRE_OK(nvfp4::check(layer));
    ZT_REQUIRE_EQ(g.bf16.size(), static_cast<std::size_t>(g.rows) * g.cols);
    std::vector<std::uint16_t> got(g.bf16.size());
    ZT_REQUIRE_OK(nvfp4::decode_rows(layer, 0, g.rows, nvfp4::Output::BF16, reinterpret_cast<std::byte*>(got.data())));
    std::size_t wrong = 0, first = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      if (!same_bf16(got[i], g.bf16[i])) {
        if (wrong == 0) first = i;
        ++wrong;
      }
    }
    if (wrong != 0) {
      ::zt::record_failure(__FILE__, __LINE__,
                           g.name + ": " + std::to_string(wrong) + " of " + std::to_string(got.size()) + " values differ; the first is " +
                               std::to_string(first) + " (row " + std::to_string(first / g.cols) + ", column " + std::to_string(first % g.cols) + ")");
    }

    // float32 is the value before the narrow rounding: rounding it to bf16 gives the reference's bytes, and float16 is its own rounding of it
    std::vector<float> wide(got.size());
    ZT_REQUIRE_OK(nvfp4::decode_rows(layer, 0, g.rows, nvfp4::Output::F32, reinterpret_cast<std::byte*>(wide.data())));
    std::vector<std::uint16_t> half(got.size());
    ZT_REQUIRE_OK(nvfp4::decode_rows(layer, 0, g.rows, nvfp4::Output::F16, reinterpret_cast<std::byte*>(half.data())));
    std::size_t disagree = 0;
    for (std::size_t i = 0; i < wide.size(); ++i) {
      if (!same_bf16(f32_to_bf16(wide[i]), g.bf16[i])) ++disagree;
      if (!(std::isnan(wide[i]) || half[i] == f32_to_f16(wide[i]))) ++disagree;
    }
    ZT_CHECK_EQ(disagree, 0u);
  }
}

ZT_TEST(nvfp4, a_split_of_the_rows_gives_the_same_bytes_as_the_whole_layer) {
  const std::vector<Golden> cases = load_golden();
  const Golden* two = nullptr;
  for (const Golden& g : cases) {
    if (g.name == "two_by_two") two = &g;
  }
  ZT_REQUIRE(two != nullptr);
  const nvfp4::Layer layer = layer_of(*two);
  std::vector<std::uint16_t> whole(static_cast<std::size_t>(two->rows) * two->cols), parts(whole.size());
  ZT_REQUIRE_OK(nvfp4::decode_rows(layer, 0, two->rows, nvfp4::Output::BF16, reinterpret_cast<std::byte*>(whole.data())));
  for (const std::uint32_t cut : {1u, 37u, 128u, 255u}) {
    std::fill(parts.begin(), parts.end(), static_cast<std::uint16_t>(0xFFFF));
    ZT_REQUIRE_OK(nvfp4::decode_rows(layer, 0, cut, nvfp4::Output::BF16, reinterpret_cast<std::byte*>(parts.data())));
    ZT_REQUIRE_OK(nvfp4::decode_rows(layer, cut, two->rows, nvfp4::Output::BF16,
                                     reinterpret_cast<std::byte*>(parts.data()) + static_cast<std::size_t>(cut) * two->cols * 2));
    ZT_CHECK(std::memcmp(whole.data(), parts.data(), whole.size() * 2) == 0);
  }
  // an empty range writes nothing and is not an error; one past the layer is
  ZT_CHECK_OK(nvfp4::decode_rows(layer, 5, 5, nvfp4::Output::BF16, nullptr));
  ZT_CHECK_ERR(nvfp4::decode_rows(layer, 0, two->rows + 1, nvfp4::Output::BF16, reinterpret_cast<std::byte*>(whole.data())), Errc::InvalidArgument);
}

ZT_TEST(nvfp4, a_layer_with_the_wrong_sizes_is_refused_before_any_decode) {
  const std::vector<Golden> cases = load_golden();
  const Golden& g = cases.front();
  nvfp4::Layer layer = layer_of(g);
  ZT_CHECK_OK(nvfp4::check(layer));
  nvfp4::Layer bad = layer;
  bad.packed = layer.packed.first(layer.packed.size() - 1);
  ZT_CHECK_ERR_MSG(nvfp4::check(bad), Errc::InvalidArgument, "packed bytes");
  bad = layer;
  bad.scales = layer.scales.first(layer.scales.size() - 1);
  ZT_CHECK_ERR_MSG(nvfp4::check(bad), Errc::InvalidArgument, "swizzled block scales");
  bad = layer;
  bad.in_features = 72;  // not a multiple of 16... and not what the bytes hold
  ZT_CHECK_ERR(nvfp4::check(bad), Errc::InvalidArgument);
  bad = layer;
  bad.out_features = 0;
  ZT_CHECK_ERR(nvfp4::check(bad), Errc::InvalidArgument);
}
