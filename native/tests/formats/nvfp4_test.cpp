// NVFP4 host decode (native/core/src/nvfp4.cpp): the table values, the scale swizzle, the decode against layers cut from a real ComfyUI-format
// file and decoded by the repository's Python reference (native/tests/data/nvfp4_golden.json), the split of rows, and the refusals.
// Host only.

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <string>
#include <vector>

#include "zethus/formats/base64.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/formats/nvfp4.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zt_test.hpp"

using namespace zethus;

namespace {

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
