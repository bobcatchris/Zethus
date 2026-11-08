// W4A8 host decode (native/formats/src/w4a8.cpp): the rounding rule at its ties and bounds, the nibble order, the decode against layers cut from a
// real file and decoded by the repository's Python reference (native/tests/data/w4a8_golden.json), the split of rows, and the refusals. Host only.

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

#include "zethus/formats/base64.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/formats/w4a8.hpp"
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
  std::vector<float> codebook;
  std::vector<std::uint8_t> packed;
  std::vector<std::uint8_t> scales;
  std::vector<std::int8_t> expected;
};

std::vector<std::uint8_t> bytes_of(const json::Value& c, const char* key) {
  Result<std::vector<std::uint8_t>> out = base64_decode(c.find(key)->as_string());
  ZT_REQUIRE_OK(out);
  return std::move(out).value();
}

std::vector<Golden> load_golden() {
  const std::string text = read_text(repo_file("native/tests/data/w4a8_golden.json"));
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
    const std::vector<std::uint8_t> codebook = bytes_of(c, "codebook_b64");
    ZT_REQUIRE_EQ(codebook.size(), 64u);
    g.codebook.resize(16);
    std::memcpy(g.codebook.data(), codebook.data(), codebook.size());
    g.packed = bytes_of(c, "packed_b64");
    g.scales = bytes_of(c, "scales_b64");
    const std::vector<std::uint8_t> expected = bytes_of(c, "int8_b64");
    g.expected.resize(expected.size());
    std::memcpy(g.expected.data(), expected.data(), expected.size());
    out.push_back(std::move(g));
  }
  return out;
}

w4a8::Layer layer_of(const Golden& g) {
  w4a8::Layer layer;
  layer.out_features = g.rows;
  layer.in_features = g.cols;
  layer.packed = g.packed;
  layer.scales = g.scales;
  layer.codebook = g.codebook;
  return layer;
}

}  // namespace

ZT_TEST(w4a8, a_value_rounds_to_nearest_even_and_clamps_to_127_either_way) {
  ZT_CHECK_EQ(static_cast<int>(w4a8::quantize_value(0.5F, 1.0F)), 0);    // ties go to the even neighbour
  ZT_CHECK_EQ(static_cast<int>(w4a8::quantize_value(1.5F, 1.0F)), 2);
  ZT_CHECK_EQ(static_cast<int>(w4a8::quantize_value(2.5F, 1.0F)), 2);
  ZT_CHECK_EQ(static_cast<int>(w4a8::quantize_value(-0.5F, 1.0F)), 0);
  ZT_CHECK_EQ(static_cast<int>(w4a8::quantize_value(-1.5F, 1.0F)), -2);
  ZT_CHECK_EQ(static_cast<int>(w4a8::quantize_value(-2.5F, 1.0F)), -2);
  ZT_CHECK_EQ(static_cast<int>(w4a8::quantize_value(0.49F, 1.0F)), 0);
  ZT_CHECK_EQ(static_cast<int>(w4a8::quantize_value(0.51F, 1.0F)), 1);
  ZT_CHECK_EQ(static_cast<int>(w4a8::quantize_value(100.0F, 1.0F)), 100);
  ZT_CHECK_EQ(static_cast<int>(w4a8::quantize_value(127.0F, 1.0F)), 127);
  ZT_CHECK_EQ(static_cast<int>(w4a8::quantize_value(127.4F, 1.0F)), 127);
  ZT_CHECK_EQ(static_cast<int>(w4a8::quantize_value(128.0F, 1.0F)), 127);
  ZT_CHECK_EQ(static_cast<int>(w4a8::quantize_value(-127.0F, 1.0F)), -127);
  ZT_CHECK_EQ(static_cast<int>(w4a8::quantize_value(-128.0F, 1.0F)), -127);  // -128 is never produced
  ZT_CHECK_EQ(static_cast<int>(w4a8::quantize_value(-1000.0F, 1.0F)), -127);
  ZT_CHECK_EQ(static_cast<int>(w4a8::quantize_value(3.0F, 0.5F)), 2);  // the product is formed first: 1.5 ties to 2
  ZT_CHECK_EQ(static_cast<int>(w4a8::quantize_value(std::numeric_limits<float>::infinity(), 1.0F)), 127);
  ZT_CHECK_EQ(static_cast<int>(w4a8::quantize_value(-std::numeric_limits<float>::infinity(), 1.0F)), -127);
  ZT_CHECK_EQ(static_cast<int>(w4a8::quantize_value(std::numeric_limits<float>::quiet_NaN(), 1.0F)), 0);
}

ZT_TEST(w4a8, the_even_column_is_the_low_nibble_and_each_group_has_its_own_scale) {
  // one row of 32 values: group 0 under scale 1.0 (0x38), group 1 under scale 2.0 (0x40); codebook entry i is i - 8
  std::array<float, 16> codebook;
  for (int i = 0; i < 16; ++i) codebook[static_cast<std::size_t>(i)] = static_cast<float>(i - 8);
  std::vector<std::uint8_t> packed(16);
  for (std::size_t i = 0; i < packed.size(); ++i) packed[i] = static_cast<std::uint8_t>(((i & 0xF) << 4) | ((15 - i) & 0xF));  // low = 15 - i, high = i
  const std::vector<std::uint8_t> scales = {0x38, 0x40};
  w4a8::Layer layer;
  layer.out_features = 1;
  layer.in_features = 32;
  layer.packed = packed;
  layer.scales = scales;
  layer.codebook = codebook;
  ZT_REQUIRE_OK(w4a8::check(layer));
  std::vector<std::int8_t> out(32);
  ZT_REQUIRE_OK(w4a8::decode_rows(layer, 0, 1, out.data()));
  for (std::size_t i = 0; i < 16; ++i) {
    const int scale = i < 8 ? 1 : 2;  // value 2 * i and 2 * i + 1 belong to byte i, i.e. column 2 * i is in group (2 * i) / 16
    ZT_CHECK_EQ(static_cast<int>(out[2 * i]), (static_cast<int>(15 - i) - 8) * scale);   // the low nibble first
    ZT_CHECK_EQ(static_cast<int>(out[2 * i + 1]), (static_cast<int>(i) - 8) * scale);    // then the high one
  }
}

ZT_TEST(w4a8, every_case_cut_from_the_real_file_and_every_synthetic_one_decodes_to_the_references_bytes) {
  const std::vector<Golden> cases = load_golden();
  ZT_REQUIRE(cases.size() >= 5);
  for (const Golden& g : cases) {
    const w4a8::Layer layer = layer_of(g);
    ZT_REQUIRE_OK(w4a8::check(layer));
    std::vector<std::int8_t> out(static_cast<std::size_t>(g.rows) * g.cols, 55);
    ZT_REQUIRE_OK(w4a8::decode_rows(layer, 0, g.rows, out.data()));
    ZT_REQUIRE_EQ(out.size(), g.expected.size());
    std::size_t wrong = 0;
    for (std::size_t i = 0; i < out.size(); ++i) wrong += out[i] != g.expected[i] ? 1U : 0U;
    if (wrong != 0) std::fprintf(stderr, "case %s: %zu of %zu values differ from the reference\n", g.name.c_str(), wrong, out.size());
    ZT_CHECK_EQ(wrong, static_cast<std::size_t>(0));
    for (std::int8_t v : out) ZT_CHECK(v >= -127);  // -128 never appears
  }
}

ZT_TEST(w4a8, a_split_of_the_rows_gives_the_bytes_of_the_whole) {
  const std::vector<Golden> cases = load_golden();
  const Golden& g = cases.back();  // the random one
  const w4a8::Layer layer = layer_of(g);
  std::vector<std::int8_t> whole(static_cast<std::size_t>(g.rows) * g.cols);
  ZT_REQUIRE_OK(w4a8::decode_rows(layer, 0, g.rows, whole.data()));
  std::vector<std::int8_t> parts(whole.size(), 0);
  const std::uint32_t cut = g.rows / 3;
  ZT_REQUIRE_OK(w4a8::decode_rows(layer, 0, cut, parts.data()));
  ZT_REQUIRE_OK(w4a8::decode_rows(layer, cut, g.rows, parts.data() + static_cast<std::size_t>(cut) * g.cols));
  ZT_CHECK(parts == whole);
}

ZT_TEST(w4a8, a_layer_that_does_not_fit_its_sizes_is_refused_by_name) {
  const std::vector<Golden> cases = load_golden();
  const Golden& g = cases.front();
  const w4a8::Layer good = layer_of(g);
  ZT_CHECK_OK(w4a8::check(good));

  w4a8::Layer bad = good;
  bad.in_features = g.cols - 8;  // not a whole number of groups
  ZT_CHECK_ERR_MSG(w4a8::check(bad), Errc::InvalidArgument, "multiple of 16");

  bad = good;
  bad.packed = std::span<const std::uint8_t>(g.packed.data(), g.packed.size() - 1);
  ZT_CHECK_ERR_MSG(w4a8::check(bad), Errc::InvalidArgument, "packed bytes");

  bad = good;
  bad.scales = std::span<const std::uint8_t>(g.scales.data(), g.scales.size() - 1);
  ZT_CHECK_ERR_MSG(w4a8::check(bad), Errc::InvalidArgument, "group scales");

  bad = good;
  bad.codebook = std::span<const float>(g.codebook.data(), 15);
  ZT_CHECK_ERR_MSG(w4a8::check(bad), Errc::InvalidArgument, "codebook");

  bad = good;
  bad.out_features = 0;
  ZT_CHECK_ERR_MSG(w4a8::check(bad), Errc::InvalidArgument, "at least one row");

  std::vector<std::int8_t> out(static_cast<std::size_t>(g.rows) * g.cols);
  ZT_CHECK_ERR_MSG(w4a8::decode_rows(good, 3, 2, out.data()), Errc::InvalidArgument, "outside");
  ZT_CHECK_ERR_MSG(w4a8::decode_rows(good, 0, g.rows + 1, out.data()), Errc::InvalidArgument, "outside");
}
