// The W4A8 device decode's CPU half: its reference re-derives the host decoder's bytes, and the three bit-exactness
// traps are each caught by name.
//
// Two things are checked here, and neither needs a GPU:
//
//   1. The reference in zethus/formats/w4a8_reference.hpp agrees with formats::w4a8::decode_rows on every case carried by
//      the repository's own goldens (native/tests/data/w4a8_golden.json and w4a8_nan_scale.json), read with the same
//      json and base64 readers the formats test uses. The reference is an INDEPENDENT implementation of the rule, not a
//      call into the host decoder, so a divergence in the rule itself is visible.
//
//   2. Each trap is exercised by a case that a wrong implementation fails and a right one passes:
//      T1 the even column is the LOW nibble (a swapped decode reads every pair backwards);
//      T2 rint is ties-to-even (a truncating or half-away decode lands on a different int8 at the half values);
//      T3 a NaN E4M3 scale byte zeroes its group of 16 and no other group.
//
// The device case (the kernel itself) is registered in native/tests/backends/hip_w4a8_test.cpp and skips without a
// lease, exactly as hip_veda_test does; this file is built and run on any machine.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "zethus/formats/base64.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/formats/w4a8.hpp"
#include "zethus/formats/w4a8_reference.hpp"
#include "zt_test.hpp"

namespace {

using zethus::w4a8::device_reference::decode_rows;
using zethus::w4a8::device_reference::quantize_value;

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

std::vector<std::uint8_t> bytes_of(const zethus::json::Value& c, const char* key) {
  zethus::Result<std::vector<std::uint8_t>> out = zethus::base64_decode(c.find(key)->as_string());
  ZT_REQUIRE_OK(out);
  return std::move(out).value();
}

Golden case_of(const zethus::json::Value& c) {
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
  // the two goldens name their expected bytes differently: w4a8_golden.json "int8_b64", w4a8_nan_scale.json "host_int8_b64"
  const char* key = c.find("int8_b64") != nullptr ? "int8_b64" : "host_int8_b64";
  const std::vector<std::uint8_t> expected = bytes_of(c, key);
  g.expected.resize(expected.size());
  std::memcpy(g.expected.data(), expected.data(), expected.size());
  return g;
}

// Reads either shape: {"cases": [ {...}, ... ]} (w4a8_golden.json) or one case object at the top level
// (w4a8_nan_scale.json, which carries "name"/"rows"/... beside a "note").
std::vector<Golden> load_golden(const char* file) {
  const std::string text = read_text(repo_file(file));
  ZT_REQUIRE(!text.empty());
  zethus::Result<zethus::json::Value> doc = zethus::json::parse(text);
  ZT_REQUIRE_OK(doc);
  std::vector<Golden> out;
  const zethus::json::Value* cases = doc->find("cases");
  if (cases != nullptr && cases->is_array()) {
    for (const zethus::json::Value& c : cases->as_array()) out.push_back(case_of(c));
  } else {
    out.push_back(case_of(*doc));
  }
  return out;
}

}  // namespace

ZT_TEST(w4a8_device_reference, the_reference_reproduces_every_golden_case_of_the_host_decoder) {
  int cases = 0;
  int mismatched = 0;
  for (const char* file : {"native/tests/data/w4a8_golden.json", "native/tests/data/w4a8_nan_scale.json"}) {
    for (const Golden& c : load_golden(file)) {
      ++cases;
      std::vector<std::int8_t> got(static_cast<std::size_t>(c.rows) * c.cols, 0);
      decode_rows(c.cols, c.packed, c.scales, c.codebook, 0, c.rows, got.data());
      if (got.size() != c.expected.size() || !std::equal(got.begin(), got.end(), c.expected.begin())) {
        ++mismatched;
        ::zt::record_failure(__FILE__, __LINE__, "the reference disagreed on " + c.name);
        continue;
      }
      // the host decoder, on the same bytes, must reach the same answer
      zethus::w4a8::Layer layer;
      layer.out_features = c.rows;
      layer.in_features = c.cols;
      layer.packed = c.packed;
      layer.scales = c.scales;
      layer.codebook = c.codebook;
      std::vector<std::int8_t> host(static_cast<std::size_t>(c.rows) * c.cols, 0);
      const auto status = zethus::w4a8::decode_rows(layer, 0, c.rows, host.data());
      if (!status.ok()) {
        ::zt::record_failure(__FILE__, __LINE__, "the host decoder refused " + c.name);
        continue;
      }
      if (host != c.expected) {
        ++mismatched;
        ::zt::record_failure(__FILE__, __LINE__, "the host decoder disagreed on " + c.name);
      }
    }
  }
  ZT_CHECK(cases > 0);
  ZT_CHECK(mismatched == 0);
}

ZT_TEST(w4a8_device_reference, t1_the_even_column_is_the_low_nibble) {
  // One row of 16 values, a codebook whose entries are the indices themselves at scale 1, and packed bytes 0x10 and
  // 0x32: the low nibble first reads 0, 1, 2, 3, ... ; a swapped decode reads 1, 0, 3, 2, ...
  float codebook[16];
  for (int i = 0; i < 16; ++i) codebook[i] = static_cast<float>(i);
  std::vector<std::uint8_t> packed = {0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE};
  std::vector<std::uint8_t> scales = {0x38};  // E4M3 1.0 (exponent 7, mantissa 0)
  std::int8_t got[16] = {0};
  decode_rows(16, packed, scales, codebook, 0, 1, got);
  bool low_first = true;
  for (int c = 0; c < 16; ++c) {
    const int want = (c & 1) ? (packed[c / 2] >> 4) : (packed[c / 2] & 0xF);
    if (got[c] != static_cast<std::int8_t>(want)) low_first = false;
  }
  ZT_CHECK(low_first);
}

ZT_TEST(w4a8_device_reference, t2_rint_is_ties_to_even) {
  // 0.5 -> 0, 1.5 -> 2, 2.5 -> 2, -0.5 -> 0, -1.5 -> -2. A truncating or half-away decode differs at every one.
  ZT_CHECK_EQ(static_cast<int>(quantize_value(0.5f, 1.0f)), 0);
  ZT_CHECK_EQ(static_cast<int>(quantize_value(1.5f, 1.0f)), 2);
  ZT_CHECK_EQ(static_cast<int>(quantize_value(2.5f, 1.0f)), 2);
  ZT_CHECK_EQ(static_cast<int>(quantize_value(-0.5f, 1.0f)), 0);
  ZT_CHECK_EQ(static_cast<int>(quantize_value(-1.5f, 1.0f)), -2);
  ZT_CHECK_EQ(static_cast<int>(quantize_value(0.49f, 1.0f)), 0);
  ZT_CHECK_EQ(static_cast<int>(quantize_value(0.51f, 1.0f)), 1);
  ZT_CHECK_EQ(static_cast<int>(quantize_value(127.4f, 1.0f)), 127);
  ZT_CHECK_EQ(static_cast<int>(quantize_value(128.0f, 1.0f)), 127);
  ZT_CHECK_EQ(static_cast<int>(quantize_value(-128.0f, 1.0f)), -127);  // -128 is never produced
}

ZT_TEST(w4a8_device_reference, t3_a_nan_scale_byte_zeroes_its_group_of_sixteen) {
  float codebook[16];
  for (int i = 0; i < 16; ++i) codebook[i] = 1.0f;
  std::vector<std::uint8_t> packed(16, 0x11);  // every value would decode to 1 at scale 1
  std::vector<std::uint8_t> scales = {0x38, 0x7F, 0x38, 0xFF};  // groups 1 and 3 are NaN E4M3
  std::int8_t got[64] = {0};
  decode_rows(64, packed, scales, codebook, 0, 1, got);
  bool ok = true;
  for (int c = 0; c < 64; ++c) {
    const int group = c / 16;
    if (group == 1 || group == 3) {
      if (got[c] != 0) ok = false;
    } else if (got[c] != 1) {
      ok = false;
    }
  }
  ZT_CHECK(ok);
}