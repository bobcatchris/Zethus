// The committed LoRA fixture (Z-176) checked against the library it was emitted from: every case's inputs are decoded
// again here and the library's answer is compared with the document byte for byte, so the artifact QA's probes pin to
// cannot drift from the code. Host only.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "zethus/core/lora_adapter.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/models/adapters.hpp"
#include "zt_test.hpp"

namespace {

using zethus::lora::Adapter;
using zethus::lora::Matrix;
using zethus::lora::Storage;

constexpr char kFixture[] = "native/tests/data/lora_fixture.json";

// The fixture is a repository artifact, not a build output, so the path is anchored at the source root the test is
// compiled with (ZETHUS_REPO_ROOT_DIR, the define ZethusTest.cmake sets for every test) - the working directory of a
// ctest run is the build tree, where the file does not exist.
std::string fixture_path() { return std::string(ZETHUS_REPO_ROOT_DIR) + "/" + kFixture; }

std::string read_text(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

const zethus::json::Value& member(const zethus::json::Value& parent, const char* key, const char* where) {
  const zethus::json::Value* found = parent.find(key);
  if (found == nullptr) zt::fatal(__FILE__, __LINE__, std::string(where) + ": '" + key + "' is absent");
  return *found;
}

std::int64_t int_of(const zethus::json::Value& parent, const char* key, const char* where) {
  const zethus::json::Value& v = member(parent, key, where);
  if (!v.is_number()) zt::fatal(__FILE__, __LINE__, std::string(where) + ": '" + key + "' is not a number");
  return static_cast<std::int64_t>(v.as_number().u64);
}

double number_of(const zethus::json::Value& parent, const char* key, const char* where) {
  const zethus::json::Value& v = member(parent, key, where);
  if (!v.is_number()) zt::fatal(__FILE__, __LINE__, std::string(where) + ": '" + key + "' is not a number");
  return v.as_number().f64;
}

std::string text_of(const zethus::json::Value& parent, const char* key, const char* where) {
  const zethus::json::Value& v = member(parent, key, where);
  if (!v.is_string()) zt::fatal(__FILE__, __LINE__, std::string(where) + ": '" + key + "' is not a string");
  return v.as_string();
}

std::vector<double> numbers_of(const zethus::json::Value& parent, const char* key, const char* where) {
  const zethus::json::Value& array = member(parent, key, where);
  if (!array.is_array()) zt::fatal(__FILE__, __LINE__, std::string(where) + ": '" + key + "' is not an array");
  std::vector<double> out;
  for (const zethus::json::Value& v : array.as_array()) out.push_back(v.as_number().f64);
  return out;
}

std::vector<std::uint8_t> bytes_of_hex(const std::string& hex) {
  std::vector<std::uint8_t> out;
  const auto digit = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  for (std::size_t i = 0; i + 1 < hex.size(); i += 2) {
    const int high = digit(hex[i]);
    const int low = digit(hex[i + 1]);
    if (high < 0 || low < 0) zt::fatal(__FILE__, __LINE__, "a fixture byte is not hex");
    out.push_back(static_cast<std::uint8_t>((high << 4) | low));
  }
  return out;
}

Storage storage_of(const std::string& name) {
  if (name == "bf16") return Storage::Bf16;
  if (name == "int8") return Storage::Int8;
  if (name == "fp8_e4m3") return Storage::Fp8E4M3;
  if (name == "f32") return Storage::F32;
  zt::fatal(__FILE__, __LINE__, "a fixture case names a storage this test does not know: " + name);
  return Storage::F32;
}

}  // namespace

ZT_TEST(lora_fixture, the_committed_document_recomputes_to_the_same_numbers) {
  const std::string text = read_text(fixture_path());
  if (text.empty()) ZT_SKIP(std::string("the fixture ") + fixture_path() + " is absent");
  zethus::Result<zethus::json::Value> parsed = zethus::json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const zethus::json::Value& root = parsed.value();

  // The schema block is the contract QA's probe asserts: the names, and the limits this library enforces.
  const zethus::json::Value& schema = member(root, "schema", "fixture");
  const zethus::json::Value& adapter = member(schema, "adapter", "schema");
  for (const char* field : {"path", "rank", "alpha", "strength"}) {
    (void)text_of(adapter, field, "schema.adapter");
  }
  const zethus::json::Value& capability = member(schema, "family_capability", "schema");
  for (const char* field : {"lora_compatible", "supported_ranks", "strength_range", "max_stack"}) {
    (void)member(capability, field, "schema.family_capability");
  }
  // The limits are the ones the core judges a descriptor by (models/adapters.hpp), read from there and not written a second time: the
  // emitter prints those constants, so a ruling on a limit is one edit in the header and a regenerated document, and this is the check
  // that the document was regenerated (Z-179 item 1 moved the rank bound from 256 to 512, which this test used to hold as a literal).
  const std::vector<double> strength_range = numbers_of(schema, "strength_range", "schema");
  ZT_REQUIRE_EQ(strength_range.size(), std::size_t{2});
  ZT_CHECK_EQ(strength_range[0], zethus::models::kGatewayAdapterStrengthMin);
  ZT_CHECK_EQ(strength_range[1], zethus::models::kGatewayAdapterStrengthMax);
  const std::vector<double> rank_range = numbers_of(schema, "rank_range", "schema");
  ZT_REQUIRE_EQ(rank_range.size(), std::size_t{2});
  ZT_CHECK_EQ(rank_range[0], 1.0);
  ZT_CHECK_EQ(rank_range[1], static_cast<double>(zethus::models::kAdapterRankMax));
  ZT_CHECK_EQ(int_of(schema, "max_stack", "schema"), static_cast<std::int64_t>(zethus::models::kGatewayMaxAdapters));
  const std::string rank_text = text_of(adapter, "rank", "schema.adapter");
  ZT_CHECK(rank_text.find("(1.." + std::to_string(zethus::models::kAdapterRankMax) + ")") != std::string::npos);

  // Every case: the inputs as the document states them, the library's answer, and the quantization it chose - bit for bit,
  // because this is the same code path the emitter ran.
  const zethus::json::Value& cases = member(root, "math", "fixture");
  ZT_REQUIRE(cases.is_array());
  std::size_t checked = 0;
  for (const zethus::json::Value& c : cases.as_array()) {
    const std::string name = text_of(c, "name", "case");
    const Storage storage = storage_of(text_of(c, "storage", name.c_str()));
    const std::int64_t rows = int_of(c, "rows", name.c_str());
    const std::int64_t cols = int_of(c, "cols", name.c_str());
    const std::vector<std::uint8_t> bytes = bytes_of_hex(text_of(c, "base_storage_hex", name.c_str()));
    std::vector<float> row_scales;  // a bf16 case has none: the key is absent, not empty
    if (const zethus::json::Value* scales_json = c.find("base_row_scales"); scales_json != nullptr) {
      for (const zethus::json::Value& v : scales_json->as_array()) {
        row_scales.push_back(static_cast<float>(v.as_number().f64));
      }
    }
    const zethus::json::Value* tensor_scale = c.find("base_tensor_scale");
    const float tensor_scale_f = tensor_scale != nullptr ? static_cast<float>(tensor_scale->as_number().f64) : 1.0f;

    auto base = zethus::lora::decode(bytes.data(), rows, cols, storage, row_scales, tensor_scale_f);
    ZT_REQUIRE_OK(base);
    const std::vector<double> documented_base = numbers_of(c, "base_decoded", name.c_str());
    ZT_REQUIRE_EQ(base.value().values.size(), documented_base.size());
    for (std::size_t i = 0; i < documented_base.size(); ++i) {
      ZT_CHECK_EQ(static_cast<double>(base.value().values[i]), documented_base[i]);
    }

    Adapter adapter_case;
    adapter_case.rank = int_of(c, "rank", name.c_str());
    adapter_case.alpha = number_of(c, "alpha", name.c_str());
    adapter_case.strength = number_of(c, "strength", name.c_str());
    const std::vector<double> a = numbers_of(c, "adapter_a", name.c_str());
    const std::vector<double> b = numbers_of(c, "adapter_b", name.c_str());
    adapter_case.a.rows = adapter_case.rank;
    adapter_case.a.cols = cols;
    adapter_case.a.values.reserve(a.size());
    for (const double value : a) adapter_case.a.values.push_back(static_cast<float>(value));
    adapter_case.b.rows = rows;
    adapter_case.b.cols = adapter_case.rank;
    adapter_case.b.values.reserve(b.size());
    for (const double value : b) adapter_case.b.values.push_back(static_cast<float>(value));

    auto factor = zethus::lora::peft_factor(adapter_case);
    ZT_REQUIRE_OK(factor);
    ZT_CHECK_EQ(factor.value(), number_of(c, "factor", name.c_str()));

    auto patched = zethus::lora::apply(base.value(), adapter_case);
    ZT_REQUIRE_OK(patched);
    const std::vector<double> expected = numbers_of(c, "expected", name.c_str());
    ZT_REQUIRE_EQ(patched.value().values.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
      ZT_CHECK_EQ(static_cast<double>(patched.value().values[i]), expected[i]);
    }

    if (c.find("written_int8") != nullptr) {
      std::vector<float> scales;
      auto encoded = zethus::lora::encode_int8(patched.value(), scales);
      ZT_REQUIRE_OK(encoded);
      const std::vector<double> documented = numbers_of(c, "written_int8", name.c_str());
      ZT_REQUIRE_EQ(encoded.value().size(), documented.size());
      for (std::size_t i = 0; i < documented.size(); ++i) {
        ZT_CHECK_EQ(static_cast<double>(encoded.value()[i]), documented[i]);
      }
      const std::vector<double> documented_scales = numbers_of(c, "written_row_scales", name.c_str());
      ZT_REQUIRE_EQ(scales.size(), documented_scales.size());
      for (std::size_t i = 0; i < documented_scales.size(); ++i) {
        ZT_CHECK_EQ(static_cast<double>(scales[i]), documented_scales[i]);
      }
    } else {
      auto encoded = zethus::lora::encode_bf16(patched.value());
      ZT_REQUIRE_OK(encoded);
      const std::vector<double> documented = numbers_of(c, "written_bf16_bits", name.c_str());
      ZT_REQUIRE_EQ(encoded.value().size(), documented.size());
      for (std::size_t i = 0; i < documented.size(); ++i) {
        ZT_CHECK_EQ(static_cast<double>(encoded.value()[i]), documented[i]);
      }
    }
    ++checked;
  }
  std::printf("    [fixture] %zu cases recomputed to the same numbers as %s\n", checked, fixture_path().c_str());
  ZT_CHECK(checked > 0);
}

ZT_TEST(lora_fixture, a_case_whose_stored_bytes_disagree_with_its_documented_base_is_caught) {
  // The guard on the guard: one byte of a case's storage changed, and the recomputation no longer matches its
  // documented base. This is what proves the case above is comparing against something real.
  const std::string text = read_text(fixture_path());
  if (text.empty()) ZT_SKIP(std::string("the fixture ") + fixture_path() + " is absent");
  zethus::Result<zethus::json::Value> parsed = zethus::json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const zethus::json::Value& cases = member(parsed.value(), "math", "fixture");
  const zethus::json::Value& first = cases.as_array().front();
  const std::string name = text_of(first, "name", "case");
  std::vector<std::uint8_t> bytes = bytes_of_hex(text_of(first, "base_storage_hex", name.c_str()));
  bytes.front() = static_cast<std::uint8_t>(bytes.front() ^ 0x01u);
  std::vector<float> scales;
  if (const zethus::json::Value* scales_json = first.find("base_row_scales"); scales_json != nullptr) {
    for (const zethus::json::Value& v : scales_json->as_array()) scales.push_back(static_cast<float>(v.as_number().f64));
  }
  auto base = zethus::lora::decode(bytes.data(), int_of(first, "rows", name.c_str()), int_of(first, "cols", name.c_str()),
                                    storage_of(text_of(first, "storage", name.c_str())), scales, 1.0f);
  ZT_REQUIRE_OK(base);
  const std::vector<double> documented = numbers_of(first, "base_decoded", name.c_str());
  std::size_t differing = 0;
  for (std::size_t i = 0; i < documented.size(); ++i) {
    if (static_cast<double>(base.value().values[i]) != documented[i]) ++differing;
  }
  ZT_CHECK(differing > 0);  // flipped byte, different base: the comparison above is real
}
