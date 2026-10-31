// Tests for native/formats: UTF-8, JSON, base64, dtype names and the safetensors reader, including a
// malformed-input corpus, huge-offset cases that never allocate, and a deterministic mutation fuzz.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>
#include <string>
#include <vector>

#include "fixtures.hpp"
#include "zethus/formats/base64.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/formats/utf8.hpp"
#include "zt_test.hpp"

using namespace zethus;
using fixtures::as_bytes;
using fixtures::assemble;
using fixtures::build_file;
using fixtures::make_tensor;

namespace {

constexpr std::uint64_t kU64Max = std::numeric_limits<std::uint64_t>::max();

Result<SafetensorsIndex> parse(const std::vector<std::uint8_t>& bytes, const SafetensorsLimits& limits = {}) {
  return parse_safetensors_header(as_bytes(bytes), bytes.size(), limits);
}

// A file whose header is the given text (padded to 8) followed by the given data.
std::vector<std::uint8_t> raw(const std::string& header, std::size_t data_bytes) {
  return assemble(header, fixtures::pattern(data_bytes, 3));
}

std::string entry(const char* name, const char* dtype, const char* shape, std::uint64_t begin, std::uint64_t end) {
  return std::string("\"") + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[" + shape + "],\"data_offsets\":[" +
         std::to_string(begin) + "," + std::to_string(end) + "]}";
}

}  // namespace

// ------------------------------------------------------------------------------------------- utf8

ZT_TEST(utf8, accepts_well_formed_sequences_at_every_boundary) {
  const char* good[] = {"", "ascii", "\xc2\x80", "\xdf\xbf", "\xe0\xa0\x80", "\xef\xbf\xbf", "\xed\x9f\xbf",
                        "\xee\x80\x80", "\xf0\x90\x80\x80", "\xf4\x8f\xbf\xbf"};
  for (const char* s : good) ZT_CHECK(is_valid_utf8(s));
}

ZT_TEST(utf8, rejects_overlong_surrogate_out_of_range_and_truncated) {
  const char* bad[] = {"\xc0\x80",         "\xc1\xbf",         "\xe0\x80\x80",     "\xe0\x9f\xbf",
                       "\xf0\x80\x80\x80", "\xf0\x8f\xbf\xbf", "\xed\xa0\x80",     "\xed\xbf\xbf",
                       "\xf4\x90\x80\x80", "\xf5\x80\x80\x80", "\xff",             "\x80",
                       "\xc2",             "\xe2\x82",         "\xf0\x9f\x98",     "\xc2\x20",
                       "\xe2\x82\x20",     "\xf8\x88\x80\x80\x80"};
  for (const char* s : bad) ZT_CHECK(!is_valid_utf8(s));
}

ZT_TEST(utf8, append_then_decode_round_trips_sampled_code_points) {
  const std::uint32_t cps[] = {0x0, 0x41, 0x7f, 0x80, 0x7ff, 0x800, 0xd7ff, 0xe000, 0xffff, 0x10000, 0x1f600, 0x10ffff};
  for (std::uint32_t cp : cps) {
    std::string s;
    utf8_append(s, cp);
    std::uint32_t back = 0;
    const std::size_t n = utf8_decode(s, 0, &back);
    ZT_CHECK_EQ(n, s.size());
    ZT_CHECK_EQ(back, cp);
  }
}

// ------------------------------------------------------------------------------------------- json

ZT_TEST(json, parses_scalars_arrays_and_objects) {
  auto doc = json::parse(R"( {"a": [1, 2.5, -3, true, false, null, "x"], "b": {"c": "d"}, "e": ""} )");
  ZT_REQUIRE_OK(doc);
  const json::Value& v = doc.value();
  ZT_REQUIRE(v.is_object());
  const json::Value* a = v.find("a");
  ZT_REQUIRE(a != nullptr && a->is_array());
  ZT_CHECK_EQ(a->as_array().size(), 7u);
  ZT_CHECK_EQ(a->as_array()[0].as_number().u64, 1u);
  ZT_CHECK(!a->as_array()[1].as_number().integral);
  ZT_CHECK_NEAR(a->as_array()[1].as_number().f64, 2.5, 0.0);
  ZT_CHECK(a->as_array()[2].as_number().negative);
  ZT_CHECK(a->as_array()[3].as_bool());
  ZT_CHECK(!a->as_array()[4].as_bool());
  ZT_CHECK(a->as_array()[5].is_null());
  ZT_CHECK_EQ(a->as_array()[6].as_string(), "x");
  ZT_CHECK_EQ(v.find("b")->find("c")->as_string(), "d");
  ZT_CHECK(v.find("zzz") == nullptr);
  ZT_CHECK(a->find("x") == nullptr);  // not an object
}

ZT_TEST(json, integers_are_exact_up_to_two_to_the_64) {
  auto ok = json::parse("[18446744073709551615, 9007199254740993, 0]");
  ZT_REQUIRE_OK(ok);
  const auto& arr = ok.value().as_array();
  ZT_CHECK(arr[0].as_number().fits_u64);
  ZT_CHECK_EQ(arr[0].as_number().u64, kU64Max);
  ZT_CHECK_EQ(arr[1].as_number().u64, 9007199254740993ull);  // not representable as a double
  ZT_CHECK_EQ(arr[2].as_number().u64, 0u);
  auto big = json::parse("[18446744073709551616]");
  ZT_REQUIRE_OK(big);
  ZT_CHECK(!big.value().as_array()[0].as_number().fits_u64);
  ZT_CHECK(big.value().as_array()[0].as_number().integral);
  auto neg = json::parse("[-1, -0]");
  ZT_REQUIRE_OK(neg);
  ZT_CHECK(!neg.value().as_array()[0].as_number().fits_u64);
  ZT_CHECK(!neg.value().as_array()[1].as_number().fits_u64);
  auto frac = json::parse("[1.0, 1e3, 2E-2]");
  ZT_REQUIRE_OK(frac);
  for (const auto& n : frac.value().as_array()) {
    ZT_CHECK(!n.as_number().integral);
    ZT_CHECK(!n.as_number().fits_u64);
  }
}

// `f64` is "the nearest double", and a number beyond the double's range has one: infinity (or zero for the tiny side), not
// the 0.0 a failed conversion leaves behind. A caller that refuses a non-finite value (the manifest and adapter readers do)
// must see 1e999 as such, not as a legitimate zero. The text is kept as written either way.
ZT_TEST(json, a_number_beyond_the_double_range_reads_as_its_nearest_double_not_as_zero) {
  auto ok = json::parse("[1e999, -1e999, 1.5e999, 1e-999, -1e-999, 1e308, 5e-324]");
  ZT_REQUIRE_OK(ok);
  const auto& arr = ok.value().as_array();
  ZT_REQUIRE_EQ(arr.size(), 7u);
  ZT_CHECK(std::isinf(arr[0].as_number().f64) && arr[0].as_number().f64 > 0.0);
  ZT_CHECK(std::isinf(arr[1].as_number().f64) && arr[1].as_number().f64 < 0.0);
  ZT_CHECK(std::isinf(arr[2].as_number().f64) && arr[2].as_number().f64 > 0.0);
  ZT_CHECK(arr[3].as_number().f64 == 0.0);
  ZT_CHECK(arr[4].as_number().f64 == 0.0 && std::signbit(arr[4].as_number().f64));
  ZT_CHECK_NEAR(arr[5].as_number().f64, 1e308, 0.0);   // the top of the range still converts exactly as before
  ZT_CHECK(arr[6].as_number().f64 > 0.0);              // the smallest subnormal is representable, not "out of range"
  ZT_CHECK_EQ(arr[0].as_number().text, std::string("1e999"));
  ZT_CHECK_EQ(arr[1].as_number().text, std::string("-1e999"));
  ZT_CHECK(!arr[0].as_number().integral && !arr[0].as_number().fits_u64);
  // An integer too long for a double reads the same way, and stays an integer that does not fit 64 bits.
  const std::string huge(400, '9');
  auto digits = json::parse("[" + huge + "]");
  ZT_REQUIRE_OK(digits);
  const auto& n = digits.value().as_array()[0].as_number();
  ZT_CHECK(std::isinf(n.f64) && n.f64 > 0.0);
  ZT_CHECK(n.integral && !n.fits_u64);
}

ZT_TEST(json, rejects_malformed_numbers) {
  const char* bad[] = {"01", "-", "+1", "1.", ".5", "1e", "1e+", "--1", "0x10", "1_000", "NaN", "Infinity", "-Infinity", "00", "-01", "1.e3"};
  for (const char* s : bad) ZT_CHECK_ERR(json::parse(s), Errc::Corrupt);
}

ZT_TEST(json, strings_escapes_and_surrogates) {
  auto ok = json::parse(R"("a\"b\\c\/d\b\f\n\r\t \u0041 \u00e9 \ud83d\ude00 \u0000")");
  ZT_REQUIRE_OK(ok);
  const std::string expect = std::string("a\"b\\c/d\b\f\n\r\t A \xc3\xa9 \xf0\x9f\x98\x80 ") + std::string(1, '\0');
  ZT_CHECK_EQ(ok.value().as_string(), expect);
  ZT_CHECK_ERR_MSG(json::parse(R"("\ud83d")"), Errc::Corrupt, "high surrogate");
  ZT_CHECK_ERR_MSG(json::parse(R"("\ude00")"), Errc::Corrupt, "lone low surrogate");
  ZT_CHECK_ERR_MSG(json::parse(R"("\ud83d\u0041")"), Errc::Corrupt, "high surrogate");
  ZT_CHECK_ERR(json::parse(R"("\ud83dx")"), Errc::Corrupt);
  ZT_CHECK_ERR_MSG(json::parse(R"("\x41")"), Errc::Corrupt, "invalid escape");
  ZT_CHECK_ERR(json::parse(R"("\u12")"), Errc::Corrupt);
  ZT_CHECK_ERR(json::parse(R"("\u12G4")"), Errc::Corrupt);
  ZT_CHECK_ERR_MSG(json::parse(std::string("\"a\tb\"")), Errc::Corrupt, "control character");
  ZT_CHECK_ERR_MSG(json::parse(std::string("\"a\nb\"")), Errc::Corrupt, "control character");
  ZT_CHECK_ERR_MSG(json::parse("\"\xc3\x28\""), Errc::Corrupt, "UTF-8");
  ZT_CHECK_ERR_MSG(json::parse("\"\xed\xa0\x80\""), Errc::Corrupt, "UTF-8");
  ZT_CHECK_ERR_MSG(json::parse("\"abc"), Errc::Corrupt, "unterminated");
  ZT_CHECK_ERR(json::parse("\"abc\\"), Errc::Corrupt);
}

ZT_TEST(json, structure_errors_name_the_byte_offset) {
  ZT_CHECK_ERR_MSG(json::parse(""), Errc::Corrupt, "unexpected end");
  ZT_CHECK_ERR_MSG(json::parse("{"), Errc::Corrupt, "at byte");
  ZT_CHECK_ERR(json::parse("{\"a\":1,}"), Errc::Corrupt);
  ZT_CHECK_ERR(json::parse("[1,]"), Errc::Corrupt);
  ZT_CHECK_ERR(json::parse("[1 2]"), Errc::Corrupt);
  ZT_CHECK_ERR(json::parse("{\"a\" 1}"), Errc::Corrupt);
  ZT_CHECK_ERR(json::parse("{a:1}"), Errc::Corrupt);
  ZT_CHECK_ERR(json::parse("{'a':1}"), Errc::Corrupt);
  ZT_CHECK_ERR(json::parse("{\"a\":1} x"), Errc::Corrupt);
  ZT_CHECK_ERR(json::parse("{} {}"), Errc::Corrupt);
  ZT_CHECK_ERR(json::parse("// c\n{}"), Errc::Corrupt);
  ZT_CHECK_ERR(json::parse("{/* c */}"), Errc::Corrupt);
  ZT_CHECK_ERR(json::parse("tru"), Errc::Corrupt);
  ZT_CHECK_ERR(json::parse("nul"), Errc::Corrupt);
  ZT_CHECK_ERR(json::parse(std::string("{\"a\":1}\0", 8)), Errc::Corrupt);
  ZT_CHECK_OK(json::parse(" \t\r\n {} \n"));
}

ZT_TEST(json, duplicate_keys_are_rejected_for_small_and_large_objects) {
  ZT_CHECK_ERR_MSG(json::parse(R"({"a":1,"b":2,"a":3})"), Errc::Corrupt, "duplicate object key 'a'");
  // Past the scan limit the hash set takes over; the duplicate sits after more than 16 distinct keys.
  std::string big = "{";
  for (int i = 0; i < 40; ++i) big += "\"k" + std::to_string(i) + "\":" + std::to_string(i) + ",";
  std::string with_dup = big + "\"k7\":0}";
  ZT_CHECK_ERR_MSG(json::parse(with_dup), Errc::Corrupt, "duplicate object key 'k7'");
  std::string no_dup = big + "\"k40\":0}";
  ZT_CHECK_OK(json::parse(no_dup));
  // Same key in different objects is fine.
  ZT_CHECK_OK(json::parse(R"({"a":{"x":1},"b":{"x":2}})"));
}

ZT_TEST(json, depth_and_node_limits) {
  json::ParseLimits limits;
  limits.max_depth = 32;
  ZT_CHECK_OK(json::parse(std::string(32, '[') + std::string(32, ']'), limits));
  ZT_CHECK_ERR(json::parse(std::string(33, '[') + std::string(33, ']'), limits), Errc::LimitExceeded);
  // A pathological nesting depth must fail cleanly, not overflow the stack.
  ZT_CHECK_ERR(json::parse(std::string(2'000'000, '['), limits), Errc::LimitExceeded);
  std::string objects;
  for (int i = 0; i < 40; ++i) objects += "{\"a\":";
  ZT_CHECK_ERR(json::parse(objects, limits), Errc::LimitExceeded);

  json::ParseLimits small;
  small.max_nodes = 5;
  ZT_CHECK_OK(json::parse("[1,2,3,4]", small));    // 5 nodes
  ZT_CHECK_ERR(json::parse("[1,2,3,4,5]", small), Errc::LimitExceeded);
}

ZT_TEST(json, writer_output_parses_back_to_the_same_document) {
  for (const bool pretty : {true, false}) {
    json::Writer w(pretty);
    w.begin_object();
    w.key("name").value("a \"quoted\"\n\t\\ value \xc3\xa9");
    w.key("count").value(std::uint64_t{18446744073709551615ull});
    w.key("neg").value(std::int64_t{-42});
    w.key("flag").value(true);
    w.key("nothing").null();
    w.key("list").begin_array().value(1).value("two").begin_object().end_object().begin_array().end_array().end_array();
    w.key("nested").begin_object().key("k").value("v").end_object();
    w.key("raw").raw("1.5e3");
    w.end_object();
    const std::string text = w.str();
    auto back = json::parse(text);
    ZT_REQUIRE_OK(back);
    const json::Value& v = back.value();
    ZT_CHECK_EQ(v.find("name")->as_string(), "a \"quoted\"\n\t\\ value \xc3\xa9");
    ZT_CHECK_EQ(v.find("count")->as_number().u64, kU64Max);
    ZT_CHECK_EQ(v.find("neg")->as_number().text, "-42");
    ZT_CHECK(v.find("flag")->as_bool());
    ZT_CHECK(v.find("nothing")->is_null());
    ZT_CHECK_EQ(v.find("list")->as_array().size(), 4u);
    ZT_CHECK_EQ(v.find("nested")->find("k")->as_string(), "v");
    ZT_CHECK_NEAR(v.find("raw")->as_number().f64, 1500.0, 0.0);
    if (!pretty) ZT_CHECK(text.find('\n') == std::string::npos);
  }
  ZT_CHECK_EQ(json::escape(std::string("\x01\x1f", 2)), "\\u0001\\u001f");
}

// ----------------------------------------------------------------------------------------- base64

ZT_TEST(base64, rfc4648_vectors_round_trip) {
  struct V { const char* plain; const char* b64; };
  const V vectors[] = {{"", ""}, {"f", "Zg=="}, {"fo", "Zm8="}, {"foo", "Zm9v"}, {"foob", "Zm9vYg=="}, {"fooba", "Zm9vYmE="}, {"foobar", "Zm9vYmFy"}};
  for (const V& v : vectors) {
    const std::string plain = v.plain;
    const std::vector<std::uint8_t> bytes(plain.begin(), plain.end());
    ZT_CHECK_EQ(base64_encode(bytes), std::string(v.b64));
    auto dec = base64_decode(v.b64);
    ZT_REQUIRE_OK(dec);
    ZT_CHECK(dec.value() == bytes);
  }
  fixtures::XorShift rng{12345};
  for (int n = 0; n < 200; ++n) {
    std::vector<std::uint8_t> bytes(rng.below(70));
    for (auto& b : bytes) b = static_cast<std::uint8_t>(rng.next());
    auto dec = base64_decode(base64_encode(bytes));
    ZT_REQUIRE_OK(dec);
    ZT_REQUIRE(dec.value() == bytes);
  }
}

ZT_TEST(base64, rejects_everything_that_is_not_canonical_padded_text) {
  const char* bad[] = {"Zg=", "Zg", "Zm9", "Zm9v=", "Z===", "=Zg=", "Zg=a", "Zm 9v", "Zm9v\n", "Zm9-", "Zm9_", "Zg==Zg==", "Z\xc3\xa9g"};
  for (const char* s : bad) ZT_CHECK_ERR(base64_decode(s), Errc::Corrupt);
}

// ------------------------------------------------------------------------------------------ dtype

ZT_TEST(dtype, names_sizes_and_the_unsupported_set) {
  struct D { DType t; const char* name; std::size_t size; };
  const D all[] = {{DType::F32, "F32", 4}, {DType::F16, "F16", 2}, {DType::BF16, "BF16", 2}, {DType::F64, "F64", 8},
                   {DType::I8, "I8", 1},   {DType::U8, "U8", 1},   {DType::I16, "I16", 2},   {DType::U16, "U16", 2},
                   {DType::I32, "I32", 4}, {DType::U32, "U32", 4}, {DType::I64, "I64", 8},   {DType::U64, "U64", 8},
                   {DType::Bool, "BOOL", 1}, {DType::F8E4M3, "F8_E4M3", 1}, {DType::F8E5M2, "F8_E5M2", 1}};
  for (const D& d : all) {
    ZT_CHECK_EQ(std::string(dtype_name(d.t)), std::string(d.name));
    ZT_CHECK_EQ(dtype_size(d.t), d.size);
    ZT_CHECK(dtype_from_name(d.name) == d.t);
  }
  ZT_CHECK_EQ(dtype_size(DType::Invalid), 0u);
  for (const char* n : {"F8_E8M0", "F4", "F6_E2M3", "F6_E3M2", "C64", "bf16", "BF16 ", "", "F32x", "f32"}) {
    ZT_CHECK(!dtype_from_name(n).has_value());
  }
  ZT_CHECK(!dtype_from_name(std::string_view("F32\0", 4)).has_value());  // an embedded NUL is not a terminator
}

// ------------------------------------------------------------------------------------ safetensors

ZT_TEST(safetensors, round_trip_with_mixed_dtypes_scalars_and_zero_size_tensors) {
  std::vector<fixtures::Tensor> tensors = {
      make_tensor("a.weight", DType::BF16, {4, 6}, 1),
      make_tensor("scalar", DType::F32, {}, 2),
      make_tensor("empty_front", DType::F32, {0, 7}, 3),
      make_tensor("b.weight", DType::I8, {5, 3}, 4),
      make_tensor("b.weight_scale", DType::F32, {5, 1}, 5),
      make_tensor("empty_back", DType::U8, {0}, 6),
      make_tensor("quant", DType::U8, {72}, 7),
      make_tensor("wide", DType::I64, {3}, 8),
  };
  const auto file = build_file(tensors, {{"format", "pt"}, {"config", "{\"a\": 1}"}});
  auto idx = parse(file);
  ZT_REQUIRE_OK(idx);
  const SafetensorsIndex& ix = idx.value();
  ZT_CHECK_EQ(ix.tensors.size(), tensors.size());
  ZT_CHECK_EQ(ix.file_size, file.size());
  ZT_CHECK_EQ(ix.data_offset + ix.data_size, file.size());
  ZT_CHECK_EQ(ix.metadata.size(), 2u);
  ZT_CHECK_EQ(*ix.find_metadata("format"), "pt");
  ZT_CHECK(ix.find_metadata("nope") == nullptr);
  std::uint64_t cursor = 0;
  for (const auto& t : ix.tensors) {  // offset order
    ZT_CHECK_EQ(t.data_begin, cursor);
    cursor = t.data_end;
  }
  ZT_CHECK_EQ(cursor, ix.data_size);
  for (const auto& want : tensors) {
    const TensorInfo* got = ix.find(want.name);
    ZT_REQUIRE(got != nullptr);
    ZT_CHECK(got->dtype == want.dtype);
    ZT_CHECK_EQ(got->rank, static_cast<std::uint32_t>(want.shape.size()));
    for (std::size_t i = 0; i < want.shape.size(); ++i) ZT_CHECK_EQ(got->shape()[i], want.shape[i]);
    ZT_CHECK_EQ(got->nbytes, want.data.size());
    ZT_CHECK(std::memcmp(file.data() + got->file_offset, want.data.data(), want.data.size()) == 0);
  }
  ZT_CHECK(ix.find("missing") == nullptr);
  ZT_CHECK_EQ(ix.find("scalar")->element_count, 1u);
  ZT_CHECK_EQ(ix.find("empty_front")->element_count, 0u);
}

ZT_TEST(safetensors, rank_limit_is_inclusive) {
  auto eight = build_file({make_tensor("r8", DType::U8, {1, 1, 1, 1, 1, 1, 1, 2})});
  ZT_CHECK_OK(parse(eight));
  auto nine = build_file({make_tensor("r9", DType::U8, {1, 1, 1, 1, 1, 1, 1, 1, 2})});
  ZT_CHECK_ERR_MSG(parse(nine), Errc::LimitExceeded, "rank 9");
}

ZT_TEST(safetensors, header_prefix_and_length_checks) {
  ZT_CHECK_ERR_MSG(parse({}), Errc::Corrupt, "shorter than the 8-byte");
  ZT_CHECK_ERR_MSG(parse(std::vector<std::uint8_t>(7, 0)), Errc::Corrupt, "shorter than the 8-byte");
  ZT_CHECK_ERR_MSG(parse(std::vector<std::uint8_t>(8, 0)), Errc::Corrupt, "header length is 0");

  std::vector<std::uint8_t> too_long;
  fixtures::append_u64_le(too_long, 1000);
  too_long.insert(too_long.end(), 10, ' ');
  ZT_CHECK_ERR_MSG(parse(too_long), Errc::Corrupt, "claims 1000 bytes but the file has only 18");

  SafetensorsLimits small;
  small.max_header_bytes = 64;
  auto big_header = build_file({make_tensor("a_rather_long_tensor_name_to_exceed_the_header_limit_for_sure_yes", DType::U8, {1})});
  ZT_CHECK_ERR_MSG(parse(big_header, small), Errc::LimitExceeded, "above the limit of 64");

  std::vector<std::uint8_t> huge(8, 0xff);  // header length 2^64 - 1
  ZT_CHECK_ERR_MSG(parse(huge), Errc::LimitExceeded, "above the limit");
  SafetensorsLimits unlimited;
  unlimited.max_header_bytes = kU64Max;
  ZT_CHECK_ERR_MSG(parse(huge, unlimited), Errc::Corrupt, "claims");  // 8 + length wraps; must not be accepted

  // A prefix shorter than the header the file claims is the caller's mistake, not corruption.
  auto file = build_file({make_tensor("a", DType::U8, {4})});
  const auto prefix = std::span<const std::byte>(as_bytes(file).data(), 10);
  ZT_CHECK_ERR(parse_safetensors_header(prefix, file.size()), Errc::InvalidArgument);
}

ZT_TEST(safetensors, header_json_must_be_an_object_starting_with_a_brace) {
  ZT_CHECK_ERR_MSG(parse(assemble("[]", {})), Errc::Corrupt, "does not start with '{'");
  ZT_CHECK_ERR_MSG(parse(assemble(" {}", {})), Errc::Corrupt, "does not start with '{'");
  ZT_CHECK_ERR_MSG(parse(assemble("{\"a\":", {})), Errc::Corrupt, "header");
  ZT_CHECK_ERR(parse(assemble("{\"a\":{},}", {})), Errc::Corrupt);
  ZT_CHECK_OK(parse(assemble("{}", {})));  // no tensors, no data: valid
  ZT_CHECK_ERR(parse(raw("{}", 5)), Errc::Corrupt);  // data that nothing describes
}

ZT_TEST(safetensors, entries_with_wrong_fields_or_types_are_rejected) {
  auto h = [](const std::string& body) { return raw("{" + body + "}", 8); };
  ZT_CHECK_ERR_MSG(parse(h("\"a\":1")), Errc::Corrupt, "is not an object");
  ZT_CHECK_ERR_MSG(parse(h("\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8],\"extra\":1}")), Errc::Corrupt, "unexpected field 'extra'");
  ZT_CHECK_ERR_MSG(parse(h("\"a\":{\"shape\":[2],\"data_offsets\":[0,8]}")), Errc::Corrupt, "must have the fields");
  ZT_CHECK_ERR_MSG(parse(h("\"a\":{\"dtype\":\"F32\",\"data_offsets\":[0,8]}")), Errc::Corrupt, "must have the fields");
  ZT_CHECK_ERR_MSG(parse(h("\"a\":{\"dtype\":\"F32\",\"shape\":[2]}")), Errc::Corrupt, "must have the fields");
  ZT_CHECK_ERR_MSG(parse(h("\"a\":{\"dtype\":7,\"shape\":[2],\"data_offsets\":[0,8]}")), Errc::Corrupt, "dtype is not a string");
  ZT_CHECK_ERR_MSG(parse(h("\"a\":{\"dtype\":\"F32\",\"shape\":\"2\",\"data_offsets\":[0,8]}")), Errc::Corrupt, "shape is not an array");
  ZT_CHECK_ERR_MSG(parse(h("\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8,8]}")), Errc::Corrupt, "two integers");
  ZT_CHECK_ERR_MSG(parse(h("\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0]}")), Errc::Corrupt, "two integers");
  ZT_CHECK_ERR_MSG(parse(h("\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":{}}")), Errc::Corrupt, "two integers");
  ZT_CHECK_ERR_MSG(parse(h("\"a\":{\"dtype\":\"F32\",\"shape\":[-2],\"data_offsets\":[0,8]}")), Errc::Corrupt, "shape entry 0");
  ZT_CHECK_ERR_MSG(parse(h("\"a\":{\"dtype\":\"F32\",\"shape\":[2.0],\"data_offsets\":[0,8]}")), Errc::Corrupt, "shape entry 0");
  ZT_CHECK_ERR_MSG(parse(h("\"a\":{\"dtype\":\"F32\",\"shape\":[2e0],\"data_offsets\":[0,8]}")), Errc::Corrupt, "shape entry 0");
  ZT_CHECK_ERR_MSG(parse(h("\"a\":{\"dtype\":\"F32\",\"shape\":[\"2\"],\"data_offsets\":[0,8]}")), Errc::Corrupt, "shape entry 0");
  ZT_CHECK_ERR_MSG(parse(h("\"a\":{\"dtype\":\"F32\",\"shape\":[18446744073709551616],\"data_offsets\":[0,8]}")), Errc::Corrupt, "shape entry 0");
  ZT_CHECK_ERR_MSG(parse(h("\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[-0,8]}")), Errc::Corrupt, "data_offsets entry 0");
  ZT_CHECK_ERR_MSG(parse(h("\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8.0]}")), Errc::Corrupt, "data_offsets entry 1");
  ZT_CHECK_ERR_MSG(parse(h("\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[\"0\",8]}")), Errc::Corrupt, "data_offsets entry 0");
  ZT_CHECK_OK(parse(h("\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}")));
}

ZT_TEST(safetensors, unsupported_dtypes_are_named) {
  for (const char* dt : {"F8_E8M0", "F4", "F6_E2M3", "C64", "float32", "bf16", ""}) {
    auto r = parse(raw("{" + entry("a", dt, "2", 0, 8) + "}", 8));
    ZT_CHECK_ERR_MSG(r, Errc::Unsupported, "does not read");
  }
}

ZT_TEST(safetensors, offsets_and_sizes_must_agree_exactly) {
  ZT_CHECK_ERR_MSG(parse(raw("{" + entry("a", "F32", "2", 8, 0) + "}", 8)), Errc::Corrupt, "reversed");
  ZT_CHECK_ERR_MSG(parse(raw("{" + entry("a", "F32", "2", 0, 4) + "}", 4)), Errc::Corrupt, "span 4 bytes but its shape and dtype need 8");
  ZT_CHECK_ERR_MSG(parse(raw("{" + entry("a", "F32", "2", 0, 12) + "}", 12)), Errc::Corrupt, "span 12 bytes but its shape and dtype need 8");
  ZT_CHECK_OK(parse(raw("{" + entry("a", "F32", "0", 0, 0) + "}", 0)));  // an empty tensor spans zero bytes
}

ZT_TEST(safetensors, shape_and_byte_size_overflow_are_detected) {
  // 2^40 * 2^40 elements overflows the element count.
  auto a = raw("{" + entry("a", "U8", "1099511627776,1099511627776", 0, 0) + "}", 0);
  ZT_CHECK_ERR_MSG(parse(a), Errc::Corrupt, "shape overflows");
  // 2^62 F32 elements fit, but 2^62 * 4 bytes does not.
  auto b = raw("{" + entry("b", "F32", "4611686018427387904", 0, 0) + "}", 0);
  ZT_CHECK_ERR_MSG(parse(b), Errc::Corrupt, "byte size overflows");
  // A zero extent wins over any overflow in the other extents.
  auto c = raw("{" + entry("c", "F64", "0,18446744073709551615,18446744073709551615", 0, 0) + "}", 0);
  ZT_CHECK_OK(parse(c));
  // The largest representable extent is accepted by the arithmetic and then fails the range check.
  auto d = raw("{" + entry("d", "U8", "18446744073709551615", 0, 18446744073709551615ull) + "}", 0);
  ZT_CHECK_ERR_MSG(parse(d), Errc::Corrupt, "beyond the data region");
}

ZT_TEST(safetensors, range_overlap_gap_and_trailing_data_are_rejected) {
  // out of range
  ZT_CHECK_ERR_MSG(parse(raw("{" + entry("a", "F32", "2", 0, 8) + "}", 4)), Errc::Corrupt, "beyond the data region of 4 bytes");
  // offsets near 2^64 must not wrap into a valid-looking range
  ZT_CHECK_ERR_MSG(parse(raw("{" + entry("a", "U8", "1", 18446744073709551614ull, 18446744073709551615ull) + "}", 8)), Errc::Corrupt, "beyond the data region");
  // overlap
  ZT_CHECK_ERR_MSG(parse(raw("{" + entry("a", "F32", "2", 0, 8) + "," + entry("b", "F32", "2", 4, 12) + "}", 12)), Errc::Corrupt, "overlaps");
  ZT_CHECK_ERR_MSG(parse(raw("{" + entry("a", "F32", "2", 0, 8) + "," + entry("b", "F32", "2", 0, 8) + "}", 8)), Errc::Corrupt, "overlaps");
  // gap
  ZT_CHECK_ERR_MSG(parse(raw("{" + entry("a", "F32", "2", 0, 8) + "," + entry("b", "F32", "2", 12, 20) + "}", 20)), Errc::Corrupt, "gap of 4 bytes before tensor 'b'");
  ZT_CHECK_ERR_MSG(parse(raw("{" + entry("a", "F32", "2", 4, 12) + "}", 12)), Errc::Corrupt, "gap of 4 bytes before tensor 'a'");
  // trailing bytes
  ZT_CHECK_ERR_MSG(parse(raw("{" + entry("a", "F32", "2", 0, 8) + "}", 12)), Errc::Corrupt, "4 trailing bytes");
  // order in the JSON does not matter
  ZT_CHECK_OK(parse(raw("{" + entry("b", "F32", "2", 8, 16) + "," + entry("a", "F32", "2", 0, 8) + "}", 16)));
  // zero-size tensors may share an offset with each other and with their neighbours
  ZT_CHECK_OK(parse(raw("{" + entry("z1", "F32", "0", 8, 8) + "," + entry("a", "F32", "2", 0, 8) + "," + entry("z2", "F32", "0", 8, 8) + "," + entry("b", "F32", "2", 8, 16) + "," + entry("z3", "F32", "0", 16, 16) + "}", 16)));
}

ZT_TEST(safetensors, names_and_metadata_are_validated) {
  ZT_CHECK_ERR_MSG(parse(raw("{" + entry("", "F32", "2", 0, 8) + "}", 8)), Errc::Corrupt, "empty name");
  ZT_CHECK_ERR_MSG(parse(raw("{" + entry("a\\u0000b", "F32", "2", 0, 8) + "}", 8)), Errc::Corrupt, "NUL");
  auto longname = std::string(5000, 'x');
  ZT_CHECK_ERR_MSG(parse(raw("{" + entry(longname.c_str(), "F32", "2", 0, 8) + "}", 8)), Errc::LimitExceeded, "5000 bytes");
  // Names may contain dots, slashes, spaces and non-ASCII text.
  ZT_CHECK_OK(parse(raw("{" + entry("a/b c.d\xc3\xa9", "F32", "2", 0, 8) + "}", 8)));

  ZT_CHECK_ERR_MSG(parse(raw("{\"__metadata__\":{\"k\":1}," + entry("a", "F32", "2", 0, 8) + "}", 8)), Errc::Corrupt, "is not a string");
  ZT_CHECK_ERR_MSG(parse(raw("{\"__metadata__\":[]," + entry("a", "F32", "2", 0, 8) + "}", 8)), Errc::Corrupt, "must be an object");
  ZT_CHECK_ERR_MSG(parse(raw("{\"__metadata__\":\"x\"," + entry("a", "F32", "2", 0, 8) + "}", 8)), Errc::Corrupt, "must be an object");
  ZT_CHECK_ERR(parse(raw("{\"__metadata__\":{\"k\":\"a\",\"k\":\"b\"}," + entry("a", "F32", "2", 0, 8) + "}", 8)), Errc::Corrupt);
  ZT_CHECK_OK(parse(raw("{\"__metadata__\":null," + entry("a", "F32", "2", 0, 8) + "}", 8)));
  ZT_CHECK_ERR_MSG(parse(raw("{" + entry("a", "F32", "2", 0, 8) + "," + entry("a", "F32", "2", 8, 16) + "}", 16)), Errc::Corrupt, "duplicate object key 'a'");
}

ZT_TEST(safetensors, tensor_count_limit) {
  std::vector<fixtures::Tensor> tensors;
  for (int i = 0; i < 4; ++i) tensors.push_back(make_tensor("t" + std::to_string(i), DType::U8, {2}));
  const auto file = build_file(tensors);
  SafetensorsLimits limits;
  limits.max_tensors = 4;
  ZT_CHECK_OK(parse(file, limits));
  limits.max_tensors = 3;
  ZT_CHECK_ERR_MSG(parse(file, limits), Errc::LimitExceeded, "more than 3 tensors");
}

ZT_TEST(safetensors, a_header_with_a_huge_declared_file_never_allocates_the_data) {
  // A header describing one ~1 PiB tensor, parsed from the header bytes alone. file_size is a number,
  // not an allocation; the reader must do all its range arithmetic without wrapping.
  const std::uint64_t file_size = 1ull << 50;
  std::uint64_t data_size = file_size - 8 - 64;  // first guess; the header length depends on the digits
  std::string header;
  for (int attempt = 0; attempt < 8; ++attempt) {
    header = "{" + entry("giant", "U8", std::to_string(data_size).c_str(), 0, data_size) + "}";
    while (header.size() % 8 != 0) header.push_back(' ');
    const std::uint64_t next = file_size - 8 - header.size();
    if (next == data_size) break;
    data_size = next;
  }
  std::vector<std::uint8_t> prefix;
  fixtures::append_u64_le(prefix, header.size());
  prefix.insert(prefix.end(), header.begin(), header.end());
  auto idx = parse_safetensors_header(as_bytes(prefix), file_size);
  ZT_REQUIRE_OK(idx);
  ZT_CHECK_EQ(idx.value().tensors[0].nbytes, data_size);
  ZT_CHECK_EQ(idx.value().tensors[0].file_offset, 8 + header.size());
  ZT_CHECK_EQ(idx.value().data_size, data_size);
  // One byte more than the file holds is out of range.
  auto too_big = parse_safetensors_header(as_bytes(prefix), file_size - 1);
  ZT_CHECK_ERR(too_big, Errc::Corrupt);
  // The same header at the largest possible file size leaves undescribed bytes.
  auto huge_file = parse_safetensors_header(as_bytes(prefix), kU64Max);
  ZT_CHECK_ERR_MSG(huge_file, Errc::Corrupt, "trailing bytes");
}

ZT_TEST(safetensors, alignment_is_reported_not_required) {
  auto tensors = std::vector<fixtures::Tensor>{make_tensor("a", DType::U8, {3}), make_tensor("b", DType::F32, {2})};
  const auto file = assemble(fixtures::header_json(tensors), fixtures::concat_data(tensors), /*pad_to_8=*/true);
  auto idx = parse(file);
  ZT_REQUIRE_OK(idx);
  ZT_CHECK(idx.value().is_naturally_aligned(*idx.value().find("a")));
  ZT_CHECK(!idx.value().is_naturally_aligned(*idx.value().find("b")));  // starts at 3 bytes into the data
}

ZT_TEST(safetensors, plan_chunks_covers_the_tensor_exactly) {
  auto idx = parse(build_file({make_tensor("big", DType::F32, {10, 10})}));  // 400 bytes
  ZT_REQUIRE_OK(idx);
  const TensorInfo& t = idx.value().tensors[0];
  auto plan = plan_chunks(t, 96);  // 96 is a multiple of 4
  ZT_REQUIRE_OK(plan);
  std::uint64_t cursor = 0;
  for (const ByteRange& r : plan.value()) {
    ZT_CHECK_EQ(r.offset, cursor);
    ZT_CHECK(r.length <= 96 && r.length % 4 == 0 && r.length > 0);
    cursor += r.length;
  }
  ZT_CHECK_EQ(cursor, 400u);
  ZT_CHECK_EQ(plan.value().size(), 5u);
  // a limit that is not a multiple of the unit is rounded down
  auto rounded = plan_chunks(t, 99);
  ZT_REQUIRE_OK(rounded);
  ZT_CHECK_EQ(rounded.value().front().length, 96u);
  // rows kept intact: 40-byte rows, 100-byte limit -> 80-byte chunks
  auto rows = plan_chunks(t, 100, 40);
  ZT_REQUIRE_OK(rows);
  ZT_CHECK_EQ(rows.value().front().length, 80u);
  ZT_CHECK_EQ(rows.value().back().length, 80u);
  ZT_CHECK_EQ(rows.value().size(), 5u);
  // one chunk when the limit is big enough
  ZT_CHECK_EQ(plan_chunks(t, 1u << 20).value().size(), 1u);
  ZT_CHECK_ERR(plan_chunks(t, 3), Errc::InvalidArgument);        // smaller than one element
  ZT_CHECK_ERR(plan_chunks(t, 100, 30), Errc::InvalidArgument);  // 400 is not a multiple of 30
  // zero-size tensor
  auto z = parse(build_file({make_tensor("z", DType::F32, {0})}));
  ZT_REQUIRE_OK(z);
  ZT_CHECK(plan_chunks(z.value().tensors[0], 64).value().empty());
  // a plan that would need an absurd number of ranges is refused
  TensorInfo giant = t;
  giant.dtype = DType::U8;
  giant.nbytes = 1ull << 40;
  ZT_CHECK_ERR(plan_chunks(giant, 1), Errc::LimitExceeded);
}

ZT_TEST(safetensors, opening_a_file_maps_it_and_checks_foreign_tensors) {
  const auto a = build_file({make_tensor("w", DType::BF16, {8, 8}, 11), make_tensor("v", DType::U8, {5}, 12)}, {{"config", "{}"}});
  const auto b = build_file({make_tensor("w", DType::BF16, {4, 4}, 13)});
  const auto path_a = zt::scratch_dir() / "a.safetensors";
  const auto path_b = zt::scratch_dir() / "b.safetensors";
  zt::write_file(path_a, a);
  zt::write_file(path_b, b);

  auto fa = SafetensorsFile::open(path_a);
  auto fb = SafetensorsFile::open(path_b);
  ZT_REQUIRE_OK(fa);
  ZT_REQUIRE_OK(fb);
  const TensorInfo* w = fa.value().index().find("w");
  ZT_REQUIRE(w != nullptr);
  auto bytes = fa.value().tensor_bytes(*w);
  ZT_REQUIRE_OK(bytes);
  ZT_CHECK_EQ(bytes.value().size(), 128u);
  ZT_CHECK(std::memcmp(bytes.value().data(), fixtures::pattern(128, 11).data(), 128) == 0);

  std::vector<std::byte> part(16);
  ZT_CHECK_OK(fa.value().copy_tensor_range(*w, 32, part));
  ZT_CHECK(std::memcmp(part.data(), fixtures::pattern(128, 11).data() + 32, 16) == 0);
  ZT_CHECK_OK(fa.value().copy_tensor_range(*w, 128, std::span<std::byte>{}));  // empty range at the end
  ZT_CHECK_ERR(fa.value().copy_tensor_range(*w, 120, part), Errc::InvalidArgument);
  ZT_CHECK_ERR(fa.value().copy_tensor_range(*w, kU64Max, part), Errc::InvalidArgument);
  ZT_CHECK_ERR(fa.value().copy_tensor_range(*w, kU64Max - 7, part), Errc::InvalidArgument);

  // A TensorInfo from another file is refused, even though its name exists here.
  const TensorInfo* foreign = fb.value().index().find("w");
  ZT_REQUIRE(foreign != nullptr);
  ZT_CHECK_ERR(fa.value().tensor_bytes(*foreign), Errc::InvalidArgument);
  TensorInfo forged = *w;
  forged.nbytes += 1;
  ZT_CHECK_ERR(fa.value().tensor_bytes(forged), Errc::InvalidArgument);
  forged = *w;
  forged.name = "nonexistent";
  ZT_CHECK_ERR(fa.value().tensor_bytes(forged), Errc::InvalidArgument);

  // The mapping outlives the SafetensorsFile object that produced it.
  auto keep = fa.value().mapping();
  ZT_CHECK_EQ(keep->size(), a.size());
}

ZT_TEST(safetensors, errors_from_open_carry_the_path) {
  auto good = build_file({make_tensor("a", DType::U8, {4})});
  good.push_back(0);  // one stray trailing byte
  const auto path = zt::scratch_dir() / "stray.safetensors";
  zt::write_file(path, good);
  auto r = SafetensorsFile::open(path);
  ZT_CHECK_ERR_MSG(r, Errc::Corrupt, "stray.safetensors");
  ZT_CHECK_ERR_MSG(r, Errc::Corrupt, "trailing bytes");
  ZT_CHECK_ERR(SafetensorsFile::open(zt::scratch_dir() / "does_not_exist.safetensors"), Errc::NotFound);
  zt::write_file(zt::scratch_dir() / "tiny.safetensors", std::vector<std::uint8_t>{1, 2, 3});
  ZT_CHECK_ERR_MSG(SafetensorsFile::open(zt::scratch_dir() / "tiny.safetensors"), Errc::Corrupt, "shorter than");
  zt::write_file(zt::scratch_dir() / "zero.safetensors", {});
  ZT_CHECK_ERR_MSG(SafetensorsFile::open(zt::scratch_dir() / "zero.safetensors"), Errc::Corrupt, "shorter than");
}

// -------------------------------------------------------------------------------- mutation fuzzing

namespace {

// Whatever the mutation did, an accepted file must satisfy every invariant the reader promises.
void check_invariants(const SafetensorsIndex& ix, std::size_t file_size) {
  ZT_REQUIRE_EQ(ix.file_size, file_size);
  ZT_REQUIRE_EQ(ix.data_offset, 8 + ix.header_length);
  ZT_REQUIRE_EQ(ix.data_offset + ix.data_size, ix.file_size);
  std::uint64_t cursor = 0;
  std::set<std::string> names;
  for (const TensorInfo& t : ix.tensors) {
    ZT_REQUIRE(names.insert(t.name).second);
    ZT_REQUIRE_EQ(t.data_begin, cursor);
    ZT_REQUIRE_EQ(t.data_end - t.data_begin, t.nbytes);
    ZT_REQUIRE_EQ(t.nbytes, t.element_count * dtype_size(t.dtype));
    ZT_REQUIRE_EQ(t.file_offset, ix.data_offset + t.data_begin);
    ZT_REQUIRE(t.file_offset + t.nbytes <= ix.file_size);
    ZT_REQUIRE(t.rank <= kMaxTensorRank);
    ZT_REQUIRE(ix.find(t.name) == &t);
    cursor = t.data_end;
  }
  ZT_REQUIRE_EQ(cursor, ix.data_size);
}

void mutate(std::vector<std::uint8_t>& v, fixtures::XorShift& rng) {
  if (v.empty()) {
    v.push_back(static_cast<std::uint8_t>(rng.next()));
    return;
  }
  static constexpr std::uint8_t kInteresting[] = {0x00, 0xff, '"', '{', '}', ',', ':', '[', ']', '-', '0', '9', '\\', 'u', ' ', '.', 'e'};
  const std::size_t pos = rng.below(static_cast<std::uint32_t>(v.size()));
  switch (rng.below(10)) {
    case 0: v[pos] ^= static_cast<std::uint8_t>(1u << rng.below(8)); break;
    case 1: v[pos] = static_cast<std::uint8_t>(rng.next()); break;
    case 2: v[pos] = kInteresting[rng.below(sizeof kInteresting)]; break;
    case 3: {
      const std::size_t n = std::min<std::size_t>(1 + rng.below(8), v.size() - pos);
      v.erase(v.begin() + static_cast<std::ptrdiff_t>(pos), v.begin() + static_cast<std::ptrdiff_t>(pos + n));
      break;
    }
    case 4: {
      const std::size_t n = 1 + rng.below(8);
      for (std::size_t i = 0; i < n; ++i) v.insert(v.begin() + static_cast<std::ptrdiff_t>(pos), kInteresting[rng.below(sizeof kInteresting)]);
      break;
    }
    case 5: {
      const std::size_t n = std::min<std::size_t>(1 + rng.below(24), v.size() - pos);
      const std::vector<std::uint8_t> slice(v.begin() + static_cast<std::ptrdiff_t>(pos), v.begin() + static_cast<std::ptrdiff_t>(pos + n));
      v.insert(v.begin() + static_cast<std::ptrdiff_t>(rng.below(static_cast<std::uint32_t>(v.size()))), slice.begin(), slice.end());
      break;
    }
    case 6: v.resize(rng.below(static_cast<std::uint32_t>(v.size()) + 1)); break;
    case 7: {  // rewrite the length prefix: tiny, off by a little, or enormous
      if (v.size() >= 8) {
        std::uint64_t len = 0;
        for (int i = 7; i >= 0; --i) len = (len << 8) | v[static_cast<std::size_t>(i)];
        const std::uint64_t choices[] = {0, 1, len - 1, len + 1, len + 8, v.size(), kU64Max, kU64Max - 7, 1ull << 63, rng.next()};
        const std::uint64_t pick = choices[rng.below(10)];
        for (int i = 0; i < 8; ++i) v[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(pick >> (8 * i));
      }
      break;
    }
    case 8: std::swap(v[pos], v[rng.below(static_cast<std::uint32_t>(v.size()))]); break;
    default: v.push_back(static_cast<std::uint8_t>(rng.next())); break;
  }
}

}  // namespace

ZT_TEST(safetensors_fuzz, mutated_files_are_rejected_or_satisfy_every_invariant) {
  std::vector<fixtures::Tensor> tensors = {
      make_tensor("model.layers.0.attn.weight", DType::I8, {6, 5}, 1),
      make_tensor("model.layers.0.attn.weight_scale", DType::F32, {6, 1}, 2),
      make_tensor("quant", DType::U8, {72}, 3),
      make_tensor("norm.bias", DType::BF16, {9}, 4),
      make_tensor("empty", DType::F32, {0, 3}, 5),
      make_tensor("scalar", DType::F64, {}, 6),
  };
  const auto seed_file = build_file(tensors, {{"format", "pt"}, {"config", "{\"a\":[1,2,3]}"}});
  {
    auto base = parse(seed_file);
    ZT_REQUIRE_OK(base);
    check_invariants(base.value(), seed_file.size());
  }
  std::size_t accepted = 0;
  std::size_t rejected = 0;
  fixtures::XorShift rng{0xC0FFEE1234567ull};
  for (int iteration = 0; iteration < 150'000; ++iteration) {
    std::vector<std::uint8_t> v = seed_file;
    const std::uint32_t rounds = 1 + rng.below(4);
    for (std::uint32_t r = 0; r < rounds; ++r) mutate(v, rng);
    auto result = parse(v);
    if (result.ok()) {
      ++accepted;
      check_invariants(result.value(), v.size());
    } else {
      ++rejected;
      const Errc c = result.error().code;
      ZT_REQUIRE(c == Errc::Corrupt || c == Errc::LimitExceeded || c == Errc::Unsupported || c == Errc::InvalidArgument);
      ZT_REQUIRE(!result.error().message.empty());
    }
  }
  // The corpus must exercise both outcomes, or the test proves nothing.
  ZT_CHECK(rejected > 1000);
  ZT_CHECK(accepted > 10);
}

ZT_TEST(safetensors_fuzz, random_bytes_never_crash_the_parser) {
  fixtures::XorShift rng{0xDEADBEEFull};
  for (int i = 0; i < 50'000; ++i) {
    std::vector<std::uint8_t> v(rng.below(300));
    for (auto& b : v) b = static_cast<std::uint8_t>(rng.next());
    if (v.size() >= 8 && rng.below(2) == 0) {  // plausible length prefix so the JSON parser sees the rest
      const std::uint64_t len = v.size() - 8;
      for (int k = 0; k < 8; ++k) v[static_cast<std::size_t>(k)] = static_cast<std::uint8_t>(len >> (8 * k));
      if (v.size() > 8) v[8] = '{';
    }
    auto r = parse(v);
    ZT_REQUIRE(r.ok() || !r.error().message.empty());
  }
}
