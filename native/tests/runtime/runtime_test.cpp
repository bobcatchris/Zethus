// Tests for native/runtime: checked arithmetic, float16/bfloat16 conversion, SHA-256, memory-mapped
// files, dynamic libraries, paths and string helpers.
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#endif

#include "zethus/runtime/checked.hpp"
#include "zethus/runtime/dynlib.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/mapped_file.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/prefault.hpp"
#include "zethus/runtime/sha256.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

using namespace zethus;

// ------------------------------------------------------------------------------- checked arithmetic

ZT_TEST(checked, add_sub_mul_detect_overflow) {
  using namespace zethus::checked;
  ZT_CHECK_EQ(add(1, 2).value(), 3u);
  ZT_CHECK(!add(kU64Max, 1));
  ZT_CHECK(add(kU64Max, 0).has_value());
  ZT_CHECK(!add(kU64Max / 2 + 1, kU64Max / 2 + 1));
  ZT_CHECK(sub(5, 5).has_value());
  ZT_CHECK(!sub(4, 5));
  ZT_CHECK_EQ(mul(0, kU64Max).value(), 0u);
  ZT_CHECK_EQ(mul(kU64Max, 1).value(), kU64Max);
  ZT_CHECK(!mul(kU64Max, 2));
  ZT_CHECK(!mul(1ull << 32, 1ull << 32));
  ZT_CHECK_EQ(mul(1ull << 31, 1ull << 32).value(), 1ull << 63);
}

ZT_TEST(checked, product_of_extents) {
  using namespace zethus::checked;
  const std::uint64_t none[] = {1};
  ZT_CHECK_EQ(product(std::span<const std::uint64_t>(none, 0)).value(), 1u);  // empty product: a scalar
  const std::uint64_t a[] = {2, 3, 4};
  ZT_CHECK_EQ(product(a).value(), 24u);
  const std::uint64_t zero[] = {kU64Max, 0, kU64Max};
  ZT_CHECK_EQ(product(zero).value(), 0u);  // a zero extent wins before any overflow can matter
  const std::uint64_t big[] = {1ull << 40, 1ull << 40};
  ZT_CHECK(!product(big));
  // An overflow later in the list is still caught even if an early partial product is small.
  const std::uint64_t late[] = {2, 1ull << 62, 4};
  ZT_CHECK(!product(late));
}

ZT_TEST(checked, align_and_conversions) {
  using namespace zethus::checked;
  ZT_CHECK_EQ(align_up(0, 8).value(), 0u);
  ZT_CHECK_EQ(align_up(1, 8).value(), 8u);
  ZT_CHECK_EQ(align_up(8, 8).value(), 8u);
  ZT_CHECK_EQ(align_up(9, 8).value(), 16u);
  ZT_CHECK(!align_up(5, 0));
  ZT_CHECK(!align_up(kU64Max, 8));
  ZT_CHECK(!to_u64(-1));
  ZT_CHECK_EQ(to_u64(7).value(), 7u);
  ZT_CHECK(!to_i64(kU64Max));
  ZT_CHECK(to_i64(static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())).has_value());
  ZT_CHECK(!to_i32(std::int64_t{1} << 31));
  ZT_CHECK(to_i32((std::int64_t{1} << 31) - 1).has_value());
  ZT_CHECK(to_i32(-(std::int64_t{1} << 31)).has_value());
  ZT_CHECK(!to_i32(-(std::int64_t{1} << 31) - 1));
}

ZT_TEST(checked, range_within_never_wraps) {
  using namespace zethus::checked;
  ZT_CHECK(range_within(0, 10, 10));
  ZT_CHECK(!range_within(0, 11, 10));
  ZT_CHECK(range_within(10, 0, 10));
  ZT_CHECK(!range_within(11, 0, 10));
  ZT_CHECK(!range_within(kU64Max, 1, kU64Max));      // offset + length wraps to 0
  ZT_CHECK(!range_within(1, kU64Max, kU64Max));      // ... and the other way round
  ZT_CHECK(!range_within(kU64Max - 3, 8, kU64Max));  // wraps to 4, which a naive check would accept
}

// ------------------------------------------------------------------------------------ float formats

namespace {

// Independent reference conversions: exact scaling in double and the C runtime's round-to-nearest-even.
// They share no logic with the bit-twiddling implementation under test.
std::uint16_t reference_to_half(float f, int mantissa_bits, int min_exp, std::uint16_t inf_bits,
                                double max_finite, int exp_bias) {
  const std::uint16_t sign = std::signbit(f) ? 0x8000u : 0u;
  if (std::isinf(f)) return static_cast<std::uint16_t>(sign | inf_bits);
  double a = std::fabs(static_cast<double>(f));
  if (a == 0.0) return sign;
  int e = 0;
  (void)std::frexp(a, &e);
  const int lead = e - 1;
  const int q_exp = std::max(lead, min_exp) - mantissa_bits;
  const double r = std::nearbyint(std::ldexp(a, -q_exp));
  const double v = std::ldexp(r, q_exp);
  if (v > max_finite) return static_cast<std::uint16_t>(sign | inf_bits);
  if (v == 0.0) return sign;
  if (v < std::ldexp(1.0, min_exp)) {  // subnormal: v is an integer multiple of 2^(min_exp - mantissa_bits)
    return static_cast<std::uint16_t>(sign | static_cast<std::uint16_t>(std::ldexp(v, mantissa_bits - min_exp)));
  }
  const int e2 = std::ilogb(v);
  const double frac = std::ldexp(v, -e2) - 1.0;  // [0, 1)
  const auto mant = static_cast<std::uint16_t>(std::ldexp(frac, mantissa_bits));
  return static_cast<std::uint16_t>(sign | static_cast<std::uint16_t>((e2 + exp_bias) << mantissa_bits) | mant);
}

std::uint16_t reference_f16(float f) { return reference_to_half(f, 10, -14, 0x7c00u, 65504.0, 15); }
std::uint16_t reference_bf16(float f) {
  return reference_to_half(f, 7, -126, 0x7f80u, std::ldexp(2.0 - std::ldexp(1.0, -7), 127), 127);
}

float float_from_bits(std::uint32_t bits) { return std::bit_cast<float>(bits); }
std::uint32_t bits_of(float f) { return std::bit_cast<std::uint32_t>(f); }

struct XorShift {
  std::uint64_t s;
  std::uint32_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return static_cast<std::uint32_t>(s >> 16);
  }
};

}  // namespace

ZT_TEST(float_convert, rounding_mode_is_nearest_even) {
  // The reference conversions above depend on the default rounding mode.
  ZT_REQUIRE_EQ(std::fegetround(), FE_TONEAREST);
}

ZT_TEST(float_convert, f16_known_values) {
  ZT_CHECK_EQ(f32_to_f16(1.0f), 0x3c00u);
  ZT_CHECK_EQ(f32_to_f16(-2.0f), 0xc000u);
  ZT_CHECK_EQ(f32_to_f16(0.0f), 0x0000u);
  ZT_CHECK_EQ(f32_to_f16(-0.0f), 0x8000u);
  ZT_CHECK_EQ(f32_to_f16(65504.0f), 0x7bffu);
  ZT_CHECK_EQ(f32_to_f16(65519.0f), 0x7bffu);
  ZT_CHECK_EQ(f32_to_f16(65520.0f), 0x7c00u);  // exactly halfway to 65536: ties to even, which is infinity
  ZT_CHECK_EQ(f32_to_f16(1e30f), 0x7c00u);
  ZT_CHECK_EQ(f32_to_f16(std::numeric_limits<float>::infinity()), 0x7c00u);
  ZT_CHECK_EQ(f32_to_f16(-std::numeric_limits<float>::infinity()), 0xfc00u);
  ZT_CHECK_EQ(f32_to_f16(std::ldexp(1.0f, -24)), 0x0001u);  // smallest subnormal
  ZT_CHECK_EQ(f32_to_f16(std::ldexp(1.0f, -25)), 0x0000u);  // tie between 0 and the smallest subnormal -> 0
  ZT_CHECK_EQ(f32_to_f16(std::ldexp(1.5f, -25)), 0x0001u);
  ZT_CHECK_EQ(f32_to_f16(std::ldexp(1.0f, -14)), 0x0400u);  // smallest normal
  ZT_CHECK((f32_to_f16(std::numeric_limits<float>::quiet_NaN()) & 0x7fffu) > 0x7c00u);
  ZT_CHECK_EQ(f16_to_f32(0x3c00u), 1.0f);
  ZT_CHECK_EQ(f16_to_f32(0x7bffu), 65504.0f);
  ZT_CHECK_EQ(f16_to_f32(0x0001u), std::ldexp(1.0f, -24));
  ZT_CHECK(std::isinf(f16_to_f32(0x7c00u)));
  ZT_CHECK(std::isnan(f16_to_f32(0x7c01u)));
  ZT_CHECK(std::signbit(f16_to_f32(0x8000u)));
}

ZT_TEST(float_convert, f16_exhaustive_round_trip_and_decode) {
  for (std::uint32_t h = 0; h <= 0xffffu; ++h) {
    const auto half = static_cast<std::uint16_t>(h);
    const float f = f16_to_f32(half);
    const std::uint32_t exp = (h >> 10) & 0x1fu;
    const std::uint32_t mant = h & 0x3ffu;
    if (exp == 31 && mant != 0) {  // NaN: stays NaN, keeps its sign and payload, and is made quiet
      ZT_REQUIRE(std::isnan(f));
      const std::uint16_t back = f32_to_f16(f);
      ZT_REQUIRE_EQ(back, static_cast<std::uint16_t>(half | 0x0200u));
      continue;
    }
    // Decode against the definition of the format.
    double expected = 0.0;
    if (exp == 31) {
      expected = std::numeric_limits<double>::infinity();
    } else if (exp == 0) {
      expected = std::ldexp(static_cast<double>(mant), -24);
    } else {
      expected = std::ldexp(1.0 + static_cast<double>(mant) / 1024.0, static_cast<int>(exp) - 15);
    }
    if ((h & 0x8000u) != 0) expected = -expected;
    ZT_REQUIRE_EQ(static_cast<double>(f), expected);
    ZT_REQUIRE_EQ(f32_to_f16(f), half);
  }
}

ZT_TEST(float_convert, f16_ties_and_neighbours_of_every_midpoint) {
  // For every pair of adjacent positive half values, the exact midpoint must tie to the even
  // neighbour, and one binary32 ulp either side must round to the nearer neighbour.
  for (std::uint32_t h = 0; h < 0x7bffu; ++h) {
    const float lo = f16_to_f32(static_cast<std::uint16_t>(h));
    const float hi = f16_to_f32(static_cast<std::uint16_t>(h + 1));
    const float mid = static_cast<float>((static_cast<double>(lo) + static_cast<double>(hi)) / 2.0);
    ZT_REQUIRE_EQ(static_cast<double>(mid), (static_cast<double>(lo) + static_cast<double>(hi)) / 2.0);
    const std::uint16_t even = static_cast<std::uint16_t>((h % 2 == 0) ? h : h + 1);
    ZT_REQUIRE_EQ(f32_to_f16(mid), even);
    ZT_REQUIRE_EQ(f32_to_f16(std::nextafter(mid, std::numeric_limits<float>::infinity())), static_cast<std::uint16_t>(h + 1));
    ZT_REQUIRE_EQ(f32_to_f16(std::nextafter(mid, 0.0f)), static_cast<std::uint16_t>(h));
    ZT_REQUIRE_EQ(f32_to_f16(-mid), static_cast<std::uint16_t>(even | 0x8000u));
  }
}

ZT_TEST(float_convert, f16_matches_reference_on_random_bit_patterns) {
  XorShift rng{0x9e3779b97f4a7c15ull};
  for (int i = 0; i < 2'000'000; ++i) {
    const float f = float_from_bits(rng.next() ^ (rng.next() << 16));
    if (std::isnan(f)) continue;
    const std::uint16_t got = f32_to_f16(f);
    const std::uint16_t want = reference_f16(f);
    if (got != want) {
      ZT_REQUIRE_EQ(got, want);  // prints the pair; the bit pattern is in the next line
    }
  }
  // Focus on the interesting exponent range too: values near and below the subnormal boundary.
  for (int i = 0; i < 1'000'000; ++i) {
    const std::uint32_t exp = 90u + (rng.next() % 56u);  // 2^-37 .. 2^18, across both ends of the range
    const float f = float_from_bits((exp << 23) | (rng.next() & 0x7fffffu) | ((rng.next() & 1u) << 31));
    ZT_REQUIRE_EQ(f32_to_f16(f), reference_f16(f));
  }
}

ZT_TEST(float_convert, bf16_known_values) {
  ZT_CHECK_EQ(f32_to_bf16(1.0f), 0x3f80u);
  ZT_CHECK_EQ(f32_to_bf16(-1.0f), 0xbf80u);
  ZT_CHECK_EQ(f32_to_bf16(0.0f), 0x0000u);
  ZT_CHECK_EQ(f32_to_bf16(-0.0f), 0x8000u);
  ZT_CHECK_EQ(f32_to_bf16(std::numeric_limits<float>::infinity()), 0x7f80u);
  ZT_CHECK_EQ(f32_to_bf16(-std::numeric_limits<float>::infinity()), 0xff80u);
  ZT_CHECK_EQ(f32_to_bf16(std::numeric_limits<float>::max()), 0x7f80u);  // rounds up to infinity
  ZT_CHECK((f32_to_bf16(std::numeric_limits<float>::quiet_NaN()) & 0x7fffu) > 0x7f80u);
  // Signalling NaN with only low payload bits set must not collapse to infinity.
  ZT_CHECK((f32_to_bf16(float_from_bits(0x7f800001u)) & 0x7fffu) > 0x7f80u);
  ZT_CHECK_EQ(bf16_to_f32(0x3f80u), 1.0f);
  ZT_CHECK_EQ(bits_of(bf16_to_f32(0x8000u)), 0x80000000u);
  ZT_CHECK(std::isinf(bf16_to_f32(0x7f80u)));
  ZT_CHECK(std::isnan(bf16_to_f32(0x7fc0u)));
}

ZT_TEST(float_convert, bf16_exhaustive_round_trip) {
  for (std::uint32_t h = 0; h <= 0xffffu; ++h) {
    const auto half = static_cast<std::uint16_t>(h);
    const float f = bf16_to_f32(half);
    if (std::isnan(f)) {
      ZT_REQUIRE(std::isnan(bf16_to_f32(f32_to_bf16(f))));
      continue;
    }
    ZT_REQUIRE_EQ(f32_to_bf16(f), half);
  }
}

ZT_TEST(float_convert, bf16_ties_and_neighbours_of_every_midpoint) {
  for (std::uint32_t h = 0; h < 0x7f7fu; ++h) {
    const float lo = bf16_to_f32(static_cast<std::uint16_t>(h));
    const float hi = bf16_to_f32(static_cast<std::uint16_t>(h + 1));
    const float mid = float_from_bits(static_cast<std::uint32_t>((h << 16) | 0x8000u));
    ZT_REQUIRE(lo <= mid && mid <= hi);
    const std::uint16_t even = static_cast<std::uint16_t>((h % 2 == 0) ? h : h + 1);
    ZT_REQUIRE_EQ(f32_to_bf16(mid), even);
    ZT_REQUIRE_EQ(f32_to_bf16(std::nextafter(mid, std::numeric_limits<float>::infinity())), static_cast<std::uint16_t>(h + 1));
    ZT_REQUIRE_EQ(f32_to_bf16(std::nextafter(mid, 0.0f)), static_cast<std::uint16_t>(h));
  }
}

ZT_TEST(float_convert, bf16_matches_reference_on_random_bit_patterns) {
  XorShift rng{0x2545f4914f6cdd1dull};
  for (int i = 0; i < 2'000'000; ++i) {
    const float f = float_from_bits(rng.next() ^ (rng.next() << 16));
    if (std::isnan(f)) continue;
    ZT_REQUIRE_EQ(f32_to_bf16(f), reference_bf16(f));
  }
}

// ----------------------------------------------------------------------------------------- SHA-256

ZT_TEST(sha256, fips_vectors) {
  ZT_CHECK_EQ(sha256_hex(std::string_view("")), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  ZT_CHECK_EQ(sha256_hex(std::string_view("abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  ZT_CHECK_EQ(sha256_hex(std::string_view("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
  ZT_CHECK_EQ(sha256_hex(std::string_view("abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu")),
              "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1");
  const std::string million(1'000'000, 'a');
  ZT_CHECK_EQ(sha256_hex(std::string_view(million)), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

ZT_TEST(sha256, padding_boundaries) {
  struct Vec { std::size_t n; const char* hex; };
  const Vec vectors[] = {
      {55, "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318"},
      {56, "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a"},
      {57, "f13b2d724659eb3bf47f2dd6af1accc87b81f09f59f2b75e5c0bed6589dfe8c6"},
      {63, "7d3e74a05d7db15bce4ad9ec0658ea98e3f06eeecf16b4c6fff2da457ddc2f34"},
      {64, "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"},
      {65, "635361c48bb9eab14198e76ea8ab7f1a41685d6ad62aa9146d301d4f17eb0ae0"},
      {119, "31eba51c313a5c08226adf18d4a359cfdfd8d2e816b13f4af952f7ea6584dcfb"},
      {120, "2f3d335432c70b580af0e8e1b3674a7c020d683aa5f73aaaedfdc55af904c21c"},
      {121, "e9615320128cc7a3d6078e9af05603188e5ccbf0d07d8b735d3df5e8e0c1281f"},
      {128, "6836cf13bac400e9105071cd6af47084dfacad4e5e302c94bfed24e013afb73e"},
  };
  for (const Vec& v : vectors) {
    const std::string s(v.n, 'a');
    ZT_CHECK_EQ(sha256_hex(std::string_view(s)), std::string(v.hex));
  }
}

ZT_TEST(sha256, streaming_equals_one_shot_for_every_split) {
  std::string msg;
  for (int i = 0; i < 300; ++i) msg.push_back(static_cast<char>('a' + (i * 7) % 26));
  const std::string want = sha256_hex(std::string_view(msg));
  for (std::size_t split = 0; split <= msg.size(); ++split) {
    Sha256 h;
    h.update(msg.data(), split);
    h.update(msg.data() + split, msg.size() - split);
    ZT_REQUIRE_EQ(digest_hex(h.finish()), want);
  }
  // Byte at a time.
  Sha256 h;
  for (char c : msg) h.update(&c, 1);
  ZT_CHECK_EQ(digest_hex(h.finish()), want);
}

ZT_TEST(sha256, integer_helpers_are_little_endian_and_reset_reuses) {
  Sha256 a;
  a.update_u32_le(0x04030201u);
  a.update_u64_le(0x0807060504030201ull);
  a.update_u8(9);
  const auto d1 = a.finish();
  const std::uint8_t raw[] = {1, 2, 3, 4, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  Sha256 b;
  b.update(raw, sizeof raw);
  ZT_CHECK_EQ(digest_hex(d1), digest_hex(b.finish()));
  a.reset();
  ZT_CHECK_EQ(digest_hex(a.finish()), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
}

// ------------------------------------------------------------------------------------- mapped files

ZT_TEST(mapped_file, maps_the_exact_bytes) {
  const auto path = zt::scratch_dir() / "pattern.bin";
  std::vector<std::uint8_t> data(4097 + 65536);
  for (std::size_t i = 0; i < data.size(); ++i) data[i] = static_cast<std::uint8_t>((i * 31 + 7) & 0xff);
  zt::write_file(path, data);
  auto file = MappedFile::open(path);
  ZT_REQUIRE_OK(file);
  ZT_REQUIRE_EQ(file.value()->size(), data.size());
  ZT_CHECK(std::memcmp(file.value()->bytes().data(), data.data(), data.size()) == 0);
  // The file can be mapped more than once at the same time.
  auto again = MappedFile::open(path);
  ZT_CHECK_OK(again);
}

ZT_TEST(mapped_file, empty_file_maps_to_an_empty_span) {
  const auto path = zt::scratch_dir() / "empty.bin";
  zt::write_file(path, {});
  auto file = MappedFile::open(path);
  ZT_REQUIRE_OK(file);
  ZT_CHECK_EQ(file.value()->size(), 0u);
  ZT_CHECK(file.value()->bytes().empty());
}

ZT_TEST(mapped_file, missing_file_and_directory_are_reported) {
  auto missing = MappedFile::open(zt::scratch_dir() / "no-such-file.bin");
  ZT_CHECK_ERR_MSG(missing, Errc::NotFound, "no-such-file.bin");
  auto dir = MappedFile::open(zt::scratch_dir());
  ZT_CHECK(!dir.ok());
}

#if defined(_WIN32)
ZT_TEST(mapped_file, a_mapped_file_cannot_be_opened_for_writing) {
  const auto path = zt::scratch_dir() / "locked.bin";
  const std::uint8_t byte = 1;
  zt::write_file(path, std::span<const std::uint8_t>(&byte, 1));
  auto file = MappedFile::open(path);
  ZT_REQUIRE_OK(file);
  std::ofstream writer(path, std::ios::binary | std::ios::app);
  ZT_CHECK(!writer.is_open());  // weights that change under a reader are corrupt data, not a race
}
#endif

// ------------------------------------------------------------------------------------- prefaulting a mapping

namespace {

// How many pages [offset, offset + length) touches, the first one being the page that holds `offset`.
std::uint64_t pages_of(std::uint64_t offset, std::uint64_t length) {
  const std::uint64_t page = Prefaulter::page_bytes();
  return (offset + length - 1) / page - offset / page + 1;
}

std::shared_ptr<const MappedFile> map_pattern(const char* name, std::size_t bytes) {
  const auto path = zt::scratch_dir() / name;
  std::vector<std::uint8_t> data(bytes);
  for (std::size_t i = 0; i < data.size(); ++i) data[i] = static_cast<std::uint8_t>((i * 131 + 17) & 0xff);
  zt::write_file(path, data);
  auto file = MappedFile::open(path);
  return file.ok() ? file.value() : nullptr;
}

}  // namespace

ZT_TEST(prefaulter, touches_each_page_of_a_range_once_and_the_wait_is_for_all_of_it) {
  const std::uint64_t page = Prefaulter::page_bytes();
  ZT_CHECK(page >= 4096 && (page & (page - 1)) == 0);
  const std::size_t size = (9u << 20) + 123;  // two whole 4 MiB pieces and a short third
  const auto file = map_pattern("prefault_pattern.bin", size);
  ZT_REQUIRE(file != nullptr);

  Prefaulter pool(3);
  ZT_CHECK_EQ(pool.threads(), 3u);
  ZT_CHECK_EQ(pool.pages_touched(), 0u);
  pool.queue(file, 0, size);
  pool.wait();
  ZT_CHECK_EQ(pool.pages_touched(), pages_of(0, size));
  // the same range again is the same pages again, and nothing in the file changed
  pool.queue(file, 0, size);
  pool.wait();
  ZT_CHECK_EQ(pool.pages_touched(), 2 * pages_of(0, size));
  ZT_CHECK_EQ(static_cast<unsigned>(file->bytes()[5]), (5u * 131u + 17u) & 0xffu);
}

ZT_TEST(prefaulter, a_range_starts_on_the_page_it_is_in_and_is_clamped_to_the_file) {
  const std::size_t size = (1u << 20) + 77;
  const auto file = map_pattern("prefault_clamp.bin", size);
  ZT_REQUIRE(file != nullptr);
  Prefaulter pool(2);

  // 5000 bytes in, 20000 long: from the page that holds byte 5000 to the page that holds byte 24999
  pool.queue(file, 5000, 20000);
  pool.wait();
  std::uint64_t expected = pages_of(5000, 20000);
  ZT_CHECK_EQ(pool.pages_touched(), expected);

  // past the end: only the part that is in the file
  pool.queue(file, size - 100, std::uint64_t{1} << 40);
  pool.wait();
  expected += pages_of(size - 100, 100);
  ZT_CHECK_EQ(pool.pages_touched(), expected);

  // nothing to read: an empty range, a start at or past the end, no mapping at all
  pool.queue(file, 10, 0);
  pool.queue(file, size, 100);
  pool.queue(file, size + 4096, 100);
  pool.queue(file, std::numeric_limits<std::uint64_t>::max(), std::numeric_limits<std::uint64_t>::max());
  pool.queue(nullptr, 0, 100);
  pool.wait();
  ZT_CHECK_EQ(pool.pages_touched(), expected);

  // a range that would overflow its own end is clamped, not wrapped
  pool.queue(file, 4096, std::numeric_limits<std::uint64_t>::max());
  pool.wait();
  expected += pages_of(4096, size - 4096);
  ZT_CHECK_EQ(pool.pages_touched(), expected);
}

ZT_TEST(prefaulter, a_pool_with_nothing_queued_is_idle_and_the_machine_picks_the_threads_when_none_are_asked_for) {
  Prefaulter pool;
  ZT_CHECK(pool.threads() >= 2 && pool.threads() <= 6);
  pool.wait();  // returns at once
  ZT_CHECK_EQ(pool.pages_touched(), 0u);
}

ZT_TEST(prefaulter, queued_pieces_keep_the_mapping_alive_and_a_pool_that_goes_away_drops_the_rest) {
  const std::size_t size = 6u << 20;
  std::weak_ptr<const MappedFile> weak;
  {
    Prefaulter pool(1);
    {
      std::shared_ptr<const MappedFile> file = map_pattern("prefault_alive.bin", size);
      ZT_REQUIRE(file != nullptr);
      weak = file;
      for (int i = 0; i < 4; ++i) pool.queue(file, 0, size);
    }  // the caller's reference is gone; what is queued holds the mapping
    pool.wait();
    ZT_CHECK_EQ(pool.pages_touched(), 4 * pages_of(0, size));
    ZT_CHECK(weak.expired());  // and lets it go once it is read
  }
  {
    std::weak_ptr<const MappedFile> pending;
    {
      Prefaulter pool(1);
      std::shared_ptr<const MappedFile> file = map_pattern("prefault_dropped.bin", size);
      ZT_REQUIRE(file != nullptr);
      pending = file;
      for (int i = 0; i < 400; ++i) pool.queue(file, 0, size);
    }  // the pool joins its helper and drops what it did not get to
    ZT_CHECK(pending.expired());
  }
}

#if defined(_WIN32)
// What the helpers are for: after them, the reader finds the pages mapped. The working set says which pages of the mapping are valid in this
// process (a page that is not is a fault for whoever touches it first).
ZT_TEST(prefaulter, the_pages_it_read_are_valid_in_the_working_set_where_a_fresh_mapping_has_none) {
  const std::uint64_t page = Prefaulter::page_bytes();
  const std::size_t size = 24u << 20;
  const auto file = map_pattern("prefault_working_set.bin", size);
  ZT_REQUIRE(file != nullptr);
  const std::size_t count = size / page;
  const auto valid_pages = [&]() -> std::size_t {
    std::vector<PSAPI_WORKING_SET_EX_INFORMATION> info(count);
    for (std::size_t i = 0; i < count; ++i) info[i].VirtualAddress = const_cast<std::byte*>(file->bytes().data() + i * page);
    if (!QueryWorkingSetEx(GetCurrentProcess(), info.data(), static_cast<DWORD>(count * sizeof(info[0])))) return 0;
    std::size_t valid = 0;
    for (const PSAPI_WORKING_SET_EX_INFORMATION& entry : info) valid += entry.VirtualAttributes.Valid ? 1U : 0U;
    return valid;
  };
  ZT_CHECK(valid_pages() <= count / 4);  // nothing has read the mapping: its pages are not there yet

  Prefaulter pool(4);
  pool.queue(file, 0, size);
  pool.wait();
  ZT_CHECK(valid_pages() >= count - count / 20);  // the helpers read them, and this thread takes no fault on them now
}
#endif

// ---------------------------------------------------------------------------- libraries and paths

#if defined(_WIN32)
ZT_TEST(dynlib, loads_a_system_library_and_resolves_symbols) {
  const char* root = std::getenv("SystemRoot");
  ZT_REQUIRE(root != nullptr);
  const auto path = std::filesystem::path(root) / "System32" / "kernel32.dll";
  auto lib = DynLib::open(path);
  ZT_REQUIRE_OK(lib);
  auto tick = lib.value().symbol("GetTickCount64");
  ZT_CHECK_OK(tick);
  ZT_CHECK_ERR_MSG(lib.value().symbol("ZethusNoSuchExport"), Errc::NotFound, "ZethusNoSuchExport");
}
#endif

ZT_TEST(dynlib, rejects_relative_and_missing_paths) {
  ZT_CHECK_ERR(DynLib::open("relative/library.dll"), Errc::InvalidArgument);
  const auto missing = std::filesystem::absolute(zt::scratch_dir() / "missing_library.dll");
  ZT_CHECK_ERR(DynLib::open(missing), Errc::NotFound);
  DynLib empty;
  ZT_CHECK(!empty.valid());
  ZT_CHECK_ERR(empty.symbol("anything"), Errc::InvalidHandle);
}

ZT_TEST(dynlib, a_file_that_is_not_a_library_is_an_io_error) {
  const auto path = std::filesystem::absolute(zt::scratch_dir() / "not_a_library.dll");
  const std::uint8_t junk[] = {'n', 'o', 'p', 'e'};
  zt::write_file(path, junk);
  ZT_CHECK_ERR(DynLib::open(path), Errc::Io);
}

ZT_TEST(paths, utf8_round_trip_and_executable_dir) {
  const std::string text = "h\xc3\xa9llo-\xe6\x97\xa5\xe6\x9c\xac";  // "héllo-日本"
  ZT_CHECK_EQ(path_to_utf8(path_from_utf8(text)), text);
  const auto dir = executable_dir();
  ZT_CHECK(!dir.empty());
  ZT_CHECK(std::filesystem::is_directory(dir));
  ZT_CHECK(std::filesystem::exists(executable_path()));
}

ZT_TEST(strutil, formatting_helpers) {
  ZT_CHECK_EQ(strf("%d-%s-%05.1f", 5, "x", 2.26), "5-x-002.3");
  const std::string long_arg(3000, 'z');
  ZT_CHECK_EQ(strf("<%s>", long_arg.c_str()).size(), 3002u);
  ZT_CHECK_EQ(strf("%s", ""), "");
  const std::uint8_t bytes[] = {0x00, 0x0f, 0xa5, 0xff};
  ZT_CHECK_EQ(hex_encode(bytes), "000fa5ff");
  ZT_CHECK_EQ(human_bytes(5), "5 B");
  ZT_CHECK_EQ(human_bytes(1536), "1.50 KiB");
  ZT_CHECK_EQ(human_bytes(1ull << 40), "1.00 TiB");
  ZT_CHECK(starts_with("model.diffusion", "model."));
  ZT_CHECK(!starts_with("mo", "model."));
  ZT_CHECK(ends_with("a.weight_scale", "_scale"));
  ZT_CHECK(!ends_with("le", "_scale"));
}
