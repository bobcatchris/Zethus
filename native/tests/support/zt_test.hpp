// A small in-tree test harness: registration, assertions, scratch files. No third-party dependency,
// so the whole native tree builds from a clean checkout with nothing but a compiler and CMake.
//
//   ZT_TEST(suite, name) { ... }          registers a test case
//   ZT_CHECK(cond)                        records a failure and keeps going
//   ZT_REQUIRE(cond)                      records a failure and abandons the test case
//   ZT_CHECK_EQ / ZT_REQUIRE_EQ(a, b)     values are printed on mismatch; mixed signedness compares by value
//   ZT_CHECK_NEAR(a, b, tolerance)
//   ZT_CHECK_OK / ZT_REQUIRE_OK(result)   a Result or Status that must hold a value
//   ZT_CHECK_ERR(result, Errc::X)         a Result or Status that must fail with that code
//   ZT_CHECK_ERR_MSG(result, Errc::X, "text")   ... and whose message contains the text
//   ZT_SKIP("reason")                     abandons the test case as SKIPPED (an input it needs is absent)
//
// Run a binary with --list, or with a substring to run only the matching "suite.name" cases.
// A test binary exits 77 (skipped) instead of running when it needs a GPU lease and none is held, or
// when every case it was asked to run skipped itself.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "zethus/runtime/result.hpp"

namespace zt {

struct TestCase {
  const char* suite;
  const char* name;
  void (*fn)();
};

std::vector<TestCase>& registry();

struct Registrar {
  Registrar(const char* suite, const char* name, void (*fn)()) { registry().push_back({suite, name, fn}); }
};

struct FatalFailure {};  // unwinds one test case after a REQUIRE failed

// Unwinds one test case that cannot run here (a file it needs is absent). It is reported as SKIPPED,
// never as passed; a binary whose every selected case skipped exits 77 so CTest reports it skipped.
struct SkipTest {
  std::string reason;
};
[[noreturn]] inline void skip(std::string reason) { throw SkipTest{std::move(reason)}; }

void record_failure(const char* file, int line, const std::string& message);
[[noreturn]] void fatal(const char* file, int line, const std::string& message);
void require_gpu_lease();  // marks this binary as GPU-touching; main() skips it unless a lease is held
bool gpu_lease_held();

// ---------------------------------------------------------------------------------------- printing

std::string format_double(double v);

template <class T>
std::string repr(const T& v) {
  using D = std::decay_t<T>;
  if constexpr (std::is_same_v<D, bool>) {
    return v ? "true" : "false";
  } else if constexpr (std::is_enum_v<D>) {
    return std::to_string(static_cast<long long>(static_cast<std::underlying_type_t<D>>(v)));
  } else if constexpr (std::is_integral_v<D>) {
    if constexpr (std::is_signed_v<D>) {
      return std::to_string(static_cast<long long>(v));
    } else {
      return std::to_string(static_cast<unsigned long long>(v));
    }
  } else if constexpr (std::is_floating_point_v<D>) {
    return format_double(static_cast<double>(v));
  } else if constexpr (std::is_convertible_v<const D&, std::string_view>) {
    return "\"" + std::string(std::string_view(v)) + "\"";
  } else if constexpr (std::is_pointer_v<D> || std::is_null_pointer_v<D>) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%p", static_cast<const void*>(v));
    return buf;
  } else {
    return "<value>";
  }
}

template <class A, class B>
bool equal(const A& a, const B& b) {
  constexpr bool a_int = std::is_integral_v<A> && !std::is_same_v<A, bool> && !std::is_same_v<A, char>;
  constexpr bool b_int = std::is_integral_v<B> && !std::is_same_v<B, bool> && !std::is_same_v<B, char>;
  if constexpr (a_int && b_int) {
    return std::cmp_equal(a, b);
  } else {
    return a == b;
  }
}

// -------------------------------------------------------------------------------- scratch and files

#ifdef ZETHUS_TEST_SCRATCH_DIR
inline const std::filesystem::path& scratch_dir() {
  static const std::filesystem::path dir = [] {
    std::filesystem::path p(ZETHUS_TEST_SCRATCH_DIR);
    std::filesystem::create_directories(p);
    return p;
  }();
  return dir;
}
#endif

inline void write_file(const std::filesystem::path& path, std::span<const std::uint8_t> bytes) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  out.flush();
  if (!out) fatal(__FILE__, __LINE__, "cannot write scratch file " + path.string());
}

inline std::vector<std::uint8_t> read_file(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

template <class R>
std::string error_text(const R& r) {
  if (r.ok()) return "<ok>";
  return std::string(zethus::errc_name(r.error().code)) + ": " + r.error().message;
}

}  // namespace zt

#ifdef ZETHUS_TEST_GPU
namespace {
[[maybe_unused]] const bool zt_gpu_marker = (::zt::require_gpu_lease(), true);
}
#endif

#define ZT_TEST(suite, name)                                                                        \
  static void zt_fn_##suite##_##name();                                                             \
  static const ::zt::Registrar zt_reg_##suite##_##name(#suite, #name, &zt_fn_##suite##_##name);    \
  static void zt_fn_##suite##_##name()

#define ZT_SKIP(reason) ::zt::skip(reason)

#define ZT_CHECK(cond)                                                              \
  do {                                                                              \
    if (!(cond)) ::zt::record_failure(__FILE__, __LINE__, "CHECK failed: " #cond);  \
  } while (0)

#define ZT_REQUIRE(cond)                                                       \
  do {                                                                         \
    if (!(cond)) ::zt::fatal(__FILE__, __LINE__, "REQUIRE failed: " #cond);    \
  } while (0)

#define ZT_CHECK_EQ(a, b)                                                                              \
  do {                                                                                                 \
    const auto& zt_lhs = (a);                                                                          \
    const auto& zt_rhs = (b);                                                                          \
    if (!::zt::equal(zt_lhs, zt_rhs)) {                                                                \
      ::zt::record_failure(__FILE__, __LINE__,                                                         \
                           std::string("CHECK_EQ failed: " #a " == " #b "  (") + ::zt::repr(zt_lhs) + \
                               " vs " + ::zt::repr(zt_rhs) + ")");                                     \
    }                                                                                                  \
  } while (0)

#define ZT_REQUIRE_EQ(a, b)                                                                            \
  do {                                                                                                 \
    const auto& zt_lhs = (a);                                                                          \
    const auto& zt_rhs = (b);                                                                          \
    if (!::zt::equal(zt_lhs, zt_rhs)) {                                                                \
      ::zt::fatal(__FILE__, __LINE__,                                                                  \
                  std::string("REQUIRE_EQ failed: " #a " == " #b "  (") + ::zt::repr(zt_lhs) +         \
                      " vs " + ::zt::repr(zt_rhs) + ")");                                              \
    }                                                                                                  \
  } while (0)

#define ZT_CHECK_NEAR(a, b, tol)                                                                       \
  do {                                                                                                 \
    const double zt_na = static_cast<double>(a);                                                       \
    const double zt_nb = static_cast<double>(b);                                                       \
    if (!(std::fabs(zt_na - zt_nb) <= static_cast<double>(tol))) {                                     \
      ::zt::record_failure(__FILE__, __LINE__,                                                         \
                           std::string("CHECK_NEAR failed: " #a " ~ " #b "  (") + ::zt::repr(zt_na) +  \
                               " vs " + ::zt::repr(zt_nb) + ", tolerance " #tol ")");                  \
    }                                                                                                  \
  } while (0)

#define ZT_CHECK_OK(expr)                                                                       \
  do {                                                                                          \
    const auto& zt_res = (expr);                                                                \
    if (!zt_res.ok()) {                                                                         \
      ::zt::record_failure(__FILE__, __LINE__,                                                  \
                           std::string("CHECK_OK failed: " #expr "  -> ") + ::zt::error_text(zt_res)); \
    }                                                                                           \
  } while (0)

#define ZT_REQUIRE_OK(expr)                                                                     \
  do {                                                                                          \
    const auto& zt_res = (expr);                                                                \
    if (!zt_res.ok()) {                                                                         \
      ::zt::fatal(__FILE__, __LINE__,                                                           \
                  std::string("REQUIRE_OK failed: " #expr "  -> ") + ::zt::error_text(zt_res)); \
    }                                                                                           \
  } while (0)

#define ZT_CHECK_ERR(expr, expected_code)                                                            \
  do {                                                                                               \
    const auto& zt_res = (expr);                                                                     \
    if (zt_res.ok() || zt_res.error().code != (expected_code)) {                                     \
      ::zt::record_failure(__FILE__, __LINE__,                                                       \
                           std::string("CHECK_ERR failed: " #expr " expected " #expected_code        \
                                       "  -> ") + ::zt::error_text(zt_res));                         \
    }                                                                                                \
  } while (0)

#define ZT_CHECK_ERR_MSG(expr, expected_code, text)                                                  \
  do {                                                                                               \
    const auto& zt_res = (expr);                                                                     \
    if (zt_res.ok() || zt_res.error().code != (expected_code) ||                                     \
        zt_res.error().message.find(text) == std::string::npos) {                                    \
      ::zt::record_failure(__FILE__, __LINE__,                                                       \
                           std::string("CHECK_ERR_MSG failed: " #expr " expected " #expected_code    \
                                       " containing \"" text "\"  -> ") + ::zt::error_text(zt_res)); \
    }                                                                                                \
  } while (0)
