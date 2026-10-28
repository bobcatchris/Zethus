// The GEMM conformance suite for backend plugins.
//
// One set of cases, run against every plugin through the C ABI (via the host loader): the host-only mock
// on every build, and the vendor plugins when a GPU is available. A case that fails on a device plugin
// while it passes on the mock points at the device plugin. The expected values come from an oracle
// written here straight from the ABI's definition of the product (row-major, no operand swap), so it
// shares no code with the plugins' column-major mapping.
//
// Data: every input is a small dyadic number (multiples of 0.25 in [-2, 2], int8 in [-8, 7]), so every
// product and every partial sum is exact in float32 and the only rounding is the final store to the
// output type, which the oracle applies once, round-to-nearest-even. A host reference therefore matches
// bit for bit and a GPU library matches to the output type's ulp.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

namespace zethus::conformance {

// `value >= minimum` through a function, for the cases where the minimum is a constant 0 and the inline
// comparison would be (correctly) reported as always true.
inline bool at_least(std::uint32_t value, std::uint32_t minimum) noexcept { return value >= minimum; }

// ------------------------------------------------------------------------------------------ fixture

struct Profile {
  bool exact{true};              // results must match the oracle bit for bit (host reference)
  bool int32_dimensions{false};  // the plugin's vendor interface takes 32-bit dimensions
};

struct Fixture {
  host::Plugin plugin;
  Profile profile;
  std::vector<host::GemmImplementation> impls;
  std::optional<host::Context> context;

  host::Context& ctx() { return *context; }

  // `with_context` is false for the static queries: those must work without ever creating a context.
  static Fixture make(host::Plugin plugin, bool with_context) {
    auto description = plugin.describe();
    ZT_REQUIRE_OK(description);
    auto impls = plugin.gemm_implementations();
    ZT_REQUIRE_OK(impls);
    Profile profile;
    profile.exact = !description.value().device;
    profile.int32_dimensions = description.value().device;
    Fixture f{std::move(plugin), profile, std::move(impls).value(), std::nullopt};
    if (with_context) {
      auto ctx = f.plugin.create_context(0);
      ZT_REQUIRE_OK(ctx);
      f.context.emplace(std::move(ctx).value());
    }
    return f;
  }
};

// ----------------------------------------------------------------------------------- numeric helpers

struct Rng {
  std::uint64_t state;
  explicit Rng(std::uint64_t seed) : state(seed * 0x9E3779B97F4A7C15ull + 0x2545F4914F6CDD1Dull) {}
  std::uint64_t next() {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return state * 0x2545F4914F6CDD1Dull;
  }
  std::uint32_t below(std::uint32_t n) { return static_cast<std::uint32_t>((next() >> 33) % n); }
};

inline bool is_float_type(DType t) {
  return t == DType::F32 || t == DType::F64 || t == DType::F16 || t == DType::BF16;
}

// Rounds a double to what storing it in type t and loading it back gives.
inline double round_to(DType t, double v) {
  switch (t) {
    case DType::F32: return static_cast<double>(static_cast<float>(v));
    case DType::F64: return v;
    case DType::F16: return static_cast<double>(f16_to_f32(f32_to_f16(static_cast<float>(v))));
    case DType::BF16: return static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(v))));
    case DType::I8: return static_cast<double>(static_cast<std::int8_t>(static_cast<std::int64_t>(v)));
    case DType::I32:
      return static_cast<double>(static_cast<std::int32_t>(static_cast<std::uint32_t>(static_cast<std::uint64_t>(static_cast<std::int64_t>(v)))));
    default: return v;
  }
}

inline std::vector<std::byte> encode(DType t, const std::vector<double>& values) {
  const std::size_t size = dtype_size(t);
  std::vector<std::byte> out(values.size() * size);
  for (std::size_t i = 0; i < values.size(); ++i) {
    std::byte* dst = out.data() + i * size;
    const double v = values[i];
    switch (t) {
      case DType::F32: { const float x = static_cast<float>(v); std::memcpy(dst, &x, sizeof x); break; }
      case DType::F64: { std::memcpy(dst, &v, sizeof v); break; }
      case DType::F16: { const std::uint16_t x = f32_to_f16(static_cast<float>(v)); std::memcpy(dst, &x, sizeof x); break; }
      case DType::BF16: { const std::uint16_t x = f32_to_bf16(static_cast<float>(v)); std::memcpy(dst, &x, sizeof x); break; }
      case DType::I8: { const std::int8_t x = static_cast<std::int8_t>(static_cast<std::int64_t>(v)); std::memcpy(dst, &x, sizeof x); break; }
      case DType::I32: { const std::int32_t x = static_cast<std::int32_t>(static_cast<std::int64_t>(v)); std::memcpy(dst, &x, sizeof x); break; }
      default: std::memset(dst, 0, size); break;
    }
  }
  return out;
}

inline std::vector<double> decode(DType t, const std::vector<std::byte>& bytes) {
  const std::size_t size = dtype_size(t);
  std::vector<double> out(bytes.size() / size);
  for (std::size_t i = 0; i < out.size(); ++i) {
    const std::byte* src = bytes.data() + i * size;
    switch (t) {
      case DType::F32: { float x; std::memcpy(&x, src, sizeof x); out[i] = static_cast<double>(x); break; }
      case DType::F64: { std::memcpy(&out[i], src, sizeof(double)); break; }
      case DType::F16: { std::uint16_t x; std::memcpy(&x, src, sizeof x); out[i] = static_cast<double>(f16_to_f32(x)); break; }
      case DType::BF16: { std::uint16_t x; std::memcpy(&x, src, sizeof x); out[i] = static_cast<double>(bf16_to_f32(x)); break; }
      case DType::I8: { std::int8_t x; std::memcpy(&x, src, sizeof x); out[i] = static_cast<double>(x); break; }
      case DType::I32: { std::int32_t x; std::memcpy(&x, src, sizeof x); out[i] = static_cast<double>(x); break; }
      default: out[i] = 0.0; break;
    }
  }
  return out;
}

// A value representable in t whose products and sums stay exact.
inline double sample(DType t, Rng& rng) {
  if (t == DType::I8) return static_cast<double>(static_cast<int>(rng.below(16)) - 8);
  if (t == DType::I32) return static_cast<double>(static_cast<int>(rng.below(21)) - 10);
  return (static_cast<double>(rng.below(17)) - 8.0) / 4.0;
}

inline std::uint64_t matrix_elements(std::int64_t rows, std::int64_t cols, std::int64_t ld, std::int64_t batch,
                                     std::int64_t stride) {
  std::uint64_t one = static_cast<std::uint64_t>((rows - 1) * ld + cols);
  if (batch > 1) one += static_cast<std::uint64_t>((batch - 1) * stride);
  return one;
}

// -------------------------------------------------------------------------------------------- a case

struct Spec {
  std::int64_t m{4}, n{4}, k{4}, batch{1};
  bool ta{false}, tb{false};
  DType a{DType::F32}, b{DType::F32}, c{DType::F32}, compute{DType::F32};
  std::int64_t pad_ld{0};      // added to the smallest legal leading dimension of A, B and C
  std::int64_t pad_stride{0};  // added to the smallest legal batch stride
  double alpha{1.0}, beta{0.0};
  std::string impl;            // empty: let the plugin choose
  std::uint64_t a_off{0}, b_off{0}, c_off{0};  // start of each operand, in elements, inside its buffer
  std::uint64_t tail{0};       // extra elements after every operand's extent
  bool poison_c{false};        // C starts as NaN (floating output types only)
  bool extremes{false};        // int8 inputs are -128 or 127 only (a wrapped or saturated sum shows at once)
  std::uint64_t seed{1};

  // Derived by finalize().
  std::int64_t lda{0}, ldb{0}, ldc{0}, sa{0}, sb{0}, sc{0};
};

inline void finalize(Spec& s) {
  s.lda = (s.ta ? s.m : s.k) + s.pad_ld;
  s.ldb = (s.tb ? s.k : s.n) + s.pad_ld;
  s.ldc = s.n + s.pad_ld;
  if (s.batch > 1) {
    s.sa = (((s.ta ? s.k : s.m) - 1) * s.lda + (s.ta ? s.m : s.k)) + s.pad_stride;
    s.sb = (((s.tb ? s.n : s.k) - 1) * s.ldb + (s.tb ? s.k : s.n)) + s.pad_stride;
    s.sc = ((s.m - 1) * s.ldc + s.n) + s.pad_stride;
  }
}

inline std::string describe(const Spec& s) {
  return strf("%s*%s->%s/%s m=%lld n=%lld k=%lld batch=%lld ta=%d tb=%d pad_ld=%lld pad_stride=%lld alpha=%g beta=%g impl='%s' "
              "off=(%llu,%llu,%llu) tail=%llu",
              dtype_name(s.a), dtype_name(s.b), dtype_name(s.c), dtype_name(s.compute), static_cast<long long>(s.m),
              static_cast<long long>(s.n), static_cast<long long>(s.k), static_cast<long long>(s.batch), s.ta ? 1 : 0, s.tb ? 1 : 0,
              static_cast<long long>(s.pad_ld), static_cast<long long>(s.pad_stride), s.alpha, s.beta, s.impl.c_str(),
              static_cast<unsigned long long>(s.a_off), static_cast<unsigned long long>(s.b_off),
              static_cast<unsigned long long>(s.c_off), static_cast<unsigned long long>(s.tail));
}

inline zethus_gemm_desc to_desc(const Spec& s) {
  zethus_gemm_desc d = host::make_gemm_desc();
  d.m = s.m;
  d.n = s.n;
  d.k = s.k;
  d.batch = s.batch;
  d.trans_a = s.ta ? 1u : 0u;
  d.trans_b = s.tb ? 1u : 0u;
  d.a_type = static_cast<zethus_dtype>(s.a);
  d.b_type = static_cast<zethus_dtype>(s.b);
  d.c_type = static_cast<zethus_dtype>(s.c);
  d.compute_type = static_cast<zethus_dtype>(s.compute);
  d.lda = s.lda;
  d.ldb = s.ldb;
  d.ldc = s.ldc;
  d.stride_a = s.sa;
  d.stride_b = s.sb;
  d.stride_c = s.sc;
  d.alpha = s.alpha;
  d.beta = s.beta;
  d.implementation = s.impl.empty() ? nullptr : s.impl.c_str();
  return d;
}

// The product as the ABI defines it, in the output type's rounding. Everything outside the written
// elements (padding, offsets, tails) keeps its initial value.
inline std::vector<double> oracle(const Spec& s, const std::vector<double>& A, const std::vector<double>& B,
                                  const std::vector<double>& C0) {
  std::vector<double> out = C0;
  for (std::int64_t bi = 0; bi < s.batch; ++bi) {
    const std::int64_t a_base = static_cast<std::int64_t>(s.a_off) + bi * s.sa;
    const std::int64_t b_base = static_cast<std::int64_t>(s.b_off) + bi * s.sb;
    const std::int64_t c_base = static_cast<std::int64_t>(s.c_off) + bi * s.sc;
    for (std::int64_t i = 0; i < s.m; ++i) {
      for (std::int64_t j = 0; j < s.n; ++j) {
        double acc = 0.0;
        for (std::int64_t l = 0; l < s.k; ++l) {
          const double av = A[static_cast<std::size_t>(a_base + (s.ta ? l * s.lda + i : i * s.lda + l))];
          const double bv = B[static_cast<std::size_t>(b_base + (s.tb ? j * s.ldb + l : l * s.ldb + j))];
          acc += av * bv;
        }
        const std::size_t ci = static_cast<std::size_t>(c_base + i * s.ldc + j);
        const double old = s.beta == 0.0 ? 0.0 : s.beta * C0[ci];  // beta == 0: C is not read
        out[ci] = round_to(s.c, s.alpha * acc + old);
      }
    }
  }
  return out;
}

inline bool close_enough(const Profile& profile, DType t, double got, double want) {
  if (std::isnan(want)) return std::isnan(got);
  if (std::isnan(got)) return false;
  if (got == want) return true;
  if (profile.exact) return false;
  double rel = 0.0;
  double atol = 0.0;
  switch (t) {
    case DType::F64: rel = 1e-12; atol = 1e-12; break;
    case DType::F32: rel = 4e-6;  atol = 1e-6; break;
    case DType::F16: rel = 2.5e-3; atol = 1e-5; break;
    case DType::BF16: rel = 2e-2; atol = 2e-5; break;
    default: rel = 0.0; atol = 0.0; break;  // integers are exact on every plugin
  }
  return std::fabs(got - want) <= rel * std::fabs(want) + atol;
}

// What running one spec produced. run_spec never asserts (so a worker thread may call it: the test
// harness' failure counter is not thread safe); the caller turns the outcome into checks.
struct RunOutcome {
  std::string setup_error;  // non-empty: the operands could not be prepared or C could not be read back
  Result<host::GemmRunReport> report{make_error(Errc::Internal, "not run")};
  std::vector<double> got;
  std::vector<double> want;
};

// The operands of a spec: the host-side values, the device buffers they were uploaded to, and C's element
// count. Quiet like run_spec: a problem is reported in `error`.
struct Staged {
  std::string error;
  std::vector<double> A, B, C0;
  std::optional<host::Buffer> a, b, c;
  std::uint64_t c_count{0};
};

inline Staged stage(Fixture& f, Spec s) {
  finalize(s);
  Staged out;
  Rng rng(s.seed);
  const std::uint64_t a_count = s.a_off + matrix_elements(s.ta ? s.k : s.m, s.ta ? s.m : s.k, s.lda, s.batch, s.sa) + s.tail;
  const std::uint64_t b_count = s.b_off + matrix_elements(s.tb ? s.n : s.k, s.tb ? s.k : s.n, s.ldb, s.batch, s.sb) + s.tail;
  out.c_count = s.c_off + matrix_elements(s.m, s.n, s.ldc, s.batch, s.sc) + s.tail;
  auto draw = [&](DType t) {
    if (s.extremes && t == DType::I8) return rng.below(2) != 0 ? 127.0 : -128.0;
    return sample(t, rng);
  };
  out.A.resize(a_count);
  out.B.resize(b_count);
  out.C0.resize(out.c_count);
  for (double& v : out.A) v = draw(s.a);
  for (double& v : out.B) v = draw(s.b);
  for (double& v : out.C0) v = s.poison_c ? std::numeric_limits<double>::quiet_NaN() : draw(s.c);

  auto upload = [&](DType t, const std::vector<double>& values, std::optional<host::Buffer>& slot) {
    const std::vector<std::byte> bytes = encode(t, values);
    auto buffer = f.ctx().allocate(bytes.size());
    if (!buffer.ok()) {
      out.error = "allocate failed: " + ::zt::error_text(buffer);
      return false;
    }
    const Status stored = f.ctx().upload(buffer.value(), 0, bytes);
    if (!stored.ok()) {
      out.error = "upload failed: " + ::zt::error_text(stored);
      return false;
    }
    slot.emplace(std::move(buffer).value());
    return true;
  };
  if (!upload(s.a, out.A, out.a) || !upload(s.b, out.B, out.b) || !upload(s.c, out.C0, out.c)) return out;
  return out;
}

// Reads C back as the spec's output type.
inline std::vector<double> read_c(Fixture& f, const Spec& s, Staged& st, std::string& error) {
  std::vector<std::byte> raw(st.c_count * dtype_size(s.c));
  const Status fetched = f.ctx().download(*st.c, 0, raw);
  if (!fetched.ok()) {
    error = "download failed: " + ::zt::error_text(fetched);
    return {};
  }
  return decode(s.c, raw);
}

// Builds the operands for the spec, runs it on the fixture's context and reads C back; does not compare.
inline RunOutcome run_spec(Fixture& f, Spec s) {
  finalize(s);
  RunOutcome out;
  Staged st = stage(f, s);
  if (!st.error.empty()) {
    out.setup_error = st.error;
    return out;
  }
  out.want = oracle(s, st.A, st.B, st.C0);

  const zethus_gemm_desc desc = to_desc(s);
  const Status checked = f.plugin.gemm_check(desc);
  if (!checked.ok()) {
    out.setup_error = "gemm_check rejected the spec: " + ::zt::error_text(checked);
    return out;
  }
  out.report = f.ctx().gemm(desc, {&*st.a, s.a_off * dtype_size(s.a)}, {&*st.b, s.b_off * dtype_size(s.b)},
                            {&*st.c, s.c_off * dtype_size(s.c)});
  out.got = read_c(f, s, st, out.setup_error);
  return out;
}

// Runs `desc` (which may differ from the spec's own descriptor) on freshly staged operands and checks
// that the call failed with `code`, mentions `message_part` when given, and left C exactly as it was.
inline void expect_rejected(Fixture& f, const Spec& base, const zethus_gemm_desc& desc, Errc code, const char* what,
                            const char* message_part = nullptr) {
  Spec s = base;
  finalize(s);
  Staged st = stage(f, s);
  if (!st.error.empty()) {
    ::zt::record_failure(__FILE__, __LINE__, std::string(what) + ": " + st.error);
    return;
  }
  const auto r = f.ctx().gemm(desc, {&*st.a, s.a_off * dtype_size(s.a)}, {&*st.b, s.b_off * dtype_size(s.b)},
                              {&*st.c, s.c_off * dtype_size(s.c)});
  if (r.ok()) {
    ::zt::record_failure(__FILE__, __LINE__, strf("%s: the call succeeded, expected %s", what, errc_name(code)));
  } else if (r.error().code != code) {
    ::zt::record_failure(__FILE__, __LINE__,
                         strf("%s: expected %s, got %s", what, errc_name(code), ::zt::error_text(r).c_str()));
  } else if (message_part != nullptr && r.error().message.find(message_part) == std::string::npos) {
    ::zt::record_failure(__FILE__, __LINE__,
                         strf("%s: the message does not mention '%s': %s", what, message_part, r.error().message.c_str()));
  }
  std::string error;
  const std::vector<double> after = read_c(f, s, st, error);
  if (!error.empty()) {
    ::zt::record_failure(__FILE__, __LINE__, std::string(what) + ": " + error);
    return;
  }
  bool untouched = after.size() == st.C0.size();
  for (std::size_t i = 0; untouched && i < after.size(); ++i) {
    const double before = round_to(s.c, st.C0[i]);
    untouched = (std::isnan(before) && std::isnan(after[i])) || before == after[i];
  }
  if (!untouched) ::zt::record_failure(__FILE__, __LINE__, std::string(what) + ": a rejected call modified C");
}

// Compares C element by element (padding included); returns the first few differences, empty when equal.
inline std::vector<std::string> compare_c(const Profile& profile, const Spec& s, const RunOutcome& r) {
  std::vector<std::string> out;
  if (r.got.size() != r.want.size()) {
    out.push_back(strf("C has %zu elements, expected %zu", r.got.size(), r.want.size()));
    return out;
  }
  int bad = 0;
  for (std::size_t i = 0; i < r.got.size(); ++i) {
    if (close_enough(profile, s.c, r.got[i], r.want[i])) continue;
    if (++bad <= 3) out.push_back(strf("C[%zu] = %.9g, expected %.9g", i, r.got[i], r.want[i]));
  }
  if (bad > 3) out.push_back(strf("... and %d more mismatches", bad - 3));
  return out;
}

// One line per problem with a finished run: setup trouble, a failed call, a wrong implementation name or
// wrong numbers. Empty means the run was correct. Pure, so a worker thread may use it too.
inline std::vector<std::string> problems(const Profile& profile, const Spec& s, const RunOutcome& r,
                                         const char* expect_impl = nullptr) {
  std::vector<std::string> out;
  if (!r.setup_error.empty()) {
    out.push_back(r.setup_error);
    return out;
  }
  if (!r.report.ok()) {
    out.push_back("gemm failed: " + ::zt::error_text(r.report));
    return out;
  }
  if (expect_impl != nullptr && r.report.value().implementation != expect_impl) {
    out.push_back(strf("ran implementation '%s', expected '%s'", r.report.value().implementation.c_str(), expect_impl));
  }
  for (std::string& line : compare_c(profile, s, r)) out.push_back(std::move(line));
  return out;
}

inline void record_problems(const Spec& s, const std::vector<std::string>& lines) {
  for (const std::string& line : lines) {
    ::zt::record_failure(__FILE__, __LINE__, line + "  [" + describe(s) + "]");
  }
}

// Run and compare; the report must name `expect_impl` when it is given.
inline void check_spec(Fixture& f, const Spec& s, const char* expect_impl = nullptr) {
  const RunOutcome r = run_spec(f, s);
  record_problems(s, problems(f.profile, s, r, expect_impl));
}

// -------------------------------------------------------------------------------------- raw ABI helpers

inline zethus_error fresh_error() {
  zethus_error e;
  zethus_error_init(&e);
  return e;
}

// The status and error record of a raw ABI call, for the tests that speak the C interface directly.
struct RawResult {
  zethus_status status{ZETHUS_OK};
  zethus_error error{};
};

template <class Fn>
RawResult raw_call(Fn&& fn) {
  RawResult r;
  zethus_error_init(&r.error);
  r.status = fn(&r.error);
  return r;
}

// Checks a raw call's status and, with it, the error-record contract: a failure fills status and a
// non-empty NUL-terminated message, and a success leaves the record exactly as the caller prepared it.
inline void expect_status(const RawResult& r, zethus_status want, const char* what) {
  if (r.status != want) {
    ::zt::record_failure(__FILE__, __LINE__,
                         strf("%s: expected status %d, got %d (%s)", what, static_cast<int>(want), static_cast<int>(r.status),
                              r.error.message));
    return;
  }
  if (want == ZETHUS_OK) {
    if (r.error.status != ZETHUS_OK || r.error.message[0] != '\0' || r.error.vendor_api[0] != '\0') {
      ::zt::record_failure(__FILE__, __LINE__, strf("%s: a successful call wrote into the error record", what));
    }
  } else {
    if (r.error.status != want) {
      ::zt::record_failure(__FILE__, __LINE__, strf("%s: error record status %d does not match the returned %d", what,
                                                    static_cast<int>(r.error.status), static_cast<int>(want)));
    }
    if (r.error.message[0] == '\0') ::zt::record_failure(__FILE__, __LINE__, strf("%s: a failure left no message", what));
    if (std::memchr(r.error.message, '\0', sizeof r.error.message) == nullptr) {
      ::zt::record_failure(__FILE__, __LINE__, strf("%s: the message is not NUL terminated", what));
    }
  }
}

// Every (implementation, combo) pair the plugin lists.
struct ListedCombo {
  std::string impl;
  zethus_gemm_type_combo combo;
};

inline std::vector<ListedCombo> listed_combos(const Fixture& f) {
  std::vector<ListedCombo> out;
  for (const host::GemmImplementation& impl : f.impls) {
    for (const zethus_gemm_type_combo& combo : impl.combos) out.push_back({impl.name, combo});
  }
  return out;
}

inline bool lists_combo(const host::GemmImplementation& impl, const zethus_gemm_type_combo& want) {
  for (const zethus_gemm_type_combo& c : impl.combos) {
    if (c.a_type == want.a_type && c.b_type == want.b_type && c.c_type == want.c_type && c.compute_type == want.compute_type) {
      return true;
    }
  }
  return false;
}

}  // namespace zethus::conformance
