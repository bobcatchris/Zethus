// The cases of the backend conformance suite (fixture and helpers: gemm_conformance.hpp).
//
// Static cases need a plugin and nothing else. They never create a context, so a vendor plugin runs them
// on a machine with no GPU and no vendor library installed, and they prove that the static queries stay
// away from the vendor runtime.
//
// Device cases create a context and run work. For a mock that is plain host memory; for a vendor plugin
// it is a GPU, and those cases sit behind the GPU lease.
//
// Each case takes the Fixture and records its own failures. A test binary registers them through the
// X-macro lists at the bottom.
#pragma once

#include <cctype>
#include <functional>
#include <set>
#include <thread>
#include <utility>

#include "gemm_conformance.hpp"
#include "zethus/runtime/dynlib.hpp"

namespace zethus::conformance {

// Runs a raw ABI call; `err_` names the error record inside the expression.
#define ZC_CALL(...) ::zethus::conformance::raw_call([&](zethus_error* err_) -> zethus_status { return __VA_ARGS__; })

inline constexpr zethus_status kOk = ZETHUS_OK;
inline constexpr zethus_status kInvalidArg = ZETHUS_ERROR_INVALID_ARGUMENT;
inline constexpr zethus_status kUnsupportedStatus = ZETHUS_ERROR_UNSUPPORTED;
inline constexpr zethus_status kInvalidHandle = ZETHUS_ERROR_INVALID_HANDLE;
inline constexpr zethus_status kNotFoundStatus = ZETHUS_ERROR_NOT_FOUND;
inline constexpr zethus_status kVersionStatus = ZETHUS_ERROR_VERSION;

// A T followed by extra bytes the callee must leave alone: what a caller built against a later revision
// of the ABI passes, with struct_size covering the extra bytes.
template <class T>
class Oversized {
 public:
  explicit Oversized(std::size_t extra_bytes, const T& init = T{})
      : extra_(extra_bytes), storage_((sizeof(T) + extra_bytes + 7) / 8) {
    std::memset(storage_.data(), kFill, storage_.size() * sizeof(std::uint64_t));
    std::memcpy(storage_.data(), &init, sizeof(T));
    get()->struct_size = static_cast<std::uint32_t>(sizeof(T) + extra_bytes);
  }
  T* get() noexcept { return reinterpret_cast<T*>(storage_.data()); }
  bool tail_intact() const noexcept {
    const auto* bytes = reinterpret_cast<const unsigned char*>(storage_.data());
    for (std::size_t i = sizeof(T); i < sizeof(T) + extra_; ++i) {
      if (bytes[i] != kFill) return false;
    }
    return true;
  }

 private:
  static constexpr unsigned char kFill = 0xA5;
  std::size_t extra_;
  std::vector<std::uint64_t> storage_;
};

// ---------------------------------------------------------------------------------------- small helpers

inline DType dtype_of(zethus_dtype code) { return static_cast<DType>(code); }

inline bool same_combo(const zethus_gemm_type_combo& x, const zethus_gemm_type_combo& y) {
  return x.a_type == y.a_type && x.b_type == y.b_type && x.c_type == y.c_type && x.compute_type == y.compute_type;
}

inline Spec spec_for(const zethus_gemm_type_combo& combo) {
  Spec s;
  s.a = dtype_of(combo.a_type);
  s.b = dtype_of(combo.b_type);
  s.c = dtype_of(combo.c_type);
  s.compute = dtype_of(combo.compute_type);
  return s;
}

inline bool is_int_type(DType t) { return t == DType::I8 || t == DType::I32; }

// The element types the data generators and the oracle understand.
inline bool suite_can_drive(const zethus_gemm_type_combo& c) {
  auto known = [](zethus_dtype code) {
    switch (dtype_of(code)) {
      case DType::F32:
      case DType::F64:
      case DType::F16:
      case DType::BF16:
      case DType::I8:
      case DType::I32: return true;
      default: return false;
    }
  };
  return known(c.a_type) && known(c.b_type) && known(c.c_type) && known(c.compute_type);
}

inline void complain_undrivable(const ListedCombo& lc) {
  ::zt::record_failure(__FILE__, __LINE__,
                       strf("implementation %s lists %s x %s -> %s with %s compute, which the conformance suite cannot generate "
                            "data for: extend the suite before listing it",
                            lc.impl.c_str(), dtype_name(dtype_of(lc.combo.a_type)), dtype_name(dtype_of(lc.combo.b_type)),
                            dtype_name(dtype_of(lc.combo.c_type)), dtype_name(dtype_of(lc.combo.compute_type))));
}

// alpha and beta that exercise both terms; integral for an integer compute type.
inline void typical_scalars(Spec& s) {
  if (is_int_type(s.compute)) {
    s.alpha = 2.0;
    s.beta = 1.0;
  } else {
    s.alpha = 1.5;
    s.beta = 0.5;
  }
}

// Vendor int8 GEMMs are picky about alignment; the suite keeps its int8 shapes, offsets and batch-stride padding to
// multiples of four so a failure means a wrong result rather than a vendor alignment rule. (The stride padding was
// the one missing: cuBLAS 13.2 on sm_120 refuses an int8 strided batch whose strides are not multiples of four,
// CUBLAS_STATUS_NOT_SUPPORTED at padding 1, 2 and 3 and ok at 0, 4, 8 and 16 - measured with a probe on an RTX 5070 Ti.
// Padding of 4 still makes the strides non-tight, which is what the padded cases are for.)
inline void int8_friendly(Spec& s) {
  if (s.a != DType::I8 && s.b != DType::I8) return;
  s.m = 20;
  s.n = 24;
  s.k = 28;
  s.pad_ld = s.pad_ld != 0 ? 4 : 0;
  s.pad_stride = s.pad_stride != 0 ? 4 : 0;
  s.a_off = s.a_off != 0 ? 4 : 0;
  s.b_off = s.b_off != 0 ? 8 : 0;
}

inline const host::GemmImplementation* first_listing(const Fixture& f, const zethus_gemm_type_combo& combo) {
  for (const host::GemmImplementation& impl : f.impls) {
    if (lists_combo(impl, combo)) return &impl;
  }
  return nullptr;
}

// Every combination some implementation lists, each once.
inline std::vector<zethus_gemm_type_combo> offered_combos(const Fixture& f) {
  std::vector<zethus_gemm_type_combo> out;
  for (const ListedCombo& lc : listed_combos(f)) {
    bool seen = false;
    for (const zethus_gemm_type_combo& c : out) seen = seen || same_combo(c, lc.combo);
    if (!seen) out.push_back(lc.combo);
  }
  return out;
}

inline constexpr zethus_gemm_type_combo kF32Combo{ZETHUS_DTYPE_F32, ZETHUS_DTYPE_F32, ZETHUS_DTYPE_F32, ZETHUS_DTYPE_F32};

// =================================================================================================== static

inline void describe_and_implementations(Fixture& f) {
  const auto d = f.plugin.describe();
  ZT_REQUIRE_OK(d);
  ZT_CHECK(!d.value().name.empty());
  ZT_CHECK(!d.value().vendor.empty());
  ZT_CHECK(!d.value().version.empty());

  ZT_REQUIRE(!f.impls.empty());
  std::set<std::string> names;
  for (const host::GemmImplementation& impl : f.impls) {
    ZT_CHECK(!impl.name.empty());
    ZT_CHECK(!impl.library.empty());
    ZT_CHECK(names.insert(impl.name).second);  // names are unique
    ZT_CHECK(!impl.combos.empty());
    ZT_CHECK(impl.combos.size() <= ZETHUS_GEMM_MAX_COMBOS);
    for (std::size_t i = 0; i < impl.combos.size(); ++i) {
      const zethus_gemm_type_combo& c = impl.combos[i];
      for (zethus_dtype t : {c.a_type, c.b_type, c.c_type, c.compute_type}) ZT_CHECK(t >= 1 && t <= 15);
      for (std::size_t j = i + 1; j < impl.combos.size(); ++j) ZT_CHECK(!same_combo(c, impl.combos[j]));
    }
  }

  // The count and info queries agree with the list, and a second look gives the same answer.
  const zethus_backend_api& api = f.plugin.api();
  std::uint32_t count = 0;
  expect_status(ZC_CALL(api.gemm_implementation_count(&count, err_)), kOk, "gemm_implementation_count");
  ZT_CHECK_EQ(count, f.impls.size());
  expect_status(ZC_CALL(api.gemm_implementation_count(nullptr, err_)), kInvalidArg, "gemm_implementation_count(null)");
  zethus_gemm_impl_info info{};
  info.struct_size = sizeof info;
  expect_status(ZC_CALL(api.gemm_implementation_info(count, &info, err_)), kInvalidArg, "gemm_implementation_info(index == count)");
  expect_status(ZC_CALL(api.gemm_implementation_info(0, nullptr, err_)), kInvalidArg, "gemm_implementation_info(null)");
  const auto again = f.plugin.gemm_implementations();
  ZT_REQUIRE_OK(again);
  ZT_REQUIRE_EQ(again.value().size(), f.impls.size());
  for (std::size_t i = 0; i < f.impls.size(); ++i) {
    ZT_CHECK_EQ(again.value()[i].name, f.impls[i].name);
    ZT_CHECK_EQ(again.value()[i].combos.size(), f.impls[i].combos.size());
  }

  // gemm_check accepts a small problem for every listed combination, unnamed and named.
  for (const ListedCombo& lc : listed_combos(f)) {
    if (!suite_can_drive(lc.combo)) {
      complain_undrivable(lc);
      continue;
    }
    Spec s = spec_for(lc.combo);
    finalize(s);
    zethus_gemm_desc desc = to_desc(s);
    ZT_CHECK_OK(f.plugin.gemm_check(desc));
    desc.implementation = lc.impl.c_str();
    ZT_CHECK_OK(f.plugin.gemm_check(desc));
  }
}

inline void entry_point_rules(Fixture& f) {
  auto lib = DynLib::open(f.plugin.path());
  ZT_REQUIRE_OK(lib);
  const auto entry = lib.value().symbol_as<zethus_backend_get_api_fn>(ZETHUS_BACKEND_ENTRY_POINT);
  ZT_REQUIRE_OK(entry);
  const zethus_backend_get_api_fn get_api = entry.value();

  const zethus_backend_api* table = nullptr;
  expect_status(ZC_CALL(get_api(ZETHUS_ABI_VERSION_MAJOR, ZETHUS_ABI_VERSION_MINOR, &table, err_)), kOk, "get_api(1.0)");
  ZT_REQUIRE(table != nullptr);
  ZT_CHECK(table == &f.plugin.api());  // one table in static storage, however often it is asked for
  ZT_CHECK_EQ(table->abi_major, ZETHUS_ABI_VERSION_MAJOR);
  // A function, not an inline `>=`: while the minor revision is 0 the inline comparison is always true.
  ZT_CHECK(at_least(table->abi_minor, ZETHUS_ABI_VERSION_MINOR));
  ZT_CHECK(table->struct_size >= sizeof(zethus_backend_api));

  // A revision the plugin does not implement is refused with VERSION and the output is cleared.
  const zethus_backend_api* sentinel = reinterpret_cast<const zethus_backend_api*>(&table);
  auto expect_refused = [&](std::uint32_t major, std::uint32_t minor, const char* what) {
    const zethus_backend_api* out = sentinel;
    expect_status(ZC_CALL(get_api(major, minor, &out, err_)), kVersionStatus, what);
    ZT_CHECK(out == nullptr);
  };
  expect_refused(ZETHUS_ABI_VERSION_MAJOR + 1, 0, "major + 1");
  expect_refused(0, 0, "major 0");
  expect_refused(ZETHUS_ABI_VERSION_MAJOR, ZETHUS_ABI_VERSION_MINOR + 1, "minor + 1");
  expect_status(ZC_CALL(get_api(ZETHUS_ABI_VERSION_MAJOR, ZETHUS_ABI_VERSION_MINOR, nullptr, err_)), kInvalidArg, "null output");

  // A refusal does not poison the plugin.
  const zethus_backend_api* second = nullptr;
  expect_status(ZC_CALL(get_api(ZETHUS_ABI_VERSION_MAJOR, ZETHUS_ABI_VERSION_MINOR, &second, err_)), kOk, "get_api after refusals");
  ZT_CHECK(second == table);
}

inline void error_record_rules(Fixture& f) {
  const zethus_backend_api& api = f.plugin.api();

  // Without a record the status still comes back.
  ZT_CHECK_EQ(api.describe(nullptr, nullptr), kInvalidArg);

  // A record that is too small for the 1.0 layout is left exactly as the caller had it.
  {
    std::vector<std::uint64_t> storage(sizeof(zethus_error) / 8 + 1);
    std::memset(storage.data(), 0xCD, storage.size() * 8);
    auto* record = reinterpret_cast<zethus_error*>(storage.data());
    record->struct_size = 8;
    std::vector<std::uint64_t> before = storage;
    ZT_CHECK_EQ(api.describe(nullptr, record), kInvalidArg);
    ZT_CHECK(storage == before);
  }

  // A larger record is filled up to the size this revision knows and not a byte further.
  {
    Oversized<zethus_error> big(40, fresh_error());
    const zethus_status status = api.describe(nullptr, big.get());
    ZT_CHECK_EQ(status, kInvalidArg);
    ZT_CHECK_EQ(big.get()->status, kInvalidArg);
    ZT_CHECK(big.get()->message[0] != '\0');
    ZT_CHECK_EQ(big.get()->struct_size, sizeof(zethus_error) + 40);
    ZT_CHECK(big.tail_intact());
  }

  // A success leaves a prepared record untouched.
  {
    zethus_error keep = fresh_error();
    keep.status = 77;
    keep.vendor_code = 5;
    std::memcpy(keep.vendor_api, "keep_api", sizeof "keep_api");
    std::memcpy(keep.message, "keep me", sizeof "keep me");
    std::uint32_t count = 0;
    ZT_CHECK_EQ(api.gemm_implementation_count(&count, &keep), kOk);
    ZT_CHECK_EQ(keep.status, 77);
    ZT_CHECK_EQ(keep.vendor_code, 5);
    ZT_CHECK_EQ(std::string(keep.vendor_api), std::string("keep_api"));
    ZT_CHECK_EQ(std::string(keep.message), std::string("keep me"));
  }

  // Messages are bounded and terminated even when they quote a long caller-supplied string.
  {
    const std::string long_name(300, 'q');
    Spec s;
    finalize(s);
    zethus_gemm_desc desc = to_desc(s);
    desc.implementation = long_name.c_str();
    const RawResult r = ZC_CALL(api.gemm_check(&desc, err_));
    expect_status(r, kNotFoundStatus, "gemm_check(300 character name)");
    ZT_CHECK(std::memchr(r.error.message, '\0', sizeof r.error.message) != nullptr);
    ZT_CHECK(std::strlen(r.error.message) < sizeof r.error.message);
  }
}

inline void struct_size_rules(Fixture& f) {
  const zethus_backend_api& api = f.plugin.api();

  expect_status(ZC_CALL(api.describe(nullptr, err_)), kInvalidArg, "describe(null)");
  for (std::uint32_t bad : {0u, 4u, 8u}) {
    zethus_backend_description d{};
    d.struct_size = bad;
    expect_status(ZC_CALL(api.describe(&d, err_)), kInvalidArg, strf("describe(struct_size %u)", bad).c_str());
  }
  {
    Oversized<zethus_backend_description> big(64);
    expect_status(ZC_CALL(api.describe(big.get(), err_)), kOk, "describe(larger struct)");
    ZT_CHECK(big.tail_intact());
    ZT_CHECK_EQ(big.get()->struct_size, sizeof(zethus_backend_description) + 64);
    ZT_CHECK(big.get()->name[0] != '\0');
  }

  for (std::uint32_t bad : {0u, 4u, 8u}) {
    zethus_gemm_impl_info info{};
    info.struct_size = bad;
    expect_status(ZC_CALL(api.gemm_implementation_info(0, &info, err_)), kInvalidArg,
                  strf("gemm_implementation_info(struct_size %u)", bad).c_str());
  }
  {
    Oversized<zethus_gemm_impl_info> big(48);
    expect_status(ZC_CALL(api.gemm_implementation_info(0, big.get(), err_)), kOk, "gemm_implementation_info(larger struct)");
    ZT_CHECK(big.tail_intact());
    ZT_CHECK(big.get()->name[0] != '\0');
    ZT_CHECK(big.get()->combo_count >= 1);
  }

  Spec s;
  finalize(s);
  const zethus_gemm_desc good = to_desc(s);
  expect_status(ZC_CALL(api.gemm_check(&good, err_)), kOk, "gemm_check(good)");
  expect_status(ZC_CALL(api.gemm_check(nullptr, err_)), kInvalidArg, "gemm_check(null)");
  for (std::uint32_t bad : {0u, 16u, static_cast<std::uint32_t>(sizeof(zethus_gemm_desc)) - 8u}) {
    zethus_gemm_desc d = good;
    d.struct_size = bad;
    expect_status(ZC_CALL(api.gemm_check(&d, err_)), kInvalidArg, strf("gemm_check(struct_size %u)", bad).c_str());
  }
  {
    Oversized<zethus_gemm_desc> big(32, good);
    expect_status(ZC_CALL(api.gemm_check(big.get(), err_)), kOk, "gemm_check(larger struct)");
    ZT_CHECK(big.tail_intact());
  }
}

inline void gemm_invalid_descriptors(Fixture& f) {
  Spec base;
  base.m = 4;
  base.n = 5;
  base.k = 6;
  finalize(base);
  const zethus_gemm_desc good = to_desc(base);
  ZT_REQUIRE_OK(f.plugin.gemm_check(good));

  auto expect_invalid = [&](const char* what, auto mutate) {
    zethus_gemm_desc d = good;
    mutate(d);
    const Status s = f.plugin.gemm_check(d);
    if (s.ok() || s.error().code != Errc::InvalidArgument) {
      ::zt::record_failure(__FILE__, __LINE__,
                           strf("gemm_check did not report INVALID_ARGUMENT for %s: %s", what, ::zt::error_text(s).c_str()));
    }
  };
  using D = zethus_gemm_desc;
  expect_invalid("reserved flags", [](D& d) { d.flags = 1; });
  expect_invalid("m = 0", [](D& d) { d.m = 0; });
  expect_invalid("m < 0", [](D& d) { d.m = -1; });
  expect_invalid("n = 0", [](D& d) { d.n = 0; });
  expect_invalid("k = 0", [](D& d) { d.k = 0; });
  expect_invalid("batch = 0", [](D& d) { d.batch = 0; });
  expect_invalid("batch < 0", [](D& d) { d.batch = -2; });
  expect_invalid("trans_a = 2", [](D& d) { d.trans_a = 2; });
  expect_invalid("trans_b = 7", [](D& d) { d.trans_b = 7; });
  expect_invalid("a_type = 0", [](D& d) { d.a_type = 0; });
  expect_invalid("a_type = 16", [](D& d) { d.a_type = 16; });
  expect_invalid("a_type < 0", [](D& d) { d.a_type = -1; });
  expect_invalid("b_type = 0", [](D& d) { d.b_type = 0; });
  expect_invalid("c_type = 99", [](D& d) { d.c_type = 99; });
  expect_invalid("compute_type = 0", [](D& d) { d.compute_type = 0; });
  expect_invalid("lda < k", [](D& d) { d.lda = 5; });
  expect_invalid("lda = 0", [](D& d) { d.lda = 0; });
  expect_invalid("lda < 0", [](D& d) { d.lda = -6; });
  expect_invalid("ldb < n", [](D& d) { d.ldb = 4; });
  expect_invalid("ldc < n", [](D& d) { d.ldc = 4; });
  expect_invalid("trans_a with lda < m", [](D& d) { d.trans_a = 1; d.lda = 3; });
  expect_invalid("trans_b with ldb < k", [](D& d) { d.trans_b = 1; d.ldb = 5; });
  expect_invalid("alpha = NaN", [](D& d) { d.alpha = std::numeric_limits<double>::quiet_NaN(); });
  expect_invalid("alpha = inf", [](D& d) { d.alpha = std::numeric_limits<double>::infinity(); });
  expect_invalid("beta = NaN", [](D& d) { d.beta = std::numeric_limits<double>::quiet_NaN(); });
  expect_invalid("beta = -inf", [](D& d) { d.beta = -std::numeric_limits<double>::infinity(); });

  // Integer compute needs integral int32 scalars.
  auto integer = [](D& d) {
    d.a_type = ZETHUS_DTYPE_I8;
    d.b_type = ZETHUS_DTYPE_I8;
    d.c_type = ZETHUS_DTYPE_I32;
    d.compute_type = ZETHUS_DTYPE_I32;
  };
  expect_invalid("integer compute with alpha = 0.5", [&](D& d) { integer(d); d.alpha = 0.5; });
  expect_invalid("integer compute with alpha = 3e9", [&](D& d) { integer(d); d.alpha = 3e9; });
  expect_invalid("integer compute with beta = 2.5", [&](D& d) { integer(d); d.beta = 2.5; });
  expect_invalid("integer compute with beta = -3e9", [&](D& d) { integer(d); d.beta = -3e9; });

  // Batch strides must clear one member's span: members never overlap.
  Spec batched;
  batched.m = 4;
  batched.n = 5;
  batched.k = 6;
  batched.batch = 3;
  finalize(batched);
  const zethus_gemm_desc good_batched = to_desc(batched);
  ZT_REQUIRE_OK(f.plugin.gemm_check(good_batched));
  auto expect_invalid_batched = [&](const char* what, auto mutate) {
    zethus_gemm_desc d = good_batched;
    mutate(d);
    const Status s = f.plugin.gemm_check(d);
    if (s.ok() || s.error().code != Errc::InvalidArgument) {
      ::zt::record_failure(__FILE__, __LINE__,
                           strf("gemm_check did not report INVALID_ARGUMENT for %s: %s", what, ::zt::error_text(s).c_str()));
    }
  };
  expect_invalid_batched("stride_a one short of a member", [](D& d) { d.stride_a -= 1; });
  expect_invalid_batched("stride_b one short of a member", [](D& d) { d.stride_b -= 1; });
  expect_invalid_batched("stride_c one short of a member", [](D& d) { d.stride_c -= 1; });
  expect_invalid_batched("stride_a = 0 (broadcast)", [](D& d) { d.stride_a = 0; });
  expect_invalid_batched("stride_c = 0", [](D& d) { d.stride_c = 0; });
  expect_invalid_batched("negative stride", [](D& d) { d.stride_b = -30; });

  // An extent that overflows 64 bits is refused, not wrapped.
  expect_invalid("overflowing extent", [](D& d) {
    d.m = std::int64_t{1} << 40;
    d.n = 1;
    d.k = 1;
    d.lda = std::int64_t{1} << 40;
    d.ldb = 1;
    d.ldc = 1;
  });
}

inline void implementation_selection(Fixture& f) {
  ZT_REQUIRE(!f.impls.empty());
  const std::string& first_name = f.impls[0].name;
  Spec s;
  finalize(s);
  zethus_gemm_desc d = to_desc(s);
  ZT_CHECK_OK(f.plugin.gemm_check(d));

  // An empty name is the same as no name.
  d.implementation = "";
  ZT_CHECK_OK(f.plugin.gemm_check(d));

  // Unknown names are NOT_FOUND, and the message says what exists.
  auto expect_not_found = [&](const std::string& name, const char* what) {
    zethus_gemm_desc named = d;
    named.implementation = name.c_str();
    const Status st = f.plugin.gemm_check(named);
    if (st.ok() || st.error().code != Errc::NotFound) {
      ::zt::record_failure(__FILE__, __LINE__,
                           strf("naming %s: expected NOT_FOUND, got %s", what, ::zt::error_text(st).c_str()));
    } else if (st.error().message.find(first_name) == std::string::npos) {
      ::zt::record_failure(__FILE__, __LINE__,
                           strf("naming %s: the message does not list the implementations that exist: %s", what,
                                st.error().message.c_str()));
    }
  };
  expect_not_found("definitely_not_an_implementation", "an unknown implementation");
  expect_not_found(first_name.substr(0, first_name.size() - 1), "a prefix of a real name");
  expect_not_found(first_name + "_x", "a real name with a suffix");
  expect_not_found(std::string(300, 'q'), "a 300 character name");
  std::string shouted = first_name;
  for (char& ch : shouted) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  if (shouted != first_name) expect_not_found(shouted, "a real name in another case");

  // A name that exists but does not do the combination is UNSUPPORTED and says which implementation.
  // Never another implementation substituted.
  // (A plugin whose implementations all list the same combinations has no such pair; the F8 probe in
  // unsupported_combinations covers that case.)
  for (const host::GemmImplementation& impl : f.impls) {
    for (const zethus_gemm_type_combo& combo : offered_combos(f)) {
      if (lists_combo(impl, combo) || !suite_can_drive(combo)) continue;
      Spec t = spec_for(combo);
      finalize(t);
      zethus_gemm_desc named = to_desc(t);
      named.implementation = impl.name.c_str();
      const Status st = f.plugin.gemm_check(named);
      if (st.ok() || st.error().code != Errc::Unsupported || st.error().message.find(impl.name) == std::string::npos) {
        ::zt::record_failure(__FILE__, __LINE__,
                             strf("naming %s for a combination it does not list: expected UNSUPPORTED naming it, got %s",
                                  impl.name.c_str(), ::zt::error_text(st).c_str()));
      }
    }
  }
}

inline void unsupported_combinations(Fixture& f) {
  // Nobody lists float8 inputs here; the answer is UNSUPPORTED naming the types, never a conversion.
  const zethus_gemm_type_combo f8{ZETHUS_DTYPE_F8_E4M3, ZETHUS_DTYPE_F8_E4M3, ZETHUS_DTYPE_F16, ZETHUS_DTYPE_F32};
  bool somebody_lists_it = false;
  for (const host::GemmImplementation& impl : f.impls) somebody_lists_it = somebody_lists_it || lists_combo(impl, f8);
  if (somebody_lists_it) return;  // the plugin grew float8; this probe no longer proves anything

  Spec s;
  s.a = DType::F8E4M3;
  s.b = DType::F8E4M3;
  s.c = DType::F16;
  s.compute = DType::F32;
  finalize(s);
  zethus_gemm_desc d = to_desc(s);
  ZT_CHECK_ERR_MSG(f.plugin.gemm_check(d), Errc::Unsupported, "F8_E4M3");
  for (const host::GemmImplementation& impl : f.impls) {
    d.implementation = impl.name.c_str();
    const Status st = f.plugin.gemm_check(d);
    if (st.ok() || st.error().code != Errc::Unsupported || st.error().message.find(impl.name) == std::string::npos) {
      ::zt::record_failure(__FILE__, __LINE__,
                           strf("naming %s for float8 inputs: expected UNSUPPORTED naming it, got %s", impl.name.c_str(),
                                ::zt::error_text(st).c_str()));
    }
  }
}

// Plugins whose vendor interface takes 32-bit dimensions (m, n, k, the leading dimensions and the batch
// count; the strides are 64-bit).
inline void gemm_oversized_dimensions(Fixture& f) {
  const std::int64_t big = std::int64_t{1} << 31;
  auto expect_refused = [&](const char* what, auto build) {
    Spec s;
    build(s);
    finalize(s);
    const zethus_gemm_desc d = to_desc(s);
    const Status st = f.plugin.gemm_check(d);
    if (st.ok() || st.error().code != Errc::Unsupported || st.error().message.find("32-bit") == std::string::npos) {
      ::zt::record_failure(__FILE__, __LINE__,
                           strf("%s: expected UNSUPPORTED naming the 32-bit limit, got %s", what, ::zt::error_text(st).c_str()));
    }
  };
  expect_refused("m = 2^31", [&](Spec& s) { s.m = big; s.n = 1; s.k = 1; });
  expect_refused("n = 2^31", [&](Spec& s) { s.m = 1; s.n = big; s.k = 1; });
  expect_refused("k = 2^31", [&](Spec& s) { s.m = 1; s.n = 1; s.k = big; });
  expect_refused("batch = 2^31", [&](Spec& s) { s.m = s.n = s.k = 1; s.batch = big; });
  expect_refused("lda = 2^31 + 1", [&](Spec& s) { s.m = s.n = s.k = 1; s.pad_ld = big; });

  // Batch strides are 64-bit in every vendor interface (rocblas_stride, hipblasStride, long long in
  // cuBLAS), so a stride past 2^31 is a legal descriptor and must not be refused as a 32-bit overflow. Whether
  // the buffer holds it is a run-time question the static check cannot ask.
  Spec wide;
  wide.m = wide.n = wide.k = 1;
  wide.batch = 2;
  wide.pad_stride = big;
  finalize(wide);
  const Status st = f.plugin.gemm_check(to_desc(wide));
  if (!st.ok()) {
    ::zt::record_failure(__FILE__, __LINE__,
                         strf("stride = 2^31 + 1: a 64-bit stride was refused: %s", ::zt::error_text(st).c_str()));
  }
}

inline void handles_without_a_context(Fixture& f) {
  const zethus_backend_api& api = f.plugin.api();
  Spec s;
  finalize(s);
  const zethus_gemm_desc desc = to_desc(s);
  const zethus_buffer_ref ref{1, 0};
  std::byte scratch[8] = {};
  zethus_context_info info{};
  info.struct_size = sizeof info;
  zethus_buffer out = 0;

  struct BadContext {
    const char* name;
    zethus_context* handle;
  };
  const BadContext bad_contexts[] = {
      {"null", nullptr},
      {"0x1", reinterpret_cast<zethus_context*>(std::uintptr_t{0x1})},
      {"wild", reinterpret_cast<zethus_context*>(std::uintptr_t{0xdeadbeefcafe})},
  };
  for (const BadContext& bad : bad_contexts) {
    zethus_context* ctx = bad.handle;
    auto label = [&](const char* call) { return strf("%s(%s context)", call, bad.name); };
    expect_status(ZC_CALL(api.context_info(ctx, &info, err_)), kInvalidHandle, label("context_info").c_str());
    expect_status(ZC_CALL(api.context_synchronize(ctx, err_)), kInvalidHandle, label("context_synchronize").c_str());
    expect_status(ZC_CALL(api.buffer_alloc(ctx, 16, &out, err_)), kInvalidHandle, label("buffer_alloc").c_str());
    expect_status(ZC_CALL(api.buffer_free(ctx, 1, err_)), kInvalidHandle, label("buffer_free").c_str());
    expect_status(ZC_CALL(api.buffer_upload(ctx, 1, 0, scratch, 8, err_)), kInvalidHandle, label("buffer_upload").c_str());
    expect_status(ZC_CALL(api.buffer_download(ctx, 1, 0, scratch, 8, err_)), kInvalidHandle, label("buffer_download").c_str());
    expect_status(ZC_CALL(api.gemm_run(ctx, &desc, &ref, &ref, &ref, nullptr, err_)), kInvalidHandle, label("gemm_run").c_str());
    expect_status(ZC_CALL(api.context_destroy(ctx, err_)), kInvalidHandle, label("context_destroy").c_str());
  }

  // Context creation refuses malformed options before it asks anything of a vendor runtime.
  zethus_context* made = reinterpret_cast<zethus_context*>(std::uintptr_t{0x10});
  zethus_context_options small{};
  small.struct_size = 4;
  expect_status(ZC_CALL(api.context_create(&small, &made, err_)), kInvalidArg, "context_create(struct_size 4)");
  ZT_CHECK(made == nullptr);
  zethus_context_options flagged{};
  flagged.struct_size = sizeof flagged;
  flagged.flags = 1;
  expect_status(ZC_CALL(api.context_create(&flagged, &made, err_)), kInvalidArg, "context_create(flags = 1)");
  zethus_context_options fine{};
  fine.struct_size = sizeof fine;
  expect_status(ZC_CALL(api.context_create(&fine, nullptr, err_)), kInvalidArg, "context_create(null out)");
}

// ==================================================================================================== device

inline void context_info_values(Fixture& f) {
  host::Context& ctx = f.ctx();
  const auto info = ctx.info();
  ZT_REQUIRE_OK(info);
  ZT_CHECK(!info.value().device_name.empty());
  ZT_CHECK(!info.value().architecture.empty());
  ZT_CHECK(info.value().total_memory_bytes > 0);
  ZT_CHECK(info.value().free_memory_bytes <= info.value().total_memory_bytes);

  const zethus_backend_api& api = ctx.api();
  {
    Oversized<zethus_context_info> big(40);
    expect_status(ZC_CALL(api.context_info(ctx.raw(), big.get(), err_)), kOk, "context_info(larger struct)");
    ZT_CHECK(big.tail_intact());
    ZT_CHECK_EQ(big.get()->struct_size, sizeof(zethus_context_info) + 40);
  }
  zethus_context_info small{};
  small.struct_size = 8;
  expect_status(ZC_CALL(api.context_info(ctx.raw(), &small, err_)), kInvalidArg, "context_info(struct_size 8)");
  expect_status(ZC_CALL(api.context_info(ctx.raw(), nullptr, err_)), kInvalidArg, "context_info(null out)");
}

inline void context_lifecycle(Fixture& f) {
  const zethus_backend_api& api = f.plugin.api();
  zethus_context_options opts{};
  opts.struct_size = sizeof opts;

  // Bad options are refused and leave *out cleared.
  {
    zethus_context* out = reinterpret_cast<zethus_context*>(std::uintptr_t{0x10});
    zethus_context_options negative = opts;
    negative.device_ordinal = -1;
    expect_status(ZC_CALL(api.context_create(&negative, &out, err_)), kInvalidArg, "context_create(ordinal -1)");
    ZT_CHECK(out == nullptr);
    zethus_context_options far_away = opts;
    far_away.device_ordinal = 4096;
    expect_status(ZC_CALL(api.context_create(&far_away, &out, err_)), kInvalidArg, "context_create(ordinal 4096)");
    ZT_CHECK(out == nullptr);
  }

  zethus_context* made = nullptr;
  expect_status(ZC_CALL(api.context_create(&opts, &made, err_)), kOk, "context_create");
  ZT_REQUIRE(made != nullptr);
  zethus_buffer buffer = 0;
  expect_status(ZC_CALL(api.buffer_alloc(made, 64, &buffer, err_)), kOk, "buffer_alloc");
  ZT_CHECK(buffer != 0);

  // Destroying frees what is still allocated, and the handle is dead afterwards.
  expect_status(ZC_CALL(api.context_destroy(made, err_)), kOk, "context_destroy");
  expect_status(ZC_CALL(api.context_destroy(made, err_)), kInvalidHandle, "context_destroy twice");
  expect_status(ZC_CALL(api.context_synchronize(made, err_)), kInvalidHandle, "context_synchronize after destroy");
  expect_status(ZC_CALL(api.buffer_free(made, buffer, err_)), kInvalidHandle, "buffer_free after destroy");

  // A context made afterwards does not revive the old handles, and a buffer of the old one is foreign to it.
  zethus_context* next = nullptr;
  expect_status(ZC_CALL(api.context_create(&opts, &next, err_)), kOk, "context_create again");
  ZT_REQUIRE(next != nullptr);
  ZT_CHECK(next != made);
  expect_status(ZC_CALL(api.context_synchronize(made, err_)), kInvalidHandle, "old context handle after a new context");
  expect_status(ZC_CALL(api.buffer_free(next, buffer, err_)), kInvalidHandle, "buffer of a destroyed context");
  expect_status(ZC_CALL(api.context_synchronize(next, err_)), kOk, "context_synchronize");
  expect_status(ZC_CALL(api.context_destroy(next, err_)), kOk, "context_destroy again");
}

inline void buffer_roundtrip(Fixture& f) {
  host::Context& ctx = f.ctx();
  std::vector<std::byte> data(1000);
  for (std::size_t i = 0; i < data.size(); ++i) data[i] = static_cast<std::byte>((i * 7 + 3) & 0xff);

  auto buffer = ctx.allocate(data.size());
  ZT_REQUIRE_OK(buffer);
  ZT_CHECK(buffer.value().raw() != 0);
  ZT_CHECK_EQ(buffer.value().size_bytes(), data.size());
  ZT_REQUIRE_OK(ctx.upload(buffer.value(), 0, data));
  std::vector<std::byte> back(data.size());
  ZT_REQUIRE_OK(ctx.download(buffer.value(), 0, back));
  ZT_CHECK(back == data);

  // A partial upload lands where it says and nowhere else.
  const std::vector<std::byte> patch(100, std::byte{0xAB});
  ZT_REQUIRE_OK(ctx.upload(buffer.value(), 450, patch));
  std::vector<std::byte> window(200);
  ZT_REQUIRE_OK(ctx.download(buffer.value(), 400, window));
  std::vector<std::byte> expected(data.begin() + 400, data.begin() + 600);
  std::fill(expected.begin() + 50, expected.begin() + 150, std::byte{0xAB});
  ZT_CHECK(window == expected);

  // Zero-sized transfers are fine anywhere in range, the end included.
  ZT_CHECK_OK(ctx.upload(buffer.value(), 1000, std::span<const std::byte>{}));
  ZT_CHECK_OK(ctx.download(buffer.value(), 1000, std::span<std::byte>{}));
  ZT_CHECK_OK(ctx.upload(buffer.value(), 0, std::span<const std::byte>{}));

  // A second buffer is distinct and independent.
  auto other = ctx.allocate(16);
  ZT_REQUIRE_OK(other);
  ZT_CHECK(other.value().raw() != buffer.value().raw());
  const std::vector<std::byte> sixteen(16, std::byte{0x11});
  ZT_REQUIRE_OK(ctx.upload(other.value(), 0, sixteen));
  std::vector<std::byte> again(data.size());
  ZT_REQUIRE_OK(ctx.download(buffer.value(), 0, again));
  ZT_CHECK(again[0] == data[0] && again[999] == data[999]);

  ZT_CHECK_ERR(ctx.allocate(0), Errc::InvalidArgument);  // a zero-sized buffer is rejected
  ZT_CHECK_OK(ctx.synchronize());
}

inline void buffer_bounds(Fixture& f) {
  host::Context& ctx = f.ctx();
  const zethus_backend_api& api = ctx.api();
  auto buffer = ctx.allocate(64);
  ZT_REQUIRE_OK(buffer);
  std::vector<std::byte> eight(8, std::byte{0x42});
  std::vector<std::byte> sink(8);

  ZT_CHECK_ERR(ctx.upload(buffer.value(), 57, eight), Errc::InvalidArgument);  // 57 + 8 > 64
  ZT_CHECK_OK(ctx.upload(buffer.value(), 56, eight));                         // exactly to the end
  ZT_CHECK_ERR(ctx.upload(buffer.value(), 65, std::span<const std::byte>{}), Errc::InvalidArgument);
  ZT_CHECK_ERR(ctx.download(buffer.value(), 57, sink), Errc::InvalidArgument);
  ZT_CHECK_OK(ctx.download(buffer.value(), 56, sink));
  ZT_CHECK(sink == eight);

  // An offset near 2^64 must not wrap back into range.
  const zethus_buffer raw = buffer.value().raw();
  zethus_context* c = ctx.raw();
  const std::uint64_t huge = std::numeric_limits<std::uint64_t>::max() - 3;
  expect_status(ZC_CALL(api.buffer_upload(c, raw, huge, eight.data(), 8, err_)), kInvalidArg, "buffer_upload(offset near 2^64)");
  expect_status(ZC_CALL(api.buffer_download(c, raw, huge, sink.data(), 8, err_)), kInvalidArg, "buffer_download(offset near 2^64)");
  expect_status(ZC_CALL(api.buffer_upload(c, raw, 8, eight.data(), huge, err_)), kInvalidArg, "buffer_upload(size near 2^64)");
  expect_status(ZC_CALL(api.buffer_download(c, raw, 8, sink.data(), huge, err_)), kInvalidArg, "buffer_download(size near 2^64)");

  // A null host pointer is refused when there is something to move.
  expect_status(ZC_CALL(api.buffer_upload(c, raw, 0, nullptr, 4, err_)), kInvalidArg, "buffer_upload(null source)");
  expect_status(ZC_CALL(api.buffer_download(c, raw, 0, nullptr, 4, err_)), kInvalidArg, "buffer_download(null destination)");
  expect_status(ZC_CALL(api.buffer_upload(c, raw, 0, nullptr, 0, err_)), kOk, "buffer_upload(null source, nothing to move)");

  // The refused calls changed nothing.
  std::vector<std::byte> whole(64);
  ZT_REQUIRE_OK(ctx.download(buffer.value(), 0, whole));
  ZT_CHECK(std::equal(eight.begin(), eight.end(), whole.begin() + 56));
}

inline void handle_misuse(Fixture& f) {
  host::Context& ctx = f.ctx();
  const zethus_backend_api& api = ctx.api();
  zethus_context* live = ctx.raw();
  std::byte scratch[8] = {};
  Spec s;
  finalize(s);
  const zethus_gemm_desc desc = to_desc(s);  // F32 4x4x4: 64 bytes per operand

  auto alloc = [&](std::uint64_t size) {
    zethus_buffer handle = 0;
    expect_status(ZC_CALL(api.buffer_alloc(live, size, &handle, err_)), kOk, "buffer_alloc");
    return handle;
  };

  const zethus_buffer h1 = alloc(64);
  ZT_REQUIRE(h1 != 0);
  expect_status(ZC_CALL(api.buffer_free(live, h1, err_)), kOk, "buffer_free");
  expect_status(ZC_CALL(api.buffer_free(live, h1, err_)), kInvalidHandle, "double free");
  expect_status(ZC_CALL(api.buffer_upload(live, h1, 0, scratch, 8, err_)), kInvalidHandle, "upload to a freed buffer");
  expect_status(ZC_CALL(api.buffer_download(live, h1, 0, scratch, 8, err_)), kInvalidHandle, "download from a freed buffer");

  // The storage may be reused; the old handle must stay dead and the new one must differ.
  const zethus_buffer h2 = alloc(64);
  ZT_REQUIRE(h2 != 0);
  ZT_CHECK(h2 != h1);
  expect_status(ZC_CALL(api.buffer_upload(live, h1, 0, scratch, 8, err_)), kInvalidHandle, "stale handle after reuse");
  expect_status(ZC_CALL(api.buffer_upload(live, h2, 0, scratch, 8, err_)), kOk, "fresh handle after reuse");

  // Zero is never a handle.
  expect_status(ZC_CALL(api.buffer_free(live, 0, err_)), kInvalidHandle, "buffer_free(0)");
  expect_status(ZC_CALL(api.buffer_upload(live, 0, 0, scratch, 8, err_)), kInvalidHandle, "buffer_upload(0)");
  expect_status(ZC_CALL(api.buffer_download(live, 0, 0, scratch, 8, err_)), kInvalidHandle, "buffer_download(0)");

  // A handle from another live context is foreign here, and using it here must not free or write it there.
  auto other = f.plugin.create_context(0);
  ZT_REQUIRE_OK(other);
  auto foreign = other.value().allocate(64);
  ZT_REQUIRE_OK(foreign);
  const zethus_buffer fh = foreign.value().raw();
  expect_status(ZC_CALL(api.buffer_upload(live, fh, 0, scratch, 8, err_)), kInvalidHandle, "upload with a foreign handle");
  expect_status(ZC_CALL(api.buffer_download(live, fh, 0, scratch, 8, err_)), kInvalidHandle, "download with a foreign handle");
  expect_status(ZC_CALL(api.buffer_free(live, fh, err_)), kInvalidHandle, "free with a foreign handle");
  const std::vector<std::byte> bytes(8, std::byte{0x33});
  ZT_CHECK_OK(other.value().upload(foreign.value(), 0, bytes));  // still alive and usable where it belongs

  // GEMM operands are resolved the same way, position by position.
  const zethus_buffer_ref good{h2, 0};
  const zethus_buffer_ref stale{h1, 0};
  const zethus_buffer_ref zero{0, 0};
  const zethus_buffer_ref wrong{fh, 0};
  auto run = [&](const zethus_buffer_ref* a, const zethus_buffer_ref* b, const zethus_buffer_ref* c) {
    return ZC_CALL(api.gemm_run(live, &desc, a, b, c, nullptr, err_));
  };
  expect_status(run(&stale, &good, &good), kInvalidHandle, "gemm_run(stale A)");
  expect_status(run(&good, &stale, &good), kInvalidHandle, "gemm_run(stale B)");
  expect_status(run(&good, &good, &stale), kInvalidHandle, "gemm_run(stale C)");
  expect_status(run(&zero, &good, &good), kInvalidHandle, "gemm_run(zero A)");
  expect_status(run(&wrong, &good, &good), kInvalidHandle, "gemm_run(foreign A)");
  expect_status(run(nullptr, &good, &good), kInvalidArg, "gemm_run(null A reference)");
  expect_status(run(&good, nullptr, &good), kInvalidArg, "gemm_run(null B reference)");
  expect_status(run(&good, &good, nullptr), kInvalidArg, "gemm_run(null C reference)");
  expect_status(ZC_CALL(api.gemm_run(live, nullptr, &good, &good, &good, nullptr, err_)), kInvalidArg, "gemm_run(null descriptor)");

  // The report is optional, and when it is there it has to be big enough.
  zethus_gemm_report report{};
  report.struct_size = sizeof report;
  const zethus_buffer h3 = alloc(64);
  const zethus_buffer h4 = alloc(64);
  const zethus_buffer_ref ra{h2, 0}, rb{h3, 0}, rc{h4, 0};
  expect_status(ZC_CALL(api.gemm_run(live, &desc, &ra, &rb, &rc, &report, err_)), kOk, "gemm_run with a report");
  ZT_CHECK(report.implementation[0] != '\0');
  ZT_CHECK_EQ(report.struct_size, sizeof(zethus_gemm_report));
  zethus_gemm_report tiny{};
  tiny.struct_size = 8;
  expect_status(ZC_CALL(api.gemm_run(live, &desc, &ra, &rb, &rc, &tiny, err_)), kInvalidArg, "gemm_run(report struct_size 8)");
  Oversized<zethus_gemm_report> roomy(24);
  expect_status(ZC_CALL(api.gemm_run(live, &desc, &ra, &rb, &rc, roomy.get(), err_)), kOk, "gemm_run(larger report)");
  ZT_CHECK(roomy.tail_intact());
}

inline void gemm_transposes(Fixture& f) {
  std::uint64_t seed = 40;
  for (const ListedCombo& lc : listed_combos(f)) {
    if (!suite_can_drive(lc.combo)) {
      complain_undrivable(lc);
      continue;
    }
    for (int mode = 0; mode < 4; ++mode) {
      Spec s = spec_for(lc.combo);
      s.impl = lc.impl;
      s.m = 9;
      s.n = 11;
      s.k = 13;
      s.ta = (mode & 2) != 0;
      s.tb = (mode & 1) != 0;
      s.seed = ++seed;
      typical_scalars(s);
      int8_friendly(s);
      check_spec(f, s, lc.impl.c_str());
    }
  }
}

inline void gemm_shapes(Fixture& f) {
  struct Shape {
    std::int64_t m, n, k;
  };
  const Shape shapes[] = {{1, 1, 1},   {1, 9, 5},    {9, 1, 5},    {9, 5, 1},    {2, 2, 2},    {3, 5, 7},   {16, 16, 16},
                          {17, 19, 23}, {31, 33, 35}, {64, 64, 64}, {65, 63, 129}, {130, 3, 9}, {3, 130, 9}};
  std::uint64_t seed = 100;
  for (const Shape& shape : shapes) {
    for (int mode = 0; mode < 4; ++mode) {
      Spec s;
      s.m = shape.m;
      s.n = shape.n;
      s.k = shape.k;
      s.ta = (mode & 2) != 0;
      s.tb = (mode & 1) != 0;
      s.seed = ++seed;
      check_spec(f, s);
    }
  }
}

inline void gemm_leading_dimensions(Fixture& f) {
  std::uint64_t seed = 200;
  for (std::int64_t pad : {1, 5, 32}) {
    for (int mode = 0; mode < 4; ++mode) {
      Spec s;
      s.m = 9;
      s.n = 11;
      s.k = 13;
      s.ta = (mode & 2) != 0;
      s.tb = (mode & 1) != 0;
      s.pad_ld = pad;
      s.tail = 3;
      s.seed = ++seed;
      check_spec(f, s);
    }
  }
}

inline void gemm_strided_batch(Fixture& f) {
  std::uint64_t seed = 300;
  for (std::int64_t batch : {2, 3, 5}) {
    for (std::int64_t pad_stride : {0, 7}) {
      for (int mode = 0; mode < 4; ++mode) {
        Spec s;
        s.m = 6;
        s.n = 5;
        s.k = 4;
        s.batch = batch;
        s.pad_stride = pad_stride;
        s.pad_ld = 2;
        s.ta = (mode & 2) != 0;
        s.tb = (mode & 1) != 0;
        s.seed = ++seed;
        check_spec(f, s);
      }
    }
  }
}

inline void gemm_alpha_beta(Fixture& f) {
  std::uint64_t seed = 400;
  for (double alpha : {1.0, 0.5, -2.0, 0.0}) {
    for (double beta : {0.0, 1.0, 0.5, -1.0, 2.0}) {
      Spec s;
      s.m = 7;
      s.n = 6;
      s.k = 5;
      s.alpha = alpha;
      s.beta = beta;
      s.seed = ++seed;
      check_spec(f, s);
    }
  }
}

inline void gemm_beta_zero_ignores_nan(Fixture& f) {
  std::uint64_t seed = 500;
  for (const ListedCombo& lc : listed_combos(f)) {
    if (!suite_can_drive(lc.combo)) {
      complain_undrivable(lc);
      continue;
    }
    if (is_int_type(dtype_of(lc.combo.c_type))) continue;  // integers have no NaN to ignore
    Spec s = spec_for(lc.combo);
    s.impl = lc.impl;
    s.m = 8;
    s.n = 7;
    s.k = 6;
    s.pad_ld = 1;
    s.poison_c = true;
    s.beta = 0.0;  // C is write-only: its NaNs are not read
    s.seed = ++seed;
    check_spec(f, s, lc.impl.c_str());

    // Control: with beta != 0 the NaNs are read and must show up, so the check above can fail.
    Spec control = s;
    control.beta = 1.0;
    check_spec(f, control, lc.impl.c_str());
  }
}

inline void gemm_buffer_offsets(Fixture& f) {
  std::uint64_t seed = 600;
  for (const ListedCombo& lc : listed_combos(f)) {
    if (!suite_can_drive(lc.combo)) {
      complain_undrivable(lc);
      continue;
    }
    Spec s = spec_for(lc.combo);
    s.impl = lc.impl;
    s.m = 5;
    s.n = 6;
    s.k = 7;
    s.a_off = 3;
    s.b_off = 5;
    s.c_off = 7;
    s.tail = 4;
    s.seed = ++seed;
    typical_scalars(s);
    int8_friendly(s);
    check_spec(f, s, lc.impl.c_str());
  }

  // An offset that is not a multiple of the element size is refused. A has room to spare, so the reason
  // is the alignment and not the size.
  Spec roomy;
  roomy.tail = 2;
  finalize(roomy);
  Staged st = stage(f, roomy);
  ZT_REQUIRE(st.error.empty());
  const zethus_gemm_desc desc = to_desc(roomy);
  ZT_CHECK_ERR(f.ctx().gemm(desc, {&*st.a, 1}, {&*st.b, 0}, {&*st.c, 0}), Errc::InvalidArgument);
}

inline void gemm_every_listed_combo(Fixture& f) {
  std::uint64_t seed = 700;
  for (const ListedCombo& lc : listed_combos(f)) {
    if (!suite_can_drive(lc.combo)) {
      complain_undrivable(lc);
      continue;
    }
    // The linear-layer layout (B transposed), padded leading dimensions.
    Spec s = spec_for(lc.combo);
    s.impl = lc.impl;
    s.m = 19;
    s.n = 23;
    s.k = 29;
    s.tb = true;
    s.pad_ld = 1;
    s.seed = ++seed;
    typical_scalars(s);
    int8_friendly(s);
    check_spec(f, s, lc.impl.c_str());

    // Batched, A transposed, offsets and a tail.
    Spec b = spec_for(lc.combo);
    b.impl = lc.impl;
    b.m = 7;
    b.n = 6;
    b.k = 5;
    b.batch = 3;
    b.pad_stride = 2;
    b.ta = true;
    b.a_off = 1;
    b.b_off = 2;
    b.c_off = 3;
    b.tail = 2;
    b.seed = ++seed;
    typical_scalars(b);
    int8_friendly(b);
    check_spec(f, b, lc.impl.c_str());
  }
}

inline void gemm_int8_exact(Fixture& f) {
  const zethus_gemm_type_combo int8_combo{ZETHUS_DTYPE_I8, ZETHUS_DTYPE_I8, ZETHUS_DTYPE_I32, ZETHUS_DTYPE_I32};
  std::uint64_t seed = 800;
  for (const host::GemmImplementation& impl : f.impls) {
    if (!lists_combo(impl, int8_combo)) continue;
    for (int mode = 0; mode < 4; ++mode) {
      Spec s = spec_for(int8_combo);
      s.impl = impl.name;
      s.m = 12;
      s.n = 8;
      s.k = 200;  // up to 200 * 128 * 128: far past int8 and 16 bits, well inside int32
      s.ta = (mode & 2) != 0;
      s.tb = (mode & 1) != 0;
      s.extremes = true;
      s.alpha = 2.0;
      s.beta = -1.0;
      s.seed = ++seed;
      check_spec(f, s, impl.name.c_str());
    }
  }
}

inline void gemm_selection(Fixture& f) {
  const host::GemmImplementation* first = first_listing(f, kF32Combo);
  ZT_REQUIRE(first != nullptr);  // every plugin offers float32
  std::uint32_t first_index = 0;
  for (std::size_t i = 0; i < f.impls.size(); ++i) {
    if (&f.impls[i] == first) first_index = static_cast<std::uint32_t>(i);
  }

  // Unnamed: the first listed implementation that does the problem, and the report says so.
  {
    Spec s;
    s.seed = 900;
    const RunOutcome r = run_spec(f, s);
    record_problems(s, problems(f.profile, s, r, first->name.c_str()));
    if (r.report.ok()) ZT_CHECK_EQ(r.report.value().implementation_index, first_index);
  }

  // Named: exactly that one runs, whichever position it has in the list.
  for (std::size_t i = 0; i < f.impls.size(); ++i) {
    if (!lists_combo(f.impls[i], kF32Combo)) continue;
    Spec s;
    s.impl = f.impls[i].name;
    s.seed = 901 + i;
    const RunOutcome r = run_spec(f, s);
    record_problems(s, problems(f.profile, s, r, f.impls[i].name.c_str()));
    if (r.report.ok()) ZT_CHECK_EQ(r.report.value().implementation_index, i);
  }

  // Named but not supporting the problem: UNSUPPORTED naming that implementation, nothing else runs and
  // C is not written.
  for (const host::GemmImplementation& impl : f.impls) {
    for (const zethus_gemm_type_combo& combo : offered_combos(f)) {
      if (lists_combo(impl, combo) || !suite_can_drive(combo)) continue;
      Spec s = spec_for(combo);
      finalize(s);
      zethus_gemm_desc d = to_desc(s);
      d.implementation = impl.name.c_str();
      expect_rejected(f, s, d, Errc::Unsupported, ("named " + impl.name + " without its combination").c_str(), impl.name.c_str());
    }
  }

  // Unknown name: NOT_FOUND, C is not written.
  {
    Spec s;
    finalize(s);
    zethus_gemm_desc d = to_desc(s);
    d.implementation = "no_such_implementation";
    expect_rejected(f, s, d, Errc::NotFound, "unknown name", "no_such_implementation");
  }
}

inline void gemm_run_rejects_invalid(Fixture& f) {
  Spec s;
  s.m = 4;
  s.n = 5;
  s.k = 6;
  finalize(s);
  const zethus_gemm_desc good = to_desc(s);
  using D = zethus_gemm_desc;
  auto reject = [&](const char* what, auto mutate, Errc code) {
    zethus_gemm_desc d = good;
    mutate(d);
    expect_rejected(f, s, d, code, what);
  };
  reject("m = 0", [](D& d) { d.m = 0; }, Errc::InvalidArgument);
  reject("reserved flags", [](D& d) { d.flags = 1; }, Errc::InvalidArgument);
  reject("trans_a = 2", [](D& d) { d.trans_a = 2; }, Errc::InvalidArgument);
  reject("lda < k", [](D& d) { d.lda = 5; }, Errc::InvalidArgument);
  reject("ldc < n", [](D& d) { d.ldc = 4; }, Errc::InvalidArgument);
  reject("unknown dtype", [](D& d) { d.a_type = 99; }, Errc::InvalidArgument);
  reject("NaN alpha", [](D& d) { d.alpha = std::numeric_limits<double>::quiet_NaN(); }, Errc::InvalidArgument);
  reject("struct_size below the 1.0 layout", [](D& d) { d.struct_size = 16; }, Errc::InvalidArgument);
  reject("float8 inputs", [](D& d) {
    d.a_type = ZETHUS_DTYPE_F8_E4M3;
    d.b_type = ZETHUS_DTYPE_F8_E4M3;
    d.c_type = ZETHUS_DTYPE_F16;
    d.compute_type = ZETHUS_DTYPE_F32;
  }, Errc::Unsupported);
}

inline void gemm_operand_bounds(Fixture& f) {
  host::Context& ctx = f.ctx();
  const zethus_backend_api& api = ctx.api();
  Spec s;
  s.m = 4;
  s.n = 5;
  s.k = 6;
  finalize(s);  // F32, no padding
  const zethus_gemm_desc desc = to_desc(s);
  const std::uint64_t a_bytes = 4 * 6 * 4;  // 96
  const std::uint64_t b_bytes = 6 * 5 * 4;  // 120
  const std::uint64_t c_bytes = 4 * 5 * 4;  // 80

  auto zeroed = [&](std::uint64_t bytes) {
    auto buffer = ctx.allocate(bytes);
    ZT_REQUIRE_OK(buffer);
    const std::vector<std::byte> zeros(bytes, std::byte{0});
    ZT_REQUIRE_OK(ctx.upload(buffer.value(), 0, zeros));
    return std::move(buffer).value();
  };

  // Exactly enough room is enough.
  {
    host::Buffer a = zeroed(a_bytes);
    host::Buffer b = zeroed(b_bytes);
    host::Buffer c = zeroed(c_bytes);
    ZT_CHECK_OK(ctx.gemm(desc, {&a, 0}, {&b, 0}, {&c, 0}));
  }

  // Anything less, or an offset that pushes the extent past the end, is refused and C is not written.
  auto expect_refused = [&](const char* what, std::uint64_t a_size, std::uint64_t a_off, std::uint64_t b_size,
                            std::uint64_t b_off, std::uint64_t c_size, std::uint64_t c_off) {
    host::Buffer a = zeroed(a_size);
    host::Buffer b = zeroed(b_size);
    host::Buffer c = zeroed(c_size);
    const std::vector<std::byte> pattern(c_size, std::byte{0x5A});
    ZT_REQUIRE_OK(ctx.upload(c, 0, pattern));
    const auto r = ctx.gemm(desc, {&a, a_off}, {&b, b_off}, {&c, c_off});
    if (r.ok() || r.error().code != Errc::InvalidArgument) {
      ::zt::record_failure(__FILE__, __LINE__, strf("%s: expected INVALID_ARGUMENT, got %s", what, ::zt::error_text(r).c_str()));
    }
    std::vector<std::byte> after(c_size);
    ZT_REQUIRE_OK(ctx.download(c, 0, after));
    if (after != pattern) ::zt::record_failure(__FILE__, __LINE__, std::string(what) + ": C was written");
  };
  expect_refused("A one byte short", a_bytes - 1, 0, b_bytes, 0, c_bytes, 0);
  expect_refused("B one byte short", a_bytes, 0, b_bytes - 1, 0, c_bytes, 0);
  expect_refused("C one byte short", a_bytes, 0, b_bytes, 0, c_bytes - 1, 0);
  expect_refused("A offset past the end", a_bytes + 4, 8, b_bytes, 0, c_bytes, 0);
  expect_refused("B offset past the end", a_bytes, 0, b_bytes + 4, 8, c_bytes, 0);
  expect_refused("C offset past the end", a_bytes, 0, b_bytes, 0, c_bytes + 4, 8);
  expect_refused("A offset not a multiple of the element size", a_bytes + 4, 2, b_bytes, 0, c_bytes, 0);
  expect_refused("C offset not a multiple of the element size", a_bytes, 0, b_bytes, 0, c_bytes + 4, 1);

  // An offset inside the buffer works.
  {
    host::Buffer a = zeroed(a_bytes + 4);
    host::Buffer b = zeroed(b_bytes);
    host::Buffer c = zeroed(c_bytes);
    ZT_CHECK_OK(ctx.gemm(desc, {&a, 4}, {&b, 0}, {&c, 0}));
  }

  // Padding between rows is part of the extent: (rows - 1) * ld + cols elements, not rows * cols.
  {
    Spec p = s;
    p.pad_ld = 3;
    finalize(p);
    const zethus_gemm_desc pd = to_desc(p);
    const std::uint64_t pa = matrix_elements(p.m, p.k, p.lda, 1, 0) * 4;
    const std::uint64_t pb = matrix_elements(p.k, p.n, p.ldb, 1, 0) * 4;
    const std::uint64_t pc = matrix_elements(p.m, p.n, p.ldc, 1, 0) * 4;
    {
      host::Buffer a = zeroed(pa);
      host::Buffer b = zeroed(pb);
      host::Buffer c = zeroed(pc);
      ZT_CHECK_OK(ctx.gemm(pd, {&a, 0}, {&b, 0}, {&c, 0}));
    }
    {
      host::Buffer a = zeroed(pa - 1);
      host::Buffer b = zeroed(pb);
      host::Buffer c = zeroed(pc);
      ZT_CHECK_ERR(ctx.gemm(pd, {&a, 0}, {&b, 0}, {&c, 0}), Errc::InvalidArgument);
    }
    {
      host::Buffer a = zeroed(pa);
      host::Buffer b = zeroed(pb);
      host::Buffer c = zeroed(pc - 1);
      ZT_CHECK_ERR(ctx.gemm(pd, {&a, 0}, {&b, 0}, {&c, 0}), Errc::InvalidArgument);
    }
  }

  // Operands may share one buffer when C overlaps neither input; C against an input is refused.
  {
    host::Buffer buf = zeroed(600);
    ZT_CHECK_OK(ctx.gemm(desc, {&buf, 0}, {&buf, 96}, {&buf, 216}));  // A | B | C back to back
    ZT_CHECK_OK(ctx.gemm(desc, {&buf, 80}, {&buf, 176}, {&buf, 0}));  // C | A | B: C ends where A begins
    ZT_CHECK_OK(ctx.gemm(desc, {&buf, 0}, {&buf, 0}, {&buf, 216}));   // inputs may overlap each other
    ZT_CHECK_ERR_MSG(ctx.gemm(desc, {&buf, 0}, {&buf, 300}, {&buf, 0}), Errc::InvalidArgument, "overlap");   // C is A
    ZT_CHECK_ERR_MSG(ctx.gemm(desc, {&buf, 0}, {&buf, 300}, {&buf, 48}), Errc::InvalidArgument, "overlap");  // C inside A
    ZT_CHECK_ERR_MSG(ctx.gemm(desc, {&buf, 0}, {&buf, 300}, {&buf, 92}), Errc::InvalidArgument, "overlap");  // by one element
    ZT_CHECK_ERR_MSG(ctx.gemm(desc, {&buf, 0}, {&buf, 96}, {&buf, 212}), Errc::InvalidArgument, "overlap"); // C into B's tail
    ZT_CHECK_ERR_MSG(ctx.gemm(desc, {&buf, 300}, {&buf, 0}, {&buf, 0}), Errc::InvalidArgument, "overlap");  // C is B
  }

  // A missing buffer reference is an argument error, a zero handle a handle error.
  host::Buffer a = zeroed(a_bytes);
  host::Buffer b = zeroed(b_bytes);
  host::Buffer c = zeroed(c_bytes);
  const zethus_buffer_ref ra{a.raw(), 0}, rb{b.raw(), 0}, rc{c.raw(), 0};
  expect_status(ZC_CALL(api.gemm_run(ctx.raw(), &desc, &ra, &rb, &rc, nullptr, err_)), kOk, "gemm_run(exact)");
  const zethus_buffer_ref none{0, 0};
  expect_status(ZC_CALL(api.gemm_run(ctx.raw(), &desc, &none, &rb, &rc, nullptr, err_)), kInvalidHandle, "gemm_run(handle 0)");
}

inline void gemm_concurrent_contexts(Fixture& f) {
  // Different contexts may be used from different threads at the same time. Fixtures are made here, on
  // the test's thread; the workers use run_spec and problems, which touch no shared state.
  constexpr int kThreads = 4;
  constexpr int kRounds = 6;
  std::vector<Fixture> fixtures;
  fixtures.reserve(kThreads);
  for (int i = 0; i < kThreads; ++i) fixtures.push_back(Fixture::make(f.plugin, true));

  std::vector<std::vector<std::string>> reports(kThreads);
  std::vector<std::thread> workers;
  workers.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&fixtures, &reports, t] {
      try {
        for (int round = 0; round < kRounds; ++round) {
          Spec s;
          s.m = 12 + t;
          s.n = 9 + round;
          s.k = 17;
          s.ta = (round & 1) != 0;
          s.tb = (round & 2) != 0;
          s.pad_ld = round % 3;
          s.batch = 1 + (round % 2);
          s.seed = static_cast<std::uint64_t>(1000 + 100 * t + round);
          const RunOutcome r = run_spec(fixtures[static_cast<std::size_t>(t)], s);
          for (const std::string& line : problems(fixtures[static_cast<std::size_t>(t)].profile, s, r)) {
            reports[static_cast<std::size_t>(t)].push_back(line + "  [" + describe(s) + "]");
          }
        }
      } catch (const std::exception& e) {
        reports[static_cast<std::size_t>(t)].push_back(std::string("exception in worker: ") + e.what());
      }
    });
  }
  for (std::thread& w : workers) w.join();
  for (const auto& lines : reports) {
    for (const std::string& line : lines) ::zt::record_failure(__FILE__, __LINE__, line);
  }
}

// ----------------------------------------------------------------------------------------- the lists

// Cases that need nothing but the loaded plugin.
#define ZT_CONFORMANCE_STATIC_CASES(X) \
  X(describe_and_implementations)      \
  X(entry_point_rules)                 \
  X(error_record_rules)                \
  X(struct_size_rules)                 \
  X(gemm_invalid_descriptors)          \
  X(implementation_selection)          \
  X(unsupported_combinations)          \
  X(handles_without_a_context)

// Static cases for plugins whose vendor interface takes 32-bit dimensions.
#define ZT_CONFORMANCE_INT32_CASES(X) X(gemm_oversized_dimensions)

// Cases that create a context and run work.
#define ZT_CONFORMANCE_DEVICE_CASES(X) \
  X(context_info_values)               \
  X(context_lifecycle)                 \
  X(buffer_roundtrip)                  \
  X(buffer_bounds)                     \
  X(handle_misuse)                     \
  X(gemm_transposes)                   \
  X(gemm_shapes)                       \
  X(gemm_leading_dimensions)           \
  X(gemm_strided_batch)                \
  X(gemm_alpha_beta)                   \
  X(gemm_beta_zero_ignores_nan)        \
  X(gemm_buffer_offsets)               \
  X(gemm_every_listed_combo)           \
  X(gemm_int8_exact)                   \
  X(gemm_selection)                    \
  X(gemm_run_rejects_invalid)          \
  X(gemm_operand_bounds)               \
  X(gemm_concurrent_contexts)

}  // namespace zethus::conformance
