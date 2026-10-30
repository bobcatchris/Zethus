// The HIP plugin's static surface: what it says about itself and what it accepts or refuses, all of it
// answered without a GPU and without a vendor library.
//
// This binary can never reach a GPU, on purpose. Before the plugin is loaded it points the plugin's vendor
// search path at an empty directory and clears HIP_PATH / ROCM_PATH, so a context_create that slipped into
// a test would fail with NOT_FOUND instead of waking the device. It also checks, after every test, that no
// HIP runtime, rocBLAS or hipBLAS module is mapped into the process: the plugin must be inspectable on a
// machine whose GPU is busy or whose ROCm install is absent.
//
// The device half of the conformance suite is hip_gpu_test, which needs the GPU lease.
#include <cstdlib>
#include <filesystem>
#include <iterator>
#include <string>
#include <system_error>

#include "async_upload_conformance.hpp"
#include "gemm_conformance_cases.hpp"
#include "ops_conformance.hpp"
#include "vendor_modules.hpp"
#include "zethus/runtime/paths.hpp"

using namespace zethus;
using namespace zethus::conformance;

namespace {

void set_environment(const char* name, const std::string& value) {
#if defined(_WIN32)
  // An empty string removes the variable.
  (void)_putenv_s(name, value.c_str());
#else
  if (value.empty()) {
    (void)unsetenv(name);
  } else {
    (void)setenv(name, value.c_str(), 1);
  }
#endif
}

std::filesystem::path empty_vendor_directory() {
  return std::filesystem::path(ZETHUS_TEST_SCRATCH_DIR) / "hip_static_no_vendor";
}

// Runs before main(), so before the plugin is loaded and reads its environment.
[[maybe_unused]] const bool kVendorSearchPinned = [] {
  std::error_code ec;
  std::filesystem::create_directories(empty_vendor_directory(), ec);
  set_environment("ZETHUS_BACKEND_DLL_DIRS", path_to_utf8(empty_vendor_directory()));
  set_environment("HIP_PATH", "");
  set_environment("ROCM_PATH", "");
  return true;
}();

host::Plugin hip_plugin() {
  static const Result<host::Plugin> loaded = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "hip"));
  ZT_REQUIRE_OK(loaded);
  return loaded.value();
}

using ::zt::expect_no_vendor_module;  // no HIP, rocBLAS, hipBLAS (or NVIDIA) module may be mapped

constexpr zethus_gemm_type_combo kExpectedCombos[] = {
    {ZETHUS_DTYPE_F32, ZETHUS_DTYPE_F32, ZETHUS_DTYPE_F32, ZETHUS_DTYPE_F32},
    {ZETHUS_DTYPE_F64, ZETHUS_DTYPE_F64, ZETHUS_DTYPE_F64, ZETHUS_DTYPE_F64},
    {ZETHUS_DTYPE_F16, ZETHUS_DTYPE_F16, ZETHUS_DTYPE_F16, ZETHUS_DTYPE_F32},
    {ZETHUS_DTYPE_F16, ZETHUS_DTYPE_F16, ZETHUS_DTYPE_F32, ZETHUS_DTYPE_F32},
    {ZETHUS_DTYPE_BF16, ZETHUS_DTYPE_BF16, ZETHUS_DTYPE_BF16, ZETHUS_DTYPE_F32},
    {ZETHUS_DTYPE_BF16, ZETHUS_DTYPE_BF16, ZETHUS_DTYPE_F32, ZETHUS_DTYPE_F32},
    {ZETHUS_DTYPE_I8, ZETHUS_DTYPE_I8, ZETHUS_DTYPE_I32, ZETHUS_DTYPE_I32},
};

}  // namespace

// ---------------------------------------------------------------------------------------- the shared suite

#define ZT_HIP_STATIC_CASE(name)                                                                    \
  ZT_TEST(hip_static, name) {                                                                       \
    ::zethus::conformance::Fixture f = ::zethus::conformance::Fixture::make(hip_plugin(), false);   \
    ::zethus::conformance::name(f);                                                                 \
    expect_no_vendor_module();                                                                      \
  }
ZT_CONFORMANCE_STATIC_CASES(ZT_HIP_STATIC_CASE)
ZT_CONFORMANCE_INT32_CASES(ZT_HIP_STATIC_CASE)

// The ABI 1.1 operations: the shared static rules (what a descriptor must say to be accepted, refused or
// unsupported, and that a dead context is an InvalidHandle), none of it needing a device.
ZT_CONFORMANCE_OP_STATIC_CASES(ZT_HIP_STATIC_CASE)

// ABI 1.10: the table carries the three upload entries (the rules around them need a context: hip_gpu_test).
ZT_CONFORMANCE_ASYNC_STATIC_CASES(ZT_HIP_STATIC_CASE)

// What this plugin's kernels cover, answered statically: float32 and bfloat16 storage for activations and for
// vectors, in every combination, for every operation. Float16 is not implemented and is refused by name, never
// converted; a request beyond 32-bit indexing is refused, never split.
ZT_TEST(hip_ops, float32_and_bfloat16_are_accepted_in_every_combination) {
  ::zethus::conformance::Fixture f = ::zethus::conformance::Fixture::make(hip_plugin(), false);
  for (const zethus_op_kind kind : ::zethus::conformance::op_detail::kAllKinds) {
    for (const DType act : {DType::F32, DType::BF16}) {
      for (const DType aux : {DType::F32, DType::BF16}) {
        zethus_op_desc d = ::zethus::conformance::op_detail::valid_desc(kind);
        d.dtype = static_cast<zethus_dtype>(act);
        if (d.aux_dtype != 0) d.aux_dtype = static_cast<zethus_dtype>(aux);
        ::zethus::conformance::op_detail::expect_check(f, d, kOk, ::zethus::conformance::op_label(kind));
      }
    }
  }
  expect_no_vendor_module();
}

ZT_TEST(hip_ops, float16_is_not_implemented_and_is_never_converted) {
  ::zethus::conformance::Fixture f = ::zethus::conformance::Fixture::make(hip_plugin(), false);
  const zethus_dtype f16 = static_cast<zethus_dtype>(DType::F16);
  for (const zethus_op_kind kind : ::zethus::conformance::op_detail::kAllKinds) {
    zethus_op_desc d = ::zethus::conformance::op_detail::valid_desc(kind);
    d.dtype = f16;
    ::zethus::conformance::op_detail::expect_check(f, d, kUnsupportedStatus, ::zethus::conformance::op_label(kind), "F16");
    d = ::zethus::conformance::op_detail::valid_desc(kind);
    if (d.aux_dtype != 0) {
      d.aux_dtype = f16;
      ::zethus::conformance::op_detail::expect_check(f, d, kUnsupportedStatus, ::zethus::conformance::op_label(kind), "F16");
    }
  }
  expect_no_vendor_module();
}

ZT_TEST(hip_ops, a_tensor_beyond_32_bit_indexing_is_refused_not_split) {
  ::zethus::conformance::Fixture f = ::zethus::conformance::Fixture::make(hip_plugin(), false);
  constexpr std::int64_t kMost = 0x7fffffff;  // 2^31 - 1 elements, the most a kernel indexes
  zethus_op_desc d = ::zethus::conformance::op_detail::valid_desc(ZETHUS_OP_GELU_TANH);
  d.rows = 1;
  d.cols = kMost;
  ::zethus::conformance::op_detail::expect_check(f, d, kOk, "GELU_TANH on 2^31 - 1 elements");
  d.cols = kMost + 1;
  ::zethus::conformance::op_detail::expect_check(f, d, kUnsupportedStatus, "GELU_TANH on 2^31 elements", "32 bits");
  // The limit is on the largest tensor of the operation, not on the one the descriptor names.
  d = ::zethus::conformance::op_detail::valid_desc(ZETHUS_OP_HEADS_SPLIT);
  d.rows = 1 << 16;
  d.heads = 1 << 8;
  d.head_dim = 1 << 8;  // x is 2^32 elements
  ::zethus::conformance::op_detail::expect_check(f, d, kUnsupportedStatus, "HEADS_SPLIT on 2^32 elements", "32 bits");
  expect_no_vendor_module();
}

// ------------------------------------------------------------------------------------------ the plugin itself

ZT_TEST(hip_backend, describes_itself_as_the_amd_device_backend) {
  const auto d = hip_plugin().describe();
  ZT_REQUIRE_OK(d);
  ZT_CHECK_EQ(d.value().name, std::string("hip"));
  ZT_CHECK_EQ(d.value().vendor, std::string("amd"));
  ZT_CHECK(d.value().device);
  ZT_CHECK(!d.value().version.empty());
  // The versions it was built against, read from the headers; no vendor library is asked.
  ZT_CHECK(d.value().build_libraries.find("hip ") != std::string::npos);
  ZT_CHECK(d.value().build_libraries.find("rocblas ") != std::string::npos);
  ZT_CHECK(d.value().build_libraries.find("hipblas ") != std::string::npos);
  expect_no_vendor_module();
}

ZT_TEST(hip_backend, lists_rocblas_then_hipblas_with_the_same_seven_combinations) {
  const auto impls = hip_plugin().gemm_implementations();
  ZT_REQUIRE_OK(impls);
  ZT_REQUIRE_EQ(impls.value().size(), 2u);  // an unnamed request takes the first, so the order is part of the contract
  ZT_CHECK_EQ(impls.value()[0].name, std::string("rocblas_gemm_ex"));
  ZT_CHECK_EQ(impls.value()[0].library, std::string("rocblas"));
  ZT_CHECK_EQ(impls.value()[1].name, std::string("hipblas_gemm_ex"));
  ZT_CHECK_EQ(impls.value()[1].library, std::string("hipblas"));
  for (const host::GemmImplementation& impl : impls.value()) {
    ZT_CHECK(impl.strided_batch);
    ZT_CHECK_EQ(impl.combos.size(), std::size(kExpectedCombos));
    for (const zethus_gemm_type_combo& want : kExpectedCombos) ZT_CHECK(lists_combo(impl, want));
  }
  expect_no_vendor_module();
}

ZT_TEST(hip_backend, a_context_without_a_runtime_is_a_clean_error) {
  // The search path is pinned at an empty directory (see the top of this file). The failure names what was
  // wanted and where it looked, and repeating the call neither crashes nor caches the failure.
  const host::Plugin plugin = hip_plugin();
  for (int attempt = 0; attempt < 3; ++attempt) {
    const auto ctx = plugin.create_context(0);
    ZT_REQUIRE(!ctx.ok());
    ZT_CHECK_EQ(ctx.error().code, Errc::NotFound);
    ZT_CHECK(ctx.error().message.find("amdhip64") != std::string::npos);
    ZT_CHECK(ctx.error().message.find("hip_static_no_vendor") != std::string::npos);
    expect_no_vendor_module();
  }
}

ZT_TEST(hip_backend, a_bad_ordinal_is_rejected_before_any_vendor_call) {
  // Negative ordinals never reach the runtime: the ABI layer refuses them.
  const host::Plugin plugin = hip_plugin();
  const auto ctx = plugin.create_context(-1);
  ZT_REQUIRE(!ctx.ok());
  ZT_CHECK_EQ(ctx.error().code, Errc::InvalidArgument);
  expect_no_vendor_module();
}
