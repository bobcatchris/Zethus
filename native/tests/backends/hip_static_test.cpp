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

// The plugin carries the ABI 1.1 operation entries but implements no operation yet (the kernels are a later
// milestone), and it says so: a well-formed descriptor is Unsupported with a message that names the reason, a
// malformed one is still InvalidArgument, and a dead context is still an InvalidHandle. The full static rules
// (ZT_CONFORMANCE_OP_STATIC_CASES) replace this test the day the plugin runs operations.
ZT_TEST(hip_ops, an_operation_is_unsupported_not_unspecified) {
  ::zethus::conformance::Fixture f = ::zethus::conformance::Fixture::make(hip_plugin(), false);
  ZT_CHECK(f.plugin.api().op_check != nullptr);
  ZT_CHECK(f.plugin.api().op_run != nullptr);
  for (const zethus_op_kind kind : ::zethus::conformance::op_detail::kAllKinds) {
    ::zethus::conformance::op_detail::expect_check(f, ::zethus::conformance::op_detail::valid_desc(kind), kUnsupportedStatus,
                                                   ::zethus::conformance::op_label(kind), "no operations");
  }
  zethus_op_desc bad = ::zethus::conformance::op_detail::valid_desc(ZETHUS_OP_GELU_TANH);
  bad.rows = 0;
  ::zethus::conformance::op_detail::expect_check(f, bad, kInvalidArg, "a malformed descriptor", "rows");
  ::zethus::conformance::op_run_without_a_context(f);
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
