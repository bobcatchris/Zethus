// The CUDA plugin's static surface: what it says about itself and what it accepts or refuses, all of it
// answered without a GPU and without a vendor library.
//
// Two builds feed this test. Against NVIDIA's headers (the build that can run on a CUDA machine) a context
// without an installed runtime is a clean NOT_FOUND. Against the in-tree stub headers (ZETHUS_CUDA_STUB_HEADERS,
// the windows-msvc-cuda-syntax preset, for a machine with no toolkit) the plugin refuses to create a context at
// all and says why. Everything else is the same: the description, the implementation list and the static half
// of the conformance suite.
//
// Like the HIP static test, this binary can never reach a GPU, on purpose. Before the plugin is loaded it points
// the plugin's vendor search path at an empty directory and clears CUDA_PATH / CUDA_HOME, and after every test
// it checks that no CUDA runtime or cuBLAS module is mapped into the process.
//
// The device half of the conformance suite is cuda_gpu_test, which needs a real toolkit and the GPU lease.
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <system_error>

#if defined(_WIN32)
#include <windows.h>
#endif

#include "gemm_conformance_cases.hpp"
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
  return std::filesystem::path(ZETHUS_TEST_SCRATCH_DIR) / "cuda_static_no_vendor";
}

// Runs before main(), so before the plugin is loaded and reads its environment.
[[maybe_unused]] const bool kVendorSearchPinned = [] {
  std::error_code ec;
  std::filesystem::create_directories(empty_vendor_directory(), ec);
  set_environment("ZETHUS_BACKEND_DLL_DIRS", path_to_utf8(empty_vendor_directory()));
  set_environment("CUDA_PATH", "");
  set_environment("CUDA_HOME", "");
  return true;
}();

host::Plugin cuda_plugin() {
  static const Result<host::Plugin> loaded = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "cuda"));
  ZT_REQUIRE_OK(loaded);
  return loaded.value();
}

// The name of a vendor module mapped into this process, or an empty string.
std::string loaded_vendor_module() {
#if defined(_WIN32)
  for (const wchar_t* name : {L"cudart64_13.dll", L"cudart64_12.dll", L"cudart64_110.dll", L"cublas64_13.dll",
                              L"cublas64_12.dll", L"cublas64_11.dll", L"nvcuda.dll"}) {
    if (GetModuleHandleW(name) != nullptr) {
      std::string narrow;
      for (const wchar_t* c = name; *c != L'\0'; ++c) narrow.push_back(static_cast<char>(*c));  // ASCII names
      return narrow;
    }
  }
  return {};
#else
  std::ifstream maps("/proc/self/maps");
  std::string line;
  while (std::getline(maps, line)) {
    for (const char* needle : {"libcudart", "libcublas", "libcuda.so"}) {
      if (line.find(needle) != std::string::npos) return needle;
    }
  }
  return {};
#endif
}

void expect_no_vendor_module() {
  const std::string module = loaded_vendor_module();
  ZT_CHECK(module.empty());
  if (!module.empty()) ::zt::record_failure(__FILE__, __LINE__, "the vendor module " + module + " is loaded in this process");
}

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

#define ZT_CUDA_STATIC_CASE(name)                                                                   \
  ZT_TEST(cuda_static, name) {                                                                      \
    ::zethus::conformance::Fixture f = ::zethus::conformance::Fixture::make(cuda_plugin(), false);  \
    ::zethus::conformance::name(f);                                                                 \
    expect_no_vendor_module();                                                                      \
  }
ZT_CONFORMANCE_STATIC_CASES(ZT_CUDA_STATIC_CASE)
ZT_CONFORMANCE_INT32_CASES(ZT_CUDA_STATIC_CASE)

// ------------------------------------------------------------------------------------------ the plugin itself

ZT_TEST(cuda_backend, describes_itself_as_the_nvidia_device_backend) {
  const auto d = cuda_plugin().describe();
  ZT_REQUIRE_OK(d);
  ZT_CHECK_EQ(d.value().name, std::string("cuda"));
  ZT_CHECK_EQ(d.value().vendor, std::string("nvidia"));
  ZT_CHECK(d.value().device);
  ZT_CHECK(!d.value().version.empty());
#if defined(ZETHUS_CUDA_STUB_HEADERS)
  // A stub build says so in the one place a person looks, instead of reporting a toolkit it never saw.
  ZT_CHECK(d.value().build_libraries.find("stub headers") != std::string::npos);
#else
  ZT_CHECK(d.value().build_libraries.find("cuda ") != std::string::npos);
  ZT_CHECK(d.value().build_libraries.find("cublas ") != std::string::npos);
#endif
  expect_no_vendor_module();
}

ZT_TEST(cuda_backend, lists_cublas_with_the_seven_combinations) {
  const auto impls = cuda_plugin().gemm_implementations();
  ZT_REQUIRE_OK(impls);
  ZT_REQUIRE_EQ(impls.value().size(), 1u);
  ZT_CHECK_EQ(impls.value()[0].name, std::string("cublas_gemm_ex"));
  ZT_CHECK_EQ(impls.value()[0].library, std::string("cublas"));
  ZT_CHECK(impls.value()[0].strided_batch);
  ZT_CHECK_EQ(impls.value()[0].combos.size(), std::size(kExpectedCombos));
  for (const zethus_gemm_type_combo& want : kExpectedCombos) ZT_CHECK(lists_combo(impls.value()[0], want));
  expect_no_vendor_module();
}

ZT_TEST(cuda_backend, a_context_without_a_usable_runtime_is_a_clean_error) {
  const host::Plugin plugin = cuda_plugin();
  for (int attempt = 0; attempt < 3; ++attempt) {
    const auto ctx = plugin.create_context(0);
    ZT_REQUIRE(!ctx.ok());
#if defined(ZETHUS_CUDA_STUB_HEADERS)
    // The stub build never tries a vendor library; it says what it is.
    ZT_CHECK_EQ(ctx.error().code, Errc::Unsupported);
    ZT_CHECK(ctx.error().message.find("stub headers") != std::string::npos);
#else
    // The search path is pinned at an empty directory: the failure names what was wanted and where it
    // looked, and repeating the call neither crashes nor caches the failure.
    ZT_CHECK_EQ(ctx.error().code, Errc::NotFound);
    ZT_CHECK(ctx.error().message.find("cudart") != std::string::npos);
    ZT_CHECK(ctx.error().message.find("cuda_static_no_vendor") != std::string::npos);
#endif
    expect_no_vendor_module();
  }
}

ZT_TEST(cuda_backend, a_bad_ordinal_is_rejected_before_any_vendor_call) {
  const host::Plugin plugin = cuda_plugin();
  const auto ctx = plugin.create_context(-1);
  ZT_REQUIRE(!ctx.ok());
  ZT_CHECK_EQ(ctx.error().code, Errc::InvalidArgument);
  expect_no_vendor_module();
}
