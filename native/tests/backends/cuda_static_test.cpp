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
  return std::filesystem::path(ZETHUS_TEST_SCRATCH_DIR) / "cuda_static_no_vendor";
}

// Runs before main(), so before the plugin is loaded and reads its environment.
[[maybe_unused]] const bool kVendorSearchPinned = [] {
  std::error_code ec;
  std::filesystem::create_directories(empty_vendor_directory(), ec);
  set_environment("ZETHUS_BACKEND_DLL_DIRS", path_to_utf8(empty_vendor_directory()));
  set_environment("CUDA_PATH", "");
  set_environment("CUDA_HOME", "");
  // On Linux the plugin also tries /usr/local/cuda/lib64. Without this a machine that has a toolkit there finds
  // a runtime, creates a real context on its GPU and fails the "no usable runtime" case and the leak check after it.
  set_environment("ZETHUS_BACKEND_NO_CONVENTIONAL_DIRS", "1");
  return true;
}();

host::Plugin cuda_plugin() {
  static const Result<host::Plugin> loaded = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "cuda"));
  ZT_REQUIRE_OK(loaded);
  return loaded.value();
}

using ::zt::expect_no_vendor_module;  // no CUDA runtime, cuBLAS or driver module (nor any AMD one) may be mapped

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

// The ABI operations: the shared static rules (what a descriptor must say to be accepted, refused or unsupported, and that a dead
// context is an InvalidHandle), none of it needing a device.
ZT_CONFORMANCE_OP_STATIC_CASES(ZT_CUDA_STATIC_CASE)

// ABI 1.10: the table carries the three upload entries (the rules around them need a context: cuda_gpu_test).
ZT_CONFORMANCE_ASYNC_STATIC_CASES(ZT_CUDA_STATIC_CASE)

// ---------------------------------------------------------------------------------------------- what the kernels cover

// Answered statically: float32 and bfloat16 storage for activations and for vectors, in every combination, for every operation the
// plugin answers. Float16 is not implemented and is refused by name, never converted; a request beyond 32-bit indexing is refused,
// never split. (The same three checks the HIP plugin's static test makes.)
ZT_TEST(cuda_ops, float32_and_bfloat16_are_accepted_in_every_combination) {
  ::zethus::conformance::Fixture f = ::zethus::conformance::Fixture::make(cuda_plugin(), false);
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

ZT_TEST(cuda_ops, float16_is_not_implemented_and_is_never_converted) {
  ::zethus::conformance::Fixture f = ::zethus::conformance::Fixture::make(cuda_plugin(), false);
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

ZT_TEST(cuda_ops, a_tensor_beyond_32_bit_indexing_is_refused_not_split) {
  ::zethus::conformance::Fixture f = ::zethus::conformance::Fixture::make(cuda_plugin(), false);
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

// The Veda tile-order operations (ABI 1.5, 1.7, 1.8) are the plugin's own device image (zethus_veda_kernels.cu) and a runner that claims
// them: a well formed descriptor of SCATTER_GATED and TILE_SCORES is answered OK. (The shared suite does not require these of every plugin,
// and the full tile-order set, with its geometry, is in cuda_veda_test.cpp.)
ZT_TEST(cuda_ops, the_veda_operations_with_a_shared_descriptor_are_claimed) {
  ::zethus::conformance::Fixture f = ::zethus::conformance::Fixture::make(cuda_plugin(), false);
  for (const zethus_op_kind kind : {ZETHUS_OP_SCATTER_GATED, ZETHUS_OP_TILE_SCORES}) {
    const zethus_op_desc d = ::zethus::conformance::op_detail::valid_desc(kind);
    ::zethus::conformance::op_detail::expect_check(f, d, kOk, ::zethus::conformance::op_label(kind));
  }
  expect_no_vendor_module();
}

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
