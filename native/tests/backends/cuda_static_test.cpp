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
#include <cmath>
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

// The attention operations (ABI 1.4). FLASH_ATTN and VEDA_SPARSE_ATTN are the plugin's own kernels (zethus_attn_kernels.cu); a well formed bf16
// descriptor with heads of 128 (64 for FLASH_ATTN) is answered OK, and what the kernels are not written for is refused by name and never converted: a row stride that
// is not a multiple of 8 elements (the kernels move 16-byte pieces), a dtype other than bf16, tables that are not int32. The full numerics are in
// cuda_attn_test.cpp (against the host reference and an exact softmax) and cuda_veda_oracle_test.cpp (VEDA_SPARSE_ATTN against Triton's own cubin),
// on the device.
namespace {

zethus_op_desc flash_descriptor(std::int64_t heads, std::int64_t rows, std::int64_t key_rows, std::int64_t batch, std::int64_t row_stride,
                                std::int64_t head_dim = 128) {
  zethus_op_desc d = ::zethus::host::make_op_desc();
  d.kind = ZETHUS_OP_FLASH_ATTN;
  d.dtype = static_cast<zethus_dtype>(DType::BF16);
  d.rows = rows;
  d.heads = heads;
  d.head_dim = head_dim;
  d.scalar = 1.4426950408889634 / std::sqrt(static_cast<double>(head_dim));  // LOG2E / sqrt(head_dim)
  d.attn_batch = batch;
  d.attn_key_rows = key_rows;
  d.attn_row_stride = row_stride;
  return d;
}

// The sparse forward over `tiles` tiles of 128 rows: self attention over one sequence, the dense [H, T, T] table (strides 0 and 0).
zethus_op_desc veda_descriptor(std::int64_t heads, std::int64_t tiles, std::int64_t row_stride) {
  zethus_op_desc d = ::zethus::host::make_op_desc();
  d.kind = ZETHUS_OP_VEDA_SPARSE_ATTN;
  d.dtype = static_cast<zethus_dtype>(DType::BF16);
  d.aux_dtype = static_cast<zethus_dtype>(DType::I32);
  d.rows = tiles * 128;
  d.heads = heads;
  d.head_dim = 128;
  d.scalar = 0.12751743082459868;  // LOG2E / sqrt(128)
  d.attn_row_stride = row_stride;
  return d;
}

}  // namespace

ZT_TEST(cuda_ops, the_attention_operations_are_claimed_and_what_their_kernels_are_not_written_for_is_refused_by_name) {
  ::zethus::conformance::Fixture f = ::zethus::conformance::Fixture::make(cuda_plugin(), false);
  using ::zethus::conformance::op_detail::expect_check;
  expect_check(f, flash_descriptor(2, 256, 256, 1, 0), kOk, "FLASH_ATTN, 2 heads, 256 x 256");
  expect_check(f, flash_descriptor(4, 1, 1, 1, 0), kOk, "FLASH_ATTN, one row and one key");
  expect_check(f, flash_descriptor(3, 333, 77, 2, 3 * 128 + 8), kOk, "FLASH_ATTN, a batch, ragged rows, a wider stride");
  // The kernel moves 16-byte pieces of a row: a stride that is not a multiple of 8 elements cannot be read whole.
  expect_check(f, flash_descriptor(2, 64, 64, 1, 2 * 128 + 4), kUnsupportedStatus, "FLASH_ATTN, a stride of 4 elements past the heads", "multiple of 8");
  expect_check(f, flash_descriptor(2, 64, 64, 1, 2 * 128 + 1), kUnsupportedStatus, "FLASH_ATTN, a stride of 1 element past the heads", "multiple of 8");
  // Only bf16 tensors: float32 and float16 are the ABI's well formed question and this kernel's "no".
  zethus_op_desc f32 = flash_descriptor(2, 64, 64, 1, 0);
  f32.dtype = static_cast<zethus_dtype>(DType::F32);
  expect_check(f, f32, kUnsupportedStatus, "FLASH_ATTN on float32", "bf16");
  zethus_op_desc f16 = flash_descriptor(2, 64, 64, 1, 0);
  f16.dtype = static_cast<zethus_dtype>(DType::F16);
  expect_check(f, f16, kUnsupportedStatus, "FLASH_ATTN on float16", "bf16");
  // A grid extent is at most 65535: one block row per head.
  expect_check(f, flash_descriptor(65536, 1, 1, 1, 0), kUnsupportedStatus, "FLASH_ATTN with 65536 heads", "65535");
  // Heads of 64 (ABI 1.17, the video VAE's): the dense forward takes them on the same terms as heads of 128, and no other width.
  expect_check(f, flash_descriptor(32, 1797, 1797, 1, 0, 64), kOk, "FLASH_ATTN, 32 heads of 64, the VAE's tile");
  expect_check(f, flash_descriptor(3, 333, 77, 2, 3 * 64 + 8, 64), kOk, "FLASH_ATTN, heads of 64, a batch, ragged rows, a wider stride");
  expect_check(f, flash_descriptor(2, 64, 64, 1, 2 * 64 + 4, 64), kUnsupportedStatus, "FLASH_ATTN, heads of 64, a stride of 4 elements past the heads",
               "multiple of 8");
  zethus_op_desc narrow_f32 = flash_descriptor(2, 64, 64, 1, 0, 64);
  narrow_f32.dtype = static_cast<zethus_dtype>(DType::F32);
  expect_check(f, narrow_f32, kUnsupportedStatus, "FLASH_ATTN, heads of 64, float32", "bf16");
  for (const std::int64_t width : {std::int64_t{32}, std::int64_t{96}, std::int64_t{256}}) {
    expect_check(f, flash_descriptor(2, 64, 64, 1, 0, width), kUnsupportedStatus, "FLASH_ATTN with another head width", "128");
  }
  // The sparse one: claimed over whole tiles, whatever the table's strides and the row's width, and refused by name where the kernel is not written
  // for it.
  expect_check(f, veda_descriptor(2, 2, 0), kOk, "VEDA_SPARSE_ATTN, 2 heads, 2 tiles");
  expect_check(f, veda_descriptor(56, 120, 0), kOk, "VEDA_SPARSE_ATTN, the FL2VA step shape (56 heads, 120 tiles)");
  expect_check(f, veda_descriptor(3, 5, 3 * 128 + 8), kOk, "VEDA_SPARSE_ATTN, a row 8 elements wider than its heads");
  zethus_op_desc interleaved = veda_descriptor(3, 5, 0);
  interleaved.attn_index_query_stride = 3 * 5;  // an interleaved [T, H, T] table: G = T, Q = H * T
  interleaved.attn_index_head_stride = 5;
  expect_check(f, interleaved, kOk, "VEDA_SPARSE_ATTN, an interleaved table");
  expect_check(f, veda_descriptor(2, 2, 2 * 128 + 4), kUnsupportedStatus, "VEDA_SPARSE_ATTN, a stride of 4 elements past the heads", "multiple of 8");
  expect_check(f, veda_descriptor(65536, 1, 0), kUnsupportedStatus, "VEDA_SPARSE_ATTN with 65536 heads", "65535");
  zethus_op_desc veda_f32 = veda_descriptor(2, 2, 0);
  veda_f32.dtype = static_cast<zethus_dtype>(DType::F32);
  expect_check(f, veda_f32, kUnsupportedStatus, "VEDA_SPARSE_ATTN on float32", "bf16");
  zethus_op_desc veda_i64 = veda_descriptor(2, 2, 0);
  veda_i64.aux_dtype = static_cast<zethus_dtype>(DType::I64);
  expect_check(f, veda_i64, kUnsupportedStatus, "VEDA_SPARSE_ATTN with int64 tables", "I32");
  expect_check(f, veda_descriptor(2, 513, 0), kUnsupportedStatus, "VEDA_SPARSE_ATTN over 513 tiles", "512");
  // The sparse forward is written for heads of 128 and stays so: heads of 64 are the dense forward's alone.
  zethus_op_desc veda_narrow = veda_descriptor(2, 2, 0);
  veda_narrow.head_dim = 64;
  veda_narrow.scalar = 1.4426950408889634 / 8.0;  // LOG2E / sqrt(64)
  expect_check(f, veda_narrow, kUnsupportedStatus, "VEDA_SPARSE_ATTN with heads of 64", "128");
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
