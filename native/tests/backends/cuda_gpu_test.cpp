// The device half of the CUDA plugin's conformance run: the shared device cases on a real NVIDIA GPU through
// cuBLAS (the GEMM suite) and through the plugin's own kernels (the operation suite), plus checks that only a real
// device can answer.
//
// STATUS: first run on 2026-11-03 on an RTX 5070 Ti (sm_120), driver 595.99.02, CUDA 13.2.86, GCC 13.3; the receipts of
// every run are in outputs/receipts (*_nvtp1_cuda_gpu_test_*.json). What passes there is operator_verified for that device,
// driver, toolkit and binary and for nothing else: another part of the same architecture is built by construction and has to
// run these cases itself.
//
// This binary creates CUDA contexts, so it needs the GPU lease. Without it (ZETHUS_GPU_LEASE_HELD != 1) it
// exits 77 and CTest reports it skipped, never passed. On Linux the lease is native/tools/run_gpu_check.py, which also
// caps the process's memory and records what it held on the card. It uses the vendor libraries the CUDA toolkit
// installed (CUDA_PATH, or ZETHUS_BACKEND_DLL_DIRS); the static test is the one that pins the search path at
// an empty directory, not this one.
#include <string>

#include "async_upload_conformance.hpp"
#include "gemm_conformance_cases.hpp"
#include "ops_conformance.hpp"

using namespace zethus;
using namespace zethus::conformance;

namespace {

host::Plugin cuda_plugin() {
  static const Result<host::Plugin> loaded = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "cuda"));
  ZT_REQUIRE_OK(loaded);
  return loaded.value();
}

bool starts_with(const std::string& text, const char* prefix) { return text.rfind(prefix, 0) == 0; }

}  // namespace

// ---------------------------------------------------------------------------------------- the shared suite

#define ZT_CUDA_DEVICE_CASE(name)                                                                   \
  ZT_TEST(cuda_device, name) {                                                                      \
    ::zethus::conformance::Fixture f = ::zethus::conformance::Fixture::make(cuda_plugin(), true);   \
    ::zethus::conformance::name(f);                                                                 \
  }
ZT_CONFORMANCE_DEVICE_CASES(ZT_CUDA_DEVICE_CASE)

// The ABI operations on the plugin's own kernels: every case of the shared operation suite (each operation against the host reference, the
// geometry sweeps of the convolutions, the offsets and aliasing guards, the rejection of invalid requests). These are what an operation has to
// pass before it is listed in kQualified.
#define ZT_CUDA_OP_DEVICE_CASE(name)                                                                \
  ZT_TEST(cuda_ops_device, name) {                                                                  \
    ::zethus::conformance::Fixture f = ::zethus::conformance::Fixture::make(cuda_plugin(), true);   \
    ::zethus::conformance::name(f);                                                                 \
  }
ZT_CONFORMANCE_OP_DEVICE_CASES(ZT_CUDA_OP_DEVICE_CASE)

// ABI 1.10, uploads that overlap the compute: the rules around them and the data movement of the copy stream and the staging ring (a single
// call of 72 MiB goes through a 64 MiB ring).
#define ZT_CUDA_ASYNC_DEVICE_CASE(name)                                                             \
  ZT_TEST(cuda_device_async, name) {                                                                \
    ::zethus::conformance::Fixture f = ::zethus::conformance::Fixture::make(cuda_plugin(), true);   \
    ::zethus::conformance::name(f);                                                                 \
  }
ZT_CONFORMANCE_ASYNC_DEVICE_CASES(ZT_CUDA_ASYNC_DEVICE_CASE)

// ----------------------------------------------------------------------------------------- the real device

ZT_TEST(cuda_device, reports_the_real_device_and_the_libraries_behind_it) {
  Fixture f = Fixture::make(cuda_plugin(), true);
  const auto info = f.ctx().info();
  ZT_REQUIRE_OK(info);
  ZT_CHECK(!info.value().device_name.empty());
  ZT_CHECK(starts_with(info.value().architecture, "sm_"));
  ZT_CHECK(info.value().total_memory_bytes > 0);
  ZT_CHECK(info.value().free_memory_bytes <= info.value().total_memory_bytes);
  ZT_CHECK(!info.value().runtime_version.empty());
  ZT_CHECK(info.value().runtime_version != "unknown");
  ZT_CHECK(info.value().library_versions.find("cublas ") != std::string::npos);
  ZT_CHECK(info.value().library_versions.find("unavailable") == std::string::npos);
}

ZT_TEST(cuda_device, larger_products_agree_with_the_oracle) {
  // Several tiles in every direction, none of the sizes a power of two, a batch, padded leading dimensions and
  // strides, and B transposed (the linear-layer layout). All sizes are multiples of four so an int8 failure
  // here is a wrong result and not a vendor alignment rule.
  Fixture f = Fixture::make(cuda_plugin(), true);
  std::uint64_t seed = 9000;
  for (const ListedCombo& lc : listed_combos(f)) {
    if (!suite_can_drive(lc.combo)) {
      complain_undrivable(lc);
      continue;
    }
    Spec s = spec_for(lc.combo);
    s.impl = lc.impl;
    s.m = 160;
    s.n = 192;
    s.k = 224;
    s.tb = true;
    s.pad_ld = 8;
    s.batch = 2;
    s.pad_stride = 16;
    s.seed = ++seed;
    typical_scalars(s);
    check_spec(f, s, lc.impl.c_str());
  }
}
