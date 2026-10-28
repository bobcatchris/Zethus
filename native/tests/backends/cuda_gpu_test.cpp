// The device half of the CUDA plugin's conformance run: the shared device cases on a real NVIDIA GPU through
// cuBLAS, plus checks that only a real device can answer.
//
// STATUS: written on a machine with no CUDA toolkit and no NVIDIA device. It is compiled only against a real
// toolkit (it is not registered for the stub-header build, whose plugin cannot create a context) and has
// never been run. Treat the first run on a CUDA machine as the first test of the plugin's device half.
//
// This binary creates CUDA contexts, so it needs the GPU lease. Without it (ZETHUS_GPU_LEASE_HELD != 1) it
// exits 77 and CTest reports it skipped, never passed. It uses the vendor libraries the CUDA toolkit
// installed (CUDA_PATH, or ZETHUS_BACKEND_DLL_DIRS); the static test is the one that pins the search path at
// an empty directory, not this one.
#include <string>

#include "gemm_conformance_cases.hpp"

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
