// The device half of the HIP plugin's conformance run: the shared device cases on the real GPU, through
// rocBLAS and through hipBLAS, plus checks that only a real device can answer.
//
// This binary creates HIP contexts, so it needs the GPU lease. Without it (ZETHUS_GPU_LEASE_HELD != 1) it
// exits 77 and CTest reports it skipped, never passed. Run it through native/tools/run_gpu_gemm_check.ps1,
// which takes the lease, exports the variable and releases the lease afterwards.
//
// It uses the vendor libraries the HIP SDK installed (HIP_PATH, or ZETHUS_BACKEND_DLL_DIRS); the static
// test is the one that pins the search path at an empty directory, not this one.
#include <string>

#include "gemm_conformance_cases.hpp"
#include "ops_conformance.hpp"

using namespace zethus;
using namespace zethus::conformance;

namespace {

host::Plugin hip_plugin() {
  static const Result<host::Plugin> loaded = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "hip"));
  ZT_REQUIRE_OK(loaded);
  return loaded.value();
}

bool starts_with(const std::string& text, const char* prefix) { return text.rfind(prefix, 0) == 0; }

}  // namespace

// ---------------------------------------------------------------------------------------- the shared suite

#define ZT_HIP_DEVICE_CASE(name)                                                                   \
  ZT_TEST(hip_device, name) {                                                                      \
    ::zethus::conformance::Fixture f = ::zethus::conformance::Fixture::make(hip_plugin(), true);  \
    ::zethus::conformance::name(f);                                                                \
  }
ZT_CONFORMANCE_DEVICE_CASES(ZT_HIP_DEVICE_CASE)

// The ABI 1.1 operations on the device: every operation, every storage type combination, the shapes of one LTX 2.5
// block, buffer offsets and the aliasing and extent guards, against the suite's own float64 oracle.
#define ZT_HIP_OP_DEVICE_CASE(name)                                                                \
  ZT_TEST(hip_device_ops, name) {                                                                  \
    ::zethus::conformance::Fixture f = ::zethus::conformance::Fixture::make(hip_plugin(), true);  \
    ::zethus::conformance::name(f);                                                                \
  }
ZT_CONFORMANCE_OP_DEVICE_CASES(ZT_HIP_OP_DEVICE_CASE)

// ----------------------------------------------------------------------------------------- the real device

ZT_TEST(hip_device, reports_the_real_device_and_the_libraries_behind_it) {
  Fixture f = Fixture::make(hip_plugin(), true);
  const auto info = f.ctx().info();
  ZT_REQUIRE_OK(info);
  ZT_CHECK(!info.value().device_name.empty());
  ZT_CHECK(starts_with(info.value().architecture, "gfx"));
  ZT_CHECK(info.value().total_memory_bytes > 0);
  ZT_CHECK(info.value().free_memory_bytes <= info.value().total_memory_bytes);
  ZT_CHECK(!info.value().runtime_version.empty());
  ZT_CHECK(info.value().runtime_version != "unknown");
  // The libraries are reported as they answer, not as the plugin was built.
  ZT_CHECK(info.value().library_versions.find("rocblas ") != std::string::npos);
  ZT_CHECK(info.value().library_versions.find("hipblas") != std::string::npos);
  ZT_CHECK(info.value().library_versions.find("unavailable") == std::string::npos);
}

ZT_TEST(hip_device, larger_products_agree_with_the_oracle_through_every_implementation) {
  // Several tiles in every direction, none of the sizes a power of two, a batch, padded leading
  // dimensions and strides, and B transposed (the linear-layer layout). All sizes are multiples of four so
  // an int8 failure here is a wrong result and not a vendor alignment rule.
  Fixture f = Fixture::make(hip_plugin(), true);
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

ZT_TEST(hip_device, the_two_libraries_give_the_same_answers) {
  // The same operands through each implementation by name; both are checked against the oracle, which
  // makes them agree with each other to the output type's tolerance.
  Fixture f = Fixture::make(hip_plugin(), true);
  ZT_REQUIRE_EQ(f.impls.size(), 2u);
  const zethus_gemm_type_combo combo = {ZETHUS_DTYPE_F16, ZETHUS_DTYPE_F16, ZETHUS_DTYPE_F16, ZETHUS_DTYPE_F32};
  for (const host::GemmImplementation& impl : f.impls) {
    ZT_REQUIRE(lists_combo(impl, combo));
    Spec s = spec_for(combo);
    s.impl = impl.name;
    s.m = 96;
    s.n = 80;
    s.k = 64;
    s.seed = 777;  // identical data for both
    typical_scalars(s);
    check_spec(f, s, impl.name.c_str());
  }
}
