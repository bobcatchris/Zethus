// One LTX 2.5 block of the REAL distilled checkpoint on the GPU: the HIP plugin (rocBLAS or hipBLAS GEMMs and the
// plugin's own operation kernels), judged stage by stage against the golden tensors that the engine's own block produced
// (native/tools/ltx_block_golden.py writes them under Temp/golden/; they are never committed).
//
// This is the device half of the block's validation. The host half (ltx25_block_golden_test) pins the block graph, the
// weight reader and the ConvRot handling on the host reference; what can still be wrong here is the device: a kernel, a
// GEMM layout, a buffer offset. The comparison is the same code (ltx25_golden.hpp) with the same stated tolerances:
//
//   float32  every stage within 2e-5 relative L2 error and 1e-4 of the stage's peak (absolute): the device arithmetic
//            is float32 throughout, so this is the strict check of the kernels, free of bfloat16 noise;
//   bfloat16 every stage within three times the engine's own bfloat16 error for that stage (floor 2e-3): the policy
//            the native backend is judged by.
//
// This binary creates a HIP context, so it needs the GPU lease. Without it (ZETHUS_GPU_LEASE_HELD != 1) it exits 77 and
// CTest reports it skipped, never passed. Run it through native/tools/run_gpu_gemm_check.ps1 -Test ltx25_block_hip_test,
// which takes the lease, exports the variable, samples the process' GPU memory and releases the lease afterwards. A case
// without the checkpoint or the golden files is skipped the same way.
#include "ltx25_golden.hpp"

namespace {

zethus::host::Context hip_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "hip"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

void run_case(std::uint32_t block, zethus::DType activation, golden::Mode mode) {
  // The checkpoint and the golden are checked first, so a machine without them skips before it touches the device.
  (void)golden::need_checkpoint();
  { const golden::GoldenFile present(block); }
  zethus::host::Context ctx = hip_context();
  golden::verify(ctx, block, activation, mode);
}

}  // namespace

ZT_TEST(ltx25_hip, block_00_float32) { run_case(0, zethus::DType::F32, golden::Mode::F32); }
ZT_TEST(ltx25_hip, block_24_float32) { run_case(24, zethus::DType::F32, golden::Mode::F32); }
ZT_TEST(ltx25_hip, block_47_float32) { run_case(47, zethus::DType::F32, golden::Mode::F32); }

ZT_TEST(ltx25_hip, block_00_bfloat16) { run_case(0, zethus::DType::BF16, golden::Mode::Bf16); }
ZT_TEST(ltx25_hip, block_24_bfloat16) { run_case(24, zethus::DType::BF16, golden::Mode::Bf16); }
ZT_TEST(ltx25_hip, block_47_bfloat16) { run_case(47, zethus::DType::BF16, golden::Mode::Bf16); }
