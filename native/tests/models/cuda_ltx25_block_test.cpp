// One LTX 2.5 block of the REAL distilled checkpoint on the GPU: the CUDA plugin (cuBLAS GEMMs and the
// plugin's own operation kernels), judged stage by stage against the golden tensors that the engine's own block produced
// (native/tools/ltx_block_golden.py writes them under Temp/golden/; they are never committed: regenerate them on the CPU with that tool).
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
// This binary creates a CUDA context, so it needs the GPU lease. Without it (ZETHUS_GPU_LEASE_HELD != 1) it exits 77 and
// CTest reports it skipped, never passed. Run it through native/tools/run_gpu_check.py --test cuda_ltx25_block_test,
// which takes the lease, exports the variable, samples the process' GPU memory and releases the lease afterwards. A case
// without the checkpoint or the golden files is skipped the same way.
//
// STATUS: ported from the HIP lane's ltx25_block_hip_test.cpp (the plugin it loads and the names changed; the harness, the goldens and the stated
// tolerances are the same files). A pass here is graph_verified evidence for this graph on exactly this device, driver, toolkit and binary and for
// nothing else; the receipts are in outputs/receipts (*_nvtp1_cuda_ltx25_block_test_*.json).
#include "ltx25_golden.hpp"

namespace {

zethus::host::Context cuda_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "cuda"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

void run_case(std::uint32_t block, zethus::DType activation, golden::Mode mode) {
  // The checkpoint and the golden are checked first, so a machine without them skips before it touches the device.
  (void)golden::need_checkpoint();
  { const golden::GoldenFile present(block); }
  zethus::host::Context ctx = cuda_context();
  golden::verify(ctx, block, activation, mode);
}

// The fused attention, as the pipeline runs a block (no capture): the output against the golden's, under the same bfloat16 policy as the stages above.
// Blocks 0, 24 and 47 are the same three the stage-by-stage cases use; the golden has 64 tokens and a 32-token context, so the query tile (128 rows) and the key block
// (64 keys) of the kernel are both only part full.
void run_fused_case(std::uint32_t block) {
  (void)golden::need_checkpoint();
  { const golden::GoldenFile present(block); }
  zethus::host::Context ctx = cuda_context();
  golden::verify_fused(ctx, block);
}

}  // namespace

ZT_TEST(cuda_ltx25_block, block_00_float32) { run_case(0, zethus::DType::F32, golden::Mode::F32); }
ZT_TEST(cuda_ltx25_block, block_24_float32) { run_case(24, zethus::DType::F32, golden::Mode::F32); }
ZT_TEST(cuda_ltx25_block, block_47_float32) { run_case(47, zethus::DType::F32, golden::Mode::F32); }

ZT_TEST(cuda_ltx25_block, block_00_bfloat16) { run_case(0, zethus::DType::BF16, golden::Mode::Bf16); }
ZT_TEST(cuda_ltx25_block, block_24_bfloat16) { run_case(24, zethus::DType::BF16, golden::Mode::Bf16); }
ZT_TEST(cuda_ltx25_block, block_47_bfloat16) { run_case(47, zethus::DType::BF16, golden::Mode::Bf16); }

ZT_TEST(cuda_ltx25_block, block_00_bfloat16_fused_attention) { run_fused_case(0); }
ZT_TEST(cuda_ltx25_block, block_24_bfloat16_fused_attention) { run_fused_case(24); }
ZT_TEST(cuda_ltx25_block, block_47_bfloat16_fused_attention) { run_fused_case(47); }
