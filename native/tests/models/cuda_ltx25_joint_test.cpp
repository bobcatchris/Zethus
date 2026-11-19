// The JOINT forward of LTX 2.5 (the video stream and the audio stream with the audio/video cross attention between them, 48 blocks of
// both, both output heads) of the REAL distilled checkpoint on the GPU: the CUDA plugin (cuBLAS GEMMs and the plugin's own
// operation kernels), judged against the golden tensors that the engine's own audio/video model produced
// (native/tools/ltx_joint_golden.py writes them under Temp/golden/; they are never committed: regenerate them on the CPU with that tool).
//
// This is the device half of the joint forward's validation. The host half (ltx25_joint_golden_test) pins the runner, the cross
// phase, the cross conditioning, the weight readers and the ConvRot handling on the host reference; what can still be wrong here is
// the device: a kernel, a GEMM layout, a buffer offset, a block that is only wrong at depth, the two directions of the cross
// attention sharing buffers. The comparison is the same code (ltx25_joint_golden.hpp) with the same stated tolerances:
//
//   float32  every block given the engine's own two streams (all eight tensors of the block), and each output head given the
//            engine's last stream, within the strict rule (2e-5 relative L2, 1e-4 of the stage's peak); the free-running chain
//            within the same strict rule for the stages that do not depend on the chain and within three times the chain's own
//            measured sensitivity for the ones that do (the sensitivity is measured here, on this device);
//   bfloat16 the free-running chain, every stage within three times the engine's own bfloat16 error for that stage (floor
//            2e-3): the policy the native backend is judged by.
//
// This binary creates a CUDA context, so it needs the GPU lease. Without it (ZETHUS_GPU_LEASE_HELD != 1) it exits 77 and CTest
// reports it skipped, never passed. Run it through native/tools/run_gpu_check.py --test cuda_ltx25_joint_test, which takes the
// lease, exports the variable, samples the process' GPU memory and releases the lease afterwards. A case without the checkpoint or
// the golden file is skipped the same way.
//
// STATUS: ported from the HIP lane's ltx25_joint_hip_test.cpp (the plugin it loads and the names changed; the harness, the goldens and the stated
// tolerances are the same files). A pass here is graph_verified evidence for this graph on exactly this device, driver, toolkit and binary and for
// nothing else; the receipts are in outputs/receipts (*_nvtp1_cuda_ltx25_joint_test_*.json).
#include "ltx25_joint_golden.hpp"

namespace {

zethus::host::Context cuda_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "cuda"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

// The checkpoint and the golden are checked first, so a machine without them skips before it touches the device.
void require_files() {
  (void)golden::need_checkpoint();
  { const golden::joint::File present; }
}

}  // namespace

ZT_TEST(cuda_ltx25_joint, float32_blocks_given_the_engines_own_inputs_match_at_every_depth) {
  require_files();
  zethus::host::Context ctx = cuda_context();
  golden::joint::verify_blocks_given_the_engines_inputs(ctx);
}

ZT_TEST(cuda_ltx25_joint, float32_output_heads_given_the_engines_streams_match) {
  require_files();
  zethus::host::Context ctx = cuda_context();
  golden::joint::verify_heads_given_the_engines_streams(ctx);
}

ZT_TEST(cuda_ltx25_joint, float32_forward_matches_the_engines_golden_within_the_chains_own_sensitivity) {
  require_files();
  zethus::host::Context ctx = cuda_context();
  const golden::joint::Drift drift = golden::joint::measure_chain_sensitivity(ctx);
  golden::joint::verify(ctx, zethus::DType::F32, golden::Mode::F32, {}, &drift);
}

ZT_TEST(cuda_ltx25_joint, bfloat16_forward_stays_within_the_engines_own_noise) {
  require_files();
  zethus::host::Context ctx = cuda_context();
  golden::joint::verify(ctx, zethus::DType::BF16, golden::Mode::Bf16);
}
