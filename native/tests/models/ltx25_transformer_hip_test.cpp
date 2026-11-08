// The WHOLE LTX 2.5 video transformer of the REAL distilled checkpoint on the GPU: the HIP plugin (rocBLAS or hipBLAS GEMMs and
// the plugin's own operation kernels), judged against the golden tensors that the engine's own modules produced
// (native/tools/ltx_transformer_golden.py writes them under Temp/golden/; they are never committed).
//
// This is the device half of the forward's validation. The host half (ltx25_transformer_golden_test) pins the runner, the
// conditioning formulas, the weight reader and the ConvRot handling on the host reference; what can still be wrong here is
// the device: a kernel, a GEMM layout, a buffer offset, a block that is only wrong at depth. The comparison is the same code
// (ltx25_transformer_golden.hpp) with the same stated tolerances:
//
//   float32  every block given the engine's own input, and the output head given the engine's last stream, within the strict
//            rule (2e-5 relative L2, 1e-4 of the stage's peak); the free-running chain within the same strict rule for the
//            stages that do not depend on the chain and within three times the chain's own measured sensitivity for the ones
//            that do (the sensitivity is measured here, on this device, with this device's own largest local block error as the noise:
//            2.9e-6 on the RX 9070 XT against the 2.5e-7 of the host reference and CUDA);
//   bfloat16 the free-running chain, every stage within three times the engine's own bfloat16 error for that stage (floor
//            2e-3): the policy the native backend is judged by.
//
// This binary creates a HIP context, so it needs the GPU lease. Without it (ZETHUS_GPU_LEASE_HELD != 1) it exits 77 and CTest
// reports it skipped, never passed. Run it through native/tools/run_gpu_gemm_check.ps1 -Test ltx25_transformer_hip_test, which
// takes the lease, exports the variable, samples the process' GPU memory and releases the lease afterwards. A case without the
// checkpoint or the golden file is skipped the same way.
#include "ltx25_transformer_golden.hpp"

namespace {

zethus::host::Context hip_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "hip"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

// The checkpoint and the golden are checked first, so a machine without them skips before it touches the device.
void require_files() {
  (void)golden::need_checkpoint();
  { const golden::transformer::File present; }
}

}  // namespace

ZT_TEST(ltx25_transformer_hip, float32_blocks_given_the_engines_own_inputs_match_at_every_depth) {
  require_files();
  zethus::host::Context ctx = hip_context();
  golden::transformer::verify_blocks_given_the_engines_inputs(ctx, zethus::DType::F32, golden::Mode::F32);
}

ZT_TEST(ltx25_transformer_hip, float32_output_head_given_the_engines_stream_matches) {
  require_files();
  zethus::host::Context ctx = hip_context();
  golden::transformer::verify_head_given_the_engines_stream(ctx);
}

ZT_TEST(ltx25_transformer_hip, float32_forward_matches_the_engines_golden_within_the_chains_own_sensitivity) {
  require_files();
  zethus::host::Context ctx = hip_context();
  // The noise the chain is shaken with is the rule's own, "the largest local error of the blocks below block 46", read on THIS device: rocBLAS's float32
  // GEMM on gfx1201 is 2 to 5 times further from the golden than the 5070 Ti's on the same block (ltx25_transformer_golden.hpp), so the constant that is
  // right for the host reference and CUDA (2.5e-7) is not the noise a chain on this card carries. A block that is wrong fails the strict local rule above.
  const golden::transformer::Report blocks =
      golden::transformer::verify_blocks_given_the_engines_inputs(ctx, zethus::DType::F32, golden::Mode::F32);
  const double amplitude = golden::transformer::noise_amplitude_for(blocks.block_noise);
  std::printf("this device's largest local block error below block 46: %.3e (the host reference and CUDA: 2.5e-7), noise amplitude %.3e (the constant %.3e)\n",
              blocks.block_noise, amplitude, golden::transformer::kNoiseAmplitude);
  const golden::transformer::Drift drift =
      golden::transformer::measure_chain_sensitivity(ctx, {}, golden::video_spec(), amplitude);
  golden::transformer::verify(ctx, zethus::DType::F32, golden::Mode::F32, {}, &drift);
}

ZT_TEST(ltx25_transformer_hip, bfloat16_forward_stays_within_the_engines_own_noise) {
  require_files();
  zethus::host::Context ctx = hip_context();
  golden::transformer::verify(ctx, zethus::DType::BF16, golden::Mode::Bf16);
}
