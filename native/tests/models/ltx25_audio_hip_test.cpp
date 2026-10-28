// The LTX 2.5 AUDIO stream on its own, on the REAL distilled checkpoint, on the GPU: the HIP plugin (rocBLAS or hipBLAS GEMMs and
// the plugin's own operation kernels), judged against the tensors that the engine's own audio modules produced
// (native/tools/ltx_audio_golden.py writes them under Temp/golden/; they are never committed).
//
// This is the device half of the audio stream's validation. The host half (ltx25_audio_golden_test) pins the runner, the one-axis
// position tables, the audio layers' names and the feed-forward biases on the host reference; what can still be wrong here is the
// device: a kernel or a GEMM layout at head_dim 64 and width 2048, a buffer offset, a block that is only wrong at depth, the
// memory a run of eight forwards in a row holds (the runner's memory timeline judges the shared GPU memory against the 256 MiB
// floor). The comparison is the same code as the video stream's (ltx25_transformer_golden.hpp, ltx25_sampler_golden.hpp) with
// the same stated tolerances:
//
//   float32   every block given the engine's own input, and the output head given the engine's last stream, within the strict
//             rule (2e-5 relative L2, 1e-4 of the stage's peak); the free-running forward within the same strict rule for the
//             stages that do not depend on the chain and within three times the chain's own measured sensitivity for the ones
//             that do (measured here, on this device); the chain's steps fed the engine's latent within 1.5e-4 and its
//             free-running steps within 1.5e-4 times the growth of a perturbation along the engine's own chain
//   bfloat16  the free-running forward and chain, every stage and step within three times the engine's own bfloat16 error for
//             it (floor 2e-3): the policy the native backend is judged by
//
// This binary creates a HIP context, so it needs the GPU lease. Without it (ZETHUS_GPU_LEASE_HELD != 1) it exits 77 and CTest
// reports it skipped, never passed. Run it through native/tools/run_gpu_gemm_check.ps1 -Test ltx25_audio_hip_test, which takes the
// lease, exports the variable, samples the process' GPU memory and releases the lease afterwards. A case without the checkpoint or
// the golden files is skipped the same way, before the device is touched.
#include "ltx25_sampler_golden.hpp"
#include "ltx25_transformer_golden.hpp"

namespace {

zethus::host::Context hip_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "hip"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

const golden::StreamSpec& audio() { return golden::audio_spec(); }

// The checkpoint and the goldens are checked first, so a machine without them skips before it touches the device.
void require_forward_files() {
  (void)golden::need_checkpoint();
  { const golden::transformer::File present(audio()); }
}

void require_chain_files() {
  (void)golden::need_checkpoint();
  { const golden::sampler::File present(audio()); }
}

}  // namespace

ZT_TEST(ltx25_audio_hip, float32_blocks_given_the_engines_own_inputs_match_at_every_depth) {
  require_forward_files();
  zethus::host::Context ctx = hip_context();
  golden::transformer::verify_blocks_given_the_engines_inputs(ctx, zethus::DType::F32, golden::Mode::F32, {}, audio());
}

ZT_TEST(ltx25_audio_hip, float32_output_head_given_the_engines_stream_matches) {
  require_forward_files();
  zethus::host::Context ctx = hip_context();
  golden::transformer::verify_head_given_the_engines_stream(ctx, {}, audio());
}

ZT_TEST(ltx25_audio_hip, float32_forward_matches_the_engines_golden_within_the_chains_own_sensitivity) {
  require_forward_files();
  zethus::host::Context ctx = hip_context();
  const golden::transformer::Drift drift = golden::transformer::measure_chain_sensitivity(ctx, {}, audio());
  golden::transformer::verify(ctx, zethus::DType::F32, golden::Mode::F32, {}, &drift, audio());
}

ZT_TEST(ltx25_audio_hip, bfloat16_forward_stays_within_the_engines_own_noise) {
  require_forward_files();
  zethus::host::Context ctx = hip_context();
  golden::transformer::verify(ctx, zethus::DType::BF16, golden::Mode::Bf16, {}, nullptr, audio());
}

ZT_TEST(ltx25_audio_hip, float32_steps_fed_the_engines_own_latent_match_the_engines_steps) {
  require_chain_files();
  zethus::host::Context ctx = hip_context();
  golden::sampler::verify(ctx, zethus::DType::F32, golden::Mode::F32, golden::sampler::Feed::TeacherForced, golden::sampler::steps_to_run(0), {},
                          audio());
}

ZT_TEST(ltx25_audio_hip, float32_chain_follows_the_engines_chain_step_by_step) {
  require_chain_files();
  zethus::host::Context ctx = hip_context();
  golden::sampler::verify(ctx, zethus::DType::F32, golden::Mode::F32, golden::sampler::Feed::FreeRunning, golden::sampler::steps_to_run(0), {},
                          audio());
}

ZT_TEST(ltx25_audio_hip, bfloat16_chain_stays_within_the_engines_own_noise) {
  require_chain_files();
  zethus::host::Context ctx = hip_context();
  golden::sampler::verify(ctx, zethus::DType::BF16, golden::Mode::Bf16, golden::sampler::Feed::FreeRunning, golden::sampler::steps_to_run(0), {},
                          audio());
}
