// The distilled SAMPLER of LTX 2.5 around the REAL transformer on the GPU: the CUDA plugin, all eight steps of stage one, judged
// step by step against the chain the engine's own sampler modules produced (native/tools/ltx_sampler_golden.py writes the golden
// file under Temp/golden/; it is never committed).
//
// This is the device half of the sampler's validation. The host half (ltx25_sampler_golden_test) pins the sampler's arithmetic
// to the engine's and the chain on the host reference; what can still be wrong here is the device under repeated use: eight
// forwards in a row on one context, each starting from a latent the sampler itself produced, with the memory the run holds
// (the runner's memory timeline judges the shared GPU memory against the 256 MiB floor). The comparison is the same code
// (ltx25_sampler_golden.hpp) with the same stated tolerances:
//
//   float32, teacher-forced   each step run alone from the engine's own latent: the conditioning and the projected input
//                             strictly (2e-5 relative L2), the velocity, estimate and latent within 1.5e-4
//   float32, free-running     the conditioning strictly, the velocity, estimate and latent of every step within 1.5e-4 times
//                             the growth of a perturbation along the engine's own chain at that step
//   bfloat16, free-running    the velocity, estimate and latent of every step within three times the engine's own bfloat16
//                             error of that step (floor 2e-3), the sampler's state staying float32
//
// This binary creates a CUDA context, so it needs the GPU lease. Without it (ZETHUS_GPU_LEASE_HELD != 1) it exits 77 and CTest
// reports it skipped, never passed. Run it through native/tools/run_gpu_check.py --test cuda_ltx25_sampler_test, which takes
// the lease, exports the variable, samples the process' GPU memory and releases the lease afterwards. A case without the
// checkpoint or the golden file is skipped the same way, before the device is touched.
//
// STATUS: ported from the HIP lane's ltx25_sampler_hip_test.cpp (the plugin it loads and the names changed; the harness, the goldens and the stated
// tolerances are the same files). A pass here is graph_verified evidence for this graph on exactly this device, driver, toolkit and binary and for
// nothing else; the receipts are in outputs/receipts (*_nvtp1_cuda_ltx25_sampler_test_*.json).
#include "ltx25_sampler_golden.hpp"

namespace {

zethus::host::Context cuda_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "cuda"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

void require_files() {
  (void)golden::need_checkpoint();
  { const golden::sampler::File present; }
}

}  // namespace

ZT_TEST(cuda_ltx25_sampler, float32_steps_fed_the_engines_own_latent_match_the_engines_steps) {
  require_files();
  zethus::host::Context ctx = cuda_context();
  golden::sampler::verify(ctx, zethus::DType::F32, golden::Mode::F32, golden::sampler::Feed::TeacherForced, golden::sampler::steps_to_run(0));
}

ZT_TEST(cuda_ltx25_sampler, float32_chain_follows_the_engines_chain_step_by_step) {
  require_files();
  zethus::host::Context ctx = cuda_context();
  golden::sampler::verify(ctx, zethus::DType::F32, golden::Mode::F32, golden::sampler::Feed::FreeRunning, golden::sampler::steps_to_run(0));
}

ZT_TEST(cuda_ltx25_sampler, bfloat16_chain_stays_within_the_engines_own_noise) {
  require_files();
  zethus::host::Context ctx = cuda_context();
  golden::sampler::verify(ctx, zethus::DType::BF16, golden::Mode::Bf16, golden::sampler::Feed::FreeRunning, golden::sampler::steps_to_run(0));
}
