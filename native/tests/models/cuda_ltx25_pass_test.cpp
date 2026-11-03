// Passes with HELD TOKENS and the SECOND PASS of the LTX 2.5 distilled route around the REAL transformer on the GPU: the CUDA plugin,
// every step of three cases, judged step by step against the chains the engine's own code produced (native/tools/ltx_pass_golden.py
// writes one golden file per case under Temp/golden/; they are never committed: regenerate them on the CPU with that tool).
//
// This is the device half of the validation of per-run timesteps and of the second pass. The host half (ltx25_pass_golden_test)
// pins the arithmetic to the engine's and the chains on the host reference; what can still be wrong here is the device: the
// per-run modulation applied to row ranges of a stream by the plugin's kernels, a 256-token grid that the 64-token goldens never
// reached, and the memory a pass holds (the runner's memory timeline judges the shared GPU memory against the 256 MiB floor). The
// comparison is the same code with the same stated bounds (ltx25_pass_golden.hpp):
//
//   masked forward, float32   (cond1, step 5) every block and the head given the engine's own input and per-run modulation:
//                             the strict float32 rule
//   float32, teacher-forced   each step run alone from the engine's own latent: the conditioning strictly (one row per run), the
//                             velocity, estimate and latent within 1.5e-4
//   float32, free-running     the conditioning strictly, the velocity, estimate and latent of every step within 1.5e-4 times the
//                             growth of a perturbation along the engine's own chain at that step
//   bfloat16, free-running    the velocity, estimate and latent of every step within three times the engine's own bfloat16 error of
//                             that step (floor 2e-3), the sampler's state staying float32
//
// This binary creates a CUDA context, so it needs the GPU lease. Without it (ZETHUS_GPU_LEASE_HELD != 1) it exits 77 and CTest
// reports it skipped, never passed. Run it through native/tools/run_gpu_check.py --test cuda_ltx25_pass_test, which
// takes the lease, exports the variable, samples the process' GPU memory and releases the lease afterwards. A case without the
// checkpoint or its golden file is skipped the same way, before the device is touched.
//
// STATUS: ported from the HIP lane's ltx25_pass_hip_test.cpp (the plugin it loads and the names changed; the harness, the goldens and the stated
// tolerances are the same files). A pass here is graph_verified evidence for this graph on exactly this device, driver, toolkit and binary and for
// nothing else; the receipts are in outputs/receipts (*_nvtp1_cuda_ltx25_pass_test_*.json).
#include "ltx25_pass_golden.hpp"

namespace {

zethus::host::Context cuda_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "cuda"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

void require_files(const golden::pass::Case& c) {
  (void)golden::need_checkpoint();
  { const golden::pass::File present(c); }
}

void run(const golden::pass::Case& c, zethus::DType activation, golden::Mode mode, golden::pass::Feed feed) {
  require_files(c);
  zethus::host::Context ctx = cuda_context();
  golden::pass::verify_chain(ctx, c, activation, mode, feed, golden::sampler::steps_to_run(0));
}

}  // namespace

ZT_TEST(cuda_ltx25_pass, cond1_every_block_and_the_head_given_the_engines_inputs_match_with_three_runs_of_tokens) {
  require_files(golden::pass::cond1());
  zethus::host::Context ctx = cuda_context();
  golden::pass::verify_forward_given_the_engines_inputs(ctx, golden::pass::cond1());
}

ZT_TEST(cuda_ltx25_pass, cond1_float32_steps_fed_the_engines_own_latent_match_the_engines_steps) {
  run(golden::pass::cond1(), zethus::DType::F32, golden::Mode::F32, golden::pass::Feed::TeacherForced);
}

ZT_TEST(cuda_ltx25_pass, cond1_float32_chain_follows_the_engines_chain_step_by_step) {
  run(golden::pass::cond1(), zethus::DType::F32, golden::Mode::F32, golden::pass::Feed::FreeRunning);
}

ZT_TEST(cuda_ltx25_pass, cond1_bfloat16_chain_stays_within_the_engines_own_noise) {
  run(golden::pass::cond1(), zethus::DType::BF16, golden::Mode::Bf16, golden::pass::Feed::FreeRunning);
}

ZT_TEST(cuda_ltx25_pass, stage2_float32_steps_fed_the_engines_own_latent_match_the_engines_steps) {
  run(golden::pass::stage2(), zethus::DType::F32, golden::Mode::F32, golden::pass::Feed::TeacherForced);
}

ZT_TEST(cuda_ltx25_pass, stage2_float32_chain_follows_the_engines_chain_step_by_step) {
  run(golden::pass::stage2(), zethus::DType::F32, golden::Mode::F32, golden::pass::Feed::FreeRunning);
}

ZT_TEST(cuda_ltx25_pass, stage2_bfloat16_chain_stays_within_the_engines_own_noise) {
  run(golden::pass::stage2(), zethus::DType::BF16, golden::Mode::Bf16, golden::pass::Feed::FreeRunning);
}

ZT_TEST(cuda_ltx25_pass, stage2_cond_float32_steps_fed_the_engines_own_latent_match_the_engines_steps) {
  run(golden::pass::stage2_cond(), zethus::DType::F32, golden::Mode::F32, golden::pass::Feed::TeacherForced);
}

ZT_TEST(cuda_ltx25_pass, stage2_cond_float32_chain_follows_the_engines_chain_step_by_step) {
  run(golden::pass::stage2_cond(), zethus::DType::F32, golden::Mode::F32, golden::pass::Feed::FreeRunning);
}

ZT_TEST(cuda_ltx25_pass, stage2_cond_bfloat16_chain_stays_within_the_engines_own_noise) {
  run(golden::pass::stage2_cond(), zethus::DType::BF16, golden::Mode::Bf16, golden::pass::Feed::FreeRunning);
}
