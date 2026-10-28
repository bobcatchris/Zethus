// Passes with HELD TOKENS and the SECOND PASS of the LTX 2.5 distilled route around the REAL transformer on the host reference
// backend (the mock plugin), judged step by step against the chains the engine's own code produced (native/tools/ltx_pass_golden.py
// writes one golden file per case under Temp/golden/; they are never committed, the summary is).
//
// Three cases (ltx25_pass_golden.hpp has them, the rules and the reasons):
//   cond1         stage one with an image held on frame 0 and frame 1 held at strength 0.6: three runs of tokens, each with its own
//                 timestep, so the blocks' and the head's AdaLN differ between held and free tokens
//   stage2        the second pass, 3 Euler steps on a 256-token grid, from a labelled synthetic start
//   stage2_cond   the second pass with frame 0 held: two runs
//
// Questions, asked separately:
//   the arithmetic          no transformer and no checkpoint: the noised start, the token scales and the sampler given the engine's own
//                           velocities and noise reproduce the engine's states
//   the masked forward      cond1, step 5: every block and the head each given the engine's own input, the engine's per-run modulation
//   the chain               the sampler around the native transformer, free-running from the engine's start with the engine's noise
//                           draws: the conditioning of every step strictly (one row per run), the velocity, estimate and latent of
//                           every step within the declared bounds
//
// The host reference runs one forward of 64 tokens in about 35 seconds and a forward of 256 tokens in a few minutes, so the whole
// binary takes the better part of an hour; ZETHUS_SAMPLER_STEPS=<n> runs only the first n steps of each chain. The device test
// (ltx25_pass_hip_test) runs every case teacher-forced and free-running, in float32 and in bfloat16.
//
// Needs the golden files (and, for all but the arithmetic, the checkpoint under ckpts/ or ZETHUS_CKPTS_DIR); a case without them is
// skipped and the binary exits 77 so CTest reports it as skipped, never as passed.
#include "ltx25_pass_golden.hpp"

namespace {

zethus::host::Context mock_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

void chain(const golden::pass::Case& c) {
  zethus::host::Context ctx = mock_context();
  golden::pass::verify_chain(ctx, c, zethus::DType::F32, golden::Mode::F32, golden::pass::Feed::FreeRunning, golden::sampler::steps_to_run(0));
}

}  // namespace

ZT_TEST(ltx25_pass_golden, cond1_start_token_scales_and_sampler_given_the_engines_velocities_match_the_engine) {
  golden::pass::verify_arithmetic_given_the_engines_velocities(golden::pass::cond1());
}

ZT_TEST(ltx25_pass_golden, stage2_start_token_scales_and_sampler_given_the_engines_velocities_match_the_engine) {
  golden::pass::verify_arithmetic_given_the_engines_velocities(golden::pass::stage2());
}

ZT_TEST(ltx25_pass_golden, stage2_cond_start_token_scales_and_sampler_given_the_engines_velocities_match_the_engine) {
  golden::pass::verify_arithmetic_given_the_engines_velocities(golden::pass::stage2_cond());
}

ZT_TEST(ltx25_pass_golden, cond1_every_block_and_the_head_given_the_engines_inputs_match_with_three_runs_of_tokens) {
  zethus::host::Context ctx = mock_context();
  golden::pass::verify_forward_given_the_engines_inputs(ctx, golden::pass::cond1());
}

ZT_TEST(ltx25_pass_golden, cond1_float32_chain_follows_the_engines_chain_step_by_step) {
  chain(golden::pass::cond1());
}

ZT_TEST(ltx25_pass_golden, stage2_float32_chain_follows_the_engines_chain_step_by_step) {
  chain(golden::pass::stage2());
}

ZT_TEST(ltx25_pass_golden, stage2_cond_float32_chain_follows_the_engines_chain_step_by_step) {
  chain(golden::pass::stage2_cond());
}
