// The distilled SAMPLER of LTX 2.5 around the REAL transformer on the host reference backend (the mock plugin), judged step by
// step against the chain that the engine's own sampler modules produced (native/tools/ltx_sampler_golden.py writes the golden
// file under Temp/golden/; it is never committed, its summary is).
//
// Two questions, asked separately:
//   the arithmetic   the sampler fed the engine's own velocities and noise, 8 real steps: does it reproduce the engine's
//                    estimates and latents to the bit? No transformer and no checkpoint, so a mismatch is the sampler.
//   the chain        the sampler around the native transformer, free-running from the engine's initial state with the
//                    engine's noise: the conditioning of every step strictly, the velocity, estimate and latent of every
//                    step within the declared bounds (ltx25_sampler_golden.hpp has the rules and their reasons).
//
// The host reference runs one forward in about 35 seconds, so the chain test runs all eight steps in under five minutes;
// ZETHUS_SAMPLER_STEPS=<n> runs only the first n for a quicker look (step 0 is fed the engine's own latent, which makes it the
// transformer's local error; step 1 starts from a latent the sampler itself produced, which is what a chain is). The device
// test runs all eight steps teacher-forced and free-running, in float32 and in bfloat16.
//
// Needs the golden file (and, for the chain, the checkpoint under ckpts/ or ZETHUS_CKPTS_DIR); a case without them is skipped
// and the binary exits 77 so CTest reports it as skipped, never as passed.
#include "ltx25_sampler_golden.hpp"

namespace {

zethus::host::Context mock_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

}  // namespace

ZT_TEST(ltx25_sampler_golden, the_sampler_given_the_engines_own_velocities_and_noise_reproduces_its_latents_to_the_bit) {
  golden::sampler::verify_arithmetic_given_the_engines_velocities();
}

ZT_TEST(ltx25_sampler_golden, float32_chain_follows_the_engines_chain_step_by_step) {
  zethus::host::Context ctx = mock_context();
  golden::sampler::verify(ctx, zethus::DType::F32, golden::Mode::F32, golden::sampler::Feed::FreeRunning, golden::sampler::steps_to_run(0));
}
