// The distilled SAMPLER of LTX 2.5 for a JOINT audio/video pass around the REAL joint transformer on the host reference backend (the
// mock plugin), judged step by step and stream by stream against the chain that the engine's own sampler modules produced when they
// were given both a video and an audio state (native/tools/ltx_joint_chain_golden.py writes the golden file under Temp/golden/; it is
// never committed, its summary is).
//
// What is judged is the loop of an audio plus video job: both latents start as noise (the engine's noiser draws the video tensor and
// then the audio tensor), every step is ONE joint forward whose two velocities come from the two states entering the step, and each
// stream is advanced by the ancestral Euler rule along stage one's eight sigmas, with the engine's noise draws (the video tensor
// and then the audio tensor of each step) fed in. The audio connector, the two decoders and stage two are not part of it.
//
// The cases ask separate questions (ltx25_joint_pass_golden.hpp has the rules and their reasons):
//   the arithmetic          the sampler fed the engine's own velocities and noise, 8 real steps of both streams: does it reproduce the
//                           engine's estimates and states to the bit? No transformer and no checkpoint, so a mismatch is the sampler.
//   teacher-forced steps    each step run alone from the engine's states entering it: the joint transformer's and the sampler's local
//                           error at that noise level, per stream
//   the free-running chain  every step starts from the states the sampler produced: what a job would produce, in float32 (within the
//                           growth of a perturbation along the engine's own chain) and in bfloat16 (within the engine's own noise)
//
// The host reference runs one joint forward in 55 to 115 seconds (a cold first forward is the slowest, it pages the blocks in), so a
// chain of eight steps takes 8 to 11 minutes and the binary about 27 (measured on a Ryzen 7 7800X3D: 632, 505 and 465 seconds for the
// three chains, 1615 seconds in all); ZETHUS_SAMPLER_STEPS=<n> runs only the first n steps of each chain for a quicker look. The
// device test runs the same chains.
//
// Needs the golden file (and, for the chains, the checkpoint under ckpts/ or ZETHUS_CKPTS_DIR); a case without them is skipped and the
// binary exits 77 so CTest reports it as skipped, never as passed.
#include "ltx25_joint_pass_golden.hpp"

namespace {

zethus::host::Context mock_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

}  // namespace

// No transformer: the engine's two velocities and two noise draws of every step go in, the engine's estimates and states are compared
// on the way out, to the bit up to the compiler's freedom.
ZT_TEST(ltx25_joint_chain_golden, the_sampler_given_the_engines_own_velocities_and_noise_reproduces_its_states_to_the_bit) {
  golden::joint_pass::verify_arithmetic_given_the_engines_velocities(golden::joint_pass::chain());
}

// Each step run alone from the engine's states entering it: the joint transformer's and the sampler's local error at that noise level.
ZT_TEST(ltx25_joint_chain_golden, float32_steps_fed_the_engines_own_states_match_the_engines_steps) {
  zethus::host::Context ctx = mock_context();
  golden::joint_pass::verify(ctx, golden::joint_pass::chain(), zethus::DType::F32, golden::Mode::F32, golden::sampler::Feed::TeacherForced, golden::sampler::steps_to_run(0));
}

// What a job would produce: every step starts from the states the native sampler made, the engine's noise draws in.
ZT_TEST(ltx25_joint_chain_golden, float32_chain_follows_the_engines_chain_step_by_step) {
  zethus::host::Context ctx = mock_context();
  golden::joint_pass::verify(ctx, golden::joint_pass::chain(), zethus::DType::F32, golden::Mode::F32, golden::sampler::Feed::FreeRunning, golden::sampler::steps_to_run(0));
}

// The same chain with bfloat16 activations and the sampler's states still float32.
ZT_TEST(ltx25_joint_chain_golden, bfloat16_chain_stays_within_the_engines_own_noise_on_the_host_reference) {
  zethus::host::Context ctx = mock_context();
  golden::joint_pass::verify(ctx, golden::joint_pass::chain(), zethus::DType::BF16, golden::Mode::Bf16, golden::sampler::Feed::FreeRunning, golden::sampler::steps_to_run(0));
}
