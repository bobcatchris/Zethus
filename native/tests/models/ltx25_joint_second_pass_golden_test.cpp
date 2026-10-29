// The SECOND pass of the LTX 2.5 distilled route for a JOINT audio/video job around the REAL joint transformer on the host reference
// backend (the mock plugin), judged step by step and stream by stream against the pass that the engine's own sampler modules
// produced (native/tools/ltx_joint_pass_golden.py writes the golden file under Temp/golden/; it is never committed, its summary is).
//
// What is judged is stage two as the engine runs it for an audio plus video job: the stage-one results of both streams (the video
// latent enlarged to a 256-token grid, a labelled synthetic stand-in for the spatial upsampler; the audio latent as it is) are
// noised by the first sigma of the second schedule, the video state first and then the audio state, and every one of the three
// steps is ONE joint forward whose two velocities come from the two states entering the step, each stream advanced by the plain
// Euler rule, which draws no noise. The upsampler network, the audio connector and the decoders are not part of it.
//
// The cases ask separate questions (ltx25_joint_second_pass_golden.hpp and ltx25_joint_pass_golden.hpp have the rules and their
// reasons):
//   the starting states     add_noise on the engine's recorded draws forms the engine's noised starting state of each stream
//   the arithmetic          the sampler fed the engine's own velocities, 3 real steps of both streams: does it reproduce the engine's
//                           estimates and states to the bit? No transformer and no checkpoint, so a mismatch is the sampler.
//   teacher-forced steps    each step run alone from the engine's states entering it: the joint transformer's and the sampler's local
//                           error at that noise level, per stream, on the larger grid
//   the free-running pass   every step starts from the states the sampler produced: in float32 (within the growth of a perturbation
//                           along the engine's own pass) and in bfloat16 (within the engine's own noise)
//
// ZETHUS_SAMPLER_STEPS=<n> runs only the first n steps of each pass for a quicker look. The device test runs the same passes.
//
// Needs the golden file (and, for the passes, the checkpoint under ckpts/ or ZETHUS_CKPTS_DIR); a case without them is skipped and the
// binary exits 77 so CTest reports it as skipped, never as passed.
#include "ltx25_joint_second_pass_golden.hpp"

namespace {

zethus::host::Context mock_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

}  // namespace

// No transformer: the stage-one results, the engine's noise draws and the first sigma form the engine's starting states.
ZT_TEST(ltx25_joint_second_pass_golden, the_noised_starting_states_are_the_engines) {
  golden::joint_pass::verify_starting_states(golden::joint_pass::second_pass());
}

// No transformer: the engine's two velocities of every step go in, the engine's estimates and states are compared on the way out, to
// the bit up to the compiler's freedom.
ZT_TEST(ltx25_joint_second_pass_golden, the_sampler_given_the_engines_own_velocities_reproduces_its_states_to_the_bit) {
  golden::joint_pass::verify_arithmetic_given_the_engines_velocities(golden::joint_pass::second_pass());
}

// Each step run alone from the engine's states entering it: the joint transformer's and the sampler's local error at that noise level.
ZT_TEST(ltx25_joint_second_pass_golden, float32_steps_fed_the_engines_own_states_match_the_engines_steps) {
  zethus::host::Context ctx = mock_context();
  golden::joint_pass::verify(ctx, golden::joint_pass::second_pass(), zethus::DType::F32, golden::Mode::F32, golden::sampler::Feed::TeacherForced,
                             golden::sampler::steps_to_run(0));
}

// What a job would produce: every step starts from the states the native sampler made.
ZT_TEST(ltx25_joint_second_pass_golden, float32_pass_follows_the_engines_pass_step_by_step) {
  zethus::host::Context ctx = mock_context();
  golden::joint_pass::verify(ctx, golden::joint_pass::second_pass(), zethus::DType::F32, golden::Mode::F32, golden::sampler::Feed::FreeRunning,
                             golden::sampler::steps_to_run(0));
}

// The same pass with bfloat16 activations and the sampler's states still float32.
ZT_TEST(ltx25_joint_second_pass_golden, bfloat16_pass_stays_within_the_engines_own_noise_on_the_host_reference) {
  zethus::host::Context ctx = mock_context();
  golden::joint_pass::verify(ctx, golden::joint_pass::second_pass(), zethus::DType::BF16, golden::Mode::Bf16, golden::sampler::Feed::FreeRunning,
                             golden::sampler::steps_to_run(0));
}
