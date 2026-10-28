// The LTX 2.5 AUDIO stream on its own, on the REAL distilled checkpoint, on the host reference backend (the mock plugin), judged
// against the tensors that the engine's own audio modules produced (native/tools/ltx_audio_golden.py writes them under
// Temp/golden/; they are never committed, their summary is).
//
// The stream is 48 blocks of width 2048 (32 heads of 64, a feed-forward of 8192 with biases) on a one-axis RoPE over time, an
// input projection and an output head of its own, and the same timestep conditioning as the video stream. What is judged here is
// what the audio-only call of the engine's model does: audio latent in, audio velocity out. The audio/video cross attention that
// joins the two streams in a full pass is not part of it (the next step of the native work), and neither are the audio text
// connector (the context here is already at the stream's width), the audio VAE and the vocoder.
//
// The cases are the whole-transformer cases of the video stream and the sampler cases of its chain (ltx25_transformer_golden_test,
// ltx25_sampler_golden_test), run with audio_spec() and judged by the same rules (ltx25_golden.hpp, ltx25_transformer_golden.hpp,
// ltx25_sampler_golden.hpp):
//
//   the forward   every block given the engine's own input; the output head given the engine's last stream; the free-running
//                 float32 forward within the chain's own measured sensitivity; the bfloat16 forward within the engine's own
//                 bfloat16 noise
//   the chain     stage one's eight steps around the audio model: the sampler's arithmetic given the engine's velocities, every
//                 step fed the engine's latent, the free-running chain in float32, the free-running chain in bfloat16
//
// The noise of the chain is the golden's own. The engine draws the audio tensor's noise on a device generator that a CPU cannot
// reproduce, and its i-th draw is the tool's i-th step noise (see the summary's chain.parameters.noise): the sampler takes noise
// as input.
//
// Needs the checkpoint (ckpts/ or ZETHUS_CKPTS_DIR) and the golden files; a case without them is skipped and the binary exits 77
// so CTest reports it as skipped, never as passed. ZETHUS_SAMPLER_STEPS=<n> runs only the first n steps of each chain.
#include "ltx25_sampler_golden.hpp"
#include "ltx25_transformer_golden.hpp"

namespace {

zethus::host::Context mock_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

const golden::StreamSpec& audio() { return golden::audio_spec(); }

}  // namespace

// Each of the 48 blocks, given the engine's own input for it, against the engine's output of it: the local error of every layer,
// with no upstream difference to amplify. The strict float32 rule.
ZT_TEST(ltx25_audio, float32_blocks_given_the_engines_own_inputs_match_at_every_depth) {
  zethus::host::Context ctx = mock_context();
  golden::transformer::verify_blocks_given_the_engines_inputs(ctx, zethus::DType::F32, golden::Mode::F32, {}, audio());
}

// The output head on the engine's last stream. The strict float32 rule.
ZT_TEST(ltx25_audio, float32_output_head_given_the_engines_stream_matches) {
  zethus::host::Context ctx = mock_context();
  golden::transformer::verify_head_given_the_engines_stream(ctx, {}, audio());
}

// Every stage of the free-running float32 forward against the engine's float32 tensors. The conditioning, the tables, the shift
// and the scale are judged strictly; the stages that depend on the 48 blocks are judged against the chain's own sensitivity,
// measured here first.
ZT_TEST(ltx25_audio, float32_forward_matches_the_engines_golden_within_the_chains_own_sensitivity) {
  zethus::host::Context ctx = mock_context();
  const golden::transformer::Drift drift = golden::transformer::measure_chain_sensitivity(ctx, {}, audio());
  golden::transformer::verify(ctx, zethus::DType::F32, golden::Mode::F32, {}, &drift, audio());
}

// The bfloat16 policy on the host reference: the same arithmetic model as the device (bfloat16 storage, float32 compute) without
// a device.
ZT_TEST(ltx25_audio, bfloat16_forward_stays_within_the_engines_own_noise_on_the_host_reference) {
  zethus::host::Context ctx = mock_context();
  golden::transformer::verify(ctx, zethus::DType::BF16, golden::Mode::Bf16, {}, nullptr, audio());
}

// No transformer: the engine's velocity and noise of every step go in, the engine's estimates and latents are compared on the way
// out, to the bit up to the compiler's freedom.
ZT_TEST(ltx25_audio, the_sampler_given_the_engines_own_velocities_and_noise_reproduces_its_latents_to_the_bit) {
  golden::sampler::verify_arithmetic_given_the_engines_velocities(audio());
}

// Each step run alone from the engine's latent entering it: the audio model's and the sampler's local error at that noise level.
ZT_TEST(ltx25_audio, float32_steps_fed_the_engines_own_latent_match_the_engines_steps) {
  zethus::host::Context ctx = mock_context();
  golden::sampler::verify(ctx, zethus::DType::F32, golden::Mode::F32, golden::sampler::Feed::TeacherForced, golden::sampler::steps_to_run(0), {},
                          audio());
}

// What a job would produce: every step starts from the latent the native sampler made, the engine's noise draws in.
ZT_TEST(ltx25_audio, float32_chain_follows_the_engines_chain_step_by_step) {
  zethus::host::Context ctx = mock_context();
  golden::sampler::verify(ctx, zethus::DType::F32, golden::Mode::F32, golden::sampler::Feed::FreeRunning, golden::sampler::steps_to_run(0), {},
                          audio());
}

// The same chain with bfloat16 activations and the sampler's state still float32.
ZT_TEST(ltx25_audio, bfloat16_chain_stays_within_the_engines_own_noise_on_the_host_reference) {
  zethus::host::Context ctx = mock_context();
  golden::sampler::verify(ctx, zethus::DType::BF16, golden::Mode::Bf16, golden::sampler::Feed::FreeRunning, golden::sampler::steps_to_run(0), {},
                          audio());
}
