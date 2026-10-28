// The JOINT forward of LTX 2.5 on the REAL distilled checkpoint, on the host reference backend (the mock plugin), judged against the
// tensors that the engine's own audio/video model produced (native/tools/ltx_joint_golden.py writes them under Temp/golden/; they
// are never committed, their summary is).
//
// The forward is what the engine's full model does for one denoising step of a video with sound: the video stream (4096 wide) and
// the audio stream (2048 wide), each with its own input projection, noise-level conditioning and position tables, 48 blocks in
// which each stream runs its self-attention and its text cross-attention, then the two streams attend to each other (the
// audio queries read the video, the video queries read the audio, both from the states as they stand after the text
// cross-attention, each update gated by its own stream's cross conditioning), then each stream's feed-forward; and each stream's
// output head. The streams' own parts are ltx25_transformer_golden_test and ltx25_audio_golden_test; what this adds is the cross
// phase and the plumbing around it: each stream's cross AdaLN heads, the cross position tables, the order of the updates.
//
// The cases are the whole-transformer cases of one stream, run for both streams together and judged by the same rules
// (ltx25_joint_golden.hpp, ltx25_golden.hpp):
//
//   every block given the engine's own two streams, all eight tensors of each block against the engine's
//   each output head given the engine's last stream
//   the free-running float32 forward within the chain's own measured sensitivity
//   the bfloat16 forward within the engine's own bfloat16 noise
//
// Needs the checkpoint (ckpts/ or ZETHUS_CKPTS_DIR) and the golden file; a case without them is skipped and the binary exits 77 so
// CTest reports it as skipped, never as passed. ZETHUS_JOINT_GOLDEN_LAYERS=<n> runs the n-block smoke golden instead (bring-up).
#include "ltx25_joint_golden.hpp"

namespace {

zethus::host::Context mock_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

}  // namespace

// Each of the joint blocks, given the engine's own streams for it, against the engine's tensors of it: the local error of every
// layer and of the cross phase, with no upstream difference to amplify. The strict float32 rule, all eight tensors.
ZT_TEST(ltx25_joint_golden, float32_blocks_given_the_engines_own_inputs_match_at_every_depth) {
  zethus::host::Context ctx = mock_context();
  golden::joint::verify_blocks_given_the_engines_inputs(ctx);
}

// Each output head on the engine's last stream. The strict float32 rule.
ZT_TEST(ltx25_joint_golden, float32_output_heads_given_the_engines_streams_match) {
  zethus::host::Context ctx = mock_context();
  golden::joint::verify_heads_given_the_engines_streams(ctx);
}

// Every stage of the free-running float32 forward against the engine's float32 tensors. The conditioning, the tables, the shift
// and the scale are judged strictly; the stages that depend on the blocks are judged against the chain's own sensitivity,
// measured here first.
ZT_TEST(ltx25_joint_golden, float32_forward_matches_the_engines_golden_within_the_chains_own_sensitivity) {
  zethus::host::Context ctx = mock_context();
  const golden::joint::Drift drift = golden::joint::measure_chain_sensitivity(ctx);
  golden::joint::verify(ctx, zethus::DType::F32, golden::Mode::F32, {}, &drift);
}

// The bfloat16 policy on the host reference: the same arithmetic model as the device (bfloat16 storage, float32 compute) without a
// device, every stage against the engine's float32 golden within three times the engine's own bfloat16 noise at that stage (and not
// below 2e-3). The engine's noise is the largest of several rounding realisations of its own chain (ltx_joint_golden.py).
ZT_TEST(ltx25_joint_golden, bfloat16_forward_stays_within_the_engines_own_noise_on_the_host_reference) {
  zethus::host::Context ctx = mock_context();
  golden::joint::verify(ctx, zethus::DType::BF16, golden::Mode::Bf16);
}
