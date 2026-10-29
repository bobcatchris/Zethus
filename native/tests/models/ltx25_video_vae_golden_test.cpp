// The LTX 2.5 video decoder with the REAL checkpoint (ltx-2.5-22b_video_vae_bf16.safetensors) on the host reference backend (the mock
// plugin), judged stage by stage against the golden tensors that the engine's own VideoDecoder produced
// (native/tools/ltx_video_vae_golden.py writes them under Temp/golden/; they are never committed, their summary is).
//
// The cases ask separate questions (ltx25_video_vae_golden.hpp has the rules, written down before any native number was looked at):
//   float32, teacher-forced   each of the 13 steps (conv_in, nine up blocks, PixelNorm + SiLU, conv_out, unpatchify) run alone from the
//                             engine's own input: the local error of the graph, the weights and the layouts
//   float32, free-running     the whole decode from the latent, every step starting from what the native steps before it produced
//   bfloat16                  the whole decode with bfloat16 activations and weights, against the float32 golden, within three times the
//                             engine's own bfloat16 noise of every stage
//
// The arithmetic is the host reference's, so a mismatch here is the graph, the weight reader or a layout, not a device. The device half
// (ltx25_video_vae_hip_test) runs the same comparisons on the GPU plugin. The latent is small (2 x 2 x 2 positions, 9 x 64 x 64 pixels,
// about 49 billion multiply-adds) because the host reference is a plain loop; it is slow, which is why the matrix scripts leave this
// binary out and the real-files run takes it.
//
// Needs the checkpoint under ckpts/ (or ZETHUS_CKPTS_DIR) and the golden file; a case without them is skipped and the binary exits 77 so
// CTest reports it as skipped, never as passed.
#include "ltx25_video_vae_golden.hpp"

namespace {

zethus::host::Context mock_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

}  // namespace

namespace gv = golden::vae;

ZT_TEST(ltx25_video_vae_golden, float32_steps_fed_the_engines_own_inputs_match_the_engines_steps) {
  gv::require_files();
  zethus::host::Context ctx = mock_context();
  gv::verify_teacher_forced(ctx);
}

ZT_TEST(ltx25_video_vae_golden, float32_decode_follows_the_engines_decode) {
  gv::require_files();
  zethus::host::Context ctx = mock_context();
  gv::verify_decode(ctx, zethus::DType::F32, golden::Mode::F32);
}

ZT_TEST(ltx25_video_vae_golden, bfloat16_decode_stays_within_the_engines_own_noise) {
  gv::require_files();
  zethus::host::Context ctx = mock_context();
  gv::verify_decode(ctx, zethus::DType::BF16, golden::Mode::Bf16);
}
