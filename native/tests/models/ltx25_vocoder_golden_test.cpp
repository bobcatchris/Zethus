// The LTX 2.5 vocoder with the REAL checkpoint on the host reference backend, judged against the golden tensors the
// engine's own VocoderWithBWE produced (native/tools/ltx_vocoder_golden.py): a seeded mel of 9 frames through the base
// BigVGAN (1536 channels, x160), the causal STFT and log-mel, the bandwidth-extension BigVGAN (512 channels, x240) and
// the hann resampler skip, in float32, and the production bfloat16 path. The device half is ltx25_vocoder_hip_test; the
// rules both judge by are written in ltx25_vocoder_golden.hpp. Skipped without the checkpoint or the golden file.
#include "ltx25_vae_test_util.hpp"
#include "ltx25_vocoder_golden.hpp"

namespace gv = golden::vocoder;

ZT_TEST(ltx25_vocoder_golden, float32_run_matches_the_engine) {
  gv::require_files();
  zethus::host::Context ctx = zethus::ltx25::vae_test::mock_context();
  gv::verify(ctx, zethus::DType::F32, golden::Mode::F32);
}

ZT_TEST(ltx25_vocoder_golden, bfloat16_run_stays_within_the_engines_own_noise) {
  gv::require_files();
  zethus::host::Context ctx = zethus::ltx25::vae_test::mock_context();
  gv::verify(ctx, zethus::DType::BF16, golden::Mode::Bf16);
}
