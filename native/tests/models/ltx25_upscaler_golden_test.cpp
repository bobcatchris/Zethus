// The LTX 2.5 latent upscalers with the REAL checkpoints on the host reference backend, judged against the golden
// tensors the engine's own LatentUpsampler produced (native/tools/ltx_upscaler_golden.py): a seeded latent of
// 3 x 4 x 5 through the spatial upscaler (1024 mid channels, per-frame convolution and PixelShuffleND(2)) and the
// temporal upscaler (512 mid channels, 3D convolution and PixelShuffleND(1) with the first frame dropped), in
// float32 and in the production bfloat16. The device half is ltx25_upscaler_hip_test; the rules both judge by are
// written in ltx25_upscaler_golden.hpp. Skipped without the checkpoints or the golden files.
#include "ltx25_upscaler_golden.hpp"
#include "ltx25_vae_test_util.hpp"

namespace gu = golden::upscaler;

ZT_TEST(ltx25_upscaler_golden, spatial_float32_matches_the_engine) {
  gu::require_files();
  zethus::host::Context ctx = zethus::ltx25::vae_test::mock_context();
  gu::verify(ctx, gu::kSpatial, zethus::DType::F32, golden::Mode::F32);
}

ZT_TEST(ltx25_upscaler_golden, temporal_float32_matches_the_engine) {
  gu::require_files();
  zethus::host::Context ctx = zethus::ltx25::vae_test::mock_context();
  gu::verify(ctx, gu::kTemporal, zethus::DType::F32, golden::Mode::F32);
}

ZT_TEST(ltx25_upscaler_golden, spatial_bfloat16_stays_within_the_engines_own_noise) {
  gu::require_files();
  zethus::host::Context ctx = zethus::ltx25::vae_test::mock_context();
  gu::verify(ctx, gu::kSpatial, zethus::DType::BF16, golden::Mode::Bf16);
}

ZT_TEST(ltx25_upscaler_golden, temporal_bfloat16_stays_within_the_engines_own_noise) {
  gu::require_files();
  zethus::host::Context ctx = zethus::ltx25::vae_test::mock_context();
  gu::verify(ctx, gu::kTemporal, zethus::DType::BF16, golden::Mode::Bf16);
}
