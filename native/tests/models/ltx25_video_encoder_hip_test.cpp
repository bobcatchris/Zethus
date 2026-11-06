// The LTX 2.5 video encoder with the REAL checkpoint on the GPU: the HIP plugin, the 14 steps of the encoder (3x3x3 convolutions as implicit
// GEMMs, the strided and grouped depthwise convolutions that are the downsamples' unshuffle and skip connection, PixelNorm + SiLU, the residual
// adds), judged stage by stage against the golden tensors that the engine's own VideoEncoder produced (native/tools/ltx_video_encoder_golden.py
// writes them under Temp/golden/; they are never committed).
//
// This is the device half of the encoder's validation. The host half (ltx25_video_encoder_golden_test) pins the graph, the weight reader and
// the layouts on the host reference; what can still be wrong here is the device: the convolution kernel on the real shapes (up to 1024 input
// and output channels), its strided and grouped forms (a depthwise convolution with a stride of 2 or 4 and one-hot or averaging weights), the
// first-frame replicate flag on a strided call, the row norm over 128 to 1024 channels, and the memory the run holds (the runner's memory
// timeline judges the shared GPU memory against the 256 MiB floor). The comparison is the same code (ltx25_video_encoder_golden.hpp) with the
// same stated tolerances:
//
//   float32, teacher-forced   each step alone from the engine's own input: relative L2 <= max(2e-5, 3 * the engine's own float32 noise),
//                             largest absolute error <= 1e-4 * the stage's peak
//   float32, free-running     every stage of the chain: relative L2 <= max(1.5e-4, 3 * the engine's float32 noise)
//   bfloat16                  every stage within three times the engine's own bfloat16 error of that stage (floor 2e-3)
//
// This binary creates a HIP context, so it needs the GPU lease. Without it (ZETHUS_GPU_LEASE_HELD != 1) it exits 77 and CTest reports it
// skipped, never passed. Run it through the lease-holding runner (native/tools/run_gpu_check_amd.py --test ltx25_video_encoder_hip_test on this
// Linux cell, native/tools/run_gpu_gemm_check.ps1 -Test ... on Windows), which takes the lease, exports the variable, samples the process' GPU
// memory and releases the lease afterwards. A case without the file or the golden files is skipped the same way, before the device is touched.
#include "ltx25_video_encoder_golden.hpp"

namespace {

zethus::host::Context hip_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "hip"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

}  // namespace

namespace ge = golden::video_encoder;

ZT_TEST(ltx25_video_encoder_hip, float32_steps_fed_the_engines_own_inputs_match_the_engines_steps) {
  ge::require_files();
  zethus::host::Context ctx = hip_context();
  ge::verify_teacher_forced(ctx, ge::kPicture);
  ge::verify_teacher_forced(ctx, ge::kClip);
}

ZT_TEST(ltx25_video_encoder_hip, float32_encode_follows_the_engines_encode) {
  ge::require_files();
  zethus::host::Context ctx = hip_context();
  ge::verify_encode(ctx, ge::kPicture, zethus::DType::F32, golden::Mode::F32);
  ge::verify_encode(ctx, ge::kClip, zethus::DType::F32, golden::Mode::F32);
}

// The production path: bfloat16 weights and activations.
ZT_TEST(ltx25_video_encoder_hip, bfloat16_encode_stays_within_the_engines_own_noise) {
  ge::require_files();
  zethus::host::Context ctx = hip_context();
  ge::verify_encode(ctx, ge::kPicture, zethus::DType::BF16, golden::Mode::Bf16);
  ge::verify_encode(ctx, ge::kClip, zethus::DType::BF16, golden::Mode::Bf16);
}
