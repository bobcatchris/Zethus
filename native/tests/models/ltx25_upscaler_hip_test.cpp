// The LTX 2.5 latent upscalers with the REAL checkpoints on the GPU: the HIP plugin running the 3D convolutions (up to
// 4096 output channels in the spatial upsampling convolution), the GroupNorm statistics as grouped full-grid reduction
// convolutions with the per-channel affine applied by ROW_NORM, both pixel shuffles, judged against the golden tensors
// that the engine's own LatentUpsampler produced (native/tools/ltx_upscaler_golden.py writes them under Temp/golden/;
// they are never committed).
//
// This is the device half of Z-109. The host half (ltx25_upscaler_golden_test) pins the graph, the weight reader and the
// layouts on the host reference; what can still be wrong here is the device: the convolution kernel on the real shapes
// (a kernel covering the whole grid for the norms, grouped reductions), the depth-to-space kernel with and without the
// dropped frame, and the memory the run holds (the runner's memory timeline judges the shared GPU memory against the
// 256 MiB floor). The comparison is the same code (ltx25_upscaler_golden.hpp) with the same stated tolerances:
//
//   float32   relative L2 <= max(1.5e-4, 3 * the engine's float32 noise)
//   bfloat16  within three times the engine's own bfloat16 error (floor 2e-3)
//
// This binary creates a HIP context, so it needs the GPU lease. Without it (ZETHUS_GPU_LEASE_HELD != 1) it exits 77 and
// CTest reports it skipped, never passed. Run it through native/tools/run_gpu_gemm_check.ps1 -Test
// ltx25_upscaler_hip_test, which takes the lease, exports the variable, samples the process' GPU memory and releases
// the lease afterwards. A case without the files or the golden files is skipped the same way, before the device is touched.
#include "ltx25_upscaler_golden.hpp"

namespace {

zethus::host::Context hip_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "hip"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

}  // namespace

namespace gu = golden::upscaler;

ZT_TEST(ltx25_upscaler_hip, spatial_float32_matches_the_engine) {
  gu::require_files();
  zethus::host::Context ctx = hip_context();
  gu::verify(ctx, gu::kSpatial, zethus::DType::F32, golden::Mode::F32);
}

ZT_TEST(ltx25_upscaler_hip, temporal_float32_matches_the_engine) {
  gu::require_files();
  zethus::host::Context ctx = hip_context();
  gu::verify(ctx, gu::kTemporal, zethus::DType::F32, golden::Mode::F32);
}

// The production path: bfloat16 weights and activations.
ZT_TEST(ltx25_upscaler_hip, spatial_bfloat16_stays_within_the_engines_own_noise) {
  gu::require_files();
  zethus::host::Context ctx = hip_context();
  gu::verify(ctx, gu::kSpatial, zethus::DType::BF16, golden::Mode::Bf16);
}

ZT_TEST(ltx25_upscaler_hip, temporal_bfloat16_stays_within_the_engines_own_noise) {
  gu::require_files();
  zethus::host::Context ctx = hip_context();
  gu::verify(ctx, gu::kTemporal, zethus::DType::BF16, golden::Mode::Bf16);
}
