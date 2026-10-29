// The LTX 2.5 vocoder with the REAL checkpoint on the GPU: the HIP plugin running the two BigVGAN generators (transposed
// convolutions up to 1536 channels, the anti-aliased snake activations as depthwise transposed/strided convolutions around
// the SNAKE operation, the stage means), the causal STFT convolution and the 3x resampler, judged against the golden
// tensors that the engine's own VocoderWithBWE produced (native/tools/ltx_vocoder_golden.py writes them under
// Temp/golden/; they are never committed).
//
// This is the device half of the vocoder's validation. The host half (ltx25_vocoder_golden_test) pins the graph, the
// weight reader and the layouts on the host reference; what can still be wrong here is the device: the transposed
// convolution kernel on the real shapes (stride 5 with an 11-tap kernel, the depthwise anti-alias filters, grouped
// cases), the snake and clamp kernels, and the memory the run holds (the runner's memory timeline judges the shared
// GPU memory against the 256 MiB floor). The comparison is the same code (ltx25_vocoder_golden.hpp) with the same
// stated tolerances:
//
//   float32   every judged stage relative L2 <= max(1.5e-4, 3 * the engine's float32 noise)
//   bfloat16  every judged stage within three times the engine's own bfloat16 error of that stage (floor 2e-3)
//
// This binary creates a HIP context, so it needs the GPU lease. Without it (ZETHUS_GPU_LEASE_HELD != 1) it exits 77 and
// CTest reports it skipped, never passed. Run it through native/tools/run_gpu_gemm_check.ps1 -Test
// ltx25_vocoder_hip_test, which takes the lease, exports the variable, samples the process' GPU memory and releases
// the lease afterwards. A case without the file or the golden file is skipped the same way, before the device is touched.
#include "ltx25_vocoder_golden.hpp"

namespace {

zethus::host::Context hip_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "hip"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

}  // namespace

namespace gv = golden::vocoder;

ZT_TEST(ltx25_vocoder_hip, float32_run_matches_the_engine) {
  gv::require_files();
  zethus::host::Context ctx = hip_context();
  gv::verify(ctx, zethus::DType::F32, golden::Mode::F32);
}

// The production path: bfloat16 weights and activations.
ZT_TEST(ltx25_vocoder_hip, bfloat16_run_stays_within_the_engines_own_noise) {
  gv::require_files();
  zethus::host::Context ctx = hip_context();
  gv::verify(ctx, zethus::DType::BF16, golden::Mode::Bf16);
}
