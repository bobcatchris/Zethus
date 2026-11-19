// The LTX 2.5 vocoder with the REAL checkpoint on the GPU: the CUDA plugin running the two BigVGAN generators (transposed
// convolutions up to 1536 channels, the anti-aliased snake activations as depthwise transposed/strided convolutions around
// the SNAKE operation, the stage means), the causal STFT convolution and the 3x resampler, judged against the golden
// tensors that the engine's own VocoderWithBWE produced (native/tools/ltx_vocoder_golden.py writes them under
// Temp/golden/; they are never committed: regenerate them on the CPU with the tool named in the golden header).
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
// This binary creates a CUDA context, so it needs the GPU lease. Without it (ZETHUS_GPU_LEASE_HELD != 1) it exits 77 and
// CTest reports it skipped, never passed. Run it through native/tools/run_gpu_check.py --test
// cuda_ltx25_vocoder_test, which takes the lease, exports the variable, samples the process' GPU memory and releases
// the lease afterwards. A case without the file or the golden file is skipped the same way, before the device is touched.
//
// STATUS: ported from the HIP lane's ltx25_vocoder_hip_test.cpp (the plugin it loads and the names changed; the harness, the goldens
// and the stated tolerances are the same files). A pass here is graph_verified evidence for this component on exactly this device, driver, toolkit and
// binary and for nothing else; the receipts are in outputs/receipts (*_nvtp1_cuda_ltx25_vocoder_test_*.json).
#include "ltx25_vocoder_golden.hpp"

namespace {

zethus::host::Context cuda_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "cuda"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

}  // namespace

namespace gv = golden::vocoder;

ZT_TEST(cuda_ltx25_vocoder, float32_run_matches_the_engine) {
  gv::require_files();
  zethus::host::Context ctx = cuda_context();
  gv::verify(ctx, zethus::DType::F32, golden::Mode::F32);
}

// The production path: bfloat16 weights and activations.
ZT_TEST(cuda_ltx25_vocoder, bfloat16_run_stays_within_the_engines_own_noise) {
  gv::require_files();
  zethus::host::Context ctx = cuda_context();
  gv::verify(ctx, zethus::DType::BF16, golden::Mode::Bf16);
}
