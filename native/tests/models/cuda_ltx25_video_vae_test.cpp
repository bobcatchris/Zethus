// The LTX 2.5 video decoder with the REAL checkpoint on the GPU: the CUDA plugin, the 13 steps of the decoder (3x3x3 convolutions as
// implicit GEMMs, PixelNorm + SiLU, the residual adds, the two pixel shuffles), judged stage by stage against the golden tensors that the
// engine's own VideoDecoder produced (native/tools/ltx_video_vae_golden.py writes them under Temp/golden/; they are never committed: regenerate them on the CPU with the tool named in the golden header).
//
// This is the device half of the decoder's validation. The host half (ltx25_video_vae_golden_test) pins the graph, the weight reader and
// the layouts on the host reference; what can still be wrong here is the device: the convolution kernel on the real shapes (up to 4096
// output channels, 1024 input channels), the row norm over 128 to 1024 channels, the shuffles, and the memory the run holds (the
// runner's memory timeline judges the shared GPU memory against the 256 MiB floor). The comparison is the same code
// (ltx25_video_vae_golden.hpp) with the same stated tolerances:
//
//   float32, teacher-forced   each step alone from the engine's own input: relative L2 <= max(2e-5, 3 * the engine's own float32 noise),
//                             largest absolute error <= 1e-4 * the stage's peak
//   float32, free-running     every stage of the chain: relative L2 <= max(1.5e-4, 3 * the engine's float32 noise)
//   bfloat16                  every stage within three times the engine's own bfloat16 error of that stage (floor 2e-3)
//
// This binary creates a CUDA context, so it needs the GPU lease. Without it (ZETHUS_GPU_LEASE_HELD != 1) it exits 77 and CTest reports it
// skipped, never passed. Run it through native/tools/run_gpu_check.py --test cuda_ltx25_video_vae_test, which takes the lease,
// exports the variable, samples the process' GPU memory and releases the lease afterwards. A case without the file or the golden file is
// skipped the same way, before the device is touched.
//
// STATUS: ported from the HIP lane's ltx25_video_vae_hip_test.cpp (the plugin it loads and the names changed; the harness, the goldens
// and the stated tolerances are the same files). A pass here is graph_verified evidence for this component on exactly this device, driver, toolkit and
// binary and for nothing else; the receipts are in outputs/receipts (*_nvtp1_cuda_ltx25_video_vae_test_*.json).
#include "ltx25_video_vae_golden.hpp"

namespace {

zethus::host::Context cuda_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "cuda"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

}  // namespace

namespace gv = golden::vae;

ZT_TEST(cuda_ltx25_video_vae, float32_steps_fed_the_engines_own_inputs_match_the_engines_steps) {
  gv::require_files();
  zethus::host::Context ctx = cuda_context();
  gv::verify_teacher_forced(ctx);
}

ZT_TEST(cuda_ltx25_video_vae, float32_decode_follows_the_engines_decode) {
  gv::require_files();
  zethus::host::Context ctx = cuda_context();
  gv::verify_decode(ctx, zethus::DType::F32, golden::Mode::F32);
}

// The production path: bfloat16 weights and activations.
ZT_TEST(cuda_ltx25_video_vae, bfloat16_decode_stays_within_the_engines_own_noise) {
  gv::require_files();
  zethus::host::Context ctx = cuda_context();
  gv::verify_decode(ctx, zethus::DType::BF16, golden::Mode::Bf16);
}
