// The LTX 2.5 text conditioning head with the REAL files on the GPU: the CUDA plugin, the feature projection and the eight-block embeddings
// connector of each stream, judged stage by stage against the golden tensors that the engine's own feature extractor and connectors
// produced (native/tools/ltx_connector_golden.py writes them under Temp/golden/; they are never committed: regenerate them on the CPU with that tool).
//
// This is the device half of the head's validation. The host half (ltx25_connector_golden_test) pins the graph, the weight reader and
// the ConvRot handling on the host reference; what can still be wrong here is the device: the 188160-wide product of the projection
// (float32 and bfloat16), the ConvRot rotation and the products of the eight blocks, the attention with its RoPE tables, and the memory
// the run holds (the runner's memory timeline judges the shared GPU memory against the 256 MiB floor). The comparison is the same code
// (ltx25_connector_golden.hpp) with the same stated tolerances:
//
//   float32 projection        relative L2 <= 2e-5 and largest absolute error <= 1e-4 * the peak
//   float32 teacher-forced    each block alone from the engine's own input: relative L2 <= 2e-5 and largest absolute error <= 1e-4 * peak
//   float32 free-running      every stage of the chain relative L2 <= 1.5e-4
//   bfloat16                  every stage within three times the engine's own bfloat16 error of that stage (floor 2e-3)
//
// This binary creates a CUDA context, so it needs the GPU lease. Without it (ZETHUS_GPU_LEASE_HELD != 1) it exits 77 and CTest reports it
// skipped, never passed. Run it through native/tools/run_gpu_check.py --test cuda_ltx25_connector_test, which takes the lease,
// exports the variable, samples the process' GPU memory and releases the lease afterwards. A case without the files or the golden file is
// skipped the same way, before the device is touched.
//
// STATUS: ported from the HIP lane's ltx25_connector_hip_test.cpp (the plugin it loads and the names changed; the harness, the goldens and the stated
// tolerances are the same files). A pass here is graph_verified evidence for this graph on exactly this device, driver, toolkit and binary and for
// nothing else; the receipts are in outputs/receipts (*_nvtp1_cuda_ltx25_connector_test_*.json).
#include "ltx25_connector_golden.hpp"

namespace {

zethus::host::Context cuda_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "cuda"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

// Every file and the golden are checked before a device context exists.
void require_files() {
  (void)golden::connector::need_component("text_embedding_projection");
  (void)golden::connector::need_component("video_connector");
  (void)golden::connector::need_component("audio_connector");
  { const golden::connector::File present; }
}

}  // namespace

namespace gc = golden::connector;

ZT_TEST(cuda_ltx25_connector, float32_projections_match_the_engines_features) {
  require_files();
  zethus::host::Context ctx = cuda_context();
  gc::verify_projection(ctx, gc::video(), zethus::DType::F32, golden::Mode::F32);
  gc::verify_projection(ctx, gc::audio(), zethus::DType::F32, golden::Mode::F32);
}

ZT_TEST(cuda_ltx25_connector, float32_blocks_fed_the_engines_own_inputs_match_the_engines_blocks) {
  require_files();
  zethus::host::Context ctx = cuda_context();
  gc::verify_connector(ctx, gc::video(), zethus::DType::F32, golden::Mode::F32, gc::Feed::TeacherForced);
  gc::verify_connector(ctx, gc::audio(), zethus::DType::F32, golden::Mode::F32, gc::Feed::TeacherForced);
}

ZT_TEST(cuda_ltx25_connector, float32_chains_follow_the_engines_chains) {
  require_files();
  zethus::host::Context ctx = cuda_context();
  gc::verify_connector(ctx, gc::video(), zethus::DType::F32, golden::Mode::F32, gc::Feed::FreeRunning);
  gc::verify_connector(ctx, gc::audio(), zethus::DType::F32, golden::Mode::F32, gc::Feed::FreeRunning);
}

ZT_TEST(cuda_ltx25_connector, bfloat16_projections_stay_within_the_engines_own_noise) {
  require_files();
  zethus::host::Context ctx = cuda_context();
  gc::verify_projection(ctx, gc::video(), zethus::DType::BF16, golden::Mode::Bf16);
  gc::verify_projection(ctx, gc::audio(), zethus::DType::BF16, golden::Mode::Bf16);
}

ZT_TEST(cuda_ltx25_connector, bfloat16_chains_stay_within_the_engines_own_noise) {
  require_files();
  zethus::host::Context ctx = cuda_context();
  gc::verify_connector(ctx, gc::video(), zethus::DType::BF16, golden::Mode::Bf16, gc::Feed::FreeRunning);
  gc::verify_connector(ctx, gc::audio(), zethus::DType::BF16, golden::Mode::Bf16, gc::Feed::FreeRunning);
}

// Hidden states to context on the device: the production path (bfloat16), the projection feeding the connector.
ZT_TEST(cuda_ltx25_connector, bfloat16_head_from_hidden_states_stays_within_the_engines_own_noise) {
  require_files();
  zethus::host::Context ctx = cuda_context();
  gc::verify_head(ctx, gc::video(), zethus::DType::BF16, golden::Mode::Bf16);
  gc::verify_head(ctx, gc::audio(), zethus::DType::BF16, golden::Mode::Bf16);
}
