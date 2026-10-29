// The LTX 2.5 text conditioning head with the REAL files (the bfloat16 feature projection and the two int8 ConvRot embeddings connectors)
// on the host reference backend (the mock plugin), judged stage by stage against the golden tensors that the engine's own feature
// extractor and connectors produced (native/tools/ltx_connector_golden.py writes them under Temp/golden/; they are never committed, their
// summary is).
//
// The cases ask separate questions (ltx25_connector_golden.hpp has the rules, written down before any native number was looked at):
//   the normalisation    the engine's per-token, per-layer scale factors and its flattened, masked rows (no backend)
//   the projection       the 188160 -> 4096 and 188160 -> 2048 layers, float32 and bfloat16
//   the connectors       each of the eight blocks run alone from the engine's own input (float32 teacher-forced), the chain from the
//                        registers (float32 free-running) and the chain in bfloat16, for each stream
//   the head             hidden states to context, all native: the projection feeding the connector
//
// The arithmetic is the host reference's (a sequential double-precision sum per output), so a mismatch here is the graph, the weight
// reader or the ConvRot handling, not a device. The device half (ltx25_connector_hip_test) runs the same comparisons on the GPU plugin.
//
// Needs the three files under ckpts/ (or ZETHUS_CKPTS_DIR) and the golden file; a case without them is skipped and the binary exits 77 so
// CTest reports it as skipped, never as passed.
#include "ltx25_connector_golden.hpp"

namespace {

zethus::host::Context mock_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

}  // namespace

namespace gc = golden::connector;

// No backend: the engine's scale factors and sample rows.
ZT_TEST(ltx25_connector_golden, the_normalisation_is_the_engines) { gc::verify_normalisation(); }

ZT_TEST(ltx25_connector_golden, float32_video_projection_matches_the_engines_features) {
  zethus::host::Context ctx = mock_context();
  gc::verify_projection(ctx, gc::video(), zethus::DType::F32, golden::Mode::F32);
}

ZT_TEST(ltx25_connector_golden, float32_audio_projection_matches_the_engines_features) {
  zethus::host::Context ctx = mock_context();
  gc::verify_projection(ctx, gc::audio(), zethus::DType::F32, golden::Mode::F32);
}

// Each of the eight blocks run alone from the engine's own input: the local error of the graph, the weights and the ConvRot rotation.
ZT_TEST(ltx25_connector_golden, float32_video_blocks_fed_the_engines_own_inputs_match_the_engines_blocks) {
  zethus::host::Context ctx = mock_context();
  gc::verify_connector(ctx, gc::video(), zethus::DType::F32, golden::Mode::F32, gc::Feed::TeacherForced);
}

ZT_TEST(ltx25_connector_golden, float32_audio_blocks_fed_the_engines_own_inputs_match_the_engines_blocks) {
  zethus::host::Context ctx = mock_context();
  gc::verify_connector(ctx, gc::audio(), zethus::DType::F32, golden::Mode::F32, gc::Feed::TeacherForced);
}

// What a job would produce: every block starts from what the native block before it produced.
ZT_TEST(ltx25_connector_golden, float32_video_chain_follows_the_engines_chain) {
  zethus::host::Context ctx = mock_context();
  gc::verify_connector(ctx, gc::video(), zethus::DType::F32, golden::Mode::F32, gc::Feed::FreeRunning);
}

ZT_TEST(ltx25_connector_golden, float32_audio_chain_follows_the_engines_chain) {
  zethus::host::Context ctx = mock_context();
  gc::verify_connector(ctx, gc::audio(), zethus::DType::F32, golden::Mode::F32, gc::Feed::FreeRunning);
}

// The bfloat16 policy on the host reference: the same arithmetic model as the device (bfloat16 storage, float32 compute) without a
// device, so the policy is exercised on every machine that has the files.
ZT_TEST(ltx25_connector_golden, bfloat16_video_projection_stays_within_the_engines_own_noise) {
  zethus::host::Context ctx = mock_context();
  gc::verify_projection(ctx, gc::video(), zethus::DType::BF16, golden::Mode::Bf16);
}

ZT_TEST(ltx25_connector_golden, bfloat16_audio_projection_stays_within_the_engines_own_noise) {
  zethus::host::Context ctx = mock_context();
  gc::verify_projection(ctx, gc::audio(), zethus::DType::BF16, golden::Mode::Bf16);
}

ZT_TEST(ltx25_connector_golden, bfloat16_video_chain_stays_within_the_engines_own_noise) {
  zethus::host::Context ctx = mock_context();
  gc::verify_connector(ctx, gc::video(), zethus::DType::BF16, golden::Mode::Bf16, gc::Feed::FreeRunning);
}

ZT_TEST(ltx25_connector_golden, bfloat16_audio_chain_stays_within_the_engines_own_noise) {
  zethus::host::Context ctx = mock_context();
  gc::verify_connector(ctx, gc::audio(), zethus::DType::BF16, golden::Mode::Bf16, gc::Feed::FreeRunning);
}

// Hidden states to context, all native: the projection's output (not the engine's) feeds the connector.
ZT_TEST(ltx25_connector_golden, float32_head_from_hidden_states_matches_the_engines_contexts) {
  zethus::host::Context ctx = mock_context();
  gc::verify_head(ctx, gc::video(), zethus::DType::F32, golden::Mode::F32);
  gc::verify_head(ctx, gc::audio(), zethus::DType::F32, golden::Mode::F32);
}

ZT_TEST(ltx25_connector_golden, bfloat16_head_from_hidden_states_stays_within_the_engines_own_noise) {
  zethus::host::Context ctx = mock_context();
  gc::verify_head(ctx, gc::video(), zethus::DType::BF16, golden::Mode::Bf16);
  gc::verify_head(ctx, gc::audio(), zethus::DType::BF16, golden::Mode::Bf16);
}
