// The WHOLE LTX 2.5 video transformer on the REAL distilled checkpoint on the host reference backend (the mock plugin), judged
// stage by stage against the golden tensors that the engine's own modules produced (native/tools/ltx_transformer_golden.py
// writes them under Temp/golden/; they are never committed, their summary is).
//
// This is the correctness half of the forward's validation: the arithmetic is the host reference's (a sequential
// double-precision sum per output), so a mismatch here is the runner, the conditioning formulas, the weight reader or the
// ConvRot handling, not a device. The device half runs the same comparison on the GPU plugin under the lease.
//
// Needs the checkpoint (ckpts/ or ZETHUS_CKPTS_DIR) and the golden file; a case without them is skipped and the binary exits
// 77 so CTest reports it as skipped, never as passed.
#include "ltx25_transformer_golden.hpp"

namespace {

zethus::host::Context mock_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

}  // namespace

// Each of the 48 blocks, given the engine's own input for it, against the engine's output of it: the local error of every
// layer, with no upstream difference to amplify. The strict float32 rule.
ZT_TEST(ltx25_transformer, float32_blocks_given_the_engines_own_inputs_match_at_every_depth) {
  zethus::host::Context ctx = mock_context();
  golden::transformer::verify_blocks_given_the_engines_inputs(ctx, zethus::DType::F32, golden::Mode::F32);
}

// The output head on the engine's last stream. The strict float32 rule.
ZT_TEST(ltx25_transformer, float32_output_head_given_the_engines_stream_matches) {
  zethus::host::Context ctx = mock_context();
  golden::transformer::verify_head_given_the_engines_stream(ctx);
}

// Every stage of the free-running float32 forward against the engine's float32 tensors. The conditioning, the tables, the
// shift and the scale are judged strictly; the stages that depend on the 48 blocks are judged against the chain's own
// sensitivity, measured here first (see ltx25_transformer_golden.hpp).
ZT_TEST(ltx25_transformer, float32_forward_matches_the_engines_golden_within_the_chains_own_sensitivity) {
  zethus::host::Context ctx = mock_context();
  const golden::transformer::Drift drift = golden::transformer::measure_chain_sensitivity(ctx);
  golden::transformer::verify(ctx, zethus::DType::F32, golden::Mode::F32, {}, &drift);
}

// The bfloat16 policy on the host reference: the same arithmetic model as the device (bfloat16 storage, float32 compute)
// without a device, so the policy is exercised on every machine that has the files.
ZT_TEST(ltx25_transformer, bfloat16_forward_stays_within_the_engines_own_noise_on_the_host_reference) {
  zethus::host::Context ctx = mock_context();
  golden::transformer::verify(ctx, zethus::DType::BF16, golden::Mode::Bf16);
}
