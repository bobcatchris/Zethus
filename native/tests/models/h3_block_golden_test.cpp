// One MiniMax H3 block of the REAL FL2VA checkpoint on the host reference backend (the mock plugin), judged stage by stage against
// the golden tensors that the engine's own block produced (native/tools/h3_block_golden.py writes them under Temp/golden/; they are
// never committed, their summary is native/tests/data/h3_block_golden.json).
//
// This is the correctness half of the block's validation: the arithmetic is the host reference's (a sequential double-precision sum per
// output), so a mismatch here is the block graph, the weight reader, the ConvRot handling or the partial RoPE, not a device. The
// device half runs the same comparison on the GPU plugin under the lease.
//
// Needs the checkpoint (ckpts/ or ZETHUS_CKPTS_DIR) and the golden files; a case without them is skipped and the binary exits 77 so
// CTest reports it as skipped, never as passed.
#include "h3_golden.hpp"

namespace {

zethus::host::Context mock_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

void run_case(std::uint32_t block, zethus::DType activation, h3_golden::Mode mode) {
  zethus::host::Context ctx = mock_context();
  h3_golden::verify(ctx, block, activation, mode);
}

}  // namespace

// The first, a middle and the last of the 50 blocks: three different sets of quantized weights and three different input scales.
ZT_TEST(h3_golden, block_00_float32) { run_case(0, zethus::DType::F32, h3_golden::Mode::F32); }
ZT_TEST(h3_golden, block_24_float32) { run_case(24, zethus::DType::F32, h3_golden::Mode::F32); }
ZT_TEST(h3_golden, block_49_float32) { run_case(49, zethus::DType::F32, h3_golden::Mode::F32); }

// The bfloat16 policy on the host reference: the same arithmetic model as the device (bfloat16 storage, float32 compute) without a
// device, so the policy is exercised on every machine that has the files.
ZT_TEST(h3_golden, block_00_bfloat16_on_the_host_reference) { run_case(0, zethus::DType::BF16, h3_golden::Mode::Bf16); }
ZT_TEST(h3_golden, block_24_bfloat16_on_the_host_reference) { run_case(24, zethus::DType::BF16, h3_golden::Mode::Bf16); }
