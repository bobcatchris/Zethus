// The WHOLE MiniMax H3 model call of the REAL FL2VA checkpoint on the host reference backend (the mock plugin), judged tensor by tensor
// against the golden the engine's own MiniMaxH3Model.forward produced (native/tools/h3_transformer_golden.py writes it under
// Temp/golden/; it is never committed, its summary is native/tests/data/h3_transformer_golden.json).
//
// This is the correctness half of the transformer's validation: the arithmetic is the host reference's (a sequential double-precision
// sum per output), so a mismatch here is the call's graph - the patch projections, the time embedder, the condition projection and the
// token refiner, the packed sequence and its timesteps, the streamed blocks, the final layer - or the weight reader, never a device.
// The device half runs the same comparison on the GPU plugin under the lease (h3_transformer_hip_test). The rules are the ones stated at
// the top of h3_transformer_golden.hpp, written before any native number of the whole call was looked at.
//
// Needs the checkpoint (ckpts/ or ZETHUS_CKPTS_DIR) and the golden file; a case without them is skipped and the binary exits 77 so
// CTest reports it as skipped, never as passed.
#include "h3_transformer_golden.hpp"

namespace {

// The float32 call holds the streaming block (1.9 GB), the token refiner's block (1.5 GB) and the resident layers (0.3 GB) at once: more
// than the mock device's default 4 GiB. The host that runs this test backs a larger pretend device (it is host memory).
//
// Z-321: those 3.7 GB are the live blocks only. The process also holds the real checkpoint's weights and the goldens it compares
// against them, and its working set was measured at 23.9 to 31.4 GB with about 1.4 GB private - the rest mapped checkpoint pages.
// That total is why one case runs per process (two ctest entries) and why a reader should size a window from the total, not the blocks.
void size_the_pretend_device() {
#if defined(_WIN32)
  (void)_putenv_s("ZETHUS_MOCK_MEMORY_MB", "8192");
#else
  (void)setenv("ZETHUS_MOCK_MEMORY_MB", "8192", 1);
#endif
}

zethus::host::Context mock_context() {
  size_the_pretend_device();
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

}  // namespace

// Fifty blocks of float32 on the host reference: the strict float32 limits for every stage that does not depend on the chain, and the
// limits widened by the engine-measured noise sensitivity for the ones that do.
ZT_TEST(h3_transformer_golden, the_whole_call_in_float32_on_the_host_reference) {
  zethus::host::Context ctx = mock_context();
  h3t_golden::verify(ctx, zethus::DType::F32, h3t_golden::Mode::F32);
}

// The bfloat16 policy on the host reference: the same arithmetic model as the device (bfloat16 storage, float32 compute) without a
// device, so the policy is exercised on every machine that has the files.
ZT_TEST(h3_transformer_golden, the_whole_call_in_bfloat16_on_the_host_reference) {
  zethus::host::Context ctx = mock_context();
  h3t_golden::verify(ctx, zethus::DType::BF16, h3t_golden::Mode::Bf16);
}
