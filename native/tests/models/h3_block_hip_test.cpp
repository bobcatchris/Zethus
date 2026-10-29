// One MiniMax-H3 DiT block of the REAL checkpoint on the GPU: the HIP plugin (its GEMMs, its operation kernels and its
// fused attention), judged stage by stage against the golden tensors that the engine's own DiTBlock produced
// (native/tools/h3_block_golden.py writes them under Temp/golden/; they are never committed).
//
// This is the device half of the block's validation. The host half (h3_block_golden_test) pins the block graph, the
// weight reader and the ConvRot handling on the host reference; what can still be wrong here is the device: a kernel,
// a GEMM layout, a buffer offset, an operation the plugin answers Unsupported. The comparison is the same code
// (h3_golden.hpp) with the same stated rules:
//
//   float32  every stage within 2e-5 relative L2 error and 1e-4 of the stage's peak (absolute): the device arithmetic
//            is float32 throughout, so this is the strict check of the kernels, free of bfloat16 noise;
//   bfloat16 every stage within three times the engine's own bfloat16 error for that stage (floor 2e-3), with the
//            attention either the dense definition (the same graph the host test checks) or the plugin's fused
//            FLASH_ATTN (ABI 1.4), which is what the real run uses.
//
// The last case is not a comparison: it runs one real block at a realistic sequence length with the fused attention
// and reports what loading the block and running it cost, because the whole model is fifty of them per step.
//
// This binary creates a HIP context, so it needs the GPU lease. Without it (ZETHUS_GPU_LEASE_HELD != 1) it exits 77 and
// CTest reports it skipped, never passed. Run it through native/tools/run_gpu_gemm_check.ps1 -Test h3_block_hip_test,
// which takes the lease, exports the variable, samples the process' GPU memory and releases the lease afterwards. A case
// without the checkpoint or the golden files is skipped the same way.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "h3_golden.hpp"

namespace {

zethus::host::Context hip_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "hip"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

void run_case(std::uint32_t block, zethus::DType activation, h3_golden::Mode mode, zethus::h3::Attention attention) {
  // The checkpoint and the golden are checked first, so a machine without them skips before it touches the device.
  (void)h3_golden::need_checkpoint();
  { const h3_golden::GoldenFile present(block); }
  zethus::host::Context ctx = hip_context();
  h3_golden::verify(ctx, block, activation, mode, attention);
}

// A deterministic stream of values in (-1, 1): the timing case needs inputs, not meaningful ones.
class Stream {
 public:
  float next() {
    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    const std::uint32_t bits = static_cast<std::uint32_t>(state_ >> 40);  // 24 bits
    return static_cast<float>(bits) / 8388608.0F - 1.0F;
  }

 private:
  std::uint64_t state_ = 0x9E3779B97F4A7C15ULL;
};

}  // namespace

ZT_TEST(h3_hip, block_00_float32) { run_case(0, zethus::DType::F32, h3_golden::Mode::F32, zethus::h3::Attention::Dense); }
ZT_TEST(h3_hip, block_24_float32) { run_case(24, zethus::DType::F32, h3_golden::Mode::F32, zethus::h3::Attention::Dense); }
ZT_TEST(h3_hip, block_49_float32) { run_case(49, zethus::DType::F32, h3_golden::Mode::F32, zethus::h3::Attention::Dense); }

ZT_TEST(h3_hip, block_00_bfloat16_dense) { run_case(0, zethus::DType::BF16, h3_golden::Mode::Bf16, zethus::h3::Attention::Dense); }
ZT_TEST(h3_hip, block_24_bfloat16_dense) { run_case(24, zethus::DType::BF16, h3_golden::Mode::Bf16, zethus::h3::Attention::Dense); }

ZT_TEST(h3_hip, block_00_bfloat16_flash) { run_case(0, zethus::DType::BF16, h3_golden::Mode::Bf16, zethus::h3::Attention::Flash); }
ZT_TEST(h3_hip, block_24_bfloat16_flash) { run_case(24, zethus::DType::BF16, h3_golden::Mode::Bf16, zethus::h3::Attention::Flash); }
ZT_TEST(h3_hip, block_49_bfloat16_flash) { run_case(49, zethus::DType::BF16, h3_golden::Mode::Bf16, zethus::h3::Attention::Flash); }

// One real block (block 24) at 3840 rows - about the packed length of the 832x480, 22-frame job (text + two keyframes +
// audio + 2730 target video rows) - bfloat16 with the fused attention. Reports the load (decode the int8 ConvRot weights
// to bfloat16 and upload them) and the run, several times, so the first-use cost is visible apart from the steady state.
ZT_TEST(h3_hip, block_timing_flash_3840_rows) {
  constexpr std::uint32_t kRows = 3840;
  constexpr std::uint32_t kTimesteps = 3;
  (void)h3_golden::need_checkpoint();
  const std::filesystem::path checkpoint_path = h3_golden::need_checkpoint();
  zethus::host::Context ctx = hip_context();

  zethus::Result<zethus::SafetensorsFile> checkpoint = zethus::SafetensorsFile::open(checkpoint_path);
  ZT_REQUIRE_OK(checkpoint);
  const zethus::h3::BlockDims dims{};
  zethus::h3::CheckpointBlockSource source(checkpoint.value(), 24);

  const auto t0 = std::chrono::steady_clock::now();
  zethus::Result<zethus::h3::H3Block> block = zethus::h3::H3Block::create(ctx, dims, zethus::DType::BF16, source);
  ZT_REQUIRE_OK(block);
  const double load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  Stream stream;
  std::vector<float> x(static_cast<std::size_t>(kRows) * dims.hidden);
  for (float& v : x) v = stream.next();
  std::vector<float> temb(static_cast<std::size_t>(kTimesteps) * dims.time_dim);
  for (float& v : temb) v = 0.5F * stream.next();

  // The rotation angle of token i at pair p: i * inv_freq[p % 16], the engine's three axes of sixteen frequencies.
  std::vector<float> cos_table(static_cast<std::size_t>(kRows) * dims.rope_pairs);
  std::vector<float> sin_table(cos_table.size());
  for (std::uint32_t i = 0; i < kRows; ++i) {
    for (std::uint32_t p = 0; p < dims.rope_pairs; ++p) {
      const double inv_freq = 1.0 / std::pow(10000.0, static_cast<double>(2 * (p % 16)) / 32.0);
      const double angle = static_cast<double>(i) * inv_freq;
      cos_table[static_cast<std::size_t>(i) * dims.rope_pairs + p] = static_cast<float>(std::cos(angle));
      sin_table[static_cast<std::size_t>(i) * dims.rope_pairs + p] = static_cast<float>(std::sin(angle));
    }
  }
  zethus::Result<zethus::h3::RopeTables> rope = zethus::h3::RopeTables::create(ctx, dims, zethus::DType::BF16, kRows, cos_table, sin_table);
  ZT_REQUIRE_OK(rope);

  // text (timestep row 0, text tag), audio (row 1, audio tag), video (row 2, video tag): the engine's three groups.
  // The inputs are spans, so the data they view lives in named locals for the whole case.
  const std::vector<zethus::h3::Segment> segments = {{0, 256, 0 * 3 + zethus::h3::kModalityText},
                                                     {256, 84, 1 * 3 + zethus::h3::kModalityAudio},
                                                     {340, kRows - 340, 2 * 3 + zethus::h3::kModalityVideo}};
  zethus::h3::BlockInputs inputs;
  inputs.tokens = kRows;
  inputs.x = x;
  inputs.time_embedding = temb;
  inputs.segments = segments;
  inputs.rope = &rope.value();
  inputs.attention = zethus::h3::Attention::Flash;

  constexpr int kRuns = 5;
  double first = 0.0;
  double best = 1e30;
  double total = 0.0;
  for (int run = 0; run < kRuns; ++run) {
    zethus::Result<zethus::h3::BlockResult> result = block.value().run(inputs, false);
    ZT_REQUIRE_OK(result);
    const double seconds = result.value().seconds;
    if (run == 0) first = seconds;
    else {
      best = std::min(best, seconds);
      total += seconds;
    }
    bool finite = true;
    for (std::size_t i = 0; i < result.value().x.size(); i += 97) finite = finite && std::isfinite(result.value().x[i]);
    ZT_CHECK(finite);
  }
  const double steady = total / (kRuns - 1);
  std::printf("h3 block 24, %u rows, bf16, FLASH attention:\n", kRows);
  std::printf("  load (decode + upload): %.3f s\n", load_seconds);
  std::printf("  run: first %.3f s, steady mean %.3f s, best %.3f s\n", first, steady, best);
  std::printf("  => 50 blocks: %.2f s compute per step if the weights were resident; +%.2f s per step to load every block once\n",
              50.0 * steady, 50.0 * load_seconds);
}
