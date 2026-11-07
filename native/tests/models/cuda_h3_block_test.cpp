// One MiniMax-H3 DiT block of the REAL checkpoint on the GPU: the CUDA plugin (its GEMMs, its operation kernels and its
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
// This binary creates a CUDA context, so it needs the GPU lease. Without it (ZETHUS_GPU_LEASE_HELD != 1) it exits 77 and
// CTest reports it skipped, never passed. Run it through native/tools/run_gpu_check.py --test cuda_h3_block_test,
// which takes the lease, exports the variable, samples the process' GPU memory and releases the lease afterwards. A case
// without the checkpoint or the golden files is skipped the same way.
//
// STATUS: ported from the HIP lane's h3_block_hip_test.cpp (the plugin it loads and the names changed; the harness h3_golden.hpp, the goldens and the
// stated tolerances are the same files). The golden files are regenerated on the CPU with native/tools/h3_block_golden.py (Temp/golden/, never
// committed). A pass here is graph_verified evidence for the H3 block on exactly this device, driver, toolkit and binary and for nothing else; the
// receipts are in outputs/receipts (*_nvtp1_cuda_h3_block_test_*.json). The "flash" cases run the plugin's own FLASH_ATTN kernel on the real q and k
// of blocks 0, 24 and 49 (block 49's logits are large: q and k reach 130 and 290 after their norm).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <vector>

#include "h3_golden.hpp"

namespace {

zethus::host::Context cuda_context() {
  static const zethus::Result<zethus::host::Plugin> plugin = zethus::host::Plugin::load(zethus::host::plugin_path(ZETHUS_BIN_DIR, "cuda"));
  ZT_REQUIRE_OK(plugin);
  zethus::Result<zethus::host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

void run_case(std::uint32_t block, zethus::DType activation, h3_golden::Mode mode, zethus::h3::Attention attention) {
  // The checkpoint and the golden are checked first, so a machine without them skips before it touches the device.
  (void)h3_golden::need_checkpoint();
  { const h3_golden::GoldenFile present(block); }
  zethus::host::Context ctx = cuda_context();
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

// ABI 1.6's DEQUANT_INT8 against the host's decode on the REAL layers: every int8 layer of three blocks to bfloat16 (what a run holds its
// weights in), and the smaller ones to float32 as well. Not a tolerance: the two forms of the weight must be the same bytes, which is what lets
// a block decode on the device and still be the block the host decode makes. The extents are the model's (the AdaLN layer is 96768 rows of
// 2688, whose element count is the largest the kernel indexes with 32 bits), which the conformance suite's small cases are not.
ZT_TEST(h3_cuda, the_device_decode_of_the_real_layers_is_the_host_decode_byte_for_byte) {
  const std::filesystem::path checkpoint_path = h3_golden::need_checkpoint();
  zethus::host::Context ctx = cuda_context();
  zethus::Result<zethus::SafetensorsFile> checkpoint = zethus::SafetensorsFile::open(checkpoint_path);
  ZT_REQUIRE_OK(checkpoint);
  constexpr std::uint64_t kFloat32Limit = 80ULL * 1000 * 1000;  // elements; a float32 copy of a bigger layer is gigabytes on both sides
  std::uint64_t layers = 0;
  std::uint64_t skipped = 0;
  std::uint64_t compared = 0;
  for (const std::uint32_t block : {0u, 24u, 49u}) {
    zethus::h3::CheckpointBlockSource source(checkpoint.value(), block);
    for (std::size_t i = 0; i < zethus::h3::kLinearSlotCount; ++i) {
      const auto slot = static_cast<zethus::h3::LinearSlot>(i);
      zethus::Result<zethus::ltx25::QuantizedLinear> rows = source.linear_quantized(slot);
      // the VSA gate is FastH3's: a checkpoint without it (the FL2VA one) simply has no such layer
      if (slot == zethus::h3::LinearSlot::Gate && !rows.ok() && rows.error().code == zethus::Errc::NotFound) continue;
      if (!rows.ok() && rows.error().code == zethus::Errc::Unsupported) {  // a layer the checkpoint stores in a float type: no device decode
        ++skipped;
        continue;
      }
      ZT_REQUIRE_OK(rows);
      const zethus::ltx25::QuantizedLinear& layer = rows.value();
      const std::uint64_t elements = static_cast<std::uint64_t>(layer.out_features) * layer.in_features;
      for (const zethus::DType storage : {zethus::DType::BF16, zethus::DType::F32}) {
        if (storage == zethus::DType::F32 && elements > kFloat32Limit) continue;
        zethus::Result<zethus::ltx25::EncodedLinear> want = source.linear_encoded(slot, storage);
        ZT_REQUIRE_OK(want);
        const std::uint64_t out_bytes = elements * zethus::dtype_size(storage);
        ZT_REQUIRE_EQ(want.value().weight_bytes, out_bytes);

        zethus::Result<zethus::host::Buffer> q_buffer = ctx.allocate(elements);
        zethus::Result<zethus::host::Buffer> scale_buffer = ctx.allocate(static_cast<std::uint64_t>(layer.out_features) * sizeof(float));
        zethus::Result<zethus::host::Buffer> out_buffer = ctx.allocate(out_bytes);
        ZT_REQUIRE_OK(q_buffer);
        ZT_REQUIRE_OK(scale_buffer);
        ZT_REQUIRE_OK(out_buffer);
        ZT_REQUIRE_OK(ctx.upload(q_buffer.value(), 0, std::as_bytes(layer.q)));
        ZT_REQUIRE_OK(ctx.upload(scale_buffer.value(), 0, std::as_bytes(std::span<const float>(layer.scale))));

        zethus_op_desc d = zethus::host::make_op_desc();
        d.kind = ZETHUS_OP_DEQUANT_INT8;
        d.dtype = static_cast<zethus_dtype>(storage);
        d.aux_dtype = static_cast<zethus_dtype>(zethus::DType::F32);
        d.rows = layer.out_features;
        d.cols = layer.in_features;
        const zethus::host::BufferRef refs[] = {{&q_buffer.value(), 0}, {&scale_buffer.value(), 0}, {&out_buffer.value(), 0}};
        ZT_REQUIRE_OK(ctx.op(d, refs));
        ZT_REQUIRE_OK(ctx.synchronize());

        std::vector<std::byte> got(static_cast<std::size_t>(out_bytes));
        ZT_REQUIRE_OK(ctx.download(out_buffer.value(), 0, got));
        const std::span<const std::byte> expected = want.value().weight_data();
        if (std::memcmp(got.data(), expected.data(), got.size()) != 0) {
          std::size_t first = 0;
          while (got[first] == expected[first]) ++first;
          zt::record_failure(__FILE__, __LINE__,
                             zethus::strf("block %u %s as %s: the device decode differs from the host decode, first at byte %llu of %llu",
                                          block, zethus::h3::linear_slot_name(slot), zethus::dtype_name(storage),
                                          static_cast<unsigned long long>(first), static_cast<unsigned long long>(out_bytes)));
        } else {
          ++compared;
        }
      }
      ++layers;
    }
  }
  std::printf("  %llu int8 layers, %llu decodes compared byte for byte, %llu layers not int8 (host decode only)\n", static_cast<unsigned long long>(layers),
              static_cast<unsigned long long>(compared), static_cast<unsigned long long>(skipped));
  ZT_CHECK(layers != 0 && compared >= layers);
}

ZT_TEST(h3_cuda, block_00_float32) { run_case(0, zethus::DType::F32, h3_golden::Mode::F32, zethus::h3::Attention::Dense); }
ZT_TEST(h3_cuda, block_24_float32) { run_case(24, zethus::DType::F32, h3_golden::Mode::F32, zethus::h3::Attention::Dense); }
ZT_TEST(h3_cuda, block_49_float32) { run_case(49, zethus::DType::F32, h3_golden::Mode::F32, zethus::h3::Attention::Dense); }

ZT_TEST(h3_cuda, block_00_bfloat16_dense) { run_case(0, zethus::DType::BF16, h3_golden::Mode::Bf16, zethus::h3::Attention::Dense); }
ZT_TEST(h3_cuda, block_24_bfloat16_dense) { run_case(24, zethus::DType::BF16, h3_golden::Mode::Bf16, zethus::h3::Attention::Dense); }

ZT_TEST(h3_cuda, block_00_bfloat16_flash) { run_case(0, zethus::DType::BF16, h3_golden::Mode::Bf16, zethus::h3::Attention::Flash); }
ZT_TEST(h3_cuda, block_24_bfloat16_flash) { run_case(24, zethus::DType::BF16, h3_golden::Mode::Bf16, zethus::h3::Attention::Flash); }
ZT_TEST(h3_cuda, block_49_bfloat16_flash) { run_case(49, zethus::DType::BF16, h3_golden::Mode::Bf16, zethus::h3::Attention::Flash); }

// One real block (block 24) at 3840 rows - about the packed length of the 832x480, 22-frame job (text + two keyframes +
// audio + 2730 target video rows) - bfloat16 with the fused attention. Reports the load (decode the int8 ConvRot weights
// to bfloat16 and upload them) and the run, several times, so the first-use cost is visible apart from the steady state.
ZT_TEST(h3_cuda, block_timing_flash_3840_rows) {
  constexpr std::uint32_t kRows = 3840;
  constexpr std::uint32_t kTimesteps = 3;
  (void)h3_golden::need_checkpoint();
  const std::filesystem::path checkpoint_path = h3_golden::need_checkpoint();
  zethus::host::Context ctx = cuda_context();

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

// A block of the 10Eros NVFP4-HQ file (its layers are stored as NVFP4 codes) on the card's 4-bit matrix units (ABI 1.19, BlockOptions::Nvfp4Compute::Fp4)
// against the same block with the weights decoded on the device and multiplied in bfloat16 (ABI 1.18, Dequant). The real block, the real activation recipe:
// the two products differ by the rounding of the activation to 4 bits (ComfyUI does the same for these files), so the outputs are near, not equal, and the
// distance is bounded by the five-block chain of the mock suite (0.31); what the 4-bit units are for is the time, so the case reports it and asks that
// they are clearly the faster. Skipped without the Eros checkpoint (ZETHUS_CKPTS_DIR) or on a card whose plugin has no 4-bit product (the create says so).
ZT_TEST(h3_cuda, an_eros_block_on_the_4bit_units_is_near_the_decoded_block_and_clearly_faster) {
  constexpr std::uint32_t kRows = 3840;
  constexpr std::uint32_t kTimesteps = 3;
  constexpr std::uint32_t kBlock = 24;
  const std::filesystem::path root = zethus::models::checkpoint_root(ZETHUS_REPO_ROOT_DIR);
  std::filesystem::path checkpoint_path;
  for (const zethus::models::h3::FileSpec& f : zethus::models::h3::eros_files()) {
    if (f.id != "transformer") continue;
    const auto found = zethus::models::locate_checkpoint(root, f.path);
    if (!found) ZT_SKIP("'" + std::string(f.path) + "' is not under " + zethus::path_to_utf8(root) + " (set ZETHUS_CKPTS_DIR)");
    checkpoint_path = *found;
  }
  zethus::host::Context ctx = cuda_context();
  zethus::Result<zethus::SafetensorsFile> checkpoint = zethus::SafetensorsFile::open(checkpoint_path);
  ZT_REQUIRE_OK(checkpoint);
  zethus::h3::BlockDims dims{};
  dims.time_dim = 16;  // the Eros file's AdaLN layer is [96768, 16]: it takes a row of a curve table (16 values), not the 2688-wide time embedding
  zethus::h3::CheckpointBlockSource source(checkpoint.value(), kBlock);

  const auto make = [&](zethus::h3::BlockOptions::Nvfp4Compute compute) {
    zethus::h3::BlockOptions options;
    options.nvfp4_compute = compute;
    zethus::Result<zethus::h3::H3Block> block = zethus::h3::H3Block::create(ctx, dims, zethus::DType::BF16, source, options);
    ZT_REQUIRE_OK(block);
    ZT_REQUIRE_OK(block.value().reload(source));  // what a job does: the layers come in from the file as the codes they are stored as
    return std::move(block).value();
  };
  zethus::h3::H3Block decoded = make(zethus::h3::BlockOptions::Nvfp4Compute::Dequant);
  zethus::h3::H3Block fp4 = make(zethus::h3::BlockOptions::Nvfp4Compute::Fp4);
  ZT_CHECK_EQ(decoded.weight_decode_counts().fp4_layers, 0u);
  ZT_CHECK(fp4.weight_decode_counts().fp4_layers >= 2u);  // qkv and fc1 at least; the output projection and fc2 of this block too when it stores them as NVFP4

  Stream stream;
  std::vector<float> x(static_cast<std::size_t>(kRows) * dims.hidden);
  for (float& v : x) v = stream.next();
  std::vector<float> temb(static_cast<std::size_t>(kTimesteps) * dims.time_dim);
  for (float& v : temb) v = 0.5F * stream.next();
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

  const auto time_runs = [&](zethus::h3::H3Block& block, std::vector<float>& out) {
    double best = 1e30;
    for (int run = 0; run < 5; ++run) {
      zethus::Result<zethus::h3::BlockResult> result = block.run(inputs, false);
      ZT_REQUIRE_OK(result);
      if (run > 0) best = std::min(best, result.value().seconds);  // the first run pays the first-use costs
      out = std::move(result.value().x);
    }
    return best;
  };
  std::vector<float> want, got;
  const double decoded_best = time_runs(decoded, want);
  const double fp4_best = time_runs(fp4, got);
  ZT_REQUIRE_EQ(got.size(), want.size());
  bool finite = true;
  for (std::size_t i = 0; i < got.size(); i += 97) finite = finite && std::isfinite(got[i]);
  ZT_CHECK(finite);
  const h3_golden::Distance d = h3_golden::distance(got, want);
  std::printf("eros block %u, %u rows, bf16, FLASH attention: decoded %.3f s, 4-bit units %.3f s (x%.2f); output rel_l2 %.3e, max |diff| %.3e (peak %.3e)\n",
              kBlock, kRows, decoded_best, fp4_best, decoded_best / fp4_best, d.rel_l2, d.max_abs, d.peak);
  ZT_CHECK(d.rel_l2 > 0.0);   // the activation is rounded to 4 bits: not the same arithmetic
  ZT_CHECK(d.rel_l2 <= 0.35);
  ZT_CHECK(fp4_best <= 0.9 * decoded_best);
}

// The AdaLN tables of a job's plan (H3Block::adaln_tables) on the REAL AdaLN layers of two blocks of the checkpoint (ConvRot group 64 with a bias:
// the layer the W8A8 path cannot take), on the device. A run that brings the table of a time embedding is the run that makes its own AdaLN from it,
// bit for bit, for one, two and three timestep rows (the product is the same GEMM at the same row count either way); and a block reloaded under the
// skip, its AdaLN layer left alone, runs with the tables of the block it was reloaded to as that block runs itself.
ZT_TEST(h3_cuda, the_adaln_tables_of_real_blocks_are_the_adaln_a_run_makes_itself_bit_for_bit) {
  constexpr std::uint32_t kRows = 384;
  const std::filesystem::path checkpoint_path = h3_golden::need_checkpoint();
  zethus::host::Context ctx = cuda_context();
  zethus::Result<zethus::SafetensorsFile> checkpoint = zethus::SafetensorsFile::open(checkpoint_path);
  ZT_REQUIRE_OK(checkpoint);
  const zethus::h3::BlockDims dims{};
  zethus::h3::CheckpointBlockSource source_a(checkpoint.value(), 24);
  zethus::h3::CheckpointBlockSource source_b(checkpoint.value(), 25);
  zethus::Result<zethus::h3::H3Block> block = zethus::h3::H3Block::create(ctx, dims, zethus::DType::BF16, source_a);
  ZT_REQUIRE_OK(block);
  zethus::Result<zethus::h3::H3Block> other = zethus::h3::H3Block::create(ctx, dims, zethus::DType::BF16, source_b);
  ZT_REQUIRE_OK(other);
  ZT_CHECK(!block.value().adaln_skipped());

  Stream stream;
  std::vector<float> x(static_cast<std::size_t>(kRows) * dims.hidden);
  for (float& v : x) v = stream.next();
  std::vector<float> cos_table(static_cast<std::size_t>(kRows) * dims.rope_pairs);
  std::vector<float> sin_table(cos_table.size());
  for (std::uint32_t i = 0; i < kRows; ++i) {
    for (std::uint32_t p = 0; p < dims.rope_pairs; ++p) {
      const double inv_freq = 1.0 / std::pow(10000.0, static_cast<double>(2 * (p % 16)) / 32.0);
      cos_table[static_cast<std::size_t>(i) * dims.rope_pairs + p] = static_cast<float>(std::cos(static_cast<double>(i) * inv_freq));
      sin_table[static_cast<std::size_t>(i) * dims.rope_pairs + p] = static_cast<float>(std::sin(static_cast<double>(i) * inv_freq));
    }
  }
  zethus::Result<zethus::h3::RopeTables> rope = zethus::h3::RopeTables::create(ctx, dims, zethus::DType::BF16, kRows, cos_table, sin_table);
  ZT_REQUIRE_OK(rope);

  // one, two and three timestep rows: the segments name the rows of the embedding (a row's AdaLN is three, one for each modality)
  const std::vector<zethus::h3::Segment> one_row = {{0, 64, 0 * 3 + zethus::h3::kModalityText},
                                                    {64, 64, 0 * 3 + zethus::h3::kModalityAudio},
                                                    {128, kRows - 128, 0 * 3 + zethus::h3::kModalityVideo}};
  const std::vector<zethus::h3::Segment> two_rows = {{0, 64, 0 * 3 + zethus::h3::kModalityText},
                                                     {64, 64, 1 * 3 + zethus::h3::kModalityAudio},
                                                     {128, kRows - 128, 1 * 3 + zethus::h3::kModalityVideo}};
  const std::vector<zethus::h3::Segment> three_rows = {{0, 64, 0 * 3 + zethus::h3::kModalityText},
                                                       {64, 64, 1 * 3 + zethus::h3::kModalityAudio},
                                                       {128, kRows - 128, 2 * 3 + zethus::h3::kModalityVideo}};
  const std::vector<const std::vector<zethus::h3::Segment>*> layouts = {&one_row, &two_rows, &three_rows};
  std::vector<std::vector<float>> embeddings;
  for (std::uint32_t rows = 1; rows <= 3; ++rows) {
    embeddings.emplace_back(static_cast<std::size_t>(rows) * dims.time_dim);
    for (float& v : embeddings.back()) v = 0.5F * stream.next();
  }
  std::vector<std::span<const float>> spans(embeddings.begin(), embeddings.end());

  const auto run = [&](zethus::h3::H3Block& b, std::size_t which, std::span<const float> modulation) {
    zethus::h3::BlockInputs inputs;
    inputs.tokens = kRows;
    inputs.x = x;
    if (modulation.empty()) inputs.time_embedding = embeddings[which];
    inputs.modulation = modulation;
    inputs.segments = *layouts[which];
    inputs.rope = &rope.value();
    inputs.attention = zethus::h3::Attention::Dense;
    return b.run(inputs, false);
  };

  // block 24: the tables of the three embeddings in one call, and each run that brings its table
  zethus::Result<std::vector<std::vector<float>>> tables = block.value().adaln_tables(spans);
  ZT_REQUIRE_OK(tables);
  ZT_REQUIRE_EQ(tables.value().size(), 3u);
  for (std::size_t i = 0; i < 3; ++i) {
    ZT_CHECK_EQ(tables.value()[i].size(), (i + 1) * zethus::h3::kModalities * zethus::h3::kAdaChunks * dims.hidden);
    zethus::Result<zethus::h3::BlockResult> own = run(block.value(), i, {});
    ZT_REQUIRE_OK(own);
    zethus::Result<zethus::h3::BlockResult> brought = run(block.value(), i, tables.value()[i]);
    ZT_REQUIRE_OK(brought);
    ZT_REQUIRE_EQ(brought.value().x.size(), own.value().x.size());
    if (!(brought.value().x == own.value().x)) {
      zt::record_failure(__FILE__, __LINE__, zethus::strf("block 24, %zu timestep row(s): the run with the table is not the run with its own AdaLN", i + 1));
    }
  }

  // block 25 as the block that was reloaded under the skip: its other four layers, block 24's AdaLN layer left where it was
  zethus::Result<std::vector<std::vector<float>>> other_tables = other.value().adaln_tables(spans);
  ZT_REQUIRE_OK(other_tables);
  block.value().set_adaln_skipped(true);
  ZT_CHECK(block.value().can_prefetch());
  ZT_REQUIRE_OK(block.value().reload(source_b));
  for (std::size_t i = 0; i < 3; ++i) {
    zethus::Result<zethus::h3::BlockResult> want = run(other.value(), i, {});
    ZT_REQUIRE_OK(want);
    zethus::Result<zethus::h3::BlockResult> got = run(block.value(), i, other_tables.value()[i]);
    ZT_REQUIRE_OK(got);
    if (!(got.value().x == want.value().x)) {
      zt::record_failure(__FILE__, __LINE__, zethus::strf("block 25 reloaded under the skip, %zu timestep row(s): not the block's own run", i + 1));
    }
  }
}
