// FastH3 Omni's REAL checkpoint through the native readers, with no device and no golden: the file the engine is asked to load carries every
// tensor the native transformer reads, under the name, kind and shape the code expects, and its own metadata says what the code, the
// manifest and the VSA module's defaults say. It is the check that stands between a family registered in the engine and a first run on
// the card that dies on the third tensor: a block 0 and a block 49 are read layer by layer, the whole file's 50 blocks by name and shape,
// the resident layers (AdaLN curve table, the stacked PDD heads, the patch and condition projections) through the weight source the
// transformer uses, and one streaming block with the VSA gate layer is made from the real int8 rows on the mock backend (the same create
// the run makes; the arithmetic of a forward is the synthetic golden's and the card's).
//
// Needs the checkpoint (ckpts/ or ZETHUS_CKPTS_DIR); a case without it is skipped and the binary exits 77 so CTest reports it as skipped,
// never as passed.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "h3_synthetic.hpp"
#include "zethus/core/backend_host.hpp"
#include "zethus/core/h3_block.hpp"
#include "zethus/core/h3_pipeline.hpp"
#include "zethus/core/h3_transformer.hpp"
#include "zethus/core/h3_vsa.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/models/h3.hpp"
#include "zethus/models/manifest.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

using namespace zethus;

namespace {

// The FastH3 transformer checkpoint opened, or a skip of the calling case.
SafetensorsFile open_checkpoint() {
  const std::filesystem::path root = models::checkpoint_root(ZETHUS_REPO_ROOT_DIR);
  for (const models::h3::FileSpec& f : models::h3::fasth3_omni_files()) {
    if (f.id != "transformer") continue;
    const std::optional<std::filesystem::path> found = models::locate_checkpoint(root, f.path);
    if (!found) ZT_SKIP("'" + std::string(f.path) + "' is not under " + path_to_utf8(root) + " (set ZETHUS_CKPTS_DIR)");
    Result<SafetensorsFile> file = SafetensorsFile::open(*found);
    ZT_REQUIRE_OK(file);
    return std::move(file).value();
  }
  zt::fatal(__FILE__, __LINE__, "the family has no transformer component");
}

host::Context mock_context() {
  // The streaming block with every layer in bfloat16 is 0.85 GB; the pretend device is host memory, so it can be as large as that needs.
#if defined(_WIN32)
  (void)_putenv_s("ZETHUS_MOCK_MEMORY_MB", "8192");
#else
  (void)setenv("ZETHUS_MOCK_MEMORY_MB", "8192", 1);
#endif
  static const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

// Whether the file has `name` with this dtype and shape; a mismatch is recorded by name, not as a bare count.
void expect_tensor(const SafetensorsFile& file, const std::string& name, DType dtype, std::vector<std::uint64_t> shape) {
  const TensorInfo* info = file.index().find(name);
  if (info == nullptr) {
    zt::record_failure(__FILE__, __LINE__, "the checkpoint has no tensor '" + name + "'");
    return;
  }
  const std::span<const std::uint64_t> got = info->shape();
  const bool same_shape = got.size() == shape.size() && std::equal(got.begin(), got.end(), shape.begin());
  if (info->dtype != dtype || !same_shape) {
    std::string have;
    for (const std::uint64_t d : got) have += (have.empty() ? "" : ", ") + std::to_string(d);
    zt::record_failure(__FILE__, __LINE__, "tensor '" + name + "' is " + std::string(dtype_name(info->dtype)) + " [" + have + "], expected " +
                                               std::string(dtype_name(dtype)));
  }
}

double number_of(const json::Value& root, std::string_view key) {
  const json::Value* v = root.find(key);
  if (v == nullptr || !v->is_number()) {
    zt::record_failure(__FILE__, __LINE__, "fasth3_inference has no number '" + std::string(key) + "'");
    return -1.0;
  }
  return v->as_number().f64;
}

}  // namespace

// What the file says about itself, against what the code assumes: the transformer's dims, the manifest's schedule and the VSA module's
// defaults. A checkpoint re-exported with other numbers fails here by name, before a job runs on the wrong ones.
ZT_TEST(h3_fasth3_real, the_checkpoints_metadata_is_what_the_code_and_the_manifest_say) {
  const SafetensorsFile file = open_checkpoint();
  const h3::TransformerDims dims = h3::fasth3_transformer_dims();

  const std::string* grid = file.index().find_metadata("adaln_curve_grid");
  ZT_REQUIRE(grid != nullptr);
  ZT_CHECK_EQ(*grid, std::to_string(dims.adaln_curve_grid));

  const std::string* inference = file.index().find_metadata("fasth3_inference");
  ZT_REQUIRE(inference != nullptr);
  Result<json::Value> parsed = json::parse(*inference);
  ZT_REQUIRE_OK(parsed);
  const json::Value& meta = parsed.value();

  ZT_CHECK_EQ(number_of(meta, "pdd_steps"), static_cast<double>(dims.pdd_steps));
  const json::Value* indices = meta.find("pdd_step_indices");
  ZT_REQUIRE(indices != nullptr && indices->is_array());
  const std::vector<json::Value>& listed = indices->as_array();
  ZT_REQUIRE(listed.size() >= 2);
  ZT_CHECK_EQ(static_cast<std::uint32_t>(listed.size()) - 1u, dims.pdd_sampler_steps);       // the sampler steps the heads were distilled for
  ZT_CHECK_EQ(number_of(meta, "num_inference_steps"), static_cast<double>(dims.pdd_sampler_steps));
  ZT_CHECK_EQ(number_of(meta, "guidance_scale"), 1.0);                                       // no guide: one model call per step
  ZT_CHECK_EQ(number_of(meta, "transformer_forwards"), static_cast<double>(dims.pdd_sampler_steps));

  // the manifest the engine reads says the same: the 8 step grid, its first sigma the checkpoint's own grid_max_t, VSA the one mode
  const models::ManifestFamilyFields fields = models::h3_fasth3_omni_family_fields();
  ZT_REQUIRE(!fields.stage_1_sigmas.empty());
  ZT_CHECK_EQ(fields.stage_1_sigmas.size(), static_cast<std::size_t>(dims.pdd_sampler_steps) + 1u);
  ZT_CHECK_NEAR(number_of(meta, "grid_max_t"), fields.stage_1_sigmas.front(), 1e-9);
  ZT_REQUIRE_EQ(fields.attention_modes.size(), 1u);
  ZT_CHECK_EQ(fields.attention_modes.front(), std::string("vsa"));

  // and so do the VSA module's defaults: the checkpoint's own sparsity, tile and keep rate for the reference tiles
  const h3::VsaOptions vsa;
  ZT_CHECK_NEAR(number_of(meta, "vsa_sparsity"), vsa.sparsity, 1e-6);  // the options hold single precision
  ZT_CHECK_EQ(number_of(meta, "vsa_tile_size"), static_cast<double>(vsa.tile));
  ZT_CHECK_NEAR(number_of(meta, "vsa_ref_keep_rate"), vsa.ref_keep_rate, 1e-6);
  const json::Value* policy = meta.find("vsa_ref_policy");
  ZT_REQUIRE(policy != nullptr && policy->is_string());
  ZT_CHECK_EQ(policy->as_string(), std::string("p2_multi_region"));  // the regions the provider's tile selection follows
}

// Every tensor of the 50 blocks and the refiner, by name, dtype and shape; then the resident layers through the transformer's own weight
// source and block 0 and 49 through the block source with the dims the code carries.
ZT_TEST(h3_fasth3_real, every_tensor_the_transformer_reads_is_there_with_its_shape) {
  const SafetensorsFile file = open_checkpoint();
  const h3::TransformerDims dims = h3::fasth3_transformer_dims();
  const std::uint64_t hidden = dims.block.hidden;
  const std::uint64_t inner = dims.block.inner();
  const std::uint64_t ffn = dims.block.ffn;
  const std::uint64_t time = dims.block.time_dim;

  // all the blocks, by the index alone (no tensor is decoded)
  for (std::uint32_t b = 0; b < dims.blocks; ++b) {
    const std::string p = "blocks." + std::to_string(b) + ".";
    expect_tensor(file, p + "norm1.weight", DType::BF16, {hidden});
    expect_tensor(file, p + "norm2.weight", DType::BF16, {hidden});
    expect_tensor(file, p + "attn.q_norm.weight", DType::BF16, {dims.block.head_dim});
    expect_tensor(file, p + "attn.k_norm.weight", DType::BF16, {dims.block.head_dim});
    expect_tensor(file, p + "attn.qkv_proj.weight", DType::I8, {3 * inner, hidden});
    expect_tensor(file, p + "attn.qkv_proj.weight_scale", DType::F32, {3 * inner, 1});
    expect_tensor(file, p + "attn.out_proj.weight", DType::I8, {hidden, inner});
    expect_tensor(file, p + "attn.out_proj.weight_scale", DType::F32, {hidden, 1});
    expect_tensor(file, p + "attn.gate_proj.weight", DType::I8, {inner, hidden});  // the VSA gate: the trained compression branch
    expect_tensor(file, p + "attn.gate_proj.weight_scale", DType::F32, {inner, 1});
    expect_tensor(file, p + "mlp.fc1.weight", DType::I8, {2 * ffn, hidden});
    expect_tensor(file, p + "mlp.fc1.weight_scale", DType::F32, {2 * ffn, 1});
    expect_tensor(file, p + "mlp.fc2.weight", DType::I8, {hidden, ffn});
    expect_tensor(file, p + "mlp.fc2.weight_scale", DType::F32, {hidden, 1});
    // the AdaLN curve linear: float32, 6 chunks of the hidden width for each of the 3 modalities, from the curve's 8 channels
    expect_tensor(file, p + "adaln_proj.linear.weight", DType::F32, {static_cast<std::uint64_t>(h3::kAdaChunks) * hidden * 3, time});
    expect_tensor(file, p + "adaln_proj.linear.bias", DType::F32, {static_cast<std::uint64_t>(h3::kAdaChunks) * hidden * 3});
  }
  // the token refiner's blocks are the base model's: bfloat16, no AdaLN of their own and no gate
  for (std::uint32_t b = 0; b < dims.refiner_blocks; ++b) {
    const std::string p = "token_refiner.blocks." + std::to_string(b) + ".";
    expect_tensor(file, p + "attn.qkv_proj.weight", DType::BF16, {3 * inner, hidden});
    expect_tensor(file, p + "attn.out_proj.weight", DType::BF16, {hidden, inner});
    expect_tensor(file, p + "mlp.fc1.weight", DType::BF16, {2 * ffn, hidden});
    expect_tensor(file, p + "mlp.fc2.weight", DType::BF16, {hidden, ffn});
    ZT_CHECK(file.index().find(p + "attn.gate_proj.weight") == nullptr);
    ZT_CHECK(file.index().find(p + "adaln_proj.linear.weight") == nullptr);
  }

  // the resident layers, read the way the transformer reads them
  h3::CheckpointTransformerWeights weights(file);
  const auto vector_of = [&](const char* key, std::size_t count) {
    Result<std::vector<float>> v = weights.vector(key);
    ZT_REQUIRE_OK(v);
    ZT_CHECK_EQ(v.value().size(), count);
  };
  vector_of("adaln_t_table", static_cast<std::size_t>(dims.adaln_curve_grid) * time);
  vector_of("rope.inv_freq", 16);  // 16 frequencies; the three axes (time, height, width) use them for the 48 rotated pairs
  vector_of("final_layer.norm.weight", hidden);
  vector_of("token_refiner.final_norm.weight", hidden);
  vector_of("pdd_heads.video_out.weight", static_cast<std::size_t>(dims.pdd_steps) * 96u * hidden);
  vector_of("pdd_heads.video_out.bias", static_cast<std::size_t>(dims.pdd_steps) * 96u);
  vector_of("pdd_heads.audio_out.weight", static_cast<std::size_t>(dims.pdd_steps) * 32u * hidden);
  vector_of("pdd_heads.audio_out.bias", static_cast<std::size_t>(dims.pdd_steps) * 32u);
  // the dense heads are dropped by the PDD rule: the file has none
  ZT_CHECK(file.index().find("final_layer.video_out.weight") == nullptr);
  ZT_CHECK(file.index().find("time_embedder.proj_in.weight") == nullptr);  // the curve table is the time embedder

  const auto layer_of = [&](const char* stem, std::uint32_t out, std::uint32_t in, bool bias) {
    Result<h3::LinearWeights> layer = weights.layer(stem);
    ZT_REQUIRE_OK(layer);
    ZT_CHECK_EQ(layer.value().out_features, out);
    ZT_CHECK_EQ(layer.value().in_features, in);
    ZT_CHECK_EQ(layer.value().weight.size(), static_cast<std::size_t>(out) * in);
    ZT_CHECK_EQ(layer.value().bias.size(), bias ? static_cast<std::size_t>(out) : std::size_t{0});
  };
  layer_of("video_patch_proj", dims.block.hidden, 96, true);
  layer_of("audio_patch_proj", dims.block.hidden, 32, true);
  layer_of("condition_proj", dims.block.hidden, dims.text_dim, true);
  layer_of("final_layer.adaln_proj.linear", 2 * dims.block.hidden, dims.block.time_dim, true);
  layer_of("blocks.0.adaln_proj.linear", h3::kAdaChunks * 3 * dims.block.hidden, dims.block.time_dim, true);
  layer_of("blocks.49.adaln_proj.linear", h3::kAdaChunks * 3 * dims.block.hidden, dims.block.time_dim, true);

  // the first and the last block through the source the streaming block takes its layers from: the int8 rows as stored, a scale per row
  for (const std::uint32_t b : {0u, dims.blocks - 1u}) {
    std::unique_ptr<h3::BlockWeightSource> source = weights.block_source(b);
    ZT_REQUIRE(source != nullptr);
    struct Want {
      h3::LinearSlot slot;
      std::uint32_t out;
      std::uint32_t in;
    };
    for (const Want& want : {Want{h3::LinearSlot::Qkv, static_cast<std::uint32_t>(3 * inner), static_cast<std::uint32_t>(hidden)},
                             Want{h3::LinearSlot::Out, static_cast<std::uint32_t>(hidden), static_cast<std::uint32_t>(inner)},
                             Want{h3::LinearSlot::Gate, static_cast<std::uint32_t>(inner), static_cast<std::uint32_t>(hidden)},
                             Want{h3::LinearSlot::Fc1, static_cast<std::uint32_t>(2 * ffn), static_cast<std::uint32_t>(hidden)},
                             Want{h3::LinearSlot::Fc2, static_cast<std::uint32_t>(hidden), static_cast<std::uint32_t>(ffn)}}) {
      Result<h3::QuantizedLinear> q = source->linear_quantized(want.slot);
      ZT_REQUIRE_OK(q);
      const std::string label = "block " + std::to_string(b) + " " + h3::linear_slot_name(want.slot);
      ZT_CHECK_EQ(q.value().out_features, want.out);
      ZT_CHECK_EQ(q.value().in_features, want.in);
      ZT_CHECK_EQ(q.value().scale.size(), static_cast<std::size_t>(want.out));
      ZT_CHECK_EQ(q.value().q.size(), static_cast<std::size_t>(want.out) * want.in);
      ZT_CHECK(q.value().rotation_group > 0 && want.in % q.value().rotation_group == 0);  // ConvRot groups tile the input exactly
      ZT_CHECK(q.value().bias.empty());
      (void)label;
    }
    for (const h3::VectorSlot slot : {h3::VectorSlot::Norm1, h3::VectorSlot::Norm2}) {
      Result<std::vector<float>> v = source->vector(slot);
      ZT_REQUIRE_OK(v);
      ZT_CHECK_EQ(v.value().size(), static_cast<std::size_t>(hidden));
    }
    for (const h3::VectorSlot slot : {h3::VectorSlot::QNorm, h3::VectorSlot::KNorm}) {
      Result<std::vector<float>> v = source->vector(slot);
      ZT_REQUIRE_OK(v);
      ZT_CHECK_EQ(v.value().size(), static_cast<std::size_t>(dims.block.head_dim));
    }
  }
}

// The streaming block of a FastH3 run, made from the real int8 rows with the VSA gate layer and without the AdaLN one (the curve's
// modulation comes from the host), and the same block without the gate (what a flash or dense run streams).
ZT_TEST(h3_fasth3_real, a_block_with_the_vsa_gate_is_made_from_the_real_weights) {
  const SafetensorsFile file = open_checkpoint();
  const h3::TransformerDims dims = h3::fasth3_transformer_dims();
  host::Context ctx = mock_context();
  for (const std::uint32_t index : {0u, dims.blocks - 1u}) {
    for (const bool with_gate : {true, false}) {
      h3::CheckpointBlockSource source(file, index);
      Result<h3::H3Block> block = h3::H3Block::create(ctx, dims.block, DType::BF16, source, {}, /*with_adaln=*/false, with_gate);
      ZT_REQUIRE_OK(block);
    }
  }
}

// A whole job, the pipeline the engine runs, on the real weights: eight sampled steps with the stacked PDD heads fused by each step's plan,
// the AdaLN curves made on the host, the refiner, the first block of the 50 with its VSA gate and the VSA attention over a small clip
// (a 4 x 8 x 8 grid of video tokens: two tiles, and the text and audio rows' own). It stops at the first block (TransformerDims::blocks is
// the only thing changed), so that the host reference finishes it; the card runs all fifty. What it proves is that the real file's shapes
// go through every stage of a job to two finite latents in the right shapes, with the schedule, the grid_max_t and the attention the receipt
// will say it ran - not that the picture is right (the golden of the synthetic model and the legacy anchor are that).
ZT_TEST(h3_fasth3_real, a_job_through_the_first_block_of_the_real_weights_runs_every_stage_with_vsa) {
  const SafetensorsFile file = open_checkpoint();
  h3::TransformerDims dims = h3::fasth3_transformer_dims();
  dims.blocks = 1;
  host::Context ctx = mock_context();
  h3::CheckpointTransformerWeights weights(file);
  h3::H3PipelineRunner runner(ctx, dims, weights, h3::make_vsa_factory(h3::VsaOptions{}));
  ZT_CHECK(runner.has_sparse_attention());

  const std::filesystem::path dir = zt::scratch_dir() / "h3_fasth3_real_job";
  std::error_code ignored;
  std::filesystem::remove_all(dir, ignored);
  const h3::ref::Scene scene = h3::ref::make_scene(dims, 91, /*with_first=*/false, /*with_last=*/false, 4, 16, 16, 12);
  h3::PipelineJob job;
  job.staged = h3::ref::stage_scene(dir, scene);
  job.steps = 8;
  job.shift = 12.0;        // the checkpoint's own video and audio shifts
  job.audio_shift = 3.0;
  job.grid_max_t = 0.999;
  job.attention = h3::AttentionChoice::Vsa;
  job.output_dir = dir / "out";

  std::vector<std::uint32_t> steps_seen;
  h3::PipelineCallbacks callbacks;
  callbacks.step = [&](std::uint32_t step, std::uint32_t, std::uint32_t, double) { steps_seen.push_back(step); };
  const auto began = std::chrono::steady_clock::now();
  Result<h3::PipelineResult> run = runner.run(job, callbacks);
  ZT_REQUIRE_OK(run);
  const h3::PipelineResult& result = run.value();
  std::printf("  [real weights, 1 block] %u steps in %.1f s (the first block's GEMMs on the host reference)\n", result.steps,
              std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count());

  ZT_CHECK_EQ(result.steps, 8u);
  ZT_CHECK_EQ(steps_seen.size(), std::size_t{8});
  ZT_CHECK(result.attention == h3::AttentionChoice::Vsa);
  ZT_CHECK_EQ(result.kernel, std::string("vsa"));
  ZT_CHECK_EQ(result.pdd_plans, 8u);  // one plan per sampler step, for each of the two streams
  ZT_CHECK_NEAR(result.grid_max_t, 0.999, 1e-12);
  ZT_CHECK(result.video.finite);
  ZT_CHECK(result.audio.finite);
  ZT_CHECK(result.video.std > 0.0 && result.audio.std > 0.0);
  ZT_CHECK(result.video.shape == (std::vector<std::uint64_t>{1, 24, 4, 16, 16}));
  ZT_CHECK(result.audio.shape == (std::vector<std::uint64_t>{1, 32, 2, 12}));
  ZT_CHECK(std::filesystem::is_regular_file(dir / "out" / "video_latent.safetensors"));
  ZT_CHECK(std::filesystem::is_regular_file(dir / "out" / "audio_latent.safetensors"));

  // the module's own account: a layer for every step of the one block, over the tiles of this clip, the family's trained budget
  Result<json::Value> report = json::parse(result.attention_report);
  ZT_REQUIRE_OK(report);
  const json::Value* layers = report->find("layers");
  ZT_REQUIRE(layers != nullptr && layers->is_number());
  ZT_CHECK_EQ(layers->as_number().u64, std::uint64_t{8});
  const json::Value* video_tiles = report->find("video_tiles");
  ZT_REQUIRE(video_tiles != nullptr && video_tiles->is_number());
  ZT_CHECK_EQ(video_tiles->as_number().u64, std::uint64_t{2});
}
