// FastH3 Omni's VSA attention through the whole stack (Z-148, increment C3) on the mock backend plugin: a small gated model whose heads are
// 128 channels wide (the width the sparse kernels are written for), the pipeline runner over it, and the real H3VsaAttention behind the
// pipeline's sparse seam. No checkpoint, no GPU.
//
//   the junction  the block hands the provider its q, k, v, the gate and the output buffer with the strides and the spare row the provider
//                 expects (the provider's own test builds those calls by hand): with the gate layer at zero and every tile kept, 'vsa' is
//                 flash attention (the coarse branch is multiplied by zero and the fine branch attends to every row), to bfloat16
//                 resolution; with the gate in place it is not (the gate and the coarse branch are in the loop); with a budget it is not
//                 keep-all either (the selection is);
//   the run       a VSA run is a pure function of its inputs, the module's report is on the result (one layer per block per step, the
//                 tiles it kept), and the gate layer is read for the VSA run and for no other run (a flash run does not stream it);
//   the choice    the model decides the name: 'vsa' for the gated model, refused for an ungated one, `auto` is dense flash by the
//                 owner's ruling unless the module is asked to serve every job, and the two attention families do not answer to each other's name.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../models/h3_synthetic.hpp"
#include "zethus/core/h3_pipeline.hpp"
#include "zethus/core/h3_vsa.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;
using namespace zethus::h3;
using namespace zethus::h3::ref;

// ---------------------------------------------------------------------------------------------------------------------- the model

// The small model with heads of 128 channels and the VSA gate layer in every block.
TransformerDims gated_model() {
  TransformerDims t = small_model();
  t.block = flash_dims();
  t.blocks = 2;
  t.attention_gate = true;
  return t;
}

// The synthetic model seen through a window that counts how often the gate layer is asked for and, when told to, reads it as zeros.
class GateWatch final : public TransformerWeights {
 public:
  GateWatch(SyntheticModel& base, bool zero_gate) : base_(base), zero_(zero_gate) {}

  Result<LinearWeights> layer(std::string_view stem) override { return base_.layer(stem); }
  Result<std::vector<float>> vector(std::string_view key) override { return base_.vector(key); }
  std::unique_ptr<BlockWeightSource> refiner_source(std::uint32_t index) override { return base_.refiner_source(index); }
  std::unique_ptr<BlockWeightSource> block_source(std::uint32_t index) override {
    return std::make_unique<Block>(base_.block_source(index), this);
  }

  int gate_reads{0};

 private:
  class Block final : public BlockWeightSource {
   public:
    Block(std::unique_ptr<BlockWeightSource> inner, GateWatch* owner) : inner_(std::move(inner)), owner_(owner) {}
    Result<LinearWeights> linear(LinearSlot slot) override {
      Result<LinearWeights> w = inner_->linear(slot);
      if (slot == LinearSlot::Gate) {
        ++owner_->gate_reads;
        if (w && owner_->zero_) std::fill(w.value().weight.begin(), w.value().weight.end(), 0.0F);
      }
      return w;
    }
    Result<std::vector<float>> vector(VectorSlot slot) override { return inner_->vector(slot); }

   private:
    std::unique_ptr<BlockWeightSource> inner_;
    GateWatch* owner_;
  };

  SyntheticModel& base_;
  bool zero_;
};

// ------------------------------------------------------------------------------------------------------------------------ the job

std::filesystem::path fresh_dir(const std::string& name) {
  const std::filesystem::path dir = zt::scratch_dir() / name;
  std::error_code ignored;
  std::filesystem::remove_all(dir, ignored);
  std::filesystem::create_directories(dir);
  return dir;
}

PipelineJob pipeline_job(const StagedFiles& files, AttentionChoice attention, std::uint32_t steps, const std::filesystem::path& out_dir) {
  PipelineJob job;
  job.staged = files;
  job.steps = steps;
  job.shift = 12.0;
  job.audio_shift = 3.0;
  job.fps = 24.0;
  job.seed = 1234;
  job.attention = attention;
  job.activation = DType::BF16;
  job.output_dir = out_dir;
  return job;
}

std::vector<float> read_tensor_f32(const std::filesystem::path& path, const char* tensor) {
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  const TensorInfo* info = file.value().index().find(tensor);
  ZT_REQUIRE(info != nullptr);
  ZT_REQUIRE(info->dtype == DType::F32);
  Result<std::span<const std::byte>> bytes = file.value().tensor_bytes(*info);
  ZT_REQUIRE_OK(bytes);
  std::vector<float> out(static_cast<std::size_t>(info->element_count));
  ZT_REQUIRE_EQ(bytes.value().size(), out.size() * sizeof(float));
  if (!out.empty()) std::memcpy(out.data(), bytes.value().data(), bytes.value().size());
  return out;
}

struct Latents {
  std::vector<float> video, audio;
};

Latents latents_of(const PipelineResult& r) { return {read_tensor_f32(r.video.path, "video_latent"), read_tensor_f32(r.audio.path, "audio_latent")}; }

// Every tile kept in both regions: the module attends to the whole sequence.
VsaOptions keep_all() {
  VsaOptions o;
  o.sparsity = 0.0;
  o.ref_keep_rate = 1.0;
  return o;
}

// The scene: 16 latent frames of 4 x 4, so that the generated video has several tiles of its own to choose between.
Scene vsa_scene(const TransformerDims& dims, std::uint64_t seed) { return make_scene(dims, seed, true, true, 16, 4, 4, 3); }

constexpr std::uint32_t kSteps = 2;

struct World {
  TransformerDims dims = gated_model();
  SyntheticModel model{dims, 11};
  host::Context context = mock_context();
  Scene scene = vsa_scene(dims, 17);
  std::filesystem::path dir;
  StagedFiles files;
  explicit World(const std::string& name) {
    dir = fresh_dir(name);
    files = stage_scene(dir / "staged", scene);
  }
};

PipelineResult run_ok(H3PipelineRunner& runner, const PipelineJob& job) {
  Result<PipelineResult> done = runner.run(job, {});
  ZT_REQUIRE_OK(done);
  return std::move(done).value();
}

// ------------------------------------------------------------------------------------------------------------------- the junction

ZT_TEST(h3_vsa_pipeline, with_the_gate_at_zero_and_every_tile_kept_vsa_is_flash_and_with_the_gate_it_is_not) {
  World w("vsa_junction");
  GateWatch zero(w.model, true);
  GateWatch real(w.model, false);

  H3PipelineRunner flash_runner(w.context, w.dims, zero);
  const PipelineResult flash = run_ok(flash_runner, pipeline_job(w.files, AttentionChoice::Flash, kSteps, w.dir / "flash"));
  ZT_CHECK(flash.attention == AttentionChoice::Flash);
  ZT_CHECK_EQ(zero.gate_reads, 0);  // a flash run never streams the gate layer
  const Latents want = latents_of(flash);

  // the gate at zero, every tile kept: the same attention to bfloat16 resolution
  H3PipelineRunner zero_runner(w.context, w.dims, zero, make_vsa_factory(keep_all()));
  const PipelineResult vsa_zero = run_ok(zero_runner, pipeline_job(w.files, AttentionChoice::Vsa, kSteps, w.dir / "vsa_zero"));
  ZT_CHECK(vsa_zero.attention == AttentionChoice::Vsa);
  ZT_CHECK_EQ(vsa_zero.kernel, std::string("vsa"));
  ZT_CHECK(zero.gate_reads > 0);
  const Latents got = latents_of(vsa_zero);
  const double video_zero = rel_l2(got.video, want.video);
  const double audio_zero = rel_l2(got.audio, want.audio);
  std::printf("  vsa (gate 0, every tile) against flash: video %.3e, audio %.3e\n", video_zero, audio_zero);
  ZT_CHECK(video_zero <= 1.5e-2);
  ZT_CHECK(audio_zero <= 1.5e-2);

  // the gate in place: the coarse branch is added, and the result leaves flash far behind that resolution
  H3PipelineRunner real_runner(w.context, w.dims, real, make_vsa_factory(keep_all()));
  const PipelineResult vsa_real = run_ok(real_runner, pipeline_job(w.files, AttentionChoice::Vsa, kSteps, w.dir / "vsa_real"));
  const Latents gated = latents_of(vsa_real);
  const double video_gate = rel_l2(gated.video, want.video);
  std::printf("  vsa (gate on, every tile) against flash: video %.3e\n", video_gate);
  ZT_CHECK(video_gate > 4.0 * std::max(video_zero, 1e-3));

  // a budget: fewer tiles than keep-all, so the answer moves again, and the module says it kept less
  VsaOptions budget;
  budget.sparsity = 0.5;
  budget.ref_keep_rate = 0.5;
  H3PipelineRunner budget_runner(w.context, w.dims, real, make_vsa_factory(budget));
  const PipelineResult sparse = run_ok(budget_runner, pipeline_job(w.files, AttentionChoice::Vsa, kSteps, w.dir / "vsa_budget"));
  const Latents thinned = latents_of(sparse);
  const double video_budget = rel_l2(thinned.video, gated.video);
  std::printf("  vsa (budget) against vsa (every tile): video %.3e\n", video_budget);
  ZT_CHECK(video_budget > 1e-3);

  const auto density_of = [](const PipelineResult& r) {
    Result<json::Value> report = json::parse(r.attention_report);
    ZT_REQUIRE_OK(report);
    const json::Value* density = report.value().find("density");
    ZT_REQUIRE(density != nullptr && density->is_number());
    return density->as_number().f64;
  };
  ZT_CHECK_EQ(density_of(vsa_real), 1.0);
  ZT_CHECK(density_of(sparse) < 1.0);
  ZT_CHECK(density_of(sparse) > 0.0);
}

// ------------------------------------------------------------------------------------------------------------------------ the run

ZT_TEST(h3_vsa_pipeline, a_vsa_run_is_a_pure_function_of_its_inputs_and_its_report_is_on_the_result) {
  World w("vsa_run");
  GateWatch real(w.model, false);
  VsaOptions budget;
  budget.sparsity = 0.5;
  budget.ref_keep_rate = 0.5;
  H3PipelineRunner runner(w.context, w.dims, real, make_vsa_factory(budget));
  const PipelineResult first = run_ok(runner, pipeline_job(w.files, AttentionChoice::Vsa, kSteps, w.dir / "first"));
  const PipelineResult second = run_ok(runner, pipeline_job(w.files, AttentionChoice::Vsa, kSteps, w.dir / "second"));
  ZT_CHECK_EQ(first.video.sha256, second.video.sha256);
  ZT_CHECK_EQ(first.audio.sha256, second.audio.sha256);

  // the module's account: one layer per block per step, the tiles of the job's layout, nothing kept beyond what the budget says
  Result<json::Value> report = json::parse(first.attention_report);
  ZT_REQUIRE_OK(report);
  const auto number_of = [&](const char* key) {
    const json::Value* v = report.value().find(key);
    if (v == nullptr || !v->is_number()) zt::fatal(__FILE__, __LINE__, std::string("the report has no number '") + key + "'");
    return v->as_number().f64;
  };
  ZT_CHECK_EQ(number_of("layers"), static_cast<double>(kSteps * w.dims.blocks));
  ZT_CHECK_EQ(number_of("tile"), 128.0);
  ZT_CHECK_EQ(number_of("heads"), static_cast<double>(w.dims.block.heads));
  ZT_CHECK(number_of("video_tiles") >= 4.0);
  ZT_CHECK(number_of("tiles") == number_of("prefix_tiles") + number_of("video_tiles"));
  ZT_CHECK(number_of("kept_tiles") < number_of("dense_tiles"));
  ZT_CHECK_EQ(first.attention_note, std::string());
}

// ------------------------------------------------------------------------------------------------------------------------ the choice

ZT_TEST(h3_vsa_pipeline, the_model_decides_the_name_and_auto_is_dense_flash_unless_the_module_serves_every_job) {
  World w("vsa_choice");
  GateWatch real(w.model, false);

  {
    // `auto` by the owner's ruling: dense flash at every length, the budget still on the result, the reason on the receipt, the module
    // never begins a job and the gate layer is never streamed
    H3PipelineRunner runner(w.context, w.dims, real, make_vsa_factory(VsaOptions{}));
    const PipelineResult done = run_ok(runner, pipeline_job(w.files, AttentionChoice::Auto, kSteps, w.dir / "auto_default"));
    ZT_CHECK(done.attention == AttentionChoice::Flash);
    ZT_CHECK_EQ(done.kernel, std::string("flash"));
    ZT_CHECK(done.attention_budget_tiles > 0.0);
    ZT_CHECK(done.attention_note.find("visual-quality gate") != std::string::npos);
    ZT_CHECK(done.attention_report.empty());
    ZT_CHECK_EQ(real.gate_reads, 0);
  }
  {
    // the module asked to serve every job: `auto` is the module, which names itself on the receipt
    VsaOptions serve;
    serve.auto_serves = true;
    H3PipelineRunner runner(w.context, w.dims, real, make_vsa_factory(serve));
    const PipelineResult done = run_ok(runner, pipeline_job(w.files, AttentionChoice::Auto, kSteps, w.dir / "auto_serves"));
    ZT_CHECK(done.attention == AttentionChoice::Vsa);
    ZT_CHECK_EQ(done.kernel, std::string("vsa"));
    ZT_CHECK(!done.attention_report.empty());
    ZT_CHECK(real.gate_reads > 0);
  }
  {
    // by name, whatever `auto` is: 'vsa' runs; 'veda' is the other family's name and is refused for this model, as is 'vsa' for a model without
    // the gate layer; and a build with no module refuses 'vsa' by name rather than run another attention
    H3PipelineRunner runner(w.context, w.dims, real, make_vsa_factory(VsaOptions{}));
    ZT_CHECK(run_ok(runner, pipeline_job(w.files, AttentionChoice::Vsa, kSteps, w.dir / "named")).attention == AttentionChoice::Vsa);
    ZT_CHECK_ERR_MSG(runner.run(pipeline_job(w.files, AttentionChoice::Veda, kSteps, w.dir / "other"), {}), Errc::Unsupported,
                     "this model's sparse attention is VSA");
    H3PipelineRunner bare(w.context, w.dims, real);
    ZT_CHECK_ERR_MSG(bare.run(pipeline_job(w.files, AttentionChoice::Vsa, kSteps, w.dir / "bare"), {}), Errc::Unsupported, "no silent fallback");

    // a model without the gate layer: the same factory is refused by name for 'vsa' and never built
    TransformerDims ungated = w.dims;
    ungated.attention_gate = false;
    SyntheticModel plain(ungated, 11);
    H3PipelineRunner other(w.context, ungated, plain, make_vsa_factory(VsaOptions{}));
    ZT_CHECK_ERR_MSG(other.run(pipeline_job(w.files, AttentionChoice::Vsa, kSteps, w.dir / "ungated"), {}), Errc::Unsupported, "no VSA gate layer");
  }
}

}  // namespace
