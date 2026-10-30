// FastH3's transformer mode (Z-148): AdaLN curves and PDD heads, on the host reference backend (the mock plugin), against the tensors of the
// engine's own MiniMaxH3Model.forward for a small model of the same shape (native/tools/h3_fasth3_golden.py builds both files and commits
// them: the weights under the checkpoint's own tensor names, and the inputs and every recorded tensor of two sampler steps).
//
// What the engine does differently from the base model and this test pins:
//   * no time embedder: the embedding of a timestep is the interpolation of adaln_t_table at 1 - sigma, and every AdaLN (each block's, the
//     final layer's) is a float32 Linear of it with no SiLU in front;
//   * the final layer's norm is rounded to the activation type, then modulated in float32 (x * (1 + scale) + shift, each operation rounded)
//     and read by the heads in float32;
//   * each output head is 32 stacked heads fused by the step's plan: the base Linear plus a second Linear by the fused deltas.
//
// The limits are the strict float32 ones of the real-checkpoint transformer golden (h3_golden.hpp: relative L2 <= 2e-5, largest absolute
// error <= 1e-4 of the stage's peak), for every stage of a model three blocks deep; the bfloat16 run is judged against the engine's float32
// tensors like the synthetic transformer test does (the noise of the type). No checkpoint, no GPU.
//
// The second half (h3_fasth3_sampler) runs the whole job through H3PipelineRunner against the engine's latents after each of the eight Euler
// steps of the same model (h3_fasth3_sampler_golden.safetensors): the schedule scaled to grid_max_t, the scaled noise, the keyframe mix and
// the plan of every step, and the refusals of a model that was distilled for one number of steps.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "h3_synthetic.hpp"
#include "zethus/core/backend_host.hpp"
#include "zethus/core/h3_layout.hpp"
#include "zethus/core/h3_pdd.hpp"
#include "zethus/core/h3_pipeline.hpp"
#include "zethus/core/h3_transformer.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;
using namespace zethus::h3;

constexpr double kRelL2 = 2e-5;           // the strict float32 limits of h3_golden.hpp
constexpr double kMaxAbsOfPeak = 1e-4;
constexpr double kBf16RelL2 = 3e-2;       // eight roundings to bfloat16 deep, as the synthetic transformer test allows

host::Context mock_context() {
  static const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

std::filesystem::path data_file(const char* name) { return std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / name; }

std::uint32_t u32(const json::Value& object, const char* key) {
  const json::Value* field = object.find(key);
  ZT_REQUIRE(field != nullptr && field->is_number());
  return static_cast<std::uint32_t>(field->as_number().u64);
}

// The two committed files and what their metadata says about the run.
class Tiny {
 public:
  Tiny() {
    Result<SafetensorsFile> weights = SafetensorsFile::open(data_file("h3_fasth3_tiny_weights.safetensors"));
    ZT_REQUIRE_OK(weights);
    weights_.emplace(std::move(weights).value());
    Result<SafetensorsFile> golden = SafetensorsFile::open(data_file("h3_fasth3_tiny_golden.safetensors"));
    ZT_REQUIRE_OK(golden);
    golden_.emplace(std::move(golden).value());
    const std::string* text = golden_->index().find_metadata("zethus");
    ZT_REQUIRE(text != nullptr);
    Result<json::Value> parsed = json::parse(*text);
    ZT_REQUIRE_OK(parsed);
    meta_ = std::move(parsed).value();
    const json::Value* schema = meta_.find("schema");
    ZT_REQUIRE(schema != nullptr && schema->is_string());
    ZT_REQUIRE_EQ(schema->as_string(), std::string("zethus.native.h3_fasth3_golden/1"));
  }

  const SafetensorsFile& weights() const { return *weights_; }

  std::vector<float> f32(const std::string& name) const {
    const TensorInfo& info = need(name);
    if (info.dtype != DType::F32) zt::fatal(__FILE__, __LINE__, "golden tensor '" + name + "' is not float32");
    std::vector<float> out(static_cast<std::size_t>(info.element_count));
    std::memcpy(out.data(), bytes(info).data(), out.size() * sizeof(float));
    return out;
  }
  std::vector<double> f64(const std::string& name) const {
    const TensorInfo& info = need(name);
    if (info.dtype != DType::F64) zt::fatal(__FILE__, __LINE__, "golden tensor '" + name + "' is not float64");
    std::vector<double> out(static_cast<std::size_t>(info.element_count));
    std::memcpy(out.data(), bytes(info).data(), out.size() * sizeof(double));
    return out;
  }
  std::vector<std::int64_t> i64(const std::string& name) const {
    const TensorInfo& info = need(name);
    if (info.dtype != DType::I64) zt::fatal(__FILE__, __LINE__, "golden tensor '" + name + "' is not int64");
    std::vector<std::int64_t> out(static_cast<std::size_t>(info.element_count));
    std::memcpy(out.data(), bytes(info).data(), out.size() * sizeof(std::int64_t));
    return out;
  }
  bool has(const std::string& name) const { return golden_->index().find(name) != nullptr; }

  std::vector<std::uint32_t> steps() const {
    const json::Value* steps = meta_.find("steps");
    ZT_REQUIRE(steps != nullptr && steps->is_array());
    std::vector<std::uint32_t> out;
    for (const json::Value& s : steps->as_array()) out.push_back(static_cast<std::uint32_t>(s.as_number().u64));
    return out;
  }

  // The model as the committed run built it (the engine's constructor arguments, in this core's names).
  TransformerDims dims() const {
    const json::Value* model = meta_.find("model");
    ZT_REQUIRE(model != nullptr && model->is_object());
    TransformerDims d;
    d.block.hidden = u32(*model, "hidden_size");
    d.block.heads = u32(*model, "num_attention_heads");
    d.block.head_dim = u32(*model, "attention_head_dim");
    d.block.ffn = u32(*model, "ffn_hidden_size");
    d.block.time_dim = u32(*model, "time_embed_dim");
    d.block.rope_pairs = u32(*model, "rope_inv_freq_len") * kRopeAxes;
    d.block.norm_eps = 1e-5F;  // the engine's norm_eps and qk_norm_eps defaults
    d.blocks = u32(*model, "num_layers");
    d.refiner_blocks = u32(*model, "token_refiner_num_layers");
    d.text_dim = u32(*model, "text_dim");
    d.final_norm_eps = 1e-5F;
    d.adaln_curve_grid = u32(*model, "adaln_curve_grid");
    d.pdd_steps = u32(*model, "pdd_num_steps");
    d.pdd_sampler_steps = u32(meta_, "sampler_steps");  // the checkpoint's fasth3_inference: len(pdd_step_indices) - 1
    return d;
  }

  LayoutSpec layout_spec() const {
    LayoutSpec spec;
    for (const std::int64_t tag : i64("text_tags")) spec.text_tags.push_back(static_cast<std::uint8_t>(tag));
    const json::Value* grid = meta_.find("grid_frames_height_width");
    ZT_REQUIRE(grid != nullptr && grid->is_array() && grid->as_array().size() == 3);
    spec.latent_frames = static_cast<std::uint32_t>(grid->as_array()[0].as_number().u64);
    spec.latent_height = static_cast<std::uint32_t>(grid->as_array()[1].as_number().u64);
    spec.latent_width = static_cast<std::uint32_t>(grid->as_array()[2].as_number().u64);
    spec.audio_latents = u32(meta_, "audio_latents");
    const json::Value* keyframes = meta_.find("keyframes");
    ZT_REQUIRE(keyframes != nullptr && keyframes->is_array());
    for (const json::Value& k : keyframes->as_array()) {
      const json::Value* anchor = k.find("anchor");
      ZT_REQUIRE(anchor != nullptr && anchor->is_string());
      Keyframe keyframe;
      if (anchor->as_string() == "first") keyframe.anchor = Anchor::First;
      else if (anchor->as_string() == "last") keyframe.anchor = Anchor::Last;
      else zt::fatal(__FILE__, __LINE__, "the golden has a keyframe anchor this test does not build: " + anchor->as_string());
      keyframe.latent_frames = u32(k, "latent_frame_count");
      spec.keyframes.push_back(keyframe);
    }
    const json::Value* fps = meta_.find("fps");
    ZT_REQUIRE(fps != nullptr && fps->is_number());
    spec.video_time_scale = 24.0 / fps->as_number().f64;
    return spec;
  }

 private:
  const TensorInfo& need(const std::string& name) const {
    const TensorInfo* info = golden_->index().find(name);
    if (info == nullptr) zt::fatal(__FILE__, __LINE__, "the golden file has no tensor '" + name + "'");
    return *info;
  }
  std::span<const std::byte> bytes(const TensorInfo& info) const {
    Result<std::span<const std::byte>> data = golden_->tensor_bytes(info);
    ZT_REQUIRE_OK(data);
    return data.value();
  }

  std::optional<SafetensorsFile> weights_;
  std::optional<SafetensorsFile> golden_;
  json::Value meta_;
};

const Tiny& tiny() {
  static const Tiny files;
  return files;
}

using Seen = std::map<std::string, std::vector<float>>;

// One transformer on the committed weights with a job already begun; steps are run against it one after the other.
struct Rig {
  Rig(host::Context& ctx, const TransformerDims& dims, DType activation, const Tiny& files) : weights(files.weights()) {
    TransformerOptions options;
    options.attention = Attention::Dense;
    options.observe = [this](std::string_view name, std::span<const float> values) -> Status {
      seen[std::string(name)] = std::vector<float>(values.begin(), values.end());
      return {};
    };
    Result<H3Transformer> made = H3Transformer::create(ctx, dims, activation, weights, options);
    ZT_REQUIRE_OK(made);
    transformer.emplace(std::move(made).value());
    text = files.f32("text_states");
    condition = files.f32("condition_rows");
    JobInputs job;
    job.layout = files.layout_spec();
    job.text_states = text;
    job.condition_rows = condition;
    ZT_REQUIRE_OK(transformer->begin_job(job));
  }

  Result<StepOutputs> step(const Tiny& files, std::uint32_t index, bool with_plans) {
    video = files.f32("video_latent");
    audio = files.f32("audio_latent");
    sigma_video = files.f32("sigmas_video").at(index);
    sigma_audio = files.f32("sigmas_audio").at(index);
    plan_video = files.f64(zethus::strf("s%u.plan_video", index));
    plan_audio = files.f64(zethus::strf("s%u.plan_audio", index));
    StepInputs in;
    in.video = video;
    in.audio = audio;
    in.sigma_video = sigma_video;
    in.sigma_audio = sigma_audio;
    if (with_plans) {
      in.plan_video = plan_video;
      in.plan_audio = plan_audio;
    }
    return transformer->forward(in);
  }

  CheckpointTransformerWeights weights;
  std::optional<H3Transformer> transformer;
  Seen seen;
  std::vector<float> text, condition, video, audio;
  float sigma_video{0.0F}, sigma_audio{0.0F};
  std::vector<double> plan_video, plan_audio;
};

struct Distance {
  double rel_l2{0.0};
  double max_abs{0.0};
  double peak{0.0};
};

Distance distance(const std::vector<float>& got, const std::vector<float>& want) {
  Distance d;
  ZT_REQUIRE_EQ(got.size(), want.size());
  double diff = 0.0, norm = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double w = static_cast<double>(want[i]);
    const double e = static_cast<double>(got[i]) - w;
    diff += e * e;
    norm += w * w;
    d.max_abs = std::max(d.max_abs, std::fabs(e));
    d.peak = std::max(d.peak, std::fabs(w));
  }
  d.rel_l2 = norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);
  return d;
}

std::vector<std::string> stages(const TransformerDims& dims, bool first_step) {
  std::vector<std::string> order = {"time_embedding", "video_embeds", "audio_embeds", "hidden"};
  if (first_step) order.insert(order.begin() + 1, {"text_embeds", "cond_embeds"});  // made once, with the job
  for (std::uint32_t i = 0; i < dims.blocks; ++i) order.push_back(zethus::strf("block.%u", i));
  order.insert(order.end(), {"video_rows", "audio_rows"});
  return order;
}

// Every tensor the step reported and its two outputs against the engine's, under the limits `rel` and (float32 only) `abs_of_peak`.
void judge(const Rig& rig, const StepOutputs& out, const Tiny& files, std::uint32_t step, const TransformerDims& dims, bool first_step, double rel,
           double abs_of_peak, const char* label) {
  double worst = 0.0;
  const auto one = [&](const std::string& name, const std::vector<float>& got, const std::vector<float>& want) {
    const Distance d = distance(got, want);
    worst = std::max(worst, d.rel_l2);
    std::printf("  step %u %-16s rel_l2 %.3e  max_abs %.3e  peak %.3e  %s\n", step, name.c_str(), d.rel_l2, d.max_abs, d.peak, label);
    if (!(d.rel_l2 <= rel)) zt::record_failure(__FILE__, __LINE__, zethus::strf("%s step %u %s: rel_l2 %.3e over %.3e", label, step, name.c_str(), d.rel_l2, rel));
    if (abs_of_peak > 0.0 && !(d.max_abs <= abs_of_peak * d.peak)) {
      zt::record_failure(__FILE__, __LINE__, zethus::strf("%s step %u %s: max_abs %.3e over %.3e of the peak %.3e", label, step, name.c_str(), d.max_abs, abs_of_peak, d.peak));
    }
  };
  for (const std::string& name : stages(dims, first_step)) {
    const auto got = rig.seen.find(name);
    if (got == rig.seen.end()) {
      zt::record_failure(__FILE__, __LINE__, "the transformer did not report '" + name + "'");
      continue;
    }
    one(name, got->second, files.f32(zethus::strf("s%u.%s", step, name.c_str())));
  }
  one("video_out", out.video, files.f32(zethus::strf("s%u.video_out", step)));
  one("audio_out", out.audio, files.f32(zethus::strf("s%u.audio_out", step)));
  std::printf("  worst relative L2 error %.3e (%s)\n", worst, label);
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------------- tests

// Two sampler steps with their own plans against the engine's tensors, every stage: the curve embedding at two noise levels (both branches of
// the lerp), the hoisted modulation of every block, the float32 head modulation and the fused heads.
ZT_TEST(h3_fasth3_golden, the_whole_call_in_float32_matches_the_engine_stage_by_stage) {
  const Tiny& files = tiny();
  const TransformerDims dims = files.dims();
  host::Context ctx = mock_context();
  Rig rig(ctx, dims, DType::F32, files);
  bool first = true;
  for (const std::uint32_t step : files.steps()) {
    rig.seen.erase("time_embedding");
    Result<StepOutputs> out = rig.step(files, step, true);
    ZT_REQUIRE_OK(out);
    judge(rig, out.value(), files, step, dims, first, kRelL2, kMaxAbsOfPeak, "f32");
    first = false;
  }
}

// The same call in bfloat16: the engine's float32 tensors are the reference, the type's own noise is the allowance.
ZT_TEST(h3_fasth3_golden, the_whole_call_in_bfloat16_stays_near_the_engines_float32_tensors) {
  const Tiny& files = tiny();
  const TransformerDims dims = files.dims();
  host::Context ctx = mock_context();
  Rig rig(ctx, dims, DType::BF16, files);
  bool first = true;
  for (const std::uint32_t step : files.steps()) {
    Result<StepOutputs> out = rig.step(files, step, true);
    ZT_REQUIRE_OK(out);
    judge(rig, out.value(), files, step, dims, first, kBf16RelL2, 0.0, "bf16");
    // what the engine keeps in float32 is the float32 value in bfloat16 too: the curve embedding and the patch embeddings
    ZT_CHECK(distance(rig.seen.at("time_embedding"), files.f32(zethus::strf("s%u.time_embedding", step))).rel_l2 <= 1e-6);
    ZT_CHECK(distance(rig.seen.at("video_embeds"), files.f32(zethus::strf("s%u.video_embeds", step))).rel_l2 <= 1e-6);
    first = false;
  }
}

// A head that was never given a plan is the base head alone: an empty plan and the plan that puts everything on head 0 are the same call,
// to the bit, and a real plan moves the outputs.
ZT_TEST(h3_fasth3_golden, an_empty_plan_is_the_base_head_alone) {
  const Tiny& files = tiny();
  const TransformerDims dims = files.dims();
  host::Context ctx = mock_context();
  Rig rig(ctx, dims, DType::F32, files);
  const std::uint32_t step = files.steps().front();

  Result<StepOutputs> empty = rig.step(files, step, false);
  ZT_REQUIRE_OK(empty);

  std::vector<double> base_only(dims.pdd_steps, 0.0);
  base_only[0] = 1.0;
  StepInputs in;
  const std::vector<float> video = files.f32("video_latent"), audio = files.f32("audio_latent");
  in.video = video;
  in.audio = audio;
  in.sigma_video = files.f32("sigmas_video").at(step);
  in.sigma_audio = files.f32("sigmas_audio").at(step);
  in.plan_video = base_only;
  in.plan_audio = base_only;
  Result<StepOutputs> explicit_base = rig.transformer->forward(in);
  ZT_REQUIRE_OK(explicit_base);
  ZT_CHECK(empty.value().video == explicit_base.value().video);
  ZT_CHECK(empty.value().audio == explicit_base.value().audio);

  Result<StepOutputs> fused = rig.step(files, step, true);
  ZT_REQUIRE_OK(fused);
  ZT_CHECK(distance(fused.value().video, empty.value().video).max_abs > 1e-3);
  ZT_CHECK(distance(fused.value().audio, empty.value().audio).max_abs > 1e-3);
}

// A second step on the same transformer and a second job do not carry anything over: the step after a different one gives the engine's
// tensors again.
ZT_TEST(h3_fasth3_golden, a_step_is_the_same_whatever_ran_before_it_and_a_new_job_starts_clean) {
  const Tiny& files = tiny();
  const TransformerDims dims = files.dims();
  host::Context ctx = mock_context();
  Rig rig(ctx, dims, DType::F32, files);
  const std::vector<std::uint32_t> steps = files.steps();
  ZT_REQUIRE(steps.size() >= 2);
  Result<StepOutputs> first = rig.step(files, steps.front(), true);
  ZT_REQUIRE_OK(first);
  Result<StepOutputs> other = rig.step(files, steps.back(), true);
  ZT_REQUIRE_OK(other);
  Result<StepOutputs> again = rig.step(files, steps.front(), true);
  ZT_REQUIRE_OK(again);
  ZT_CHECK(first.value().video == again.value().video);
  ZT_CHECK(first.value().audio == again.value().audio);

  // a new job on the same transformer: the layout is rebuilt, the step is the first one again
  rig.transformer->end_job();
  JobInputs job;
  job.layout = files.layout_spec();
  job.text_states = rig.text;
  job.condition_rows = rig.condition;
  ZT_REQUIRE_OK(rig.transformer->begin_job(job));
  Result<StepOutputs> renewed = rig.step(files, steps.front(), true);
  ZT_REQUIRE_OK(renewed);
  ZT_CHECK(first.value().video == renewed.value().video);
  ZT_CHECK(first.value().audio == renewed.value().audio);
}

// The refusals of the mode: a curve table or a head stack that does not fit the model, and plans that are not the model's.
ZT_TEST(h3_fasth3_golden, refusals) {
  const Tiny& files = tiny();
  const TransformerDims dims = files.dims();
  host::Context ctx = mock_context();
  CheckpointTransformerWeights weights(files.weights());
  {
    TransformerDims bad = dims;
    bad.adaln_curve_grid = dims.adaln_curve_grid - 8;  // the table in the file has more rows than the model says
    Result<H3Transformer> t = H3Transformer::create(ctx, bad, DType::F32, weights);
    ZT_CHECK_ERR_MSG(t, Errc::InvalidArgument, "adaln_t_table");
  }
  {
    TransformerDims bad = dims;
    bad.adaln_curve_grid = 1;  // an interpolation needs two rows
    Result<H3Transformer> t = H3Transformer::create(ctx, bad, DType::F32, weights);
    ZT_CHECK_ERR(t, Errc::InvalidArgument);
  }
  {
    TransformerDims bad = dims;
    bad.pdd_steps = dims.pdd_steps / 2;  // the heads in the file are twice as many
    Result<H3Transformer> t = H3Transformer::create(ctx, bad, DType::F32, weights);
    ZT_CHECK_ERR_MSG(t, Errc::InvalidArgument, "pdd_heads.video_out");
  }
  {
    TransformerDims bad = dims;
    bad.pdd_steps = 1;  // one head is not a stack
    Result<H3Transformer> t = H3Transformer::create(ctx, bad, DType::F32, weights);
    ZT_CHECK_ERR(t, Errc::InvalidArgument);
  }

  Rig rig(ctx, dims, DType::F32, files);
  const std::uint32_t step = files.steps().front();
  const auto run_with = [&](std::span<const double> plan_video, std::span<const double> plan_audio) {
    StepInputs in;
    const std::vector<float> video = files.f32("video_latent"), audio = files.f32("audio_latent");
    in.video = video;
    in.audio = audio;
    in.sigma_video = files.f32("sigmas_video").at(step);
    in.sigma_audio = files.f32("sigmas_audio").at(step);
    in.plan_video = plan_video;
    in.plan_audio = plan_audio;
    return rig.transformer->forward(in);
  };
  const std::vector<double> good = files.f64(zethus::strf("s%u.plan_video", step));
  const std::vector<double> short_plan(good.begin(), good.end() - 1);
  ZT_CHECK_ERR_MSG(run_with(short_plan, {}), Errc::InvalidArgument, "plan");
  ZT_CHECK_ERR_MSG(run_with({}, short_plan), Errc::InvalidArgument, "audio head");
  std::vector<double> not_finite = good;
  not_finite[3] = std::nan("");
  ZT_CHECK_ERR_MSG(run_with(not_finite, {}), Errc::InvalidArgument, "not finite");
  // and the transformer still answers after a refusal
  ZT_CHECK_OK(run_with(good, {}));
}

// ----------------------------------------------------------------------------------------------------------------------- the sampler
//
// The whole job: what the gateway's pre-stage leaves (the unscaled noise tape, the text and its tags, each keyframe's latent and noise draw)
// run through H3PipelineRunner against the engine's latents after every Euler step (h3_fasth3_sampler_golden.safetensors). The pipeline makes
// the schedule scaled to grid_max_t, scales the noise, makes the PDD plans of every step and runs the eight steps; the engine side runs the
// same lines of MiniMaxH3Pipeline.generate around its own model call.

namespace {

// The committed sampler run.
class SamplerGolden {
 public:
  SamplerGolden() {
    Result<SafetensorsFile> file = SafetensorsFile::open(data_file("h3_fasth3_sampler_golden.safetensors"));
    ZT_REQUIRE_OK(file);
    file_.emplace(std::move(file).value());
    const std::string* text = file_->index().find_metadata("zethus");
    ZT_REQUIRE(text != nullptr);
    Result<json::Value> parsed = json::parse(*text);
    ZT_REQUIRE_OK(parsed);
    const json::Value* schema = parsed.value().find("schema");
    ZT_REQUIRE(schema != nullptr && schema->is_string());
    ZT_REQUIRE_EQ(schema->as_string(), std::string("zethus.native.h3_fasth3_sampler_golden/1"));
  }

  std::vector<float> f32(const std::string& name) const {
    const TensorInfo& info = need(name);
    if (info.dtype != DType::F32) zt::fatal(__FILE__, __LINE__, "sampler golden tensor '" + name + "' is not float32");
    std::vector<float> out(static_cast<std::size_t>(info.element_count));
    std::memcpy(out.data(), bytes(info).data(), out.size() * sizeof(float));
    return out;
  }
  std::vector<std::int64_t> i64(const std::string& name) const {
    const TensorInfo& info = need(name);
    if (info.dtype != DType::I64) zt::fatal(__FILE__, __LINE__, "sampler golden tensor '" + name + "' is not int64");
    std::vector<std::int64_t> out(static_cast<std::size_t>(info.element_count));
    std::memcpy(out.data(), bytes(info).data(), out.size() * sizeof(std::int64_t));
    return out;
  }
  std::vector<std::uint64_t> shape(const std::string& name) const {
    const TensorInfo& info = need(name);
    return std::vector<std::uint64_t>(info.dims.begin(), info.dims.begin() + info.rank);
  }

 private:
  const TensorInfo& need(const std::string& name) const {
    const TensorInfo* info = file_->index().find(name);
    if (info == nullptr) zt::fatal(__FILE__, __LINE__, "the sampler golden has no tensor '" + name + "'");
    return *info;
  }
  std::span<const std::byte> bytes(const TensorInfo& info) const {
    Result<std::span<const std::byte>> data = file_->tensor_bytes(info);
    ZT_REQUIRE_OK(data);
    return data.value();
  }
  std::optional<SafetensorsFile> file_;
};

const SamplerGolden& sampler_golden() {
  static const SamplerGolden golden;
  return golden;
}

std::filesystem::path fresh_dir(const std::string& name) {
  const std::filesystem::path dir = zt::scratch_dir() / name;
  std::error_code ignored;
  std::filesystem::remove_all(dir, ignored);
  std::filesystem::create_directories(dir);
  return dir;
}

// The golden's job as the files the pre-stage writes (float32 text: the engine's states are not bfloat16 values).
StagedFiles stage_sampler_job(const SamplerGolden& golden, const TransformerDims& dims, const std::filesystem::path& dir) {
  ref::Scene scene;
  scene.text_dim = dims.text_dim;
  for (const std::int64_t tag : golden.i64("text_tags")) scene.tags.push_back(static_cast<std::uint8_t>(tag));
  scene.text = golden.f32("text_states");
  const std::vector<std::uint64_t> grid = golden.shape("video_noise");  // [1, 24, frames, height, width]
  ZT_REQUIRE_EQ(grid.size(), std::size_t{5});
  scene.frames = static_cast<std::uint32_t>(grid[2]);
  scene.height = static_cast<std::uint32_t>(grid[3]);
  scene.width = static_cast<std::uint32_t>(grid[4]);
  scene.audio_latents = static_cast<std::uint32_t>(golden.shape("audio_noise")[3]);
  scene.video_noise = golden.f32("video_noise");
  scene.audio_noise = golden.f32("audio_noise");
  scene.first.present = true;
  scene.first.latent = golden.f32("keyframe.0.latent");
  scene.first.noise = golden.f32("keyframe.0.noise");
  scene.last.present = true;
  scene.last.latent = golden.f32("keyframe.1.latent");
  scene.last.noise = golden.f32("keyframe.1.noise");
  return ref::stage_scene(dir, scene, /*bf16_text=*/false);
}

// FastH3's job: the trained contract (eight Euler steps, video shift 12, audio shift 3, grid_max_t 0.999) on the dense reference attention in
// float32, the pair the engine's CPU golden is.
PipelineJob sampler_job(const StagedFiles& files, const std::filesystem::path& out_dir) {
  PipelineJob job;
  job.staged = files;
  job.steps = 8;
  job.shift = 12.0;
  job.audio_shift = 3.0;
  job.grid_max_t = 0.999;
  job.fps = 24.0;
  job.seed = 1234;
  job.attention = AttentionChoice::Dense;
  job.activation = DType::F32;
  job.output_dir = out_dir;
  return job;
}

// The one float32 tensor of a latent file the run left.
std::vector<float> read_latent(const std::filesystem::path& path, const char* tensor, std::vector<std::uint64_t>* shape = nullptr) {
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  ZT_REQUIRE_EQ(file.value().index().tensors.size(), std::size_t{1});
  const TensorInfo* info = file.value().index().find(tensor);
  ZT_REQUIRE(info != nullptr);
  ZT_REQUIRE(info->dtype == DType::F32);
  Result<std::span<const std::byte>> data = file.value().tensor_bytes(*info);
  ZT_REQUIRE_OK(data);
  std::vector<float> out(static_cast<std::size_t>(info->element_count));
  std::memcpy(out.data(), data.value().data(), out.size() * sizeof(float));
  if (shape != nullptr) shape->assign(info->dims.begin(), info->dims.begin() + info->rank);
  return out;
}

}  // namespace

// The eight-step run on the engine's own model, from the unscaled tape: the final video and audio latents against the engine's. A mistake in
// any of the schedule, the noise scale, the plans, the keyframe mix or the update shows as a difference far above the float32 noise of the
// model call (4e-7 per call), so the limit is the one of a single call.
ZT_TEST(h3_fasth3_sampler, eight_euler_steps_from_the_unscaled_tape_are_the_engines_run) {
  const Tiny& files = tiny();
  const SamplerGolden& golden = sampler_golden();
  const TransformerDims dims = files.dims();
  host::Context ctx = mock_context();
  CheckpointTransformerWeights weights(files.weights());
  const std::filesystem::path dir = fresh_dir("fasth3_sampler");
  const StagedFiles staged = stage_sampler_job(golden, dims, dir / "staged");

  H3PipelineRunner runner(ctx, dims, weights);
  const Result<PipelineResult> done = runner.run(sampler_job(staged, dir / "out"), {});
  ZT_REQUIRE_OK(done);
  const PipelineResult& result = done.value();
  ZT_CHECK_EQ(result.steps, 8u);
  ZT_CHECK_EQ(result.pdd_plans, 8u);
  ZT_CHECK(result.grid_max_t == 0.999);
  ZT_CHECK(result.attention == AttentionChoice::Dense);
  ZT_CHECK_EQ(result.keyframes, 2u);

  std::vector<std::uint64_t> video_shape, audio_shape;
  const std::vector<float> video = read_latent(result.video.path, "video_latent", &video_shape);
  const std::vector<float> audio = read_latent(result.audio.path, "audio_latent", &audio_shape);
  ZT_CHECK((video_shape == std::vector<std::uint64_t>{1, 24, 3, 4, 6}));
  ZT_CHECK((audio_shape == std::vector<std::uint64_t>{1, 32, 2, 4}));
  const Distance dv = distance(video, golden.f32("x.video.8"));
  const Distance da = distance(audio, golden.f32("x.audio.8"));
  std::printf("  finished clip: video rel_l2 %.3e max_abs %.3e (peak %.3e); audio rel_l2 %.3e max_abs %.3e (peak %.3e)\n", dv.rel_l2, dv.max_abs,
              dv.peak, da.rel_l2, da.max_abs, da.peak);
  ZT_CHECK(dv.rel_l2 <= kRelL2);
  ZT_CHECK(da.rel_l2 <= kRelL2);
  ZT_CHECK(dv.max_abs <= kMaxAbsOfPeak * dv.peak);
  ZT_CHECK(da.max_abs <= kMaxAbsOfPeak * da.peak);
  // the clip is not the noise it started as, and it is the engine's to the figures above, not merely finite
  ZT_CHECK(dv.peak > 1.0 && da.peak > 1.0);
}

// The scale is what the contract says it is: the same job with the grid at 1 (the schedule, the noise and the plans unscaled) is another
// run, far from the engine's. A grid_max_t that did nothing would pass the case above on a model whose output ignores it; this one does not.
ZT_TEST(h3_fasth3_sampler, the_grid_scale_is_applied_to_the_schedule_the_noise_and_the_plans) {
  const Tiny& files = tiny();
  const SamplerGolden& golden = sampler_golden();
  const TransformerDims dims = files.dims();
  host::Context ctx = mock_context();
  CheckpointTransformerWeights weights(files.weights());
  const std::filesystem::path dir = fresh_dir("fasth3_sampler_unscaled");
  const StagedFiles staged = stage_sampler_job(golden, dims, dir / "staged");

  H3PipelineRunner runner(ctx, dims, weights);
  PipelineJob job = sampler_job(staged, dir / "out");
  job.grid_max_t = 1.0;
  const Result<PipelineResult> done = runner.run(job, {});
  ZT_REQUIRE_OK(done);
  ZT_CHECK(done.value().grid_max_t == 1.0);
  const Distance dv = distance(read_latent(done.value().video.path, "video_latent"), golden.f32("x.video.8"));
  std::printf("  grid_max_t 1: video rel_l2 %.3e from the engine's run\n", dv.rel_l2);
  ZT_CHECK(dv.rel_l2 > 1e-3);
}

// What the pipeline refuses for a model with PDD heads, each before the staged tape is read or anything is written.
ZT_TEST(h3_fasth3_sampler, the_pipeline_refuses_what_the_trained_contract_does_not_allow) {
  const Tiny& files = tiny();
  const SamplerGolden& golden = sampler_golden();
  const TransformerDims dims = files.dims();
  host::Context ctx = mock_context();
  CheckpointTransformerWeights weights(files.weights());
  const std::filesystem::path dir = fresh_dir("fasth3_sampler_refusals");
  const StagedFiles staged = stage_sampler_job(golden, dims, dir / "staged");

  H3PipelineRunner runner(ctx, dims, weights);
  int n = 0;
  const auto refuses = [&](const char* what, const std::function<void(PipelineJob&)>& edit, Errc code, const char* text) {
    PipelineJob job = sampler_job(staged, dir / ("out_" + std::to_string(++n)));
    edit(job);
    const Result<PipelineResult> got = runner.run(job, {});
    const bool right = !got.ok() && got.error().code == code && got.error().message.find(text) != std::string::npos;
    if (!right) {
      zt::record_failure(__FILE__, __LINE__, std::string("case '") + what + "': expected a refusal containing \"" + text + "\"; got " + zt::error_text(got));
    }
    ZT_CHECK(!std::filesystem::exists(job.output_dir));  // nothing written, not even the directory a started job would make
  };
  // the engine: "MiniMax H3 FastH3 requires exactly 8 PDD inference steps with the Euler sampler"
  refuses("fewer steps than the heads were distilled for", [](PipelineJob& j) { j.steps = 7; }, Errc::InvalidArgument, "exactly 8 sampler steps");
  refuses("more steps", [](PipelineJob& j) { j.steps = 9; }, Errc::InvalidArgument, "exactly 8 sampler steps");
  refuses("the thirty steps of the base model", [](PipelineJob& j) { j.steps = 30; }, Errc::InvalidArgument, "exactly 8 sampler steps");
  refuses("a grid of zero", [](PipelineJob& j) { j.grid_max_t = 0.0; }, Errc::InvalidArgument, "grid_max_t");
  refuses("a grid above one", [](PipelineJob& j) { j.grid_max_t = 1.001; }, Errc::InvalidArgument, "grid_max_t");
  refuses("a NaN grid", [](PipelineJob& j) { j.grid_max_t = std::nan(""); }, Errc::InvalidArgument, "grid_max_t");
  // dimensions that name PDD heads and not the step count they were distilled for are a defect of the caller's, said as one
  {
    TransformerDims unlocked = dims;
    unlocked.pdd_sampler_steps = 0;
    H3PipelineRunner other(ctx, unlocked, weights);
    PipelineJob job = sampler_job(staged, dir / "out_unlocked");
    const Result<PipelineResult> got = other.run(job, {});
    ZT_CHECK_ERR_MSG(got, Errc::Internal, "sampler steps");
    ZT_CHECK(!std::filesystem::exists(job.output_dir));
  }
  // the runner is as usable after its refusals as before them
  ZT_CHECK_OK(runner.run(sampler_job(staged, dir / "out_fine"), {}));
}
