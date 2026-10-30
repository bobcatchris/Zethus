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
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/h3_layout.hpp"
#include "zethus/core/h3_pdd.hpp"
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
