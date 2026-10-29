// The H3 transformer on the mock backend plugin, with synthetic weights of a small model, against a float64 definition of the whole model
// call written in this file: the time embedder, the patch projections, the condition projection and the token refiner, the assembly of
// the packed sequence, a chain of blocks (each judged by the block test's float64 block) and the final layer. Every tensor the
// transformer reports is compared with the definition's, in float32 and bfloat16; and the job and step lifecycle, the cancel hook, the
// attention seam and every refusal. No checkpoint.
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "h3_reference.hpp"
#include "zethus/core/h3_layout.hpp"
#include "zethus/core/h3_transformer.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;
using namespace zethus::h3;
using namespace zethus::h3::ref;

// ------------------------------------------------------------------------------------------------ the synthetic model

TransformerDims small_model() {
  TransformerDims t;
  t.block.hidden = 32;
  t.block.heads = 2;
  t.block.head_dim = 16;
  t.block.ffn = 24;
  t.block.time_dim = 16;
  t.block.rope_pairs = 6;  // 3 axes x 2 frequencies
  t.block.norm_eps = 1e-5F;
  t.blocks = 3;
  t.refiner_blocks = 2;
  t.text_dim = 20;
  t.time_freq = 8;
  t.time_hidden = 12;
  t.final_norm_eps = 1e-5F;
  return t;
}

LinearWeights random_layer(Lcg& rng, std::uint32_t out, std::uint32_t in, bool bias) {
  LinearWeights w;
  w.out_features = out;
  w.in_features = in;
  w.rotation_group = 0;
  w.weight = random_floats(rng, static_cast<std::size_t>(out) * in, 1.4 / std::sqrt(static_cast<double>(in)));
  if (bias) w.bias = random_floats(rng, out, 0.3);
  return w;
}

// Forwards to a synthetic block.
class Borrowed final : public BlockWeightSource {
 public:
  explicit Borrowed(SyntheticWeights& base) : base_(base) {}
  Result<LinearWeights> linear(LinearSlot slot) override { return base_.linear(slot); }
  Result<std::vector<float>> vector(VectorSlot slot) override { return base_.vector(slot); }

 protected:
  SyntheticWeights& base_;
};

// The token refiner's blocks have no AdaLN layer: asking for it is a defect of the caller.
class RefinerBorrowed final : public BlockWeightSource {
 public:
  RefinerBorrowed(SyntheticWeights& base, bool* asked) : base_(base), asked_(asked) {}
  Result<LinearWeights> linear(LinearSlot slot) override {
    if (slot == LinearSlot::Adaln) {
      *asked_ = true;
      return make_error(Errc::Internal, "the refiner was asked for an AdaLN layer");
    }
    return base_.linear(slot);
  }
  Result<std::vector<float>> vector(VectorSlot slot) override { return base_.vector(slot); }

 private:
  SyntheticWeights& base_;
  bool* asked_;
};

class SyntheticModel final : public TransformerWeights {
 public:
  explicit SyntheticModel(const TransformerDims& d, std::uint64_t seed = 7) : dims(d) {
    Lcg rng(seed);
    const std::uint32_t D = d.block.hidden;
    layers["video_patch_proj"] = random_layer(rng, D, kVideoTokenWidth, true);
    layers["audio_patch_proj"] = random_layer(rng, D, kAudioLatentChannels, true);
    layers["condition_proj"] = random_layer(rng, D, d.text_dim, true);
    layers["time_embedder.proj_in"] = random_layer(rng, d.time_hidden, d.time_freq, true);
    layers["time_embedder.proj_out"] = random_layer(rng, d.block.time_dim, d.time_hidden, true);
    layers["final_layer.adaln_proj.linear"] = random_layer(rng, 2 * D, d.block.time_dim, true);
    layers["final_layer.video_out"] = random_layer(rng, kVideoTokenWidth, D, true);
    layers["final_layer.audio_out"] = random_layer(rng, kAudioLatentChannels, D, true);
    vectors["final_layer.norm.weight"] = plus_one(rng, D);
    vectors["token_refiner.final_norm.weight"] = plus_one(rng, D);
    std::vector<float> freq(d.block.rope_pairs / kRopeAxes);
    for (std::size_t i = 0; i < freq.size(); ++i) freq[i] = static_cast<float>(1.0 / std::pow(10.0, static_cast<double>(i) / static_cast<double>(freq.size())));
    vectors["rope.inv_freq"] = freq;
    for (std::uint32_t i = 0; i < d.blocks; ++i) blocks.emplace_back(d.block, seed * 100 + i);
    for (std::uint32_t i = 0; i < d.refiner_blocks; ++i) {
      refiner.emplace_back(d.block, seed * 100 + 50 + i);
      refiner.back().identity_modulation(d.block);  // for the definition, which runs the refiner through the AdaLN path
    }
  }

  Result<LinearWeights> layer(std::string_view stem) override {
    ++layer_reads;
    const auto found = layers.find(std::string(stem));
    if (found == layers.end()) return make_error(Errc::NotFound, "no layer " + std::string(stem));
    return found->second;
  }
  Result<std::vector<float>> vector(std::string_view key) override {
    const auto found = vectors.find(std::string(key));
    if (found == vectors.end()) return make_error(Errc::NotFound, "no vector " + std::string(key));
    return found->second;
  }
  std::unique_ptr<BlockWeightSource> refiner_source(std::uint32_t index) override {
    return std::make_unique<RefinerBorrowed>(refiner.at(index), &refiner_asked_for_adaln);
  }
  std::unique_ptr<BlockWeightSource> block_source(std::uint32_t index) override {
    ++block_reads;
    return std::make_unique<Borrowed>(blocks.at(index));
  }

  TransformerDims dims;
  std::map<std::string, LinearWeights> layers;
  std::map<std::string, std::vector<float>> vectors;
  std::vector<SyntheticWeights> blocks, refiner;
  int block_reads{0};
  int layer_reads{0};
  bool refiner_asked_for_adaln{false};

 private:
  static std::vector<float> plus_one(Lcg& rng, std::uint32_t n) {
    std::vector<float> v = random_floats(rng, n, 0.2);
    for (float& x : v) x += 1.0F;
    return v;
  }
};

LayoutSpec small_spec(bool softened = false) {
  LayoutSpec s;
  s.text_tags = {1, 1, 0, 1, 2, 1};
  s.latent_frames = 3;
  s.latent_height = 4;
  s.latent_width = 4;
  s.audio_latents = 3;
  Keyframe first;
  first.anchor = Anchor::First;
  first.latent_frames = 1;
  Keyframe last;
  last.anchor = Anchor::Last;
  last.latent_frames = 1;
  if (softened) last.timestep = 0.6;
  s.keyframes = {first, last};
  s.video_time_scale = 1.0;
  s.audio_time_offset = 0.0;
  return s;
}

struct JobData {
  LayoutSpec spec;
  std::vector<float> text, condition;
};

JobData make_job(const TransformerDims& d, std::uint64_t seed, bool softened = false) {
  JobData j;
  j.spec = small_spec(softened);
  Result<PackedLayout> layout = build_packed_layout(j.spec);
  ZT_REQUIRE_OK(layout);
  Lcg rng(seed);
  j.text = random_floats(rng, static_cast<std::size_t>(layout.value().text_rows) * d.text_dim, 1.0);
  j.condition = random_floats(rng, static_cast<std::size_t>(layout.value().condition_video_rows) * kVideoTokenWidth, 1.0);
  return j;
}

struct StepData {
  std::vector<float> video, audio;
  float sigma_video{0.0F}, sigma_audio{0.0F};
};

StepData make_step(const LayoutSpec& spec, std::uint64_t seed, float sigma_video, float sigma_audio) {
  Lcg rng(seed);
  StepData s;
  s.video = random_floats(rng, static_cast<std::size_t>(kVideoLatentChannels) * spec.latent_frames * spec.latent_height * spec.latent_width, 1.0);
  s.audio = random_floats(rng, static_cast<std::size_t>(kAudioLatentChannels) * kAudioChannels * spec.audio_latents, 1.0);
  s.sigma_video = sigma_video;
  s.sigma_audio = sigma_audio;
  return s;
}

// ---------------------------------------------------------------------------------------- the float64 definition

struct Definition {
  std::map<std::string, Vec> named;
  Vec video_rows, audio_rows;
  std::vector<float> video, audio;  // in latent layout, from the rows
};

Vec ref_rms_norm(const Vec& x, std::size_t rows, std::size_t cols, const std::vector<float>& weight, double eps) {
  Vec out(x.size());
  for (std::size_t r = 0; r < rows; ++r) {
    double ms = 0.0;
    for (std::size_t i = 0; i < cols; ++i) ms += x[r * cols + i] * x[r * cols + i];
    const double inv = 1.0 / std::sqrt(ms / static_cast<double>(cols) + eps);
    for (std::size_t i = 0; i < cols; ++i) out[r * cols + i] = x[r * cols + i] * inv * static_cast<double>(weight[i]);
  }
  return out;
}

std::vector<float> to_float(const Vec& v) {
  std::vector<float> out(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) out[i] = static_cast<float>(v[i]);
  return out;
}

Definition define(SyntheticModel& m, const JobData& job, const StepData& step) {
  const TransformerDims& dims = m.dims;
  const BlockDims& bd = dims.block;
  const std::size_t D = bd.hidden;
  Definition out;

  Result<PackedLayout> layout_r = build_packed_layout(job.spec);
  ZT_REQUIRE_OK(layout_r);
  const PackedLayout& layout = layout_r.value();
  const std::size_t T = layout.tokens, Nt = layout.text_rows, Nc = layout.condition_video_rows, Na = layout.audio_rows, Nv = layout.video_rows;

  const float vt = 1.0F - step.sigma_video, at = 1.0F - step.sigma_audio;
  Result<RowTimesteps> rt = build_row_timesteps(job.spec, layout, vt, at, condition_video_timestep(vt));
  ZT_REQUIRE_OK(rt);
  const std::vector<Segment> segments = build_segments(layout, rt.value());
  Result<RopeAngles> angles = build_rope_angles(layout, m.vectors.at("rope.inv_freq"));
  ZT_REQUIRE_OK(angles);
  const std::size_t R = rt.value().values.size();

  // the time embedder
  Vec temb;
  {
    const std::size_t half = dims.time_freq / 2;
    Vec sinusoid(R * dims.time_freq);
    for (std::size_t r = 0; r < R; ++r) {
      for (std::size_t i = 0; i < half; ++i) {
        const double freq = std::exp(-std::log(10000.0) * static_cast<double>(i) / static_cast<double>(half));
        const double angle = static_cast<double>(rt.value().values[r]) * freq;
        sinusoid[r * dims.time_freq + i] = std::cos(angle);
        sinusoid[r * dims.time_freq + half + i] = std::sin(angle);
      }
    }
    Vec hidden = linear_ref(m.layers.at("time_embedder.proj_in"), sinusoid, R);
    for (double& v : hidden) v = silu_of(v);
    temb = linear_ref(m.layers.at("time_embedder.proj_out"), hidden, R);
    out.named["time_embedding"] = temb;
  }

  // the text: the condition projection, the refiner, its closing norm
  Vec text = linear_ref(m.layers.at("condition_proj"), to_double(job.text), Nt);
  {
    for (std::uint32_t i = 0; i < dims.refiner_blocks; ++i) {
      Sequence s;
      s.tokens = static_cast<std::uint32_t>(Nt);
      s.temb_rows = 1;
      s.x = to_float(text);
      s.temb.assign(bd.time_dim, 0.0F);
      s.cos.assign(Nt * bd.rope_pairs, 1.0F);
      s.sin.assign(Nt * bd.rope_pairs, 0.0F);
      s.segments = {{0, static_cast<std::uint32_t>(Nt), 0}};
      text = reference_stages(bd, m.refiner.at(i), s).by_name.at("out");
    }
    text = ref_rms_norm(text, Nt, D, m.vectors.at("token_refiner.final_norm.weight"), static_cast<double>(dims.final_norm_eps));
    out.named["text_embeds"] = text;
  }

  // the patch embeddings
  Vec cond = linear_ref(m.layers.at("video_patch_proj"), to_double(job.condition), Nc);
  out.named["cond_embeds"] = cond;
  Result<std::vector<float>> video_tokens = patchify_video(step.video, job.spec.latent_frames, job.spec.latent_height, job.spec.latent_width);
  ZT_REQUIRE_OK(video_tokens);
  const Vec video = linear_ref(m.layers.at("video_patch_proj"), to_double(video_tokens.value()), Nv);
  out.named["video_embeds"] = video;
  Result<std::vector<float>> audio_tokens = pack_audio(step.audio, job.spec.audio_latents);
  ZT_REQUIRE_OK(audio_tokens);
  const Vec audio = linear_ref(m.layers.at("audio_patch_proj"), to_double(audio_tokens.value()), Na);
  out.named["audio_embeds"] = audio;

  Vec hidden(T * D, 0.0);
  std::copy(text.begin(), text.end(), hidden.begin());
  std::copy(cond.begin(), cond.end(), hidden.begin() + static_cast<std::ptrdiff_t>(layout.condition_video_start * D));
  std::copy(audio.begin(), audio.end(), hidden.begin() + static_cast<std::ptrdiff_t>(layout.audio_start * D));
  std::copy(video.begin(), video.end(), hidden.begin() + static_cast<std::ptrdiff_t>(layout.video_start * D));
  out.named["hidden"] = hidden;

  // the blocks
  for (std::uint32_t i = 0; i < dims.blocks; ++i) {
    Sequence s;
    s.tokens = static_cast<std::uint32_t>(T);
    s.temb_rows = static_cast<std::uint32_t>(R);
    s.x = to_float(hidden);
    s.temb = to_float(temb);
    s.cos = angles.value().cos;
    s.sin = angles.value().sin;
    s.segments = segments;
    hidden = reference_stages(bd, m.blocks.at(i), s).by_name.at("out");
    out.named["block." + std::to_string(i)] = hidden;
  }

  // the final layer
  Vec activated = temb;
  for (double& v : activated) v = silu_of(v);
  const Vec ada = linear_ref(m.layers.at("final_layer.adaln_proj.linear"), activated, R);
  const std::uint32_t audio_row = rt.value().index[layout.audio_start], video_row = rt.value().index[layout.video_start];
  const auto head = [&](std::uint32_t first, std::size_t rows, std::uint32_t row, const char* layer_name) {
    Vec x(hidden.begin() + static_cast<std::ptrdiff_t>(first * D), hidden.begin() + static_cast<std::ptrdiff_t>((first + rows) * D));
    Vec normed = ref_rms_norm(x, rows, D, m.vectors.at("final_layer.norm.weight"), static_cast<double>(dims.final_norm_eps));
    for (std::size_t r = 0; r < rows; ++r) {
      for (std::size_t i = 0; i < D; ++i) {
        const double shift = ada[static_cast<std::size_t>(row) * 2 * D + i], scale = ada[static_cast<std::size_t>(row) * 2 * D + D + i];
        normed[r * D + i] = normed[r * D + i] * (1.0 + scale) + shift;
      }
    }
    return linear_ref(m.layers.at(layer_name), normed, rows);
  };
  out.audio_rows = head(layout.audio_start, Na, audio_row, "final_layer.audio_out");
  out.video_rows = head(layout.video_start, Nv, video_row, "final_layer.video_out");
  out.named["audio_rows"] = out.audio_rows;
  out.named["video_rows"] = out.video_rows;
  Result<std::vector<float>> latent = unpatchify_video(to_float(out.video_rows), job.spec.latent_frames, job.spec.latent_height, job.spec.latent_width);
  ZT_REQUIRE_OK(latent);
  out.video = std::move(latent).value();
  Result<std::vector<float>> audio_latent = unpack_audio(to_float(out.audio_rows), job.spec.audio_latents);
  ZT_REQUIRE_OK(audio_latent);
  out.audio = std::move(audio_latent).value();
  return out;
}

// ------------------------------------------------------------------------------------------------------ the runs

using Observed = std::map<std::string, std::vector<float>>;

struct Run {
  StepOutputs outputs;
  Observed seen;
};

TransformerOptions observing(Observed* seen, Attention attention = Attention::Dense) {
  TransformerOptions o;
  o.attention = attention;
  o.observe = [seen](std::string_view name, std::span<const float> values) -> Status {
    (*seen)[std::string(name)] = std::vector<float>(values.begin(), values.end());
    return {};
  };
  return o;
}

Run run_step(host::Context& ctx, SyntheticModel& model, DType act, const JobData& job, const StepData& step, Attention attention = Attention::Dense) {
  Run run;
  Result<H3Transformer> t = H3Transformer::create(ctx, model.dims, act, model, observing(&run.seen, attention));
  ZT_REQUIRE_OK(t);
  JobInputs in;
  in.layout = job.spec;
  in.text_states = job.text;
  in.condition_rows = job.condition;
  ZT_REQUIRE_OK(t.value().begin_job(in));
  StepInputs si;
  si.video = step.video;
  si.audio = step.audio;
  si.sigma_video = step.sigma_video;
  si.sigma_audio = step.sigma_audio;
  Result<StepOutputs> out = t.value().forward(si);
  ZT_REQUIRE_OK(out);
  run.outputs = std::move(out).value();
  return run;
}

// every tensor the transformer reported against the definition's
double worst_against(const Run& run, const Definition& want, double* output_worst = nullptr, const char* label = "") {
  double worst = 0.0;
  for (const auto& [name, values] : run.seen) {
    const auto found = want.named.find(name);
    if (found == want.named.end()) {
      ZT_CHECK(false);  // the transformer reported a tensor the definition has no name for
      continue;
    }
    const double rel = rel_l2(values, found->second);
    std::printf("  %-18s rel_l2 %.3e   %s\n", name.c_str(), rel, label);
    worst = std::max(worst, rel);
  }
  if (output_worst != nullptr) {
    *output_worst = std::max(rel_l2(run.outputs.video, want.video), rel_l2(run.outputs.audio, want.audio));
  }
  return worst;
}

std::size_t expected_names(const TransformerDims& d) {
  // time_embedding, text_embeds, cond_embeds, video_embeds, audio_embeds, hidden, one per block, video_rows, audio_rows
  return 8 + d.blocks;
}

// ---------------------------------------------------------------------------------------------------------- tests

ZT_TEST(h3_transformer, the_whole_call_matches_the_float64_definition_stage_by_stage_in_float32) {
  const TransformerDims dims = small_model();
  SyntheticModel model(dims);
  const JobData job = make_job(dims, 11);
  const StepData step = make_step(job.spec, 21, 0.62F, 0.35F);
  const Definition want = define(model, job, step);
  host::Context ctx = mock_context();
  const Run run = run_step(ctx, model, DType::F32, job, step);
  ZT_CHECK_EQ(run.seen.size(), expected_names(dims));
  double outputs = 0.0;
  const double worst = worst_against(run, want, &outputs, "f32");
  std::printf("  worst tensor %.3e, outputs %.3e\n", worst, outputs);
  ZT_CHECK(worst <= 2e-6);
  ZT_CHECK(outputs <= 2e-6);
  ZT_CHECK(!model.refiner_asked_for_adaln);
  ZT_CHECK(run.outputs.timings.total_s >= 0.0);
}

ZT_TEST(h3_transformer, the_whole_call_stays_near_the_definition_in_bfloat16) {
  const TransformerDims dims = small_model();
  SyntheticModel model(dims);
  const JobData job = make_job(dims, 12);
  const StepData step = make_step(job.spec, 22, 0.8F, 0.5F);
  const Definition want = define(model, job, step);
  host::Context ctx = mock_context();
  const Run run = run_step(ctx, model, DType::BF16, job, step);
  double outputs = 0.0;
  const double worst = worst_against(run, want, &outputs, "bf16");
  std::printf("  worst tensor %.3e, outputs %.3e\n", worst, outputs);
  // eight roundings to bfloat16 deep (the refiner, three blocks, the head): the noise of the type, not the logic
  ZT_CHECK(worst <= 3e-2);
  ZT_CHECK(outputs <= 3e-2);
  // the patch embeddings and the time embedder are float32 in the engine, and so here: they are the float32 values to float32 accuracy
  ZT_CHECK(rel_l2(run.seen.at("time_embedding"), want.named.at("time_embedding")) <= 1e-6);
  ZT_CHECK(rel_l2(run.seen.at("video_embeds"), want.named.at("video_embeds")) <= 1e-6);
  ZT_CHECK(rel_l2(run.seen.at("audio_embeds"), want.named.at("audio_embeds")) <= 1e-6);
}

ZT_TEST(h3_transformer, a_second_step_and_a_second_job_reuse_the_device_state) {
  const TransformerDims dims = small_model();
  SyntheticModel model(dims);
  host::Context ctx = mock_context();
  Observed seen;
  Result<H3Transformer> t = H3Transformer::create(ctx, dims, DType::F32, model, observing(&seen));
  ZT_REQUIRE_OK(t);
  ZT_CHECK(!t.value().has_job());

  struct Case {
    std::uint64_t job_seed, step_seed;
    bool softened;
    float sigma_video, sigma_audio;
  };
  // the first job twice (the blocks come back from block 2 to block 0 in between), then another job with a softened keyframe
  const Case cases[] = {{31, 41, false, 0.9F, 0.8F}, {31, 42, false, 0.4F, 0.3F}, {32, 43, true, 0.7F, 0.1F}};
  std::uint64_t last_job = 0;
  JobData job;
  for (const Case& c : cases) {
    if (c.job_seed != last_job) {
      job = make_job(dims, c.job_seed, c.softened);
      JobInputs in;
      in.layout = job.spec;
      in.text_states = job.text;
      in.condition_rows = job.condition;
      ZT_REQUIRE_OK(t.value().begin_job(in));
      ZT_CHECK(t.value().has_job());
      last_job = c.job_seed;
    }
    const StepData step = make_step(job.spec, c.step_seed, c.sigma_video, c.sigma_audio);
    const Definition want = define(model, job, step);
    StepInputs si;
    si.video = step.video;
    si.audio = step.audio;
    si.sigma_video = step.sigma_video;
    si.sigma_audio = step.sigma_audio;
    seen.clear();
    Result<StepOutputs> out = t.value().forward(si);
    ZT_REQUIRE_OK(out);
    Run run;
    run.outputs = std::move(out).value();
    run.seen = seen;
    double outputs = 0.0;
    const double worst = worst_against(run, want, &outputs, "reuse");
    ZT_CHECK(worst <= 2e-6);
    ZT_CHECK(outputs <= 2e-6);
  }
  t.value().end_job();
  ZT_CHECK(!t.value().has_job());
}

ZT_TEST(h3_transformer, the_streaming_block_is_loaded_once_per_block_and_not_again_for_the_first) {
  const TransformerDims dims = small_model();
  SyntheticModel model(dims);
  host::Context ctx = mock_context();
  Result<H3Transformer> t = H3Transformer::create(ctx, dims, DType::F32, model);
  ZT_REQUIRE_OK(t);
  ZT_CHECK_EQ(model.block_reads, 1);  // block 0 at creation
  const JobData job = make_job(dims, 51);
  JobInputs in;
  in.layout = job.spec;
  in.text_states = job.text;
  in.condition_rows = job.condition;
  ZT_REQUIRE_OK(t.value().begin_job(in));
  ZT_CHECK_EQ(model.block_reads, 1);  // the refiner has sources of its own
  const StepData step = make_step(job.spec, 61, 0.5F, 0.5F);
  StepInputs si;
  si.video = step.video;
  si.audio = step.audio;
  si.sigma_video = step.sigma_video;
  si.sigma_audio = step.sigma_audio;
  ZT_REQUIRE_OK(t.value().forward(si));
  ZT_CHECK_EQ(model.block_reads, 1 + static_cast<int>(dims.blocks) - 1);  // blocks 1 and 2 are read, block 0 was there
  ZT_REQUIRE_OK(t.value().forward(si));
  ZT_CHECK_EQ(model.block_reads, 1 + static_cast<int>(dims.blocks) - 1 + static_cast<int>(dims.blocks));  // the next step reads all three
}

ZT_TEST(h3_transformer, the_packed_sequence_the_job_exposes_is_the_one_the_veda_module_tiles) {
  const TransformerDims dims = small_model();
  SyntheticModel model(dims);
  host::Context ctx = mock_context();
  Result<H3Transformer> t = H3Transformer::create(ctx, dims, DType::F32, model);
  ZT_REQUIRE_OK(t);
  const JobData job = make_job(dims, 52);
  JobInputs in;
  in.layout = job.spec;
  in.text_states = job.text;
  in.condition_rows = job.condition;
  ZT_REQUIRE_OK(t.value().begin_job(in));
  const PackedLayout& layout = t.value().layout();
  const VedaLayout& veda = t.value().veda_layout();
  ZT_CHECK_EQ(layout.tokens, 32u);
  ZT_CHECK_EQ(veda.sequence_length, layout.tokens);
  ZT_CHECK_EQ(veda.references.size(), static_cast<std::size_t>(2));
  ZT_CHECK_EQ(veda.target.first, layout.video_start);
  ZT_CHECK_EQ(veda.target.rows(), layout.video_rows);
  ZT_CHECK_EQ(veda.references.front().first, layout.condition_video_start);
}

// A provider that does the attention itself on the host in float64, the way the sparse module takes it over: the transformer must hand it
// the block's query, key and value for every layer of the model, and none for the token refiner.
class HostAttention final : public AttentionProvider {
 public:
  Status attend(const AttentionCall& call) override {
    if (call.activation != DType::F32) return make_error(Errc::Unsupported, "the test provider reads float32");
    layers.push_back(call.layer);
    tokens = call.tokens;
    const std::size_t T = call.tokens, inner = static_cast<std::size_t>(call.heads) * call.head_dim;
    const auto fetch = [&](const host::Buffer& b) -> Result<std::vector<float>> {
      std::vector<float> v(T * inner);
      if (Status s = call.context->download(b, 0, std::as_writable_bytes(std::span<float>(v))); !s.ok()) return std::move(s).take_error();
      return v;
    };
    Result<std::vector<float>> q = fetch(*call.q), k = fetch(*call.k), v = fetch(*call.v);
    if (!q || !k || !v) return make_error(Errc::Internal, "the test provider could not read its operands");
    std::vector<float> core(T * inner);
    const double scale = 1.0 / std::sqrt(static_cast<double>(call.head_dim));
    for (std::size_t h = 0; h < call.heads; ++h) {
      for (std::size_t tq = 0; tq < T; ++tq) {
        std::vector<double> p(T);
        double peak = -1e300;
        for (std::size_t tk = 0; tk < T; ++tk) {
          double acc = 0.0;
          for (std::size_t i = 0; i < call.head_dim; ++i) acc += static_cast<double>(q.value()[tq * inner + h * call.head_dim + i]) * k.value()[tk * inner + h * call.head_dim + i];
          p[tk] = acc * scale;
          peak = std::max(peak, p[tk]);
        }
        double sum = 0.0;
        for (double& e : p) sum += (e = std::exp(e - peak));
        for (std::size_t i = 0; i < call.head_dim; ++i) {
          double acc = 0.0;
          for (std::size_t tk = 0; tk < T; ++tk) acc += p[tk] / sum * static_cast<double>(v.value()[tk * inner + h * call.head_dim + i]);
          core[tq * inner + h * call.head_dim + i] = static_cast<float>(acc);
        }
      }
    }
    return call.context->upload(*call.out, 0, std::as_bytes(std::span<const float>(core)));
  }

  std::vector<std::uint32_t> layers;
  std::uint32_t tokens{0};
};

ZT_TEST(h3_transformer, a_provided_attention_is_asked_for_every_layer_of_the_model_and_not_for_the_refiner) {
  const TransformerDims dims = small_model();
  SyntheticModel model(dims);
  const JobData job = make_job(dims, 53);
  const StepData step = make_step(job.spec, 62, 0.55F, 0.45F);
  const Definition want = define(model, job, step);
  host::Context ctx = mock_context();
  HostAttention provider;
  Run run;
  TransformerOptions options = observing(&run.seen, Attention::Provided);
  options.provider = &provider;
  Result<H3Transformer> t = H3Transformer::create(ctx, dims, DType::F32, model, options);
  ZT_REQUIRE_OK(t);
  JobInputs in;
  in.layout = job.spec;
  in.text_states = job.text;
  in.condition_rows = job.condition;
  ZT_REQUIRE_OK(t.value().begin_job(in));
  ZT_CHECK(provider.layers.empty());  // the refiner ran its own attention
  StepInputs si;
  si.video = step.video;
  si.audio = step.audio;
  si.sigma_video = step.sigma_video;
  si.sigma_audio = step.sigma_audio;
  Result<StepOutputs> out = t.value().forward(si);
  ZT_REQUIRE_OK(out);
  run.outputs = std::move(out).value();
  ZT_REQUIRE_EQ(provider.layers.size(), static_cast<std::size_t>(dims.blocks));
  for (std::uint32_t i = 0; i < dims.blocks; ++i) ZT_CHECK_EQ(provider.layers[i], i);
  ZT_CHECK_EQ(provider.tokens, 32u);
  double outputs = 0.0;
  const double worst = worst_against(run, want, &outputs, "provided");
  ZT_CHECK(worst <= 2e-6);
  ZT_CHECK(outputs <= 2e-6);
}

ZT_TEST(h3_transformer, a_cancel_ends_the_call_within_a_layer_and_leaves_the_transformer_usable) {
  const TransformerDims dims = small_model();
  SyntheticModel model(dims);
  const JobData job = make_job(dims, 54);
  const StepData step = make_step(job.spec, 63, 0.5F, 0.5F);
  const Definition want = define(model, job, step);
  host::Context ctx = mock_context();

  // the callback answers true once `polls_left` questions have been asked
  int polls_left = 1 << 30, polls = 0;
  TransformerOptions options;
  options.cancel = [&]() {
    ++polls;
    return --polls_left < 0;
  };
  Observed seen;
  options.observe = [&seen](std::string_view name, std::span<const float> values) -> Status {
    seen[std::string(name)] = std::vector<float>(values.begin(), values.end());
    return {};
  };
  Result<H3Transformer> t = H3Transformer::create(ctx, dims, DType::F32, model, options);
  ZT_REQUIRE_OK(t);
  JobInputs in;
  in.layout = job.spec;
  in.text_states = job.text;
  in.condition_rows = job.condition;
  ZT_REQUIRE_OK(t.value().begin_job(in));
  const int begin_polls = polls;
  ZT_CHECK(begin_polls > 0);  // asked before each refiner block and while reading each one
  StepInputs si;
  si.video = step.video;
  si.audio = step.audio;
  si.sigma_video = step.sigma_video;
  si.sigma_audio = step.sigma_audio;

  // cancelled at every poll of a step in turn: always Errc::Cancelled, never a partial result, and the next step is right
  polls_left = 1 << 30;
  ZT_REQUIRE_OK(t.value().forward(si));  // the first step finds block 0 loaded; the ones after it reload every block
  polls = 0;
  ZT_REQUIRE_OK(t.value().forward(si));
  const int step_polls = polls;
  // one poll before each block, plus five layers' and four vectors' reads for each block that is loaded
  ZT_CHECK_EQ(step_polls, static_cast<int>(dims.blocks) * (1 + 5 + 4));
  for (int at = 0; at < step_polls; ++at) {
    polls_left = at;
    Result<StepOutputs> cancelled = t.value().forward(si);
    ZT_CHECK_ERR(cancelled, Errc::Cancelled);
  }
  polls_left = 1 << 30;
  seen.clear();
  Result<StepOutputs> again = t.value().forward(si);
  ZT_REQUIRE_OK(again);
  Run run;
  run.outputs = std::move(again).value();
  run.seen = seen;
  double outputs = 0.0;
  const double worst = worst_against(run, want, &outputs, "after cancels");
  ZT_CHECK(worst <= 2e-6);
  ZT_CHECK(outputs <= 2e-6);

  // a cancel while the job is made: the refiner stops, and a new job can be begun
  polls_left = 2;
  ZT_CHECK_ERR(t.value().begin_job(in), Errc::Cancelled);
  ZT_CHECK(!t.value().has_job());
  polls_left = 1 << 30;
  ZT_REQUIRE_OK(t.value().begin_job(in));
  ZT_REQUIRE_OK(t.value().forward(si));
}

ZT_TEST(h3_transformer, a_text_that_is_already_refined_goes_in_as_it_is) {
  const TransformerDims dims = small_model();
  SyntheticModel model(dims);
  JobData job = make_job(dims, 55);
  const StepData step = make_step(job.spec, 64, 0.5F, 0.5F);
  Lcg rng(99);
  const std::size_t Nt = job.spec.text_tags.size();
  job.text = random_floats(rng, Nt * dims.block.hidden, 1.0);
  host::Context ctx = mock_context();
  const Run run = run_step(ctx, model, DType::F32, job, step);
  // the rows are the ones given, to the activation type
  ZT_CHECK(run.seen.at("text_embeds") == job.text);
  const std::vector<float>& hidden = run.seen.at("hidden");
  ZT_REQUIRE(hidden.size() >= job.text.size());
  ZT_CHECK(std::equal(job.text.begin(), job.text.end(), hidden.begin()));
  // the refiner's layers were not read, the condition projection neither
  SyntheticModel fresh(dims);
  host::Context ctx2 = mock_context();
  Result<H3Transformer> t = H3Transformer::create(ctx2, dims, DType::F32, fresh);
  ZT_REQUIRE_OK(t);
  const int reads_before = fresh.layer_reads;
  JobInputs in;
  in.layout = job.spec;
  in.text_states = job.text;
  in.condition_rows = job.condition;
  ZT_REQUIRE_OK(t.value().begin_job(in));
  ZT_CHECK_EQ(fresh.layer_reads, reads_before + 0);  // only the keyframe rows' patch projection, which was loaded with the model
}

ZT_TEST(h3_transformer, a_job_without_keyframes_and_a_model_without_a_refiner_are_the_same_arithmetic) {
  TransformerDims dims = small_model();
  dims.refiner_blocks = 0;  // condition_proj and the closing norm still apply
  SyntheticModel model(dims);
  JobData job = make_job(dims, 56);
  job.spec.keyframes.clear();
  job.condition.clear();
  Result<PackedLayout> layout = build_packed_layout(job.spec);
  ZT_REQUIRE_OK(layout);
  ZT_CHECK_EQ(layout.value().condition_video_rows, 0u);
  const StepData step = make_step(job.spec, 65, 0.3F, 0.6F);
  const Definition want = define(model, job, step);
  host::Context ctx = mock_context();
  const Run run = run_step(ctx, model, DType::F32, job, step);
  double outputs = 0.0;
  const double worst = worst_against(run, want, &outputs, "no keyframes");
  ZT_CHECK(worst <= 2e-6);
  ZT_CHECK(outputs <= 2e-6);
  ZT_CHECK(run.seen.count("cond_embeds") == 0);  // nothing to report
}

ZT_TEST(h3_transformer, every_refusal_names_what_is_wrong) {
  const TransformerDims dims = small_model();
  SyntheticModel model(dims);
  host::Context ctx = mock_context();

  // the model
  ZT_CHECK_ERR_MSG(H3Transformer::create(ctx, dims, DType::F16, model), Errc::Unsupported, "F16");
  TransformerDims bad = dims;
  bad.blocks = 0;
  ZT_CHECK_ERR_MSG(H3Transformer::create(ctx, bad, DType::F32, model), Errc::InvalidArgument, "at least one block");
  bad = dims;
  bad.time_freq = 7;
  ZT_CHECK_ERR_MSG(H3Transformer::create(ctx, bad, DType::F32, model), Errc::InvalidArgument, "even");
  bad = dims;
  bad.block.rope_pairs = 9;  // the checkpoint's frequencies make 6
  ZT_CHECK_ERR_MSG(H3Transformer::create(ctx, bad, DType::F32, model), Errc::InvalidArgument, "inv_freq");
  bad = dims;
  bad.text_dim = 21;  // another condition projection than the one the weights have
  {
    Result<H3Transformer> t = H3Transformer::create(ctx, bad, DType::F32, model);
    ZT_REQUIRE_OK(t);  // the projection is read with the job
    const JobData job = make_job(dims, 57);
    JobInputs in;
    in.layout = job.spec;
    in.text_states = std::vector<float>(job.spec.text_tags.size() * 21, 0.5F);
    in.condition_rows = job.condition;
    ZT_CHECK_ERR_MSG(t.value().begin_job(in), Errc::InvalidArgument, "condition_proj");
  }
  {
    // a weight that is missing, by name
    SyntheticModel gone(dims);
    gone.layers.erase("final_layer.video_out");
    ZT_CHECK_ERR_MSG(H3Transformer::create(ctx, dims, DType::F32, gone), Errc::NotFound, "final_layer.video_out");
    SyntheticModel no_freq(dims);
    no_freq.vectors.erase("rope.inv_freq");
    ZT_CHECK_ERR_MSG(H3Transformer::create(ctx, dims, DType::F32, no_freq), Errc::NotFound, "rope.inv_freq");
    SyntheticModel wrong_shape(dims);
    wrong_shape.layers.at("video_patch_proj").out_features += 1;
    wrong_shape.layers.at("video_patch_proj").weight.resize(static_cast<std::size_t>(wrong_shape.layers.at("video_patch_proj").out_features) * kVideoTokenWidth);
    ZT_CHECK_ERR_MSG(H3Transformer::create(ctx, dims, DType::F32, wrong_shape), Errc::InvalidArgument, "video_patch_proj");
  }

  // the job and the step
  Result<H3Transformer> t = H3Transformer::create(ctx, dims, DType::F32, model);
  ZT_REQUIRE_OK(t);
  const JobData job = make_job(dims, 58);
  const StepData step = make_step(job.spec, 66, 0.5F, 0.5F);
  StepInputs si;
  si.video = step.video;
  si.audio = step.audio;
  si.sigma_video = step.sigma_video;
  si.sigma_audio = step.sigma_audio;
  ZT_CHECK_ERR_MSG(t.value().forward(si), Errc::InvalidArgument, "begin_job");

  JobInputs in;
  in.layout = job.spec;
  in.text_states = job.text;
  in.condition_rows = job.condition;
  JobInputs short_text = in;
  short_text.text_states = std::span<const float>(job.text).first(job.text.size() - 1);
  ZT_CHECK_ERR_MSG(t.value().begin_job(short_text), Errc::InvalidArgument, "text values");
  JobInputs short_condition = in;
  short_condition.condition_rows = std::span<const float>(job.condition).first(job.condition.size() - 1);
  ZT_CHECK_ERR_MSG(t.value().begin_job(short_condition), Errc::InvalidArgument, "keyframe rows");
  JobInputs odd_grid = in;
  odd_grid.layout.latent_width = 5;  // not a multiple of the patch
  ZT_CHECK(!t.value().begin_job(odd_grid).ok());
  ZT_CHECK(!t.value().has_job());  // a refused job leaves no job behind

  ZT_REQUIRE_OK(t.value().begin_job(in));
  StepInputs short_video = si;
  short_video.video = std::span<const float>(step.video).first(step.video.size() - 1);
  ZT_CHECK_ERR_MSG(t.value().forward(short_video), Errc::InvalidArgument, "video latent");
  StepInputs short_audio = si;
  short_audio.audio = std::span<const float>(step.audio).first(step.audio.size() - 1);
  ZT_CHECK_ERR_MSG(t.value().forward(short_audio), Errc::InvalidArgument, "audio latent");
  StepInputs nan = si;
  nan.sigma_video = std::nanf("");
  ZT_CHECK_ERR_MSG(t.value().forward(nan), Errc::InvalidArgument, "finite");
  ZT_CHECK_OK(t.value().forward(si));  // and the transformer is fine after all of them
}

ZT_TEST(h3_transformer, an_observer_that_refuses_ends_the_call_with_its_error) {
  const TransformerDims dims = small_model();
  SyntheticModel model(dims);
  host::Context ctx = mock_context();
  TransformerOptions options;
  options.observe = [](std::string_view name, std::span<const float>) -> Status {
    if (name == "block.1") return make_error(Errc::Internal, "the observer stopped at block 1");
    return {};
  };
  Result<H3Transformer> t = H3Transformer::create(ctx, dims, DType::F32, model, options);
  ZT_REQUIRE_OK(t);
  const JobData job = make_job(dims, 59);
  const StepData step = make_step(job.spec, 67, 0.5F, 0.5F);
  JobInputs in;
  in.layout = job.spec;
  in.text_states = job.text;
  in.condition_rows = job.condition;
  ZT_REQUIRE_OK(t.value().begin_job(in));
  StepInputs si;
  si.video = step.video;
  si.audio = step.audio;
  si.sigma_video = step.sigma_video;
  si.sigma_audio = step.sigma_audio;
  ZT_CHECK_ERR_MSG(t.value().forward(si), Errc::Internal, "block 1");
}

}  // namespace
