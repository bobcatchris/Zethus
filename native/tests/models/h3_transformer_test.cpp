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
#include "h3_synthetic.hpp"
#include "zethus/core/h3_layout.hpp"
#include "zethus/core/h3_transformer.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;
using namespace zethus::h3;
using namespace zethus::h3::ref;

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

Run run_step(host::Context& ctx, SyntheticModel& model, DType act, const JobData& job, const StepData& step, Attention attention = Attention::Dense,
             bool engine_call_casts = false) {
  Run run;
  TransformerOptions options = observing(&run.seen, attention);
  options.engine_call_casts = engine_call_casts;
  Result<H3Transformer> t = H3Transformer::create(ctx, model.dims, act, model, options);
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

// The engine's model call (TransformerOptions::engine_call_casts): the memory manager's hook casts the latents and the noise levels to bfloat16
// before the model runs, the model subtracts in bfloat16, and its velocities leave in bfloat16. Held to the same call made by hand: inputs
// rounded here, noise levels chosen so that the model's float32 `1 - sigma` is the rounded timestep, outputs rounded here.
ZT_TEST(h3_transformer, the_engines_call_casts_round_the_latents_the_noise_levels_and_the_velocities_to_bfloat16) {
  const auto narrow = [](float v) { return bf16_to_f32(f32_to_bf16(v)); };
  const TransformerDims dims = small_model();
  SyntheticModel model(dims);
  const JobData job = make_job(dims, 56);
  // two levels that bfloat16 cannot hold: 0.999 is the first step of FastH3 (it becomes 1.0, a timestep of 0), 0.3 has a timestep (0.7) that is
  // rounded again after the subtraction
  const StepData raw = make_step(job.spec, 65, 0.999F, 0.3F);
  host::Context ctx = mock_context();

  const Run cast = run_step(ctx, model, DType::BF16, job, raw, Attention::Dense, true);

  StepData by_hand = raw;
  for (float& v : by_hand.video) v = narrow(v);
  for (float& v : by_hand.audio) v = narrow(v);
  by_hand.sigma_video = 1.0F - narrow(1.0F - narrow(raw.sigma_video));  // its float32 `1 - sigma` is the engine's timestep exactly
  by_hand.sigma_audio = 1.0F - narrow(1.0F - narrow(raw.sigma_audio));
  const Run manual = run_step(ctx, model, DType::BF16, job, by_hand);

  ZT_CHECK_EQ(cast.seen.size(), manual.seen.size());
  for (const auto& [name, values] : manual.seen) {
    const auto found = cast.seen.find(name);
    ZT_REQUIRE(found != cast.seen.end());
    ZT_CHECK(found->second == values);  // every tensor the model reports, bit for bit, from the time embedding to the heads' rows
  }
  ZT_REQUIRE_EQ(cast.outputs.video.size(), manual.outputs.video.size());
  bool velocities_are_bf16 = true, same_as_rounded = true;
  for (std::size_t i = 0; i < cast.outputs.video.size(); ++i) {
    velocities_are_bf16 = velocities_are_bf16 && cast.outputs.video[i] == narrow(cast.outputs.video[i]);
    same_as_rounded = same_as_rounded && cast.outputs.video[i] == narrow(manual.outputs.video[i]);
  }
  for (std::size_t i = 0; i < cast.outputs.audio.size(); ++i) {
    velocities_are_bf16 = velocities_are_bf16 && cast.outputs.audio[i] == narrow(cast.outputs.audio[i]);
    same_as_rounded = same_as_rounded && cast.outputs.audio[i] == narrow(manual.outputs.audio[i]);
  }
  ZT_CHECK(velocities_are_bf16);
  ZT_CHECK(same_as_rounded);

  // and it is a different call from the bare model's: a timestep of 0 against 0.001 moves the time embedding, the output moves with it
  const Run bare = run_step(ctx, model, DType::BF16, job, raw);
  const double moved = rel_l2(cast.seen.at("time_embedding"), bare.seen.at("time_embedding"));
  const double output_moved = rel_l2(cast.outputs.video, bare.outputs.video);
  std::printf("  casts against the bare model: time embedding %.3e, video velocity %.3e\n", moved, output_moved);
  ZT_CHECK(moved > 1e-4);
  ZT_CHECK(output_moved > 1e-4);
  ZT_CHECK(output_moved < 3e-2);

  // float32 activations have nothing to cast to: the option changes nothing
  const Run f32_cast = run_step(ctx, model, DType::F32, job, raw, Attention::Dense, true);
  const Run f32_bare = run_step(ctx, model, DType::F32, job, raw);
  ZT_CHECK(f32_cast.outputs.video == f32_bare.outputs.video);
  ZT_CHECK(f32_cast.outputs.audio == f32_bare.outputs.audio);
  ZT_CHECK(f32_cast.seen.at("time_embedding") == f32_bare.seen.at("time_embedding"));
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
  // the original sequence (a model of float32 layers streams nothing ahead, but it would read the next block's source once to find that out)
  TransformerOptions original;
  original.prefetch_blocks = false;
  Result<H3Transformer> t = H3Transformer::create(ctx, dims, DType::F32, model, original);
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
  // a block: one poll before it, the reads of its five layers and four vectors, and the two the block asks itself (between the attention and the
  // feed-forward, and half way through the feed-forward); the step: one after the video patches, one before the sequence goes to the device and
  // one before each of the two heads
  ZT_CHECK_EQ(step_polls, static_cast<int>(dims.blocks) * (1 + 5 + 4 + 2) + 4);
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
