// The MiniMax H3 pipeline (Z-146) on the mock backend plugin, with the small synthetic model of ../models/h3_synthetic.hpp. No checkpoint,
// no GPU.
//
//   the sampler   the flow schedules, the Euler update, the keyframe mix and the Veda tau against native/tests/data/h3_sampler_golden.json,
//                 which native/tools/h3_sampler_golden.py recorded from the engine's own float32 torch arithmetic: counts and ends exact, the
//                 values to a few ulps (torch's scalar and vectorised kernels differ from each other by about that much);
//   the staging   what the reader accepts, and each of its refusals by name;
//   the run       a whole sampled run against a float64 sampler built on the float64 definition of the model call, the two latents it
//                 leaves, the job held against the request it came from, the sparse attention seam, and a cancel at every poll.
#include <algorithm>
#include <bit>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "../models/h3_synthetic.hpp"
#include "zethus/core/h3_pipeline.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/models/manifest.hpp"
#include "zethus/runtime/sha256.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;
using namespace zethus::h3;
using namespace zethus::h3::ref;

constexpr float kEpsilon = std::numeric_limits<float>::epsilon();

// ------------------------------------------------------------------------------------------------------------------ the golden

json::Value load_golden() {
  const std::filesystem::path path = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / "h3_sampler_golden.json";
  std::ifstream in(path, std::ios::binary);
  ZT_REQUIRE(in.good());
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  Result<json::Value> parsed = json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const json::Value* schema = parsed.value().find("schema");
  ZT_REQUIRE(schema != nullptr && schema->is_string());
  ZT_REQUIRE_EQ(schema->as_string(), std::string("zethus.native.h3_sampler_golden/1"));
  return std::move(parsed).value();
}

const json::Value& need(const json::Value& object, const char* key) {
  const json::Value* v = object.find(key);
  if (v == nullptr) zt::fatal(__FILE__, __LINE__, std::string("the golden has no '") + key + "'");
  return *v;
}

double number(const json::Value& v) {
  ZT_REQUIRE(v.is_number());
  return v.as_number().f64;
}

std::uint32_t u32(const json::Value& v) {
  ZT_REQUIRE(v.is_number() && v.as_number().fits_u64);
  return static_cast<std::uint32_t>(v.as_number().u64);
}

std::vector<float> floats_of(const json::Value& array) {
  ZT_REQUIRE(array.is_array());
  std::vector<float> out;
  out.reserve(array.as_array().size());
  for (const json::Value& v : array.as_array()) out.push_back(static_cast<float>(number(v)));
  return out;
}

// How many representable float32 values lie between a and b.
std::int64_t ulps_apart(float a, float b) {
  const auto line = [](float f) -> std::int64_t {
    const std::int32_t bits = std::bit_cast<std::int32_t>(f);
    return bits < 0 ? static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::min()) - bits : bits;
  };
  return std::llabs(line(a) - line(b));
}

// ----------------------------------------------------------------------------------------------------------------- the files

std::filesystem::path fresh_dir(const std::string& name) {
  const std::filesystem::path dir = zt::scratch_dir() / name;
  std::error_code ignored;
  std::filesystem::remove_all(dir, ignored);
  std::filesystem::create_directories(dir);
  return dir;
}

std::set<std::string> names_in(const std::filesystem::path& dir) {
  std::set<std::string> out;
  std::error_code ignored;
  if (!std::filesystem::exists(dir, ignored)) return out;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) out.insert(entry.path().filename().string());
  return out;
}

struct LatentFile {
  std::vector<std::uint64_t> shape;
  std::size_t tensors{0};
  std::vector<float> values;
  std::vector<std::uint8_t> raw;  // the tensor's bytes
};

// A latent file the pipeline left: one float32 tensor of the name given.
LatentFile read_latent(const std::filesystem::path& path, const char* tensor) {
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  LatentFile out;
  out.tensors = file.value().index().tensors.size();
  const TensorInfo* info = file.value().index().find(tensor);
  ZT_REQUIRE(info != nullptr);
  ZT_REQUIRE(info->dtype == DType::F32);
  Result<std::span<const std::byte>> bytes = file.value().tensor_bytes(*info);
  ZT_REQUIRE_OK(bytes);
  out.shape.assign(info->dims.begin(), info->dims.begin() + info->rank);
  out.values.resize(static_cast<std::size_t>(info->element_count));
  out.raw.resize(bytes.value().size());
  ZT_REQUIRE_EQ(out.raw.size(), out.values.size() * sizeof(float));
  if (!out.raw.empty()) std::memcpy(out.raw.data(), bytes.value().data(), out.raw.size());
  if (!out.raw.empty()) std::memcpy(out.values.data(), bytes.value().data(), out.raw.size());
  return out;
}

struct Staged {
  Scene scene;
  std::filesystem::path dir;
  StagedFiles files;
};

Staged stage(const std::string& name, std::uint64_t seed = 3) {
  Staged s;
  s.scene = make_scene(small_model(), seed);
  s.dir = fresh_dir(name);
  s.files = stage_scene(s.dir, s.scene);
  return s;
}

// ------------------------------------------------------------------------------------------------------------------- the rig

// A mock context, the synthetic model and the runners built over them.
struct Rig {
  host::Context context = mock_context();
  SyntheticModel model;
  explicit Rig(const TransformerDims& dims = small_model(), std::uint64_t seed = 7) : model(dims, seed) {}
  H3PipelineRunner runner(SparseAttentionFactory sparse = {}) { return H3PipelineRunner(context, model.dims, model, std::move(sparse)); }
};

// The job of a scene's files: float32 activations and the dense reference attention, the pair the float64 definition judges.
PipelineJob pipeline_job(const StagedFiles& files, std::uint32_t steps, const std::filesystem::path& out_dir) {
  PipelineJob job;
  job.staged = files;
  job.steps = steps;
  job.shift = 12.0;
  job.audio_shift = 3.0;
  job.fps = 24.0;
  job.seed = 1234;
  job.attention = AttentionChoice::Dense;
  job.activation = DType::F32;
  job.output_dir = out_dir;
  return job;
}

double moment_of(const std::vector<float>& values, int which) {
  double sum = 0.0, peak = 0.0;
  for (const float v : values) {
    sum += v;
    peak = std::max(peak, static_cast<double>(std::fabs(v)));
  }
  const double mean = sum / static_cast<double>(values.size());
  double squares = 0.0;
  for (const float v : values) squares += (v - mean) * (v - mean);
  const double deviation = std::sqrt(squares / static_cast<double>(values.size()));
  return which == 0 ? peak : (which == 1 ? mean : deviation);
}

std::string sha256_of(const std::vector<std::uint8_t>& bytes) {
  Sha256 hash;
  hash.update(bytes.data(), bytes.size());
  return digest_hex(hash.finish());
}

// ------------------------------------------------------------------------------------------------------------------ the sampler

ZT_TEST(h3_pipeline, the_flow_schedules_are_the_engines_with_counts_and_ends_exact) {
  const json::Value golden = load_golden();
  std::int64_t worst = 0;
  std::size_t built = 0, refused = 0;
  for (const json::Value& entry : need(golden, "schedules").as_array()) {
    const Result<Schedule> got = make_schedule(u32(need(entry, "steps")), number(need(entry, "shift")), number(need(entry, "audio_shift")));
    if (const json::Value* why = entry.find("refused")) {
      ZT_CHECK_ERR_MSG(got, Errc::InvalidArgument, why->as_string());
      ++refused;
      continue;
    }
    ZT_REQUIRE_OK(got);
    const std::vector<float> video = floats_of(need(entry, "video")), audio = floats_of(need(entry, "audio"));
    ZT_REQUIRE_EQ(got.value().video.size(), video.size());
    ZT_REQUIRE_EQ(got.value().audio.size(), audio.size());
    ZT_CHECK_EQ(got.value().steps(), video.size() - 1);
    ZT_CHECK_EQ(got.value().video.front(), 1.0F);
    ZT_CHECK_EQ(got.value().video.back(), 0.0F);
    ZT_CHECK_EQ(got.value().audio.front(), 1.0F);
    ZT_CHECK_EQ(got.value().audio.back(), 0.0F);
    for (std::size_t i = 0; i < video.size(); ++i) {
      worst = std::max({worst, ulps_apart(got.value().video[i], video[i]), ulps_apart(got.value().audio[i], audio[i])});
    }
    ++built;
  }
  std::printf("  %zu schedules built, %zu refused; worst %lld ulp from torch's\n", built, refused, static_cast<long long>(worst));
  ZT_CHECK(built >= 10);
  ZT_CHECK(refused >= 1);
  ZT_CHECK(worst <= 2);
}

ZT_TEST(h3_pipeline, a_schedule_that_cannot_be_run_is_refused_instead_of_built) {
  ZT_CHECK_ERR_MSG(make_schedule(0, 12.0), Errc::InvalidArgument, "at least one step");
  ZT_CHECK_ERR_MSG(make_schedule(8, 0.0), Errc::InvalidArgument, "finite and positive");
  ZT_CHECK_ERR_MSG(make_schedule(8, -3.0), Errc::InvalidArgument, "finite and positive");
  ZT_CHECK_ERR_MSG(make_schedule(8, std::nan("")), Errc::InvalidArgument, "finite and positive");
  ZT_CHECK_ERR_MSG(make_schedule(8, 12.0, std::numeric_limits<double>::infinity()), Errc::InvalidArgument, "finite and positive");
  // The two shifts must keep the same number of distinct points (the engine's check); a shift of 1e30 collapses every interior point to 1.
  ZT_CHECK_ERR_MSG(make_schedule(8, 1e30, 3.0), Errc::InvalidArgument, "collapses a different number");
  // ... and when both collapse alike the schedule is the one-step [1, 0] of each, which is a schedule.
  const Result<Schedule> both = make_schedule(8, 1e30, 1e30);
  ZT_REQUIRE_OK(both);
  ZT_CHECK_EQ(both.value().steps(), 1u);
  // One step is the whole way from pure noise to the clean latent.
  const Result<Schedule> one = make_schedule(1, 12.0);
  ZT_REQUIRE_OK(one);
  ZT_CHECK_EQ(one.value().video, (std::vector<float>{1.0F, 0.0F}));
  ZT_CHECK_EQ(one.value().audio, (std::vector<float>{1.0F, 0.0F}));
}

ZT_TEST(h3_pipeline, the_family_manifests_stage_1_table_is_the_schedule_the_pipeline_builds) {
  // The manifest's table is the engine's default 20-step schedule computed in double; the pipeline builds it for any step count in float32.
  const models::ManifestFamilyFields fields = models::h3_fl2va_family_fields();
  ZT_REQUIRE_EQ(fields.stage_1_sigmas.size(), 21u);
  ZT_CHECK_EQ(fields.shift, h3::kDefaultVideoShift);
  ZT_CHECK_EQ(fields.audio_shift, h3::kDefaultAudioShift);
  const Result<Schedule> built = make_schedule(20, fields.shift, fields.audio_shift);
  ZT_REQUIRE_OK(built);
  ZT_REQUIRE_EQ(built.value().video.size(), fields.stage_1_sigmas.size());
  for (std::size_t i = 0; i < fields.stage_1_sigmas.size(); ++i) {
    ZT_CHECK_NEAR(built.value().video[i], fields.stage_1_sigmas[i], 2e-7);
  }
}

ZT_TEST(h3_pipeline, the_euler_update_is_the_engines_to_float32_rounding) {
  const json::Value golden = load_golden();
  std::size_t cases = 0, values = 0;
  double worst = 0.0;  // in float32 epsilons of the terms' size
  for (const json::Value& entry : need(golden, "euler").as_array()) {
    const float sigma = static_cast<float>(number(need(entry, "sigma")));
    const float sigma_next = static_cast<float>(number(need(entry, "sigma_next")));
    const std::vector<float> before = floats_of(need(entry, "x"));
    const std::vector<float> velocity = floats_of(need(entry, "velocity"));
    const std::vector<float> want = floats_of(need(entry, "x_next"));
    ZT_REQUIRE_EQ(before.size(), velocity.size());
    ZT_REQUIRE_EQ(before.size(), want.size());
    std::vector<float> x = before;
    euler_update(x, velocity, sigma, sigma_next);
    for (std::size_t i = 0; i < x.size(); ++i) {
      const double terms = std::fabs(before[i]) + std::fabs(velocity[i] * sigma) + std::fabs(want[i]);
      const double error = std::fabs(static_cast<double>(x[i]) - static_cast<double>(want[i]));
      worst = std::max(worst, error / (static_cast<double>(kEpsilon) * std::max(terms, 1e-30)));
      ++values;
    }
    ++cases;
  }
  std::printf("  %zu cases, %zu values; worst %.2f epsilons of the terms from torch's\n", cases, values, worst);
  ZT_CHECK(cases >= 10);
  ZT_CHECK(worst <= 2.0);
}

ZT_TEST(h3_pipeline, the_euler_update_leaves_the_velocity_alone_and_takes_the_whole_way_at_the_last_step) {
  std::vector<float> x{0.5F, -2.0F, 3.0F};
  const std::vector<float> velocity{1.0F, 0.25F, -4.0F};
  const std::vector<float> kept = velocity;
  // sigma_next 0: ratio 0, so x becomes velocity * sigma + x, the clean prediction.
  euler_update(x, velocity, 0.5F, 0.0F);
  ZT_CHECK_EQ(velocity, kept);
  ZT_CHECK_EQ(x, (std::vector<float>{1.0F, -1.875F, 1.0F}));
  // sigma_next == sigma: ratio 1, so x does not move whatever the velocity.
  std::vector<float> still{0.5F, -2.0F, 3.0F};
  euler_update(still, velocity, 0.75F, 0.75F);
  ZT_CHECK_EQ(still, (std::vector<float>{0.5F, -2.0F, 3.0F}));
}

ZT_TEST(h3_pipeline, a_keyframe_row_is_the_engines_mix_of_latent_and_noise) {
  const json::Value golden = load_golden();
  ZT_CHECK_EQ(number(need(golden, "keyframe_timestep")), kKeyframeTimestep);
  std::size_t cases = 0;
  for (const json::Value& entry : need(golden, "keyframes").as_array()) {
    const std::uint32_t height = u32(need(entry, "height")), width = u32(need(entry, "width"));
    const std::vector<float> latent = floats_of(need(entry, "latent")), noise = floats_of(need(entry, "noise"));
    const std::vector<float> want = floats_of(need(entry, "rows"));
    const std::vector<json::Value>& shape = need(entry, "rows_shape").as_array();
    ZT_REQUIRE_EQ(shape.size(), 2u);
    ZT_CHECK_EQ(u32(shape[0]), (height / 2) * (width / 2));
    ZT_CHECK_EQ(u32(shape[1]), kVideoTokenWidth);
    const Result<std::vector<float>> got = keyframe_rows(latent, noise, height, width);
    ZT_REQUIRE_OK(got);
    ZT_REQUIRE_EQ(got.value().size(), want.size());
    for (std::size_t i = 0; i < want.size(); ++i) {
      ZT_CHECK(std::fabs(got.value()[i] - want[i]) <= 2.0F * kEpsilon * std::max(std::fabs(want[i]), 1e-3F));
    }
    ++cases;
  }
  ZT_CHECK(cases >= 3);
  // a grid that is not whole patches, or tensors of another size, are refused rather than mixed
  const std::vector<float> small(24 * 2 * 2, 0.0F);
  ZT_CHECK(!keyframe_rows(small, small, 3, 2).ok());
  ZT_CHECK(!keyframe_rows(small, std::vector<float>(10, 0.0F), 2, 2).ok());
  ZT_CHECK(!keyframe_rows(std::vector<float>(10, 0.0F), small, 2, 2).ok());
  ZT_CHECK(keyframe_rows(small, small, 2, 2).ok());
}

ZT_TEST(h3_pipeline, the_veda_tau_is_the_engines_and_its_start_is_the_jobs) {
  const json::Value golden = load_golden();
  ZT_CHECK_EQ(number(need(golden, "tau_end")), kAttentionTauEnd);
  std::size_t cases = 0;
  for (const json::Value& entry : need(golden, "tau").as_array()) {
    const double got = attention_tau(number(need(entry, "tau_start")), u32(need(entry, "step")), u32(need(entry, "steps")));
    ZT_CHECK_NEAR(got, number(need(entry, "tau")), 1e-15);
    ++cases;
  }
  ZT_CHECK(cases >= 8);
  ZT_CHECK_EQ(attention_tau(1.0, 0, 8), 1.0);
  ZT_CHECK_NEAR(attention_tau(1.0, 7, 8), 0.8, 1e-15);
  ZT_CHECK_EQ(attention_tau(0.5, 0, 1), 0.5);  // a one-step job stays at its start
  // 0 asks for the trained schedule; a fraction replaces its start
  ZT_CHECK_EQ(resolve_tau_start(0.0F), 1.0);
  ZT_CHECK_EQ(resolve_tau_start(1.0F), 1.0);
  ZT_CHECK_EQ(resolve_tau_start(0.5F), 0.5);
}

ZT_TEST(h3_pipeline, the_frame_ladder_and_the_latent_counts_follow_the_engines_formulas) {
  struct Case {
    std::uint32_t frames, aligned, latent_frames, audio;
  };
  // frames = 5 + 17k, latent frames = 2 + 5k, audio latents = round(aligned / 24 * 40) + 5
  const Case cases[] = {{22, 22, 7, 42}, {23, 39, 12, 70}, {39, 39, 12, 70}, {5, 5, 2, 13}, {6, 22, 7, 42}, {56, 56, 17, 98}};
  for (const Case& c : cases) {
    ZT_CHECK_EQ(video_frames_aligned(c.frames), c.aligned);
    ZT_CHECK_EQ(video_latent_frames(c.frames), c.latent_frames);
    ZT_CHECK_EQ(audio_latent_count(video_frames_aligned(c.frames), 24.0), c.audio);
  }
  ZT_CHECK_EQ(video_latent_frames(1), 1u);  // a single frame has a single latent frame
  // Python's round is half to even: 2.5 -> 2, 12.5 -> 12, 22.5 -> 22 (a round half up would say 3, 13, 23)
  ZT_CHECK_EQ(audio_latent_count(1, 16.0), 2u + kAudioTailLatents);
  ZT_CHECK_EQ(audio_latent_count(5, 16.0), 12u + kAudioTailLatents);
  ZT_CHECK_EQ(audio_latent_count(9, 16.0), 22u + kAudioTailLatents);
  // and 7.5 -> 8, 17.5 -> 18: the even neighbour is the upper one
  ZT_CHECK_EQ(audio_latent_count(3, 16.0), 8u + kAudioTailLatents);
  ZT_CHECK_EQ(audio_latent_count(7, 16.0), 18u + kAudioTailLatents);
  // the family's own ladder is the default; another is a parameter
  ZT_CHECK_EQ(video_frames_aligned(10, 8, 1), 17u);
  ZT_CHECK_EQ(video_latent_frames(10, 8, 1), 2u + 2u * 5u);
}

ZT_TEST(h3_pipeline, an_attention_mode_is_one_the_core_runs_or_is_refused_by_name) {
  struct Case {
    const char* text;
    AttentionChoice choice;
  };
  for (const Case& c : {Case{"", AttentionChoice::Auto}, Case{"auto", AttentionChoice::Auto}, Case{"flash", AttentionChoice::Flash},
                        Case{"veda", AttentionChoice::Veda}, Case{"vsa", AttentionChoice::Vsa}, Case{"sdpa", AttentionChoice::Dense}}) {
    const Result<AttentionChoice> parsed = parse_attention_choice(c.text);
    ZT_REQUIRE_OK(parsed);
    ZT_CHECK(parsed.value() == c.choice);
  }
  ZT_CHECK_EQ(std::string(attention_choice_name(AttentionChoice::Auto)), std::string("auto"));
  ZT_CHECK_EQ(std::string(attention_choice_name(AttentionChoice::Flash)), std::string("flash"));
  ZT_CHECK_EQ(std::string(attention_choice_name(AttentionChoice::Veda)), std::string("veda"));
  ZT_CHECK_EQ(std::string(attention_choice_name(AttentionChoice::Vsa)), std::string("vsa"));
  ZT_CHECK_EQ(std::string(attention_choice_name(AttentionChoice::Dense)), std::string("sdpa"));
  // the gateway has a "sage" mode; this core does not run it, and says so
  ZT_CHECK_ERR_MSG(parse_attention_choice("sage"), Errc::Unsupported, "'sage'");
  ZT_CHECK_ERR_MSG(parse_attention_choice("Flash"), Errc::Unsupported, "'Flash'");
}

// ----------------------------------------------------------------------------------------------------------------- the staging

ZT_TEST(h3_pipeline, a_staged_job_reads_back_what_was_written_in_either_text_dtype) {
  const TransformerDims dims = small_model();
  const Scene scene = make_scene(dims, 5);
  for (const bool bf16 : {true, false}) {
    const std::filesystem::path dir = fresh_dir(bf16 ? "read_bf16" : "read_f32");
    const StagedFiles files = stage_scene(dir, scene, bf16);
    const Result<StagedJob> job = read_staged_job(files, dims.text_dim);
    ZT_REQUIRE_OK(job);
    ZT_CHECK_EQ(job.value().text_tokens, scene.tags.size());
    ZT_CHECK_EQ(job.value().text_dim, dims.text_dim);
    ZT_CHECK(job.value().text_states == scene.text);  // the scene's text is bfloat16-exact: both dtypes read back the same values
    ZT_CHECK(job.value().text_tags == scene.tags);
    ZT_CHECK_EQ(job.value().latent_frames, scene.frames);
    ZT_CHECK_EQ(job.value().latent_height, scene.height);
    ZT_CHECK_EQ(job.value().latent_width, scene.width);
    ZT_CHECK_EQ(job.value().audio_latents, scene.audio_latents);
    ZT_CHECK(job.value().video_noise == scene.video_noise);
    ZT_CHECK(job.value().audio_noise == scene.audio_noise);
    ZT_REQUIRE_EQ(job.value().keyframes.size(), 2u);
    ZT_CHECK(job.value().keyframes[0].anchor == Anchor::First);
    ZT_CHECK(job.value().keyframes[1].anchor == Anchor::Last);
    // the rows are patchify(latent) * 0.999 + patchify(noise) * 0.001
    for (std::size_t k = 0; k < 2; ++k) {
      const Scene::Frame& frame = k == 0 ? scene.first : scene.last;
      const Result<std::vector<float>> latent = patchify_video(frame.latent, 1, scene.height, scene.width);
      const Result<std::vector<float>> noise = patchify_video(frame.noise, 1, scene.height, scene.width);
      ZT_REQUIRE_OK(latent);
      ZT_REQUIRE_OK(noise);
      const std::vector<float>& rows = job.value().keyframes[k].rows;
      ZT_REQUIRE_EQ(rows.size(), latent.value().size());
      for (std::size_t i = 0; i < rows.size(); ++i) {
        const double want = latent.value()[i] * kKeyframeTimestep + noise.value()[i] * (1.0 - kKeyframeTimestep);
        ZT_CHECK_NEAR(rows[i], want, 1e-6);
      }
    }
  }
}

ZT_TEST(h3_pipeline, a_job_with_one_keyframe_or_none_reads_with_the_keyframes_it_has) {
  const TransformerDims dims = small_model();
  struct Case {
    bool first, last;
  };
  for (const Case c : {Case{true, false}, Case{false, true}, Case{false, false}}) {
    const Scene scene = make_scene(dims, 6, c.first, c.last);
    const std::filesystem::path dir = fresh_dir("read_keyframes_" + std::to_string(c.first) + std::to_string(c.last));
    const StagedFiles files = stage_scene(dir, scene);
    const Result<StagedJob> job = read_staged_job(files, dims.text_dim);
    ZT_REQUIRE_OK(job);
    ZT_REQUIRE_EQ(job.value().keyframes.size(), static_cast<std::size_t>(c.first) + static_cast<std::size_t>(c.last));
    if (c.first) ZT_CHECK(job.value().keyframes.front().anchor == Anchor::First);
    if (!c.first && c.last) ZT_CHECK(job.value().keyframes.front().anchor == Anchor::Last);
  }
}

ZT_TEST(h3_pipeline, the_reader_takes_the_layouts_the_contract_names_with_or_without_the_batch_axis) {
  const TransformerDims dims = small_model();
  const Scene scene = make_scene(dims, 8);
  const Staged baseline = stage("read_layouts_baseline", 8);
  const Result<StagedJob> want = read_staged_job(baseline.files, dims.text_dim);
  ZT_REQUIRE_OK(want);

  const std::filesystem::path dir = fresh_dir("read_layouts_bare");
  StagedFiles files = baseline.files;
  const std::uint64_t tokens = scene.tags.size();
  const std::uint64_t C = kVideoLatentChannels, H = scene.height, W = scene.width;
  files.text_hidden_states = dir / "text.safetensors";
  write_safetensors_file(files.text_hidden_states, {f32_tensor("hidden_states", {tokens, dims.text_dim}, scene.text)});
  files.text_token_tags = dir / "tags.safetensors";
  write_safetensors_file(files.text_token_tags, {i64_tensor("token_tags", {tokens}, std::vector<std::int64_t>(scene.tags.begin(), scene.tags.end()))});
  files.video_noise = dir / "video.safetensors";
  write_safetensors_file(files.video_noise, {f32_tensor("video_noise", {C, scene.frames, H, W}, scene.video_noise)});
  files.audio_noise = dir / "audio.safetensors";
  write_safetensors_file(files.audio_noise, {f32_tensor("audio_noise", {kAudioLatentChannels, kAudioChannels, scene.audio_latents}, scene.audio_noise)});
  files.first_frame_latent = dir / "first.safetensors";
  write_safetensors_file(files.first_frame_latent, {f32_tensor("latent", {C, 1, H, W}, scene.first.latent), f32_tensor("cond_noise", {C, 1, H, W}, scene.first.noise)});
  files.end_frame_latent = dir / "last.safetensors";
  write_safetensors_file(files.end_frame_latent, {f32_tensor("latent", {C, 1, H, W}, scene.last.latent), f32_tensor("cond_noise", {C, 1, H, W}, scene.last.noise)});
  const Result<StagedJob> got = read_staged_job(files, dims.text_dim);
  ZT_REQUIRE_OK(got);
  ZT_CHECK(got.value().text_states == want.value().text_states);
  ZT_CHECK(got.value().text_tags == want.value().text_tags);
  ZT_CHECK(got.value().video_noise == want.value().video_noise);
  ZT_CHECK(got.value().audio_noise == want.value().audio_noise);
  ZT_REQUIRE_EQ(got.value().keyframes.size(), 2u);
  ZT_CHECK(got.value().keyframes[0].rows == want.value().keyframes[0].rows);
  ZT_CHECK(got.value().keyframes[1].rows == want.value().keyframes[1].rows);

  // and the tags as bytes
  files.text_token_tags = dir / "tags_u8.safetensors";
  write_safetensors_file(files.text_token_tags, {u8_tensor("token_tags", {1, tokens}, scene.tags)});
  const Result<StagedJob> bytes = read_staged_job(files, dims.text_dim);
  ZT_REQUIRE_OK(bytes);
  ZT_CHECK(bytes.value().text_tags == scene.tags);
}

ZT_TEST(h3_pipeline, every_defect_of_a_staged_file_is_refused_by_name) {
  const TransformerDims dims = small_model();
  const std::uint64_t tokens = 6, C = kVideoLatentChannels, A = kAudioLatentChannels;
  int n = 0;
  // `damage` spoils one staged file; the reader must then refuse the job, with `code` (any, when none is named) and a message that names it.
  const auto refuses = [&](const char* what, const auto& damage, std::optional<Errc> code, const char* text) {
    Staged s = stage("staged_defect_" + std::to_string(++n));
    damage(s);
    const Result<StagedJob> got = read_staged_job(s.files, dims.text_dim);
    const bool right = !got.ok() && (!code || got.error().code == *code) && got.error().message.find(text) != std::string::npos;
    if (!right) {
      zt::record_failure(__FILE__, __LINE__, std::string("case '") + what + "': expected a refusal containing \"" + text + "\"; got " + zt::error_text(got));
    }
  };
  const auto text_of = [&](Staged& s, RawTensor t) { write_safetensors_file(s.files.text_hidden_states, {std::move(t)}); };
  const auto tags_of = [&](Staged& s, RawTensor t) { write_safetensors_file(s.files.text_token_tags, {std::move(t)}); };
  const auto video_of = [&](Staged& s, RawTensor t) { write_safetensors_file(s.files.video_noise, {std::move(t)}); };
  const auto audio_of = [&](Staged& s, RawTensor t) { write_safetensors_file(s.files.audio_noise, {std::move(t)}); };
  const std::vector<float> text_ok(tokens * dims.text_dim, 0.25F);
  const std::vector<std::int32_t> tags_ok{1, 1, 0, 1, 2, 1};

  // ---- the text
  refuses("no text file named", [](Staged& s) { s.files.text_hidden_states.clear(); }, Errc::InvalidArgument, "text hidden states file is not named");
  refuses("text file gone", [](Staged& s) { std::filesystem::remove(s.files.text_hidden_states); }, std::nullopt, "staged text hidden states");
  refuses("text tensor under another name", [&](Staged& s) { text_of(s, f32_tensor("states", {1, tokens, dims.text_dim}, text_ok)); },
          Errc::NotFound, "holds no 'hidden_states' tensor");
  refuses("text as float16", [&](Staged& s) {
    RawTensor t{"hidden_states", "F16", {1, tokens, dims.text_dim}, std::vector<std::uint8_t>(tokens * dims.text_dim * 2)};
    text_of(s, std::move(t));
  }, Errc::Unsupported, "must be float32 or bfloat16");
  refuses("text too wide", [&](Staged& s) { text_of(s, f32_tensor("hidden_states", {1, tokens, dims.text_dim + 1}, std::vector<float>(tokens * (dims.text_dim + 1), 0.25F))); },
          Errc::InvalidArgument, "21 wide");
  refuses("text flattened", [&](Staged& s) { text_of(s, f32_tensor("hidden_states", {tokens * dims.text_dim}, text_ok)); }, Errc::InvalidArgument, "not 2 axes");
  refuses("text without tokens", [&](Staged& s) { text_of(s, f32_tensor("hidden_states", {1, 0, dims.text_dim}, {})); }, Errc::InvalidArgument, "names 0 tokens");
  refuses("text with a NaN", [&](Staged& s) {
    std::vector<float> v = text_ok;
    v[3] = std::nanf("");
    text_of(s, f32_tensor("hidden_states", {1, tokens, dims.text_dim}, v));
  }, Errc::InvalidArgument, "1 value(s) that are not finite");

  // ---- the tags
  refuses("no tags file named", [](Staged& s) { s.files.text_token_tags.clear(); }, Errc::InvalidArgument, "token tags file is not named");
  refuses("one tag short", [&](Staged& s) { tags_of(s, i32_tensor("token_tags", {1, tokens - 1}, {1, 1, 0, 1, 2})); }, Errc::InvalidArgument, "one tag per text token");
  refuses("a tag of 3", [&](Staged& s) { tags_of(s, i32_tensor("token_tags", {1, tokens}, {1, 1, 0, 3, 2, 1})); }, Errc::InvalidArgument, "carries tag 3");
  refuses("a negative tag", [&](Staged& s) { tags_of(s, i32_tensor("token_tags", {1, tokens}, {1, 1, 0, -1, 2, 1})); }, Errc::InvalidArgument, "carries tag -1");
  refuses("tags as floats", [&](Staged& s) { tags_of(s, f32_tensor("token_tags", {1, tokens}, std::vector<float>(tokens, 1.0F))); }, Errc::Unsupported,
          "int32, int64 or uint8");
  refuses("tags under another name", [&](Staged& s) { tags_of(s, i32_tensor("tags", {1, tokens}, tags_ok)); }, Errc::NotFound, "holds no 'token_tags' tensor");

  // ---- the noise tape
  refuses("video noise of 23 channels", [&](Staged& s) { video_of(s, f32_tensor("video_noise", {1, C - 1, 3, 4, 4}, std::vector<float>((C - 1) * 3 * 16, 0.5F))); },
          Errc::InvalidArgument, "has 23 channels");
  refuses("video noise on an odd grid", [&](Staged& s) { video_of(s, f32_tensor("video_noise", {1, C, 3, 3, 4}, std::vector<float>(C * 3 * 12, 0.5F))); },
          Errc::InvalidArgument, "multiples of the patch");
  refuses("video noise with no grid", [&](Staged& s) { video_of(s, f32_tensor("video_noise", {1, C, 3, 0, 4}, {})); }, Errc::InvalidArgument,
          "outside what a job can carry");
  refuses("video noise with five axes", [&](Staged& s) { video_of(s, f32_tensor("video_noise", {C, 3, 4, 4, 1}, std::vector<float>(C * 3 * 16, 0.5F))); },
          Errc::InvalidArgument, "not 4 axes");
  refuses("video noise with an infinity", [&](Staged& s) {
    std::vector<float> v(C * 3 * 16, 0.5F);
    v[100] = std::numeric_limits<float>::infinity();
    video_of(s, f32_tensor("video_noise", {1, C, 3, 4, 4}, v));
  }, Errc::InvalidArgument, "not finite");
  refuses("audio noise of 31 channels", [&](Staged& s) { audio_of(s, f32_tensor("audio_noise", {1, A - 1, 2, 3}, std::vector<float>((A - 1) * 2 * 3, 0.5F))); },
          Errc::InvalidArgument, "audio latent is [32, 2, latents]");
  refuses("audio noise of three rows", [&](Staged& s) { audio_of(s, f32_tensor("audio_noise", {1, A, 3, 3}, std::vector<float>(A * 3 * 3, 0.5F))); },
          Errc::InvalidArgument, "audio latent is [32, 2, latents]");
  refuses("audio noise without latents", [&](Staged& s) { audio_of(s, f32_tensor("audio_noise", {1, A, 2, 0}, {})); }, Errc::InvalidArgument, "names 0 latents");

  // ---- the keyframes
  const std::vector<float> cells(C * 16, 0.5F);
  refuses("a keyframe with no noise draw", [&](Staged& s) {
    write_safetensors_file(s.files.first_frame_latent, {f32_tensor("latent", {1, C, 1, 4, 4}, cells)});
  }, Errc::NotFound, "no random generator of its own");
  refuses("a keyframe on another grid", [&](Staged& s) {
    const std::vector<float> wide(C * 24, 0.5F);
    write_safetensors_file(s.files.end_frame_latent, {f32_tensor("latent", {1, C, 1, 6, 4}, wide), f32_tensor("cond_noise", {1, C, 1, 6, 4}, wide)});
  }, Errc::InvalidArgument, "target's grid");
  refuses("a keyframe of two frames", [&](Staged& s) {
    const std::vector<float> two(C * 32, 0.5F);
    write_safetensors_file(s.files.first_frame_latent, {f32_tensor("latent", {1, C, 2, 4, 4}, two), f32_tensor("cond_noise", {1, C, 2, 4, 4}, two)});
  }, Errc::InvalidArgument, "target's grid");
  refuses("a keyframe noise with a NaN", [&](Staged& s) {
    std::vector<float> noise = cells;
    noise[7] = std::nanf("");
    write_safetensors_file(s.files.first_frame_latent, {f32_tensor("latent", {1, C, 1, 4, 4}, cells), f32_tensor("cond_noise", {1, C, 1, 4, 4}, noise)});
  }, Errc::InvalidArgument, "not finite");
  refuses("a keyframe latent of integers", [&](Staged& s) {
    RawTensor ints = i32_tensor("latent", {1, C, 1, 4, 4}, std::vector<std::int32_t>(C * 16, 1));
    write_safetensors_file(s.files.first_frame_latent, {std::move(ints), f32_tensor("cond_noise", {1, C, 1, 4, 4}, cells)});
  }, Errc::Unsupported, "must be float32 or bfloat16");
}

// ------------------------------------------------------------------------------------------------------------------- the run

// The text the core's own encoder made (IPC 1.4) is read as the staged pair is: the same states, the tags all text, the same refusals said of what it made.
ZT_TEST(h3_pipeline, the_text_the_core_made_reads_as_the_staged_pair_does_and_is_refused_by_name) {
  const TransformerDims dims = small_model();
  const Scene scene = make_scene(dims, 41, false, false, 3, 4, 4, 3, std::vector<std::uint8_t>(6, 1));  // a prompt with no picture: every tag is text
  const StagedFiles files = stage_scene(fresh_dir("native_text_read"), scene);
  const Result<StagedJob> staged = read_staged_job(files, dims.text_dim);
  ZT_REQUIRE_OK(staged);

  // with the text in memory the two text files are not read: a job whose text paths are empty is the same job
  StagedFiles without = files;
  without.text_hidden_states.clear();
  without.text_token_tags.clear();
  NativeText made;
  made.tokens = static_cast<std::uint32_t>(scene.tags.size());
  made.states = scene.text;
  const Result<StagedJob> native = read_staged_job(without, dims.text_dim, &made);
  ZT_REQUIRE_OK(native);
  ZT_CHECK_EQ(native.value().text_tokens, staged.value().text_tokens);
  ZT_CHECK_EQ(native.value().text_dim, dims.text_dim);
  ZT_CHECK(native.value().text_states == staged.value().text_states);
  ZT_CHECK(native.value().text_tags == staged.value().text_tags);  // empty tags are all text: 1 for every token
  ZT_CHECK(native.value().video_noise == staged.value().video_noise);
  ZT_CHECK(native.value().audio_noise == staged.value().audio_noise);
  made.tags = std::vector<std::uint8_t>(scene.tags.size(), 1);
  const Result<StagedJob> tagged = read_staged_job(without, dims.text_dim, &made);
  ZT_REQUIRE_OK(tagged);
  ZT_CHECK(tagged.value().text_tags == staged.value().text_tags);

  // what it refuses, each by name
  const auto refuses = [&](const char* what, const std::function<void(NativeText&)>& damage, const char* text) {
    NativeText bad = made;
    damage(bad);
    const Result<StagedJob> got = read_staged_job(without, dims.text_dim, &bad);
    if (got.ok() || got.error().message.find(text) == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__, std::string("case '") + what + "': expected a refusal containing \"" + text + "\"; got " + zt::error_text(got));
    }
  };
  refuses("no tokens", [](NativeText& t) { t.tokens = 0; t.states.clear(); t.tags.clear(); }, "names 0 tokens");
  refuses("a width that is not the model's", [&](NativeText& t) { t.states.pop_back(); }, "the model's condition projection takes");
  refuses("a state that is not finite", [](NativeText& t) { t.states[3] = std::numeric_limits<float>::quiet_NaN(); }, "not finite");
  refuses("an infinity", [](NativeText& t) { t.states[0] = std::numeric_limits<float>::infinity(); }, "not finite");
  refuses("tags of another length", [](NativeText& t) { t.tags.pop_back(); }, "tags for");
  refuses("a tag that is not 0, 1 or 2", [](NativeText& t) { t.tags[2] = 3; }, "a tag 3");
  // the files of a job that is not given text are still required
  ZT_CHECK_ERR_MSG(read_staged_job(without, dims.text_dim), Errc::InvalidArgument, "text hidden states file is not named");
}

// A run on the core's own text is the run on the staged pair, bit for bit, with no text file anywhere: the latents go beside the noise tape.
ZT_TEST(h3_pipeline, a_run_on_the_cores_own_text_is_the_run_on_the_staged_pair_and_writes_beside_the_noise) {
  Rig rig;
  const Scene scene = make_scene(rig.model.dims, 43, false, false, 3, 4, 4, 3, std::vector<std::uint8_t>(6, 1));
  const std::filesystem::path dir = fresh_dir("native_text_run");
  const StagedFiles files = stage_scene(dir / "staged", scene);
  H3PipelineRunner runner = rig.runner();
  const PipelineJob staged_job = pipeline_job(files, 3, dir / "out_staged");
  Result<PipelineResult> want = runner.run(staged_job, {});
  ZT_REQUIRE_OK(want);

  // the same scene with the text in memory and the text files gone: nothing names a text file, and no output directory is named
  const std::filesystem::path noise_dir = dir / "noise_only";
  StagedFiles bare = files;
  bare.text_hidden_states.clear();
  bare.text_token_tags.clear();
  std::filesystem::create_directories(noise_dir);
  for (std::filesystem::path* moved : {&bare.video_noise, &bare.audio_noise, &bare.first_frame_latent, &bare.end_frame_latent}) {
    if (moved->empty()) continue;
    const std::filesystem::path to = noise_dir / moved->filename();
    std::filesystem::copy_file(*moved, to, std::filesystem::copy_options::overwrite_existing);
    *moved = to;
  }
  PipelineJob native_job = pipeline_job(bare, 3, {});
  NativeText made;
  made.tokens = static_cast<std::uint32_t>(scene.tags.size());
  made.states = scene.text;
  native_job.text = std::move(made);
  Result<PipelineResult> got = runner.run(native_job, {});
  ZT_REQUIRE_OK(got);
  ZT_CHECK(got.value().video.path == noise_dir / "video_latent.safetensors");  // beside the video noise: the text had no file to name the place
  ZT_CHECK(got.value().audio.path == noise_dir / "audio_latent.safetensors");
  ZT_CHECK_EQ(got.value().video.sha256, want.value().video.sha256);
  ZT_CHECK_EQ(got.value().audio.sha256, want.value().audio.sha256);
  ZT_CHECK_EQ(got.value().text_tokens, want.value().text_tokens);
  ZT_CHECK(std::filesystem::is_regular_file(noise_dir / "video_latent.safetensors"));
}

// The scene's noise tape and keyframes as the core's picture stage hands them over: in memory, the layouts of the staged tensors.
NativeTape tape_of(const Scene& scene) {
  NativeTape tape;
  tape.latent_frames = scene.frames;
  tape.latent_height = scene.height;
  tape.latent_width = scene.width;
  tape.audio_latents = scene.audio_latents;
  tape.video_noise = scene.video_noise;
  tape.audio_noise = scene.audio_noise;
  const std::pair<const Scene::Frame*, Anchor> frames[] = {{&scene.first, Anchor::First}, {&scene.last, Anchor::Last}};
  for (const auto& [frame, anchor] : frames) {
    if (!frame->present) continue;
    NativeTape::Keyframe keyframe;
    keyframe.anchor = anchor;
    keyframe.latent = frame->latent;
    keyframe.noise = frame->noise;
    tape.keyframes.push_back(std::move(keyframe));
  }
  return tape;
}

// The tape the core made (the picture stage) is read as the staged files are: the same noise and the same keyframe rows with no file anywhere, and the same refusals,
// each said of what the core made.
ZT_TEST(h3_pipeline, the_tape_the_core_made_reads_as_the_staged_files_do_and_is_refused_by_name) {
  const TransformerDims dims = small_model();
  const Scene scene = make_scene(dims, 47, true, true, 3, 4, 4, 3, std::vector<std::uint8_t>(6, 1));
  const StagedFiles files = stage_scene(fresh_dir("native_tape_read"), scene);
  const Result<StagedJob> staged = read_staged_job(files, dims.text_dim);
  ZT_REQUIRE_OK(staged);

  NativeText text;
  text.tokens = static_cast<std::uint32_t>(scene.tags.size());
  text.states = scene.text;
  const NativeTape made = tape_of(scene);
  const StagedFiles none;
  const Result<StagedJob> native = read_staged_job(none, dims.text_dim, &text, &made);
  ZT_REQUIRE_OK(native);
  ZT_CHECK_EQ(native.value().latent_frames, staged.value().latent_frames);
  ZT_CHECK_EQ(native.value().latent_height, staged.value().latent_height);
  ZT_CHECK_EQ(native.value().latent_width, staged.value().latent_width);
  ZT_CHECK_EQ(native.value().audio_latents, staged.value().audio_latents);
  ZT_CHECK(native.value().video_noise == staged.value().video_noise);
  ZT_CHECK(native.value().audio_noise == staged.value().audio_noise);
  ZT_REQUIRE_EQ(native.value().keyframes.size(), staged.value().keyframes.size());
  for (std::size_t i = 0; i < native.value().keyframes.size(); ++i) {
    ZT_CHECK(native.value().keyframes[i].anchor == staged.value().keyframes[i].anchor);
    ZT_CHECK(native.value().keyframes[i].rows == staged.value().keyframes[i].rows);  // the mix is the same function of the same latent and noise
  }

  // a clip with no picture has no keyframes, and one with only its last picture has that one
  NativeTape bare = made;
  bare.keyframes.clear();
  const Result<StagedJob> none_at_all = read_staged_job(none, dims.text_dim, &text, &bare);
  ZT_REQUIRE_OK(none_at_all);
  ZT_CHECK(none_at_all.value().keyframes.empty());
  NativeTape only_last = made;
  only_last.keyframes.erase(only_last.keyframes.begin());
  const Result<StagedJob> last_only = read_staged_job(none, dims.text_dim, &text, &only_last);
  ZT_REQUIRE_OK(last_only);
  ZT_REQUIRE_EQ(last_only.value().keyframes.size(), std::size_t{1});
  ZT_CHECK(last_only.value().keyframes[0].anchor == Anchor::Last);
  ZT_CHECK(last_only.value().keyframes[0].rows == staged.value().keyframes[1].rows);

  // what it refuses, each by name
  const auto refuses = [&](const char* what, const std::function<void(NativeTape&)>& damage, const char* wanted) {
    NativeTape broken = made;
    damage(broken);
    const Result<StagedJob> got = read_staged_job(none, dims.text_dim, &text, &broken);
    if (got.ok() || got.error().message.find(wanted) == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__, std::string("case '") + what + "': expected a refusal containing \"" + wanted + "\"; got " + zt::error_text(got));
    }
  };
  refuses("no latent frames", [](NativeTape& t) { t.latent_frames = 0; t.video_noise.clear(); }, "outside what a job can carry");
  refuses("an odd latent grid", [](NativeTape& t) { t.latent_height = 3; }, "multiples of the patch");
  refuses("video noise of another length", [](NativeTape& t) { t.video_noise.pop_back(); }, "video noise holds");
  refuses("no audio latents", [](NativeTape& t) { t.audio_latents = 0; t.audio_noise.clear(); }, "names 0 latents");
  refuses("audio noise of another length", [](NativeTape& t) { t.audio_noise.push_back(0.5F); }, "audio noise holds");
  refuses("a video noise with a NaN", [](NativeTape& t) { t.video_noise[5] = std::numeric_limits<float>::quiet_NaN(); }, "video noise holds 1 value(s) that are not finite");
  refuses("an audio noise with an infinity", [](NativeTape& t) { t.audio_noise[2] = std::numeric_limits<float>::infinity(); }, "audio noise holds 1 value(s) that are not finite");
  refuses("three keyframes", [](NativeTape& t) { t.keyframes.push_back(t.keyframes[0]); }, "a first and a last at most");
  refuses("the last keyframe before the first", [](NativeTape& t) { std::swap(t.keyframes[0], t.keyframes[1]); }, "first and then last");
  refuses("two first keyframes", [](NativeTape& t) { t.keyframes[1].anchor = Anchor::First; }, "first and then last");
  refuses("a keyframe that is neither", [](NativeTape& t) { t.keyframes.pop_back(); t.keyframes[0].anchor = Anchor::Frame; }, "neither the first nor the last");
  refuses("a keyframe latent of another size", [](NativeTape& t) { t.keyframes[0].latent.pop_back(); }, "the target's grid is");
  refuses("a keyframe noise of another size", [](NativeTape& t) { t.keyframes[1].noise.push_back(1.0F); }, "the target's grid is");
  refuses("a keyframe latent with a NaN", [](NativeTape& t) { t.keyframes[0].latent[3] = std::numeric_limits<float>::quiet_NaN(); }, "not finite");
  // when noise files are omitted on a staged call, the generator draws the tape natively; a named path that is missing fails
  Result<StagedJob> omitted = read_staged_job(none, dims.text_dim, &text);
  ZT_REQUIRE_OK(omitted);
  ZT_CHECK(omitted->video_noise.empty());
  ZT_CHECK(omitted->audio_noise.empty());
  StagedFiles missing = none;
  missing.video_noise = fresh_dir("missing_noise") / "missing_video_noise.safetensors";
  ZT_CHECK_ERR(read_staged_job(missing, dims.text_dim, &text), Errc::NotFound);
}

// A run on the core's own text and tape is the run on the staged files, bit for bit, with no file of the job anywhere but the place its latents go: that has to be named.
ZT_TEST(h3_pipeline, a_run_on_the_cores_own_text_and_tape_is_the_run_on_the_staged_files_and_writes_where_it_is_told) {
  Rig rig;
  const Scene scene = make_scene(rig.model.dims, 53, true, true, 3, 4, 4, 3, std::vector<std::uint8_t>(6, 1));
  const std::filesystem::path dir = fresh_dir("native_tape_run");
  const StagedFiles files = stage_scene(dir / "staged", scene);
  H3PipelineRunner runner = rig.runner();
  Result<PipelineResult> want = runner.run(pipeline_job(files, 3, dir / "out_staged"), {});
  ZT_REQUIRE_OK(want);

  PipelineJob native_job = pipeline_job(StagedFiles{}, 3, dir / "out_native");
  NativeText made;
  made.tokens = static_cast<std::uint32_t>(scene.tags.size());
  made.states = scene.text;
  native_job.text = std::move(made);
  native_job.tape = tape_of(scene);
  Result<PipelineResult> got = runner.run(native_job, {});
  ZT_REQUIRE_OK(got);
  ZT_CHECK(got.value().video.path == dir / "out_native" / "video_latent.safetensors");
  ZT_CHECK_EQ(got.value().video.sha256, want.value().video.sha256);
  ZT_CHECK_EQ(got.value().audio.sha256, want.value().audio.sha256);
  ZT_CHECK_EQ(got.value().keyframes, want.value().keyframes);
  ZT_CHECK_EQ(got.value().latent_height, want.value().latent_height);

  // no file names a place for the latents, so the job must
  PipelineJob homeless = native_job;
  homeless.output_dir.clear();
  ZT_CHECK_ERR_MSG(runner.run(homeless, {}), Errc::InvalidArgument, "name the output directory");
  // and the tape is held against the request like a staged one: a 4 x 4 pixel-grid job says what its latent grid is
  PipelineJob wrong_size = native_job;
  wrong_size.height = 16 * 8;
  wrong_size.width = 16 * 8;
  wrong_size.size_snap = 16;
  ZT_CHECK_ERR_MSG(runner.run(wrong_size, {}), Errc::InvalidArgument, "the staged noise tape is a");
}

ZT_TEST(h3_pipeline, a_whole_run_is_the_float64_sampler_and_leaves_the_two_latents_as_files) {
  Rig rig;
  const Scene scene = make_scene(rig.model.dims, 31);
  const std::filesystem::path dir = fresh_dir("whole_run");
  const StagedFiles files = stage_scene(dir / "staged", scene);
  const std::filesystem::path out = dir / "out";
  const std::uint32_t steps = 4;
  const PipelineJob job = pipeline_job(files, steps, out);

  std::vector<std::string> phases;
  std::vector<std::uint32_t> steps_seen;
  int vram_calls = 0;
  PipelineCallbacks callbacks;
  callbacks.phase = [&](const char* name) { phases.emplace_back(name); };
  callbacks.step = [&](std::uint32_t step, std::uint32_t total, std::uint32_t pass_no, double seconds) {
    ZT_CHECK_EQ(total, steps);
    ZT_CHECK_EQ(pass_no, 1u);
    ZT_CHECK(seconds > 0.0);
    steps_seen.push_back(step);
  };
  callbacks.vram = [&](double dedicated_mb) {
    ZT_CHECK(dedicated_mb >= 0.0);
    ++vram_calls;
  };
  H3PipelineRunner runner = rig.runner();
  Result<PipelineResult> done = runner.run(job, callbacks);
  ZT_REQUIRE_OK(done);
  const PipelineResult& r = done.value();

  // ---- what happened, in order
  ZT_CHECK_EQ(phases, (std::vector<std::string>{"cold_load", "text_encode", "denoise", "export", "end_to_end"}));
  ZT_CHECK_EQ(steps_seen, (std::vector<std::uint32_t>{1, 2, 3, 4}));
  ZT_CHECK(vram_calls >= static_cast<int>(steps) + 4);
  ZT_CHECK(r.vram_dedicated_peak_mb > 0.0);
  ZT_CHECK_EQ(r.steps, steps);
  ZT_CHECK(r.attention == AttentionChoice::Dense);
  ZT_CHECK_EQ(r.kernel, std::string("sdpa"));
  ZT_CHECK_EQ(r.text_tokens, scene.tags.size());
  ZT_CHECK_EQ(r.keyframes, 2u);
  ZT_CHECK_EQ(r.latent_frames, scene.frames);
  ZT_CHECK_EQ(r.latent_height, scene.height);
  ZT_CHECK_EQ(r.latent_width, scene.width);
  ZT_CHECK_EQ(r.audio_latents, scene.audio_latents);
  ZT_CHECK_EQ(r.tau_start, 0.0);  // no sparse attention ran
  const Result<PackedLayout> layout = build_packed_layout(job_of(scene).spec);
  ZT_REQUIRE_OK(layout);
  ZT_CHECK_EQ(r.packed_tokens, layout.value().tokens);

  ZT_REQUIRE_EQ(r.step_seconds.size(), static_cast<std::size_t>(steps));
  for (const double seconds : r.step_seconds) ZT_CHECK(seconds > 0.0);
  const PipelineTimings& t = r.timings;
  ZT_CHECK(t.cold_load_ms > 0.0 && t.text_encode_ms > 0.0 && t.denoise_ms > 0.0 && t.export_ms > 0.0);
  ZT_CHECK_NEAR(t.prestage_ms(), t.cold_load_ms + t.text_encode_ms, 1e-9);
  ZT_CHECK(t.component_sum_ms() <= t.total_ms + 1e-6);
  ZT_CHECK(t.embed_s + t.decode_s + t.compute_s + t.head_s > 0.0);

  // ---- the two files, where the gateway's post-stage reads them
  ZT_CHECK(r.video.path == out / "video_latent.safetensors");
  ZT_CHECK(r.audio.path == out / "audio_latent.safetensors");
  ZT_CHECK_EQ(names_in(out), (std::set<std::string>{"audio_latent.safetensors", "video_latent.safetensors"}));  // no .part is left
  const LatentFile video = read_latent(r.video.path, "video_latent");
  const LatentFile audio = read_latent(r.audio.path, "audio_latent");
  ZT_CHECK_EQ(video.tensors, 1u);
  ZT_CHECK_EQ(audio.tensors, 1u);
  ZT_CHECK(video.shape == (std::vector<std::uint64_t>{1, 24, 3, 4, 4}));
  ZT_CHECK(audio.shape == (std::vector<std::uint64_t>{1, 32, 2, 3}));
  const auto facts_match = [](const LatentFacts& facts, const LatentFile& file, const char* tensor) {
    ZT_CHECK_EQ(facts.tensor, std::string(tensor));
    ZT_CHECK(facts.shape == file.shape);
    ZT_CHECK_EQ(facts.bytes, file.raw.size());
    ZT_CHECK_EQ(facts.sha256, sha256_of(file.raw));
    ZT_CHECK(facts.finite);
    ZT_CHECK_NEAR(facts.abs_max, moment_of(file.values, 0), 1e-12);
    ZT_CHECK_NEAR(facts.mean, moment_of(file.values, 1), 1e-12);
    ZT_CHECK_NEAR(facts.std, moment_of(file.values, 2), 1e-12);
  };
  facts_match(r.video, video, "video_latent");
  facts_match(r.audio, audio, "audio_latent");

  // ---- the values: the float64 sampler on the float64 definition of the model call
  const Sampled want = reference_sample(rig.model, scene, steps, 12.0);
  const double video_error = rel_l2(video.values, want.video), audio_error = rel_l2(audio.values, want.audio);
  std::printf("  video rel_l2 %.3e, audio rel_l2 %.3e after %u steps\n", video_error, audio_error, steps);
  ZT_CHECK(video_error <= 2e-6);
  ZT_CHECK(audio_error <= 2e-6);
  // the run moved: the latents are not the noise they started from, nor a trivial image of it
  ZT_CHECK(rel_l2(video.values, to_double(scene.video_noise)) > 1e-2);
  ZT_CHECK(rel_l2(audio.values, to_double(scene.audio_noise)) > 1e-2);

  // ---- the same job again is the same bytes, and a second run is not blocked by the first one's files
  const std::filesystem::path again = dir / "again";
  Result<PipelineResult> second = runner.run(pipeline_job(files, steps, again), {});
  ZT_REQUIRE_OK(second);
  ZT_CHECK_EQ(second.value().video.sha256, r.video.sha256);
  ZT_CHECK_EQ(second.value().audio.sha256, r.audio.sha256);
}

// One anchor, the other one, or none (text to video, the reference's own h3-short anchor): the same arithmetic over fewer rows.
ZT_TEST(h3_pipeline, a_job_with_one_keyframe_or_none_is_the_same_arithmetic_over_fewer_rows) {
  Rig rig;
  struct Case {
    bool first, last;
  };
  for (const Case c : {Case{true, false}, Case{false, true}, Case{false, false}}) {
    const Scene scene = make_scene(rig.model.dims, 40 + static_cast<std::uint64_t>(c.first) * 2 + static_cast<std::uint64_t>(c.last), c.first, c.last);
    const std::filesystem::path dir = fresh_dir("single_keyframe_" + std::to_string(c.first) + std::to_string(c.last));
    const StagedFiles files = stage_scene(dir / "staged", scene);
    H3PipelineRunner runner = rig.runner();
    Result<PipelineResult> done = runner.run(pipeline_job(files, 3, dir / "out"), {});
    ZT_REQUIRE_OK(done);
    ZT_CHECK_EQ(done.value().keyframes, static_cast<std::uint32_t>(c.first) + static_cast<std::uint32_t>(c.last));
    const Sampled want = reference_sample(rig.model, scene, 3, 12.0);
    const LatentFile video = read_latent(done.value().video.path, "video_latent");
    const LatentFile audio = read_latent(done.value().audio.path, "audio_latent");
    ZT_CHECK(rel_l2(video.values, want.video) <= 2e-6);
    ZT_CHECK(rel_l2(audio.values, want.audio) <= 2e-6);
  }
}

ZT_TEST(h3_pipeline, a_job_on_the_frame_ladder_is_held_to_the_grid_and_the_counts_its_request_implies) {
  Rig rig;
  // 22 frames at 32 x 32 on a 16 pixel snap: 7 latent frames, a 2 x 2 grid, 42 audio latents
  const Scene scene = make_scene(rig.model.dims, 51, true, true, 7, 2, 2, 42);
  const std::filesystem::path dir = fresh_dir("ladder");
  const StagedFiles files = stage_scene(dir / "staged", scene);
  H3PipelineRunner runner = rig.runner();
  const auto run = [&](const std::function<void(PipelineJob&)>& edit, const char* out) {
    PipelineJob job = pipeline_job(files, 2, dir / out);
    job.width = 32;
    job.height = 32;
    job.frames = 22;
    edit(job);
    return runner.run(job, {});
  };
  ZT_CHECK_OK(run([](PipelineJob&) {}, "agrees"));
  ZT_CHECK_OK(run([](PipelineJob& j) { j.frames = 0; j.width = 0; j.height = 0; }, "unchecked"));  // 0 asks for no check
  ZT_CHECK_OK(run([](PipelineJob& j) { j.width = 17; j.height = 31; }, "snaps_up"));            // ceil(17 / 16) = 2, ceil(31 / 16) = 2
  ZT_CHECK_OK(run([](PipelineJob& j) { j.frames = 6; }, "rounds_up_to_22"));                    // 6 frames climb to the 22 frame rung
  ZT_CHECK_ERR_MSG(run([](PipelineJob& j) { j.frames = 39; }, "more_frames"), Errc::InvalidArgument, "has 7 latent frames; a 39 frame job has 12");
  ZT_CHECK_ERR_MSG(run([](PipelineJob& j) { j.width = 64; }, "wider"), Errc::InvalidArgument, "latent grid");
  ZT_CHECK_ERR_MSG(run([](PipelineJob& j) { j.height = 16; }, "shorter"), Errc::InvalidArgument, "latent grid");
  ZT_CHECK_ERR_MSG(run([](PipelineJob& j) { j.fps = 12.0; }, "slower"), Errc::InvalidArgument, "audio noise has 42 latents");
  ZT_CHECK_OK(run([](PipelineJob& j) { j.fps = 12.0; j.frames = 0; j.width = 0; j.height = 0; }, "slower_unchecked"));  // another rate, no counts to hold it to
}

ZT_TEST(h3_pipeline, a_job_the_runner_cannot_run_is_refused_before_anything_is_read_or_written) {
  Rig rig;
  const Scene scene = make_scene(rig.model.dims, 61);
  const std::filesystem::path dir = fresh_dir("refused_jobs");
  const StagedFiles files = stage_scene(dir / "staged", scene);
  H3PipelineRunner runner = rig.runner();
  int n = 0;
  const auto refuses = [&](const char* what, const std::function<void(PipelineJob&)>& edit, std::optional<Errc> code, const char* text) {
    PipelineJob job = pipeline_job(files, 2, dir / ("out_" + std::to_string(++n)));
    edit(job);
    const Result<PipelineResult> got = runner.run(job, {});
    const bool right = !got.ok() && (!code || got.error().code == *code) && got.error().message.find(text) != std::string::npos;
    if (!right) {
      zt::record_failure(__FILE__, __LINE__, std::string("case '") + what + "': expected a refusal containing \"" + text + "\"; got " + zt::error_text(got));
    }
    ZT_CHECK(names_in(job.output_dir).empty());  // nothing written, not even the directory a started job would make
    ZT_CHECK(!std::filesystem::exists(job.output_dir));
  };
  refuses("no steps", [](PipelineJob& j) { j.steps = 0; }, Errc::InvalidArgument, "no sampling steps");
  refuses("a zero frame rate", [](PipelineJob& j) { j.fps = 0.0; }, Errc::InvalidArgument, "frame rate");
  refuses("a NaN frame rate", [](PipelineJob& j) { j.fps = std::nan(""); }, Errc::InvalidArgument, "frame rate");
  refuses("integer activations", [](PipelineJob& j) { j.activation = DType::I32; }, Errc::InvalidArgument, "activation type");
  refuses("a sparsity above 1", [](PipelineJob& j) { j.attention_sparsity = 1.5F; }, Errc::InvalidArgument, "attention_sparsity");
  refuses("a negative sparsity", [](PipelineJob& j) { j.attention_sparsity = -0.1F; }, Errc::InvalidArgument, "attention_sparsity");
  refuses("a NaN sparsity", [](PipelineJob& j) { j.attention_sparsity = std::nanf(""); }, Errc::InvalidArgument, "attention_sparsity");
  refuses("veda without the module", [](PipelineJob& j) { j.attention = AttentionChoice::Veda; }, Errc::Unsupported, "no silent fallback");
  refuses("flash on float32", [](PipelineJob& j) { j.attention = AttentionChoice::Flash; }, Errc::Unsupported, "runs on bfloat16");
  // "auto" with no sparse module is flash, so on float32 it is refused as flash is: the answer shows which mode it chose
  refuses("auto on float32 resolves to flash", [](PipelineJob& j) { j.attention = AttentionChoice::Auto; }, Errc::Unsupported, "attention 'flash'");
  refuses("a shift of zero", [](PipelineJob& j) { j.shift = 0.0; }, Errc::InvalidArgument, "finite and positive");
  refuses("collapsing shifts", [](PipelineJob& j) { j.steps = 8; j.shift = 1e30; }, Errc::InvalidArgument, "collapses a different number");
  refuses("a missing staged file", [](PipelineJob& j) { j.staged.audio_noise = j.staged.audio_noise.parent_path() / "gone.safetensors"; }, std::nullopt,
          "audio noise");
  refuses("an unnamed staged file", [](PipelineJob& j) { j.staged.text_hidden_states.clear(); }, Errc::InvalidArgument, "text hidden states file is not named");
  // the runner is as usable after its refusals as before them
  Result<PipelineResult> fine = runner.run(pipeline_job(files, 2, dir / "out_fine"), {});
  ZT_CHECK_OK(fine);
}

ZT_TEST(h3_pipeline, the_output_goes_beside_the_staged_inputs_unless_a_directory_is_named_and_replaces_what_was_there) {
  Rig rig;
  const Scene scene = make_scene(rig.model.dims, 71);
  const std::filesystem::path dir = fresh_dir("output_place");
  const StagedFiles files = stage_scene(dir, scene);
  // a previous attempt's files are in the way; the gateway's post-stage must never read them
  zt::write_file(dir / "video_latent.safetensors", std::vector<std::uint8_t>(64, 0x5A));
  zt::write_file(dir / "audio_latent.safetensors", std::vector<std::uint8_t>(64, 0x5A));
  PipelineJob job = pipeline_job(files, 2, {});
  H3PipelineRunner runner = rig.runner();
  Result<PipelineResult> done = runner.run(job, {});
  ZT_REQUIRE_OK(done);
  ZT_CHECK(done.value().video.path == dir / "video_latent.safetensors");
  ZT_CHECK(done.value().audio.path == dir / "audio_latent.safetensors");
  const LatentFile video = read_latent(done.value().video.path, "video_latent");  // it parses: the stale bytes are gone
  ZT_CHECK_EQ(done.value().video.sha256, sha256_of(video.raw));
  const std::set<std::string> inputs{"audio_noise.safetensors",        "end_frame_latent.safetensors", "first_frame_latent.safetensors",
                                     "text_hidden_states.safetensors", "text_token_tags.safetensors",   "video_noise.safetensors"};
  std::set<std::string> expected = inputs;
  expected.insert("video_latent.safetensors");
  expected.insert("audio_latent.safetensors");
  ZT_CHECK_EQ(names_in(dir), expected);  // the inputs are untouched and no .part file remains
}

// The diagnostic tap (ZETHUS_H3_TAPS in the core): the tensors of the first model call as flat files, once, the run itself unchanged.
ZT_TEST(h3_pipeline, the_diagnostic_tap_writes_the_first_calls_tensors_once_and_leaves_the_run_alone) {
  Rig rig;
  const Scene scene = make_scene(rig.model.dims, 33);
  const std::filesystem::path dir = fresh_dir("tap_run");
  const StagedFiles files = stage_scene(dir / "staged", scene);
  H3PipelineRunner runner = rig.runner();

  Result<PipelineResult> plain = runner.run(pipeline_job(files, 3, dir / "plain"), {});
  ZT_REQUIRE_OK(plain);

  PipelineJob tapped = pipeline_job(files, 3, dir / "tapped");
  tapped.tap_dir = dir / "taps";
  tapped.tap_blocks = {1};
  Result<PipelineResult> done = runner.run(tapped, {});
  ZT_REQUIRE_OK(done);
  ZT_CHECK_EQ(done.value().video.sha256, plain.value().video.sha256);  // a tap observes: it never changes a value
  ZT_CHECK_EQ(done.value().audio.sha256, plain.value().audio.sha256);

  // exactly the first call's tensors, the blocks asked for and no block more
  const std::set<std::string> want{"audio_embeds.safetensors", "audio_rows.safetensors", "block.1.safetensors", "cond_embeds.safetensors",
                                   "hidden.safetensors",       "text_embeds.safetensors", "time_embedding.safetensors",
                                   "video_embeds.safetensors", "video_rows.safetensors"};
  ZT_CHECK_EQ(names_in(dir / "taps"), want);  // no block.0, no .part

  const std::uint64_t tokens = done.value().packed_tokens, hidden = rig.model.dims.block.hidden;
  const LatentFile after_embedding = read_latent(dir / "taps" / "hidden.safetensors", "hidden");
  const LatentFile after_block = read_latent(dir / "taps" / "block.1.safetensors", "block.1");
  ZT_CHECK(after_embedding.shape == (std::vector<std::uint64_t>{tokens * hidden}));  // flat: the reader knows the width
  ZT_CHECK(after_block.shape == (std::vector<std::uint64_t>{tokens * hidden}));
  ZT_CHECK(rel_l2(after_block.values, to_double(after_embedding.values)) > 1e-3);  // two blocks moved the stream
  const LatentFile text = read_latent(dir / "taps" / "text_embeds.safetensors", "text_embeds");
  ZT_CHECK_EQ(text.values.size(), static_cast<std::size_t>(done.value().text_tokens) * hidden);

  // it is the FIRST call: a one step run, whose only call that is, taps the same bytes
  PipelineJob first_only = pipeline_job(files, 1, dir / "one");
  first_only.tap_dir = dir / "taps_one";
  first_only.tap_blocks = {1};
  ZT_REQUIRE_OK(runner.run(first_only, {}));
  const LatentFile alone = read_latent(dir / "taps_one" / "block.1.safetensors", "block.1");
  ZT_CHECK(alone.raw == after_block.raw);

  // no list means every block
  PipelineJob every = pipeline_job(files, 1, dir / "every");
  every.tap_dir = dir / "taps_every";
  ZT_REQUIRE_OK(runner.run(every, {}));
  std::set<std::string> blocks;
  for (const std::string& name : names_in(dir / "taps_every")) {
    if (name.rfind("block.", 0) == 0) blocks.insert(name);
  }
  ZT_CHECK_EQ(blocks.size(), static_cast<std::size_t>(rig.model.dims.blocks));
}

ZT_TEST(h3_pipeline, a_cancel_at_any_poll_ends_the_run_with_no_latent_and_leaves_the_runner_usable) {
  Rig rig;
  const Scene scene = make_scene(rig.model.dims, 81);
  const std::filesystem::path dir = fresh_dir("cancel");
  const StagedFiles files = stage_scene(dir / "staged", scene);
  H3PipelineRunner runner = rig.runner();

  // how often a whole run asks
  int asked = 0;
  PipelineCallbacks counting;
  counting.cancelled = [&] {
    ++asked;
    return false;
  };
  Result<PipelineResult> whole = runner.run(pipeline_job(files, 3, dir / "count"), counting);
  ZT_REQUIRE_OK(whole);
  const int polls = asked;
  // before every block of every step, and between the phases
  ZT_CHECK(polls >= 3 * static_cast<int>(rig.model.dims.blocks));
  std::printf("  a 3 step run asks %d times\n", polls);

  int index = 0;
  for (const int allowed : {0, 1, polls / 4, polls / 2, polls - 2, polls - 1}) {
    int count = 0;
    PipelineCallbacks callbacks;
    callbacks.cancelled = [&] { return ++count > allowed; };
    const std::filesystem::path out = dir / ("out_" + std::to_string(++index));
    const Result<PipelineResult> got = runner.run(pipeline_job(files, 3, out), callbacks);
    if (got.ok() || got.error().code != Errc::Cancelled) {
      zt::record_failure(__FILE__, __LINE__, "cancel after " + std::to_string(allowed) + " polls: " + zt::error_text(got));
    }
    ZT_CHECK(!std::filesystem::exists(out / "video_latent.safetensors"));
    ZT_CHECK(!std::filesystem::exists(out / "audio_latent.safetensors"));
    ZT_CHECK(names_in(out).empty());  // not even a .part
  }
  // the same runner, no cancel: a whole run with the same bytes as before
  Result<PipelineResult> after = runner.run(pipeline_job(files, 3, dir / "after"), {});
  ZT_REQUIRE_OK(after);
  ZT_CHECK_EQ(after.value().video.sha256, whole.value().video.sha256);
  ZT_CHECK_EQ(after.value().audio.sha256, whole.value().audio.sha256);
}

// An environment variable for the length of a scope (an empty value removes it).
class ScopedEnv {
 public:
  ScopedEnv(const char* name, const std::string& value) : name_(name) { set(value); }
  ~ScopedEnv() { set(""); }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

 private:
  void set(const std::string& value) {
#if defined(_WIN32)
    (void)_putenv_s(name_, value.c_str());
#else
    if (value.empty()) {
      (void)unsetenv(name_);
    } else {
      (void)setenv(name_, value.c_str(), 1);
    }
#endif
  }
  const char* name_;
};

ZT_TEST(h3_pipeline, the_poll_gauge_says_where_a_job_goes_without_asking_and_changes_nothing) {
  Rig rig;
  const Scene scene = make_scene(rig.model.dims, 82);
  const std::filesystem::path dir = fresh_dir("gauge");
  const StagedFiles files = stage_scene(dir / "staged", scene);
  H3PipelineRunner runner = rig.runner();
  Result<PipelineResult> plain = runner.run(pipeline_job(files, 3, dir / "plain"), {});
  ZT_REQUIRE_OK(plain);
  ZT_CHECK(!std::filesystem::exists(dir / "gauge.json"));  // not asked for: nothing written

  const std::filesystem::path file = dir / "gauge.json";
  int asked = 0, steps_seen = 0;
  std::vector<std::string> phases;
  PipelineCallbacks callbacks;  // the caller's own callbacks still get every call
  callbacks.cancelled = [&] {
    ++asked;
    return false;
  };
  callbacks.phase = [&](const char* name) { phases.emplace_back(name); };
  callbacks.step = [&](std::uint32_t, std::uint32_t, std::uint32_t, double) { ++steps_seen; };
  Result<PipelineResult> watched = Result<PipelineResult>(make_error(Errc::Internal, "not run"));
  {
    const ScopedEnv env("ZETHUS_POLL_GAUGE", file.string());
    watched = runner.run(pipeline_job(files, 3, dir / "watched"), callbacks);
  }
  ZT_REQUIRE_OK(watched);
  ZT_CHECK_EQ(watched.value().video.sha256, plain.value().video.sha256);
  ZT_CHECK_EQ(watched.value().audio.sha256, plain.value().audio.sha256);
  ZT_CHECK_EQ(steps_seen, 3);
  ZT_CHECK(asked > 0);
  ZT_CHECK(phases.size() >= 3);

  std::ifstream in(file, std::ios::binary);
  ZT_REQUIRE(in.good());
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  Result<json::Value> doc = json::parse(text);
  ZT_REQUIRE_OK(doc);
  ZT_REQUIRE(doc->is_object());
  const json::Value* polls = doc->find("polls");
  ZT_REQUIRE(polls != nullptr && polls->is_number());
  ZT_CHECK_EQ(polls->as_number().u64, static_cast<std::uint64_t>(asked));  // every ask of the caller's cancel is a poll
  const json::Value* by_phase = doc->find("by_phase");
  ZT_REQUIRE(by_phase != nullptr && by_phase->is_object());
  for (const char* phase : {"cold_load", "text_encode", "denoise"}) {
    const json::Value* one = by_phase->find(phase);
    ZT_REQUIRE(one != nullptr && one->is_object());
    ZT_CHECK(one->find("polls") != nullptr && one->find("max_gap_ms") != nullptr);
  }
  // before every block of every step
  ZT_CHECK(by_phase->find("denoise")->find("polls")->as_number().u64 >= 3U * static_cast<std::uint64_t>(rig.model.dims.blocks));
  const json::Value* longest = doc->find("longest");
  ZT_REQUIRE(longest != nullptr && longest->is_array());
  double previous = 1e300;
  for (const json::Value& entry : longest->as_array()) {  // longest first, each placed by phase and step
    ZT_REQUIRE(entry.is_object());
    for (const char* key : {"gap_ms", "phase", "steps_done", "in_step_ms", "at_ms"}) ZT_CHECK(entry.find(key) != nullptr);
    const double gap = entry.find("gap_ms")->as_number().f64;
    ZT_CHECK(gap <= previous);
    previous = gap;
    ZT_CHECK(entry.find("from")->is_string() && entry.find("to")->is_string());  // between which two places
  }
  ZT_CHECK(doc->find("max_gap_ms") != nullptr && doc->find("job_ms") != nullptr);
  ZT_CHECK(doc->find("cancel") == nullptr);  // nothing was cancelled

  // the stretches by the two places they lie between: every ask but the first ends a stretch that began at the one before
  const json::Value* places = doc->find("between_places");
  ZT_REQUIRE(places != nullptr && places->is_array());
  std::uint64_t counted = 0;
  double previous_longest = 1e300;
  bool named_the_steps = false;
  for (const json::Value& entry : places->as_array()) {
    ZT_REQUIRE(entry.is_object());
    for (const char* key : {"from", "to", "count", "max_ms", "mean_ms"}) ZT_CHECK(entry.find(key) != nullptr);
    counted += entry.find("count")->as_number().u64;
    const double longest_here = entry.find("max_ms")->as_number().f64;
    ZT_CHECK(longest_here <= previous_longest);
    previous_longest = longest_here;
    if (entry.find("to")->as_string() == "pipeline: before a step") named_the_steps = true;
  }
  ZT_CHECK(counted > 0 && counted <= static_cast<std::uint64_t>(asked));  // (the table lists the longest pairs only)
  ZT_CHECK(named_the_steps);

  // a job that was cancelled says where the cancel was seen and how long the rest of the job took
  {
    const std::filesystem::path stopped_file = dir / "gauge_cancelled.json";
    int asks = 0;
    PipelineCallbacks stop;
    stop.cancelled = [&] { return ++asks >= 12; };
    Result<PipelineResult> stopped = Result<PipelineResult>(make_error(Errc::Internal, "not run"));
    {
      const ScopedEnv env("ZETHUS_POLL_GAUGE", stopped_file.string());
      stopped = runner.run(pipeline_job(files, 3, dir / "stopped"), stop);
    }
    ZT_CHECK_ERR(stopped, Errc::Cancelled);
    std::ifstream seen_in(stopped_file, std::ios::binary);
    ZT_REQUIRE(seen_in.good());
    const std::string seen_text((std::istreambuf_iterator<char>(seen_in)), std::istreambuf_iterator<char>());
    Result<json::Value> seen_doc = json::parse(seen_text);
    ZT_REQUIRE_OK(seen_doc);
    const json::Value* seen = seen_doc->find("cancel");
    ZT_REQUIRE(seen != nullptr && seen->is_object());
    for (const char* key : {"seen_at_ms", "site", "teardown_ms"}) ZT_CHECK(seen->find(key) != nullptr);
    ZT_CHECK(seen->find("site")->is_string() && !seen->find("site")->as_string().empty());
    ZT_CHECK(seen->find("teardown_ms")->as_number().f64 >= 0.0);
    ZT_CHECK_EQ(asks, 12);  // nothing asked after the one that said yes
  }
}

// --------------------------------------------------------------------------------------------------------- the sparse attention

// A sparse attention module that does the attention on the host (the transformer test's float64 provider) and writes down what it was told.
struct ModuleLog {
  std::vector<std::string> events;
  std::vector<double> taus;
  std::uint32_t tokens{0};
  std::uint32_t veda_tokens{0};
  int ends{0};
  int factory_calls{0};
  int fail_step{-1};
  int advised{0};                  // how many times the pipeline asked whether the module serves the job
  bool decline{false};             // answer the advice with "no"
  std::uint32_t advised_tokens{0};  // the packed sequence the advice was asked about
  std::string kernel{"veda"};       // what the module calls itself on the receipt
};

class RecordingModule final : public SparseAttention {
 public:
  explicit RecordingModule(ModuleLog* log) : log_(log) {}
  Status attend(const AttentionCall& call) override {
    log_->events.push_back("attend:" + std::to_string(call.layer));
    return inner_.attend(call);
  }
  Status begin_job(const PackedLayout& layout, const VedaLayout& veda) override {
    log_->events.push_back("begin_job");
    log_->tokens = layout.tokens;
    log_->veda_tokens = veda.sequence_length;
    return {};
  }
  Status begin_step(std::uint32_t step, std::uint32_t steps, double tau) override {
    log_->events.push_back("begin_step:" + std::to_string(step));
    log_->taus.push_back(tau);
    (void)steps;
    if (static_cast<int>(step) == log_->fail_step) return make_error(Errc::Internal, "the module could not plan step " + std::to_string(step));
    return {};
  }
  void end_job() noexcept override {
    log_->events.push_back("end_job");
    ++log_->ends;
  }
  SparseAdvice advise(const PackedLayout& layout, const VedaLayout& veda) const override {
    ++log_->advised;
    log_->advised_tokens = layout.tokens;
    ZT_CHECK_EQ(veda.sequence_length, layout.tokens);
    SparseAdvice advice;
    advice.budget_tiles = 3.5;
    if (log_->decline) {
      advice.serves = false;
      advice.reason = "the recording module's budget is too small for this clip";
    }
    return advice;
  }
  std::string kernel() const override { return log_->kernel; }
  std::string report() const override { return "{\"module\":\"recording\",\"begun_steps\":" + std::to_string(log_->taus.size()) + "}"; }

 private:
  HostAttention inner_;
  ModuleLog* log_;
};

SparseAttentionFactory module_factory(ModuleLog* log) {
  return [log](host::Context&) -> Result<std::unique_ptr<SparseAttention>> {
    ++log->factory_calls;
    std::unique_ptr<SparseAttention> module = std::make_unique<RecordingModule>(log);
    return module;
  };
}

ZT_TEST(h3_pipeline, the_sparse_module_is_driven_in_the_engines_order_and_its_answer_is_the_float64_sampler) {
  Rig rig;
  const Scene scene = make_scene(rig.model.dims, 91);
  const std::filesystem::path dir = fresh_dir("sparse");
  const StagedFiles files = stage_scene(dir / "staged", scene);
  const std::uint32_t steps = 3, blocks = rig.model.dims.blocks;
  const Sampled want = reference_sample(rig.model, scene, steps, 12.0);

  for (const AttentionChoice choice : {AttentionChoice::Auto, AttentionChoice::Veda}) {
    for (const float sparsity : {0.0F, 0.5F}) {
      ModuleLog log;
      H3PipelineRunner runner = rig.runner(module_factory(&log));
      ZT_CHECK(runner.has_sparse_attention());
      PipelineJob job = pipeline_job(files, steps, dir / ("out_" + std::string(attention_choice_name(choice)) + std::to_string(sparsity)));
      job.attention = choice;
      job.attention_sparsity = sparsity;
      Result<PipelineResult> done = runner.run(job, {});
      ZT_REQUIRE_OK(done);
      const PipelineResult& r = done.value();
      ZT_CHECK(r.attention == AttentionChoice::Veda);
      ZT_CHECK_EQ(r.kernel, std::string("veda"));
      // the module's account of the job rides on the result, read after its last model call
      ZT_CHECK_EQ(r.attention_report, "{\"module\":\"recording\",\"begun_steps\":" + std::to_string(steps) + "}");
      ZT_CHECK_EQ(log.factory_calls, 1);
      ZT_CHECK_EQ(log.tokens, r.packed_tokens);
      ZT_CHECK_EQ(log.veda_tokens, r.packed_tokens);
      ZT_CHECK_EQ(log.ends, 1);

      // begin_job once, then per step the module is told the step and asked once for every block, and the job ends once
      std::vector<std::string> expected{"begin_job"};
      for (std::uint32_t step = 0; step < steps; ++step) {
        expected.push_back("begin_step:" + std::to_string(step));
        for (std::uint32_t layer = 0; layer < blocks; ++layer) expected.push_back("attend:" + std::to_string(layer));
      }
      expected.push_back("end_job");
      ZT_CHECK_EQ(log.events, expected);

      const double start = sparsity == 0.0F ? kAttentionTauStart : static_cast<double>(sparsity);
      ZT_CHECK_EQ(r.tau_start, start);
      ZT_REQUIRE_EQ(log.taus.size(), static_cast<std::size_t>(steps));
      for (std::uint32_t step = 0; step < steps; ++step) ZT_CHECK_EQ(log.taus[step], attention_tau(start, step, steps));

      // the module's attention is exact on the host, so the run it carried is the float64 sampler too
      const LatentFile video = read_latent(r.video.path, "video_latent");
      const LatentFile audio = read_latent(r.audio.path, "audio_latent");
      ZT_CHECK(rel_l2(video.values, want.video) <= 2e-6);
      ZT_CHECK(rel_l2(audio.values, want.audio) <= 2e-6);
    }
  }
}

ZT_TEST(h3_pipeline, auto_asks_the_module_whether_the_clip_suits_it_and_a_named_veda_does_not) {
  Rig rig;
  const Scene scene = make_scene(rig.model.dims, 94);
  const std::filesystem::path dir = fresh_dir("sparse_auto");
  const StagedFiles files = stage_scene(dir / "staged", scene);

  {
    // The module serves: the module that was asked is the job's own (one build), the budget it named is on the result, nothing to explain.
    ModuleLog log;
    H3PipelineRunner runner = rig.runner(module_factory(&log));
    PipelineJob job = pipeline_job(files, 2, dir / "serves");
    job.attention = AttentionChoice::Auto;
    Result<PipelineResult> done = runner.run(job, {});
    ZT_REQUIRE_OK(done);
    ZT_CHECK(done.value().attention == AttentionChoice::Veda);
    ZT_CHECK_EQ(log.advised, 1);
    ZT_CHECK_EQ(log.factory_calls, 1);
    ZT_CHECK_EQ(log.advised_tokens, done.value().packed_tokens);
    ZT_CHECK_EQ(done.value().attention_budget_tiles, 3.5);
    ZT_CHECK(done.value().attention_note.empty());
    ZT_CHECK_EQ(log.ends, 1);
  }
  {
    // The module declines the clip: auto runs the dense attention (float32 here, so the reference; flash on bfloat16), the module never
    // begins a job, and the result says why.
    ModuleLog log;
    log.decline = true;
    H3PipelineRunner runner = rig.runner(module_factory(&log));
    PipelineJob job = pipeline_job(files, 2, dir / "declines");
    job.attention = AttentionChoice::Auto;
    Result<PipelineResult> done = runner.run(job, {});
    ZT_REQUIRE_OK(done);
    ZT_CHECK(done.value().attention == AttentionChoice::Dense);
    ZT_CHECK_EQ(done.value().kernel, std::string("sdpa"));
    ZT_CHECK_EQ(done.value().attention_note, std::string("the recording module's budget is too small for this clip"));
    ZT_CHECK_EQ(done.value().attention_budget_tiles, 3.5);
    ZT_CHECK(done.value().attention_report.empty());
    ZT_CHECK_EQ(log.advised, 1);
    ZT_CHECK(log.events.empty());  // no begin_job, no step, no attend, no end_job
    ZT_CHECK_EQ(log.ends, 0);
  }
  {
    // A named 'veda' is not asked: it runs the module whatever the module thinks of the clip.
    ModuleLog log;
    log.decline = true;
    H3PipelineRunner runner = rig.runner(module_factory(&log));
    PipelineJob job = pipeline_job(files, 2, dir / "named");
    job.attention = AttentionChoice::Veda;
    Result<PipelineResult> done = runner.run(job, {});
    ZT_REQUIRE_OK(done);
    ZT_CHECK(done.value().attention == AttentionChoice::Veda);
    ZT_CHECK_EQ(log.advised, 0);
    ZT_CHECK_EQ(log.factory_calls, 1);
    ZT_CHECK(done.value().attention_note.empty());
  }
}

// The model decides which sparse attention it has: blocks that carry the trained VSA gate layer are FastH3's and run 'vsa', any other model
// runs 'veda', `auto` is the model's own, and the other name is refused for the model by name before the module is built.
ZT_TEST(h3_pipeline, the_sparse_attention_a_model_has_is_the_one_its_blocks_decide) {
  TransformerDims gated = small_model();
  gated.attention_gate = true;
  struct Model {
    const char* name;
    TransformerDims dims;
    AttentionChoice own, other;
    const char* own_kernel;
    const char* refusal;
  };
  const Model models[] = {
      {"fl2va", small_model(), AttentionChoice::Veda, AttentionChoice::Vsa, "veda", "no VSA gate layer"},
      {"fasth3", gated, AttentionChoice::Vsa, AttentionChoice::Veda, "vsa", "this model's sparse attention is VSA"},
  };
  for (const Model& m : models) {
    Rig rig(m.dims);
    const Scene scene = make_scene(rig.model.dims, 95);
    const std::filesystem::path dir = fresh_dir(std::string("sparse_family_") + m.name);
    const StagedFiles files = stage_scene(dir / "staged", scene);

    // the model's own name and `auto` run the module, which calls itself what its family's kernel is
    for (const AttentionChoice choice : {m.own, AttentionChoice::Auto}) {
      ModuleLog log;
      log.kernel = m.own_kernel;
      H3PipelineRunner runner = rig.runner(module_factory(&log));
      PipelineJob job = pipeline_job(files, 2, dir / (std::string("own_") + attention_choice_name(choice)));
      job.attention = choice;
      Result<PipelineResult> done = runner.run(job, {});
      ZT_REQUIRE_OK(done);
      ZT_CHECK(done.value().attention == m.own);
      ZT_CHECK_EQ(done.value().kernel, std::string(m.own_kernel));
      ZT_CHECK_EQ(log.factory_calls, 1);
    }

    // the other family's name is refused for this model, before the module is built, and the runner is usable after
    ModuleLog log;
    H3PipelineRunner runner = rig.runner(module_factory(&log));
    PipelineJob wrong = pipeline_job(files, 2, dir / "wrong");
    wrong.attention = m.other;
    ZT_CHECK_ERR_MSG(runner.run(wrong, {}), Errc::Unsupported, m.refusal);
    ZT_CHECK_EQ(log.factory_calls, 0);
    ZT_CHECK(log.events.empty());
    PipelineJob right = pipeline_job(files, 2, dir / "right");
    right.attention = m.own;
    ZT_CHECK_OK(runner.run(right, {}));

    // without a module at all, each name says which one it wanted
    H3PipelineRunner bare = rig.runner();
    PipelineJob asked = pipeline_job(files, 2, dir / "bare");
    asked.attention = m.own;
    ZT_CHECK_ERR_MSG(bare.run(asked, {}), Errc::Unsupported, attention_choice_name(m.own));
    ZT_CHECK_ERR_MSG(bare.run(asked, {}), Errc::Unsupported, "no silent fallback");
  }
}

ZT_TEST(h3_pipeline, a_dense_or_flash_job_never_builds_the_sparse_module) {
  Rig rig;
  const Scene scene = make_scene(rig.model.dims, 92);
  const std::filesystem::path dir = fresh_dir("sparse_unused");
  const StagedFiles files = stage_scene(dir / "staged", scene);
  ModuleLog log;
  H3PipelineRunner runner = rig.runner(module_factory(&log));
  Result<PipelineResult> dense = runner.run(pipeline_job(files, 2, dir / "dense"), {});  // attention sdpa
  ZT_REQUIRE_OK(dense);
  ZT_CHECK(dense.value().attention == AttentionChoice::Dense);
  ZT_CHECK_EQ(dense.value().kernel, std::string("sdpa"));
  ZT_CHECK_EQ(dense.value().tau_start, 0.0);
  ZT_CHECK(dense.value().attention_report.empty());  // no sparse module ran, so there is nothing to report
  PipelineJob flash = pipeline_job(files, 2, dir / "flash");
  flash.attention = AttentionChoice::Flash;  // on float32 activations: refused by name, before the module is built
  ZT_CHECK_ERR_MSG(runner.run(flash, {}), Errc::Unsupported, "runs on bfloat16");
  ZT_CHECK_EQ(log.factory_calls, 0);
  ZT_CHECK(log.events.empty());
}

ZT_TEST(h3_pipeline, the_sparse_module_is_released_when_a_step_fails_or_the_job_is_cancelled) {
  Rig rig;
  const Scene scene = make_scene(rig.model.dims, 93);
  const std::filesystem::path dir = fresh_dir("sparse_ends");
  const StagedFiles files = stage_scene(dir / "staged", scene);
  PipelineJob job = pipeline_job(files, 4, dir / "out");
  job.attention = AttentionChoice::Veda;

  {
    ModuleLog log;
    log.fail_step = 2;
    H3PipelineRunner runner = rig.runner(module_factory(&log));
    ZT_CHECK_ERR_MSG(runner.run(job, {}), Errc::Internal, "could not plan step 2");
    ZT_CHECK_EQ(log.ends, 1);
    ZT_CHECK_EQ(log.events.back(), std::string("end_job"));
    ZT_CHECK(!std::filesystem::exists(job.output_dir / "video_latent.safetensors"));
  }
  {
    ModuleLog log;
    H3PipelineRunner runner = rig.runner(module_factory(&log));
    PipelineCallbacks callbacks;
    callbacks.cancelled = [&] { return log.events.size() > 6; };  // part way through the second step
    ZT_CHECK_ERR(runner.run(job, callbacks), Errc::Cancelled);
    ZT_CHECK_EQ(log.ends, 1);
    ZT_CHECK(!std::filesystem::exists(job.output_dir / "video_latent.safetensors"));
  }
  {
    // a module that cannot be built, and one that is built as nothing
    ModuleLog log;
    H3PipelineRunner broken(rig.context, rig.model.dims, rig.model, [&](host::Context&) -> Result<std::unique_ptr<SparseAttention>> {
      return make_error(Errc::Unsupported, "no device for the sparse module");
    });
    ZT_CHECK_ERR_MSG(broken.run(job, {}), Errc::Unsupported, "no device for the sparse module");
    H3PipelineRunner empty(rig.context, rig.model.dims, rig.model, [&](host::Context&) -> Result<std::unique_ptr<SparseAttention>> {
      return std::unique_ptr<SparseAttention>();
    });
    ZT_CHECK_ERR_MSG(empty.run(job, {}), Errc::Internal, "returned no module");
    ZT_CHECK(!std::filesystem::exists(job.output_dir / "video_latent.safetensors"));
  }
}

// The per-step guard (h3_pipeline.cpp, after transformer.forward): a model that returns a value that is not finite (NaN or an infinity, in the video or the audio
// velocity) ends the run at that step as Errc::Internal naming the step and the count, before the Euler update, writes no latent and leaves the runner usable.
// The synthetic model's head bias is the poison: a NaN in final_layer.video_out's bias is one NaN per video token row, an infinity in final_layer.audio_out's bias is
// one per audio row; the host forward carries them to the output unchanged.
ZT_TEST(h3_pipeline, a_model_that_returns_a_value_that_is_not_finite_ends_the_run_at_that_step_with_no_latent) {
  Rig rig;
  const Scene scene = make_scene(rig.model.dims, 97);
  const std::filesystem::path dir = fresh_dir("non_finite");
  const StagedFiles files = stage_scene(dir / "staged", scene);
  H3PipelineRunner runner = rig.runner();

  LinearWeights& video_head = rig.model.layers.at("final_layer.video_out");
  LinearWeights& audio_head = rig.model.layers.at("final_layer.audio_out");
  ZT_REQUIRE(!video_head.bias.empty() && !audio_head.bias.empty());
  const std::vector<float> video_bias = video_head.bias;
  const std::vector<float> audio_bias = audio_head.bias;

  // one poisoned value per token row: a video token is a 2 x 2 patch of the latent (24 x 4 = 96 values wide), an audio token one of kAudioChannels per latent
  const std::size_t video_rows = static_cast<std::size_t>(scene.frames) * (scene.height / 2) * (scene.width / 2);
  const std::size_t audio_rows = static_cast<std::size_t>(kAudioChannels) * scene.audio_latents;
  const auto poisoned_run = [&](const char* label, const std::filesystem::path& out, std::size_t count) {
    const Result<PipelineResult> got = runner.run(pipeline_job(files, 4, out), {});
    ZT_CHECK_ERR_MSG(got, Errc::Internal, "step 1 of 4: the model returned " + std::to_string(count) + " value(s) that are not finite");
    std::printf("  %s: %s\n", label, zt::error_text(got).c_str());
    ZT_CHECK(!std::filesystem::exists(out / "video_latent.safetensors"));
    ZT_CHECK(!std::filesystem::exists(out / "audio_latent.safetensors"));
    ZT_CHECK(names_in(out).empty());  // not even a .part
  };

  video_head.bias[0] = std::numeric_limits<float>::quiet_NaN();
  poisoned_run("a NaN in the video head", dir / "out_nan", video_rows);
  video_head.bias = video_bias;

  audio_head.bias[0] = std::numeric_limits<float>::infinity();
  poisoned_run("an infinity in the audio head", dir / "out_inf", audio_rows);
  audio_head.bias = audio_bias;

  // the same runner, the bias back: the run goes through and writes both latents
  Result<PipelineResult> after = runner.run(pipeline_job(files, 4, dir / "after"), {});
  ZT_REQUIRE_OK(after);
  ZT_CHECK(std::filesystem::exists(dir / "after" / "video_latent.safetensors"));
  ZT_CHECK(std::filesystem::exists(dir / "after" / "audio_latent.safetensors"));
}

ZT_TEST(h3_pipeline, native_latent_noise_generator_draws_reproducible_unscaled_noise) {
  std::vector<float> v1, a1, v2, a2, v3, a3;
  // Latent geometry: frames=2, height=16, width=16, audio_latents=10
  generate_h3_latent_noise(42, 2, 16, 16, 10, v1, a1);
  generate_h3_latent_noise(42, 2, 16, 16, 10, v2, a2);
  generate_h3_latent_noise(99, 2, 16, 16, 10, v3, a3);

  ZT_CHECK_EQ(v1.size(), static_cast<std::size_t>(kVideoLatentChannels) * 2 * 16 * 16);
  ZT_CHECK_EQ(a1.size(), static_cast<std::size_t>(kAudioLatentChannels) * kAudioChannels * 10);
  ZT_CHECK_EQ(v1.size(), v2.size());
  ZT_CHECK_EQ(a1.size(), a2.size());

  // Same seed produces identical draws
  ZT_CHECK_EQ(std::memcmp(v1.data(), v2.data(), v1.size() * sizeof(float)), 0);
  ZT_CHECK_EQ(std::memcmp(a1.data(), a2.data(), a1.size() * sizeof(float)), 0);

  // Different seed produces different draws
  ZT_CHECK(std::memcmp(v1.data(), v3.data(), v1.size() * sizeof(float)) != 0);
  ZT_CHECK(std::memcmp(a1.data(), a3.data(), a1.size() * sizeof(float)) != 0);

  // Values are finite and non-trivial
  double sum_v = 0.0, sum_sq_v = 0.0;
  for (float x : v1) {
    ZT_REQUIRE(std::isfinite(x));
    sum_v += x;
    sum_sq_v += x * x;
  }
  const double mean_v = sum_v / v1.size();
  const double var_v = sum_sq_v / v1.size() - mean_v * mean_v;
  // Standard normal N(0, 1): mean near 0, variance near 1
  ZT_CHECK(std::fabs(mean_v) < 0.1);
  ZT_CHECK(std::fabs(var_v - 1.0) < 0.2);
}
}  // namespace
