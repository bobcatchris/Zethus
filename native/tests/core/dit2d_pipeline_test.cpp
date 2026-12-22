// Z-839 Step 1a: the native 2D DiT pipeline refuses honestly until real inference lands. Dit2dPipeline::run
// loads no model and writes no image; it must return Errc::Unsupported, never a fabricated outcome (the old
// no-op stub reported a fixed 2 GB peak and "png"). These pins catch a revert to fake outputs. Host code only:
// zethus_dit2d links models + runtime, so no checkpoint, no card and no plugin.
#include "adapter_fixture.hpp"
#include "zt_test.hpp"

#include <cstdlib>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>

#include "zethus/core/dit2d_pipeline.hpp"
#include "zethus/models/dit2d.hpp"

using namespace zethus;

namespace {

// A GPU-only model cannot use the mock's default 4 GiB and then silently compute large linears on the host.
// Give the real-checkpoint Krea render enough simulated VRAM for all F32 DiT-level weights plus one W8A8 block.
struct MockMemory {
  explicit MockMemory(const char* mebibytes) {
    if (const char* old = std::getenv("ZETHUS_MOCK_MEMORY_MB")) previous = old;
#ifdef _WIN32
    (void)_putenv_s("ZETHUS_MOCK_MEMORY_MB", mebibytes);
#else
    (void)setenv("ZETHUS_MOCK_MEMORY_MB", mebibytes, 1);
#endif
  }
  ~MockMemory() {
#ifdef _WIN32
    (void)_putenv_s("ZETHUS_MOCK_MEMORY_MB", previous ? previous->c_str() : "");
#else
    if (previous) (void)setenv("ZETHUS_MOCK_MEMORY_MB", previous->c_str(), 1);
    else (void)unsetenv("ZETHUS_MOCK_MEMORY_MB");
#endif
  }
  std::optional<std::string> previous;
};

}  // namespace

ZT_TEST(dit2d_pipeline, run_refuses_with_unsupported_until_the_native_path_is_real) {
  const models::dit2d::FamilySpec* spec = models::dit2d::find_family("krea2_turbo");
  ZT_REQUIRE(spec != nullptr);
  core::dit2d::Dit2dPipeline pipe(core::dit2d::PipelineFiles{}, *spec);

  core::dit2d::PipelineJob job;
  job.family = "krea2_turbo";
  job.width = 512;
  job.height = 512;
  job.prompt = "a courier stops in the rain";
  job.output_file = "outputs/dit2d_stub_must_not_write.png";

  const Result<core::dit2d::PipelineOutcome> res = pipe.run(job);
  ZT_CHECK_ERR(res, Errc::Unsupported);
}

ZT_TEST(dit2d_pipeline, a_cancel_before_execution_is_honored) {
  const models::dit2d::FamilySpec* spec = models::dit2d::find_family("qwen21_base");
  ZT_REQUIRE(spec != nullptr);
  core::dit2d::Dit2dPipeline pipe(core::dit2d::PipelineFiles{}, *spec);

  core::dit2d::PipelineJob job;
  job.family = "qwen21_base";
  job.width = 1024;
  job.height = 768;

  const Result<core::dit2d::PipelineOutcome> res = pipe.run(job, [] { return true; });
  ZT_CHECK_ERR(res, Errc::Cancelled);
}

ZT_TEST(dit2d_pipeline, the_plan_law_still_refuses_a_zero_side_before_execution) {
  const models::dit2d::FamilySpec* spec = models::dit2d::find_family("krea2_turbo");
  ZT_REQUIRE(spec != nullptr);
  core::dit2d::Dit2dPipeline pipe(core::dit2d::PipelineFiles{}, *spec);

  core::dit2d::PipelineJob job;
  job.family = "krea2_turbo";
  job.width = 0;
  job.height = 512;

  ZT_CHECK_ERR(pipe.run(job), Errc::InvalidArgument);
}

// The old stub wrote a random gradient PNG here. Real inference needs staged text states;
// without them the pipeline must refuse and write nothing (no fabricated image, no fabricated
// embedding). The render test below supplies tiny real states on the mock backend.
ZT_TEST(dit2d_pipeline, a_job_without_text_states_refuses_and_writes_nothing) {
  const models::dit2d::FamilySpec* spec = models::dit2d::find_family("krea_noct");
  ZT_REQUIRE(spec != nullptr);
  core::dit2d::PipelineFiles files;
  files.transformer = "KreaNoct_V4_int8_convrot.safetensors";
  core::dit2d::Dit2dPipeline pipe(files, *spec);

  const std::filesystem::path out_file = zt::scratch_dir() / "dit2d_stub_must_not_write.png";
  std::error_code ec;
  std::filesystem::remove(out_file, ec);

  core::dit2d::PipelineJob job;
  job.family = "krea_noct";
  job.width = 512;
  job.height = 512;
  job.steps = 8;
  job.prompt = "cyberpunk neon street in rain";
  job.output_file = out_file;

  ZT_CHECK_ERR(pipe.run(job), Errc::Unsupported);
  ZT_CHECK(!std::filesystem::exists(out_file));
}

ZT_TEST(dit2d_pipeline, cancel_during_execution_is_honored) {
  const models::dit2d::FamilySpec* spec = models::dit2d::find_family("qwen21_turbo");
  ZT_REQUIRE(spec != nullptr);
  core::dit2d::PipelineFiles files;
  files.transformer = "qwen-image-2.1-turbo-int8-convrot.safetensors";
  core::dit2d::Dit2dPipeline pipe(files, *spec);

  core::dit2d::PipelineJob job;
  job.family = "qwen21_turbo";
  job.width = 512;
  job.height = 512;
  job.steps = 8;

  int call_count = 0;
  const auto cancel_after_setup = [&call_count]() {
    ++call_count;
    return call_count > 2;
  };

  const Result<core::dit2d::PipelineOutcome> res = pipe.run(job, cancel_after_setup);
  ZT_CHECK_ERR(res, Errc::Cancelled);
}

ZT_TEST(dit2d_pipeline, renders_a_real_image_from_staged_text_on_the_mock) {
  const models::dit2d::FamilySpec* spec = models::dit2d::find_family("qwen21_base");
  ZT_REQUIRE(spec != nullptr);
  const std::filesystem::path root(ZETHUS_REPO_ROOT_DIR);
  core::dit2d::PipelineFiles files;
  files.transformer = root / "ckpts" / "qwen_2_1" / "qwen-image-2.1-turbo-int8-convrot.safetensors";
  files.vae = root / "ckpts" / "qwen_2_1" / "qwen_vae.safetensors";
  files.plugin_dir = ZETHUS_BIN_DIR;
  files.backend = "mock";
  core::dit2d::Dit2dPipeline pipe(files, *spec);

  const std::filesystem::path out_file = zt::scratch_dir() / "dit2d_real_render.png";
  std::error_code ec;
  std::filesystem::remove(out_file, ec);

  core::dit2d::PipelineJob job;
  job.family = "qwen21_base";
  job.width = 32;
  job.height = 32;
  job.steps = 2;
  job.seed = 42;
  job.text_tokens = 3;
  job.text_hidden.assign(static_cast<std::size_t>(job.text_tokens) * 4096, 0.01F);
  job.block_count = 1;  // a host-sized pretend device loads a prefix of the 32 blocks
  job.output_file = out_file;

  const Result<core::dit2d::PipelineOutcome> res = pipe.run(job);
  ZT_REQUIRE_OK(res);
  ZT_CHECK_EQ(res->served_width, 32u);
  ZT_CHECK_EQ(res->served_height, 32u);
  ZT_CHECK_EQ(res->steps_executed, 2u);
  ZT_CHECK_EQ(res->format, std::string("png"));
  ZT_CHECK(std::filesystem::exists(out_file));
  ZT_CHECK(std::filesystem::file_size(out_file, ec) > 0u);
  ZT_CHECK(!ec);
}

ZT_TEST(dit2d_pipeline, token_ids_without_an_encoder_are_refused_not_fabricated) {
  const models::dit2d::FamilySpec* spec = models::dit2d::find_family("qwen21_turbo");
  ZT_REQUIRE(spec != nullptr);
  const std::filesystem::path root(ZETHUS_REPO_ROOT_DIR);
  core::dit2d::PipelineFiles files;
  files.transformer = root / "ckpts" / "qwen_2_1" / "qwen-image-2.1-turbo-int8-convrot.safetensors";
  files.vae = root / "ckpts" / "qwen_2_1" / "qwen_vae.safetensors";
  files.plugin_dir = ZETHUS_BIN_DIR;
  files.backend = "mock";
  core::dit2d::Dit2dPipeline pipe(files, *spec);

  core::dit2d::PipelineJob job;
  job.family = "qwen21_turbo";
  job.width = 32;
  job.height = 32;
  job.steps = 2;
  job.token_ids = {1, 2, 3};
  const Result<core::dit2d::PipelineOutcome> res = pipe.run(job);
  ZT_REQUIRE(!res);
  ZT_CHECK(res.error().message.find("text encoder checkpoint") != std::string::npos);
}

ZT_TEST(dit2d_pipeline, krea_renders_a_real_image_from_a_mid_layer_stack) {
  const MockMemory mock_memory("8192");
  const models::dit2d::FamilySpec* spec = models::dit2d::find_family("krea_noct");
  ZT_REQUIRE(spec != nullptr);
  const std::filesystem::path root(ZETHUS_REPO_ROOT_DIR);
  core::dit2d::PipelineFiles files;
  files.transformer = root / "ckpts" / "krea" / "KreaNoct_V4_int8_convrot.safetensors";
  files.vae = root / "ckpts" / "qwen_2_1" / "qwen_vae.safetensors";
  files.plugin_dir = ZETHUS_BIN_DIR;
  files.backend = "mock";
  core::dit2d::Dit2dPipeline pipe(files, *spec);

  const std::filesystem::path out_file = zt::scratch_dir() / "dit2d_krea_render.png";
  std::error_code ec;
  std::filesystem::remove(out_file, ec);
  core::dit2d::PipelineJob job;
  job.family = "krea_noct";
  job.width = 32;
  job.height = 32;
  job.steps = 2;
  job.seed = 42;
  job.text_tokens = 3;
  job.text_hidden.assign(static_cast<std::size_t>(job.text_tokens) * 12 * 2560, 0.01F);
  job.block_count = 1;
  job.output_file = out_file;
  const Result<core::dit2d::PipelineOutcome> res = pipe.run(job);
  ZT_REQUIRE_OK(res);
  ZT_CHECK_EQ(res->served_width, 32u);
  ZT_CHECK_EQ(res->blocks_resident, 1u);
  ZT_CHECK(res->resident_weight_bytes > 0u);
  ZT_CHECK(std::filesystem::exists(out_file));
}

ZT_TEST(dit2d_pipeline, cfg_runs_both_guidance_legs) {
  const models::dit2d::FamilySpec* spec = models::dit2d::find_family("qwen21_base");
  ZT_REQUIRE(spec != nullptr);
  const std::filesystem::path root(ZETHUS_REPO_ROOT_DIR);
  core::dit2d::PipelineFiles files;
  files.transformer = root / "ckpts" / "qwen_2_1" / "qwen-image-2.1-turbo-int8-convrot.safetensors";
  files.vae = root / "ckpts" / "qwen_2_1" / "qwen_vae.safetensors";
  files.plugin_dir = ZETHUS_BIN_DIR;
  files.backend = "mock";
  core::dit2d::Dit2dPipeline pipe(files, *spec);

  core::dit2d::PipelineJob job;
  job.family = "qwen21_base";
  job.width = 32;
  job.height = 32;
  job.steps = 2;
  job.seed = 7;
  job.guide_scale = 2.0F;
  job.text_tokens = 3;
  job.text_hidden.assign(static_cast<std::size_t>(job.text_tokens) * 4096, 0.02F);
  job.negative_text_hidden.assign(static_cast<std::size_t>(job.text_tokens) * 4096, -0.01F);
  job.block_count = 1;
  const Result<core::dit2d::PipelineOutcome> res = pipe.run(job);
  ZT_REQUIRE_OK(res);
  ZT_CHECK_EQ(res->steps_executed, 2u);
  for (const core::dit2d::PipelineOutcome::StageRoute& stage : res->stages) {
    ZT_CHECK(!stage.vector_counted);  // no Krea DiT in a Qwen job: nothing counts its vectors, and no row of zeros says so
  }
}

ZT_TEST(dit2d_pipeline, callbacks_report_phases_steps_and_vram) {
  const models::dit2d::FamilySpec* spec = models::dit2d::find_family("qwen21_base");
  ZT_REQUIRE(spec != nullptr);
  const std::filesystem::path root(ZETHUS_REPO_ROOT_DIR);
  core::dit2d::PipelineFiles files;
  files.transformer = root / "ckpts" / "qwen_2_1" / "qwen-image-2.1-turbo-int8-convrot.safetensors";
  files.vae = root / "ckpts" / "qwen_2_1" / "qwen_vae.safetensors";
  files.plugin_dir = ZETHUS_BIN_DIR;
  files.backend = "mock";
  core::dit2d::Dit2dPipeline pipe(files, *spec);

  core::dit2d::PipelineJob job;
  job.family = "qwen21_base";
  job.width = 32;
  job.height = 32;
  job.steps = 2;
  job.seed = 5;
  job.text_tokens = 3;
  job.text_hidden.assign(static_cast<std::size_t>(job.text_tokens) * 4096, 0.01F);
  job.block_count = 1;

  std::vector<std::string> phases;
  std::vector<std::uint32_t> steps;
  std::vector<double> vrams;
  core::dit2d::PipelineCallbacks cb;
  cb.phase = [&](const char* name) { phases.emplace_back(name); };
  cb.step = [&](std::uint32_t step, std::uint32_t total, double /*step_s*/) {
    ZT_CHECK_EQ(total, 2u);
    steps.push_back(step);
  };
  cb.vram = [&](double mb) { vrams.push_back(mb); };

  const Result<core::dit2d::PipelineOutcome> res = pipe.run(job, nullptr, cb);
  ZT_REQUIRE_OK(res);
  ZT_CHECK(std::find(phases.begin(), phases.end(), "cold_load") != phases.end());
  ZT_CHECK(std::find(phases.begin(), phases.end(), "denoise") != phases.end());
  ZT_CHECK(std::find(phases.begin(), phases.end(), "vae_decode") != phases.end());
  ZT_CHECK(std::find(phases.begin(), phases.end(), "export") != phases.end());
  ZT_CHECK(std::find(phases.begin(), phases.end(), "end_to_end") != phases.end());
  ZT_CHECK_EQ(steps, (std::vector<std::uint32_t>{1u, 2u}));
  ZT_CHECK(!vrams.empty());
}

// Z-819: the stages load in order and each one is gone before the next allocates. The text stage is first: with token
// ids and a checkpoint that is not there, the refusal is the encoder's own - the transformer mapping is not opened
// until the text states exist. (The old run mapped the transformer before encoding a single token.)
ZT_TEST(dit2d_pipeline, the_text_stage_runs_before_the_transformer_is_mapped) {
  const models::dit2d::FamilySpec* spec = models::dit2d::find_family("qwen21_turbo");
  ZT_REQUIRE(spec != nullptr);
  core::dit2d::PipelineFiles files;
  files.transformer = zt::scratch_dir() / "dit2d_missing_transformer.safetensors";
  files.text_encoder = zt::scratch_dir() / "dit2d_missing_text_encoder.safetensors";
  files.plugin_dir = ZETHUS_BIN_DIR;
  files.backend = "mock";
  core::dit2d::Dit2dPipeline pipe(files, *spec);

  core::dit2d::PipelineJob job;
  job.family = "qwen21_turbo";
  job.width = 32;
  job.height = 32;
  job.steps = 2;
  job.token_ids = {1, 2, 3};
  const Result<core::dit2d::PipelineOutcome> res = pipe.run(job);
  ZT_REQUIRE(!res);
  ZT_CHECK(res.error().message.find("dit2d_missing_text_encoder") != std::string::npos);
  ZT_CHECK(res.error().message.find("dit2d_missing_transformer") == std::string::npos);
}

// The VAE stage waits for the denoise stage: with a VAE checkpoint that is not there, every denoise step has run and
// been reported before the refusal, and no decode was announced. (The old run built the VAE decoder before step 1.)
ZT_TEST(dit2d_pipeline, the_vae_stage_opens_its_checkpoint_only_after_denoise) {
  const models::dit2d::FamilySpec* spec = models::dit2d::find_family("qwen21_base");
  ZT_REQUIRE(spec != nullptr);
  const std::filesystem::path root(ZETHUS_REPO_ROOT_DIR);
  core::dit2d::PipelineFiles files;
  files.transformer = root / "ckpts" / "qwen_2_1" / "qwen-image-2.1-turbo-int8-convrot.safetensors";
  files.vae = zt::scratch_dir() / "dit2d_missing_vae.safetensors";
  files.plugin_dir = ZETHUS_BIN_DIR;
  files.backend = "mock";
  core::dit2d::Dit2dPipeline pipe(files, *spec);

  core::dit2d::PipelineJob job;
  job.family = "qwen21_base";
  job.width = 32;
  job.height = 32;
  job.steps = 2;
  job.seed = 42;
  job.text_tokens = 3;
  job.text_hidden.assign(static_cast<std::size_t>(job.text_tokens) * 4096, 0.01F);
  job.block_count = 1;

  std::vector<std::string> phases;
  std::vector<std::uint32_t> steps;
  core::dit2d::PipelineCallbacks cb;
  cb.phase = [&](const char* name) { phases.emplace_back(name); };
  cb.step = [&](std::uint32_t step, std::uint32_t /*total*/, double /*step_s*/) { steps.push_back(step); };
  const Result<core::dit2d::PipelineOutcome> res = pipe.run(job, nullptr, cb);
  ZT_REQUIRE(!res);
  ZT_CHECK(res.error().message.find("dit2d_missing_vae") != std::string::npos);
  ZT_CHECK_EQ(steps, (std::vector<std::uint32_t>{1u, 2u}));
  ZT_CHECK(std::find(phases.begin(), phases.end(), "denoise") != phases.end());
  ZT_CHECK(std::find(phases.begin(), phases.end(), "vae_decode") == phases.end());
}

// Each stage gives its memory back before the next one allocates. The mock device keeps real books, so the readings
// are the buffers themselves: the reading published between the last denoise step and the decode is below the one the
// denoise stage started from (the DiT is gone), the decode starts with the VAE up, and the job's peak never held the
// denoise stage's weights and the VAE's together.
ZT_TEST(dit2d_pipeline, each_stage_gives_its_memory_back_before_the_next_one_allocates) {
  const models::dit2d::FamilySpec* spec = models::dit2d::find_family("qwen21_base");
  ZT_REQUIRE(spec != nullptr);
  const std::filesystem::path root(ZETHUS_REPO_ROOT_DIR);
  core::dit2d::PipelineFiles files;
  files.transformer = root / "ckpts" / "qwen_2_1" / "qwen-image-2.1-turbo-int8-convrot.safetensors";
  files.vae = root / "ckpts" / "qwen_2_1" / "qwen_vae.safetensors";
  files.plugin_dir = ZETHUS_BIN_DIR;
  files.backend = "mock";
  core::dit2d::Dit2dPipeline pipe(files, *spec);

  core::dit2d::PipelineJob job;
  job.family = "qwen21_base";
  job.width = 32;
  job.height = 32;
  job.steps = 2;
  job.seed = 5;
  job.text_tokens = 3;
  job.text_hidden.assign(static_cast<std::size_t>(job.text_tokens) * 4096, 0.01F);
  job.block_count = 1;

  struct Event {
    enum class Kind { phase, step, vram } kind;
    std::string phase;
    double mb = 0.0;
  };
  std::vector<Event> events;
  core::dit2d::PipelineCallbacks cb;
  cb.phase = [&](const char* name) { events.push_back({Event::Kind::phase, name, 0.0}); };
  cb.step = [&](std::uint32_t, std::uint32_t, double) { events.push_back({Event::Kind::step, std::string(), 0.0}); };
  cb.vram = [&](double mb) { events.push_back({Event::Kind::vram, std::string(), mb}); };

  const Result<core::dit2d::PipelineOutcome> res = pipe.run(job, nullptr, cb);
  ZT_REQUIRE_OK(res);

  const auto phase_at = [&](const char* name) {
    std::size_t found = events.size();
    for (std::size_t i = 0; i < events.size(); ++i) {
      if (events[i].kind == Event::Kind::phase && events[i].phase == name) return i;
    }
    return found;
  };
  const auto last_step_at = [&] {
    std::size_t found = events.size();
    for (std::size_t i = 0; i < events.size(); ++i) {
      if (events[i].kind == Event::Kind::step) found = i;
    }
    return found;
  };
  const auto readings_between = [&](std::size_t from, std::size_t to) {
    std::vector<double> out;
    for (std::size_t i = from; i < to; ++i) {
      if (events[i].kind == Event::Kind::vram) out.push_back(events[i].mb);
    }
    return out;
  };

  const std::size_t denoise_at = phase_at("denoise");
  const std::size_t done_at = last_step_at();
  const std::size_t decode_at = phase_at("vae_decode");
  ZT_CHECK(denoise_at < events.size());
  ZT_CHECK(done_at < events.size());
  ZT_CHECK(decode_at < events.size());
  ZT_CHECK(done_at < decode_at);
  if (done_at >= decode_at || denoise_at >= done_at) return;

  const std::vector<double> before_denoise = readings_between(0, denoise_at);
  const std::vector<double> between_stages = readings_between(done_at + 1, decode_at);
  const std::vector<double> at_decode = readings_between(decode_at + 1, events.size());
  ZT_CHECK(!before_denoise.empty());  // the denoise stage announces its weights before its first step
  ZT_CHECK(!between_stages.empty());  // and a reading is published once it has let go
  ZT_CHECK(!at_decode.empty());
  if (before_denoise.empty() || between_stages.empty() || at_decode.empty()) return;

  const double denoise_resident = before_denoise.back();
  const double released = between_stages.back();
  const double vae_resident = at_decode.front();
  ZT_CHECK(denoise_resident > 0.0);
  ZT_CHECK(released < denoise_resident);
  ZT_CHECK(vae_resident > released);
  const double both_together_mb = denoise_resident + vae_resident;
  ZT_CHECK(static_cast<double>(res->peak_memory_bytes) / (1024.0 * 1024.0) < both_together_mb);
}

// The IPC route keeps the loaded DiT on the card between jobs of the same model: the second
// job of the same family, checkpoint, geometry, adapters and budget reuses it (the create, the
// host weight conversion and the upload are skipped). A different geometry is a different key,
// and a run that does not ask for the cache leaves nothing behind.
ZT_TEST(dit2d_pipeline, the_model_cache_serves_the_next_job_of_the_same_model) {
  const models::dit2d::FamilySpec* spec = models::dit2d::find_family("qwen21_base");
  ZT_REQUIRE(spec != nullptr);
  const std::filesystem::path root(ZETHUS_REPO_ROOT_DIR);
  core::dit2d::PipelineFiles files;
  files.transformer = root / "ckpts" / "qwen_2_1" / "qwen-image-2.1-turbo-int8-convrot.safetensors";
  files.vae = root / "ckpts" / "qwen_2_1" / "qwen_vae.safetensors";
  files.plugin_dir = ZETHUS_BIN_DIR;
  files.backend = "mock";
  core::dit2d::Dit2dPipeline pipe(files, *spec);

  core::dit2d::PipelineJob job;
  job.family = "qwen21_base";
  job.width = 32;
  job.height = 32;
  job.steps = 2;
  job.seed = 42;
  job.text_tokens = 3;
  job.text_hidden.assign(static_cast<std::size_t>(job.text_tokens) * 4096, 0.01F);
  job.block_count = 1;
  job.cache_model = true;

  const Result<core::dit2d::PipelineOutcome> first = pipe.run(job);
  ZT_REQUIRE_OK(first);
  ZT_CHECK(!first->model_cache_hit);

  job.seed = 43;  // another latent, the same model
  const Result<core::dit2d::PipelineOutcome> second = pipe.run(job);
  ZT_REQUIRE_OK(second);
  ZT_CHECK(second->model_cache_hit);
  ZT_CHECK_EQ(second->blocks_resident, first->blocks_resident);

  // What the plugin's own copy counters say of each stage (the host ledger's uploads above them count requests). The mock makes one
  // submission per call, so the two agree exactly wherever the backend counted; and the warm hit's denoise uploads no bank, so its
  // submissions are fewer than the cold load's - the difference between two readings of a context that lives across jobs and never dies.
  for (const Result<core::dit2d::PipelineOutcome>& run : {first, second}) {
    bool counted_any = false;
    for (const core::dit2d::PipelineOutcome::StageRoute& stage : run->stages) {
      if (!stage.copy_counted) continue;
      counted_any = true;
      ZT_CHECK_EQ(stage.copy.submits, stage.uploads);
      ZT_CHECK_EQ(stage.copy.submit_bytes, stage.upload_bytes);
      ZT_CHECK_EQ(stage.copy.downloads, stage.downloads);
      ZT_CHECK_EQ(stage.copy.download_bytes, stage.download_bytes);
      ZT_CHECK_EQ(stage.copy_contexts_lost, 0u);
    }
    ZT_CHECK(counted_any);
  }
  const auto denoise = [](const core::dit2d::PipelineOutcome& run) {
    for (const core::dit2d::PipelineOutcome::StageRoute& stage : run.stages) {
      if (stage.component == "transformer") return stage;
    }
    return core::dit2d::PipelineOutcome::StageRoute{};
  };
  const core::dit2d::PipelineOutcome::StageRoute cold = denoise(*first);
  const core::dit2d::PipelineOutcome::StageRoute warm = denoise(*second);
  ZT_CHECK(cold.copy_counted);
  ZT_CHECK(warm.copy_counted);
  ZT_CHECK(cold.copy.submits > 0);
  ZT_CHECK(warm.copy.submits > 0);  // the steps' own conditioning still goes up
  ZT_CHECK(warm.copy.submits < cold.copy.submits);

  job.width = 32;
  job.height = 64;  // a different token count is a different cache key
  const Result<core::dit2d::PipelineOutcome> third = pipe.run(job);
  ZT_REQUIRE_OK(third);
  ZT_CHECK(!third->model_cache_hit);

  job.width = 32;
  job.height = 32;
  job.cache_model = false;  // a run without the cache clears the entry
  const Result<core::dit2d::PipelineOutcome> fourth = pipe.run(job);
  ZT_REQUIRE_OK(fourth);
  ZT_CHECK(!fourth->model_cache_hit);
  job.cache_model = true;
  const Result<core::dit2d::PipelineOutcome> fifth = pipe.run(job);
  ZT_REQUIRE_OK(fifth);
  ZT_CHECK(!fifth->model_cache_hit);
}

// The outcome's stage record is what the receipt is written from: each stage says where it ran, from what the stage's own
// calls submitted to the host layer. The text-to-image job had no VAE encode and no vision tower, so both say "unused" and
// publish no kernel and no transfer; the img2img job's VAE encode ran, so the same entry says "native" and names the
// kernels it used. Text states the caller supplied are "staged", never stamped native, while the stages the core ran
// itself are "native" with their kernels. The export is host work: the card has been given back.
ZT_TEST(dit2d_pipeline, the_stage_record_says_what_ran_and_what_the_job_did_not_need) {
  const models::dit2d::FamilySpec* spec = models::dit2d::find_family("qwen21_base");
  ZT_REQUIRE(spec != nullptr);
  const std::filesystem::path root(ZETHUS_REPO_ROOT_DIR);
  core::dit2d::PipelineFiles files;
  files.transformer = root / "ckpts" / "qwen_2_1" / "qwen-image-2.1-turbo-int8-convrot.safetensors";
  files.vae = root / "ckpts" / "qwen_2_1" / "qwen_vae.safetensors";
  files.plugin_dir = ZETHUS_BIN_DIR;
  files.backend = "mock";
  core::dit2d::Dit2dPipeline pipe(files, *spec);

  using StageRoute = core::dit2d::PipelineOutcome::StageRoute;
  const auto route_of = [](const core::dit2d::PipelineOutcome& outcome, const char* component) -> const StageRoute* {
    for (const StageRoute& stage : outcome.stages) {
      if (stage.component == component) return &stage;
    }
    return nullptr;
  };
  const auto has_kernel = [](const StageRoute& stage, const char* kernel) {
    return std::find(stage.kernels.begin(), stage.kernels.end(), std::string(kernel)) != stage.kernels.end();
  };

  core::dit2d::PipelineJob job;
  job.family = "qwen21_base";
  job.width = 32;
  job.height = 32;
  job.steps = 2;
  job.seed = 42;
  job.text_tokens = 3;
  job.text_hidden.assign(static_cast<std::size_t>(job.text_tokens) * 4096, 0.01F);
  job.block_count = 1;
  job.output_file = zt::scratch_dir() / "dit2d_stage_record_t2i.png";

  const Result<core::dit2d::PipelineOutcome> t2i = pipe.run(job);
  ZT_REQUIRE_OK(t2i);
  ZT_REQUIRE_EQ(t2i->stages.size(), std::size_t{6});
  const StageRoute* vision = route_of(*t2i, "vision_encoder");
  const StageRoute* text = route_of(*t2i, "text_encoder");
  const StageRoute* vae_encode = route_of(*t2i, "vae_encoder");
  const StageRoute* dit = route_of(*t2i, "transformer");
  const StageRoute* vae_decode = route_of(*t2i, "vae_decoder");
  const StageRoute* export_stage = route_of(*t2i, "export");
  ZT_REQUIRE(vision && text && vae_encode && dit && vae_decode && export_stage);
  ZT_CHECK_EQ(vision->route, std::string("unused"));
  ZT_CHECK(vision->kernels.empty());
  ZT_CHECK_EQ(vae_encode->route, std::string("unused"));
  ZT_CHECK(vae_encode->kernels.empty());
  ZT_CHECK_EQ(vae_encode->uploads, std::uint64_t{0});
  ZT_CHECK_EQ(vae_encode->upload_bytes, std::uint64_t{0});
  // negative control: the caller's text states are not the core's work
  ZT_CHECK_EQ(text->route, std::string("staged"));
  ZT_CHECK(text->kernels.empty());
  ZT_CHECK_EQ(text->uploads, std::uint64_t{0});
  ZT_CHECK_EQ(dit->route, std::string("native"));
  ZT_CHECK(has_kernel(*dit, "mock.gemm"));
  ZT_CHECK(dit->uploads > 0);  // the block's weights went to the device
  ZT_CHECK(dit->gemms > 0);
  ZT_CHECK(dit->seconds > 0.0);
  ZT_CHECK_EQ(vae_decode->route, std::string("native"));
  ZT_CHECK(!vae_decode->kernels.empty());
  ZT_CHECK(vae_decode->uploads > 0);
  ZT_CHECK_EQ(export_stage->route, std::string("host"));
  ZT_CHECK(export_stage->kernels.empty());
  ZT_CHECK_EQ(export_stage->uploads, std::uint64_t{0});

  // Positive control: the same stages, a job that does need the VAE encode. The 64-channel Qwen21 encoder reads its own
  // checkpoint (the 16-channel file above decodes this family but has no encoder in it).
  core::dit2d::PipelineFiles encode_files = files;
  encode_files.vae = root / "ckpts" / "qwen_2_1" / "qwen_image_21_vae.safetensors";
  core::dit2d::Dit2dPipeline encode_pipe(encode_files, *spec);
  job.start_rgb.assign(static_cast<std::size_t>(3) * 32 * 32, 0.5F);
  job.denoise = 0.5F;
  job.output_file = zt::scratch_dir() / "dit2d_stage_record_i2i.png";
  const Result<core::dit2d::PipelineOutcome> i2i = encode_pipe.run(job);
  ZT_REQUIRE_OK(i2i);
  const StageRoute* i2i_encode = route_of(*i2i, "vae_encoder");
  ZT_REQUIRE(i2i_encode != nullptr);
  ZT_CHECK_EQ(i2i_encode->route, std::string("native"));
  ZT_CHECK(!i2i_encode->kernels.empty());
  ZT_CHECK(i2i_encode->uploads > 0);
  ZT_CHECK(i2i_encode->ops > 0);
}

// An environment variable of the process for the length of a scope (an empty value removes it).
class ProcessVariable {
 public:
  ProcessVariable(const char* name, const char* value) : name_(name) { set(value); }
  ~ProcessVariable() { set(""); }
  ProcessVariable(const ProcessVariable&) = delete;
  ProcessVariable& operator=(const ProcessVariable&) = delete;

 private:
  void set(const char* value) {
#if defined(_WIN32)
    (void)_putenv_s(name_, value);
#else
    if (*value == '\0') {
      (void)unsetenv(name_);
    } else {
      (void)setenv(name_, value, 1);
    }
#endif
  }
  const char* name_;
};

// The Krea job's denoise stage records what its block's four norm vectors cost to upload (the DiT's own count, h3::H3Block::VectorStats, as
// the difference of its two readings), and the Krea 2 block takes the diagnostic's choice: with ZETHUS_VECTOR_PACK=packed the vectors go up
// as one range of 50,176 bytes where the default makes four uploads, and the rendered file is the same bytes either way. A model the job
// made inside the stage is all its own, and a run that lets its model go before the VAE names no DiT afterwards. (The other half, a warm
// cache hit's difference, needs a device backend: on the mock a Krea run never keeps its model, dit2d_pipeline.cpp.)
ZT_TEST(dit2d_pipeline, a_krea_job_records_its_vectors_uploads_and_the_packed_render_is_the_same_file) {
  const MockMemory mock_memory("8192");
  const models::dit2d::FamilySpec* spec = models::dit2d::find_family("krea_noct");
  ZT_REQUIRE(spec != nullptr);
  const std::filesystem::path root(ZETHUS_REPO_ROOT_DIR);
  core::dit2d::PipelineFiles files;
  files.transformer = root / "ckpts" / "krea" / "KreaNoct_V4_int8_convrot.safetensors";
  files.vae = root / "ckpts" / "qwen_2_1" / "qwen_vae.safetensors";
  files.plugin_dir = ZETHUS_BIN_DIR;
  files.backend = "mock";
  core::dit2d::Dit2dPipeline pipe(files, *spec);

  struct Render {
    h3::H3Block::VectorStats vectors;
    bool counted{false};
    bool later_stages_counted{false};  // a stage after the denoise that still names a DiT
    std::vector<char> png;
  };
  const auto render = [&](const char* name) {
    const std::filesystem::path out_file = zt::scratch_dir() / name;
    std::error_code ec;
    std::filesystem::remove(out_file, ec);
    core::dit2d::PipelineJob job;
    job.family = "krea_noct";
    job.width = 32;
    job.height = 32;
    job.steps = 2;
    job.seed = 42;
    job.text_tokens = 3;
    job.text_hidden.assign(static_cast<std::size_t>(job.text_tokens) * 12 * 2560, 0.01F);
    job.block_count = 1;
    job.output_file = out_file;
    const Result<core::dit2d::PipelineOutcome> res = pipe.run(job);
    ZT_REQUIRE_OK(res);
    Render out;
    ZT_CHECK(!res.value().model_cache_hit);
    bool denoise_seen = false;
    for (const core::dit2d::PipelineOutcome::StageRoute& stage : res.value().stages) {
      const bool denoise = stage.component == "transformer" && stage.phase == "denoise";
      if (denoise) {
        denoise_seen = true;
        out.counted = stage.vector_counted;
        out.vectors = stage.vector_uploads;
      } else if (denoise_seen) {
        out.later_stages_counted = out.later_stages_counted || stage.vector_counted;
      }
    }
    ZT_REQUIRE(denoise_seen);
    ZT_REQUIRE(std::filesystem::exists(out_file));
    std::ifstream in(out_file, std::ios::binary);
    ZT_REQUIRE(in.good());
    out.png.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return out;
  };

  // the default: four uploads for the block's vectors, and no stage after the denoise names a DiT (the run let it go before the VAE)
  const Render separate = render("dit2d_krea_vectors_separate.png");
  ZT_REQUIRE(separate.counted);
  ZT_CHECK_EQ(separate.vectors.uploads, std::uint64_t{4});
  ZT_CHECK_EQ(separate.vectors.payload_bytes, std::uint64_t{50176});
  ZT_CHECK_EQ(separate.vectors.pad_bytes, std::uint64_t{0});
  ZT_CHECK_EQ(separate.vectors.pack_buffer_bytes, std::uint64_t{0});
  ZT_CHECK_EQ(separate.vectors.staging_allocations, std::uint64_t{4});  // an encode buffer per vector
  ZT_CHECK(!separate.later_stages_counted);
  ZT_CHECK(!separate.png.empty());

  Render packed;
  {
    const ProcessVariable knob("ZETHUS_VECTOR_PACK", "packed");
    packed = render("dit2d_krea_vectors_packed.png");
    ZT_REQUIRE(packed.counted);
    ZT_CHECK_EQ(packed.vectors.uploads, std::uint64_t{1});
    ZT_CHECK_EQ(packed.vectors.payload_bytes, std::uint64_t{50176});
    ZT_CHECK_EQ(packed.vectors.pad_bytes, std::uint64_t{0});
    ZT_CHECK_EQ(packed.vectors.pack_buffer_bytes, std::uint64_t{50176});
    ZT_CHECK_EQ(packed.vectors.staging_allocations, std::uint64_t{1});
    ZT_CHECK(!packed.later_stages_counted);
    ZT_CHECK(packed.png == separate.png);  // the same image, byte for byte

  }
  // and with the knob gone the next run is on the verified path again
  const Render again = render("dit2d_krea_vectors_separate_again.png");
  ZT_REQUIRE(again.counted);
  ZT_CHECK_EQ(again.vectors.uploads, std::uint64_t{4});  // the knob is gone: the verified path
  ZT_CHECK(again.png == separate.png);
}

// A job's record says how its blocks sat (Residency: full, partial or streaming, with how many streamed) and what its tail did. On
// the mock a Krea job has no resident budget (no device is described, dit2d_pipeline.cpp), so the born set streams all three blocks
// each step from the second on: streaming. With the tail's knob every streamed block after the first of a step is staged ahead instead
// of reloaded in place, and the file is the same bytes.
ZT_TEST(dit2d_pipeline, a_krea_job_says_how_its_blocks_sat_and_what_its_tail_did) {
  const MockMemory mock_memory("8192");
  const models::dit2d::FamilySpec* spec = models::dit2d::find_family("krea_noct");
  ZT_REQUIRE(spec != nullptr);
  const std::filesystem::path root(ZETHUS_REPO_ROOT_DIR);
  core::dit2d::PipelineFiles files;
  files.transformer = root / "ckpts" / "krea" / "KreaNoct_V4_int8_convrot.safetensors";
  files.vae = root / "ckpts" / "qwen_2_1" / "qwen_vae.safetensors";
  files.plugin_dir = ZETHUS_BIN_DIR;
  files.backend = "mock";
  core::dit2d::Dit2dPipeline pipe(files, *spec);

  struct Render {
    core::dit2d::Residency residency{core::dit2d::Residency::Full};
    std::uint32_t resident{0}, streamed{0};
    std::uint64_t prefetches{0}, reloads{0};
    std::vector<char> png;
  };
  const auto render = [&](const char* name) {
    const std::filesystem::path out_file = zt::scratch_dir() / name;
    std::error_code ec;
    std::filesystem::remove(out_file, ec);
    core::dit2d::PipelineJob job;
    job.family = "krea_noct";
    job.width = 32;
    job.height = 32;
    job.steps = 2;
    job.seed = 42;
    job.text_tokens = 3;
    job.text_hidden.assign(static_cast<std::size_t>(job.text_tokens) * 12 * 2560, 0.01F);
    job.block_count = 3;
    job.output_file = out_file;
    const Result<core::dit2d::PipelineOutcome> res = pipe.run(job);
    ZT_REQUIRE_OK(res);
    Render out;
    out.residency = res.value().residency;
    out.resident = res.value().blocks_resident;
    out.streamed = res.value().blocks_streamed;
    out.prefetches = res.value().tail_prefetches;
    out.reloads = res.value().tail_reloads;
    ZT_REQUIRE(std::filesystem::exists(out_file));
    std::ifstream in(out_file, std::ios::binary);
    ZT_REQUIRE(in.good());
    out.png.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return out;
  };

  Render serial, ahead;
  {
    const ProcessVariable off("ZETHUS_TAIL_PREFETCH", "");
    serial = render("dit2d_krea_tail_serial.png");
  }
  {
    const ProcessVariable on("ZETHUS_TAIL_PREFETCH", "1");
    ahead = render("dit2d_krea_tail_ahead.png");
  }
  ZT_REQUIRE(serial.residency == core::dit2d::Residency::Streaming);
  ZT_REQUIRE_EQ(serial.resident, 1u);
  ZT_REQUIRE_EQ(serial.streamed, 3u);  // the born set streams every block from the second step on, the first included
  ZT_REQUIRE_EQ(serial.prefetches, std::uint64_t{0});
  ZT_REQUIRE_EQ(serial.reloads, std::uint64_t{5});  // two streamed blocks a step, and the first of them again from the second step
  ZT_REQUIRE(ahead.residency == serial.residency);
  ZT_REQUIRE_EQ(ahead.resident, 1u);
  ZT_REQUIRE_EQ(ahead.streamed, 3u);
  ZT_REQUIRE_EQ(ahead.prefetches, std::uint64_t{4});
  ZT_REQUIRE_EQ(ahead.reloads, std::uint64_t{1});
  ZT_REQUIRE(ahead.png == serial.png);
}

// The cache key is the model's identity, exactly: another strength is another model even where the old key's six decimals read
// the same (std::to_string), and an adapter file replaced in place is another adapter. A file stands for its contents by size and
// last-write time: the checkpoint is not hashed on every hit.
ZT_TEST(dit2d_pipeline, the_model_cache_key_takes_the_adapters_exactly_and_the_files_as_they_are) {
  const MockMemory mock_memory("8192");
  const models::dit2d::FamilySpec* spec = models::dit2d::find_family("qwen21_base");
  ZT_REQUIRE(spec != nullptr);
  const std::filesystem::path root(ZETHUS_REPO_ROOT_DIR);
  core::dit2d::PipelineFiles files;
  files.transformer = root / "ckpts" / "qwen_2_1" / "qwen-image-2.1-turbo-int8-convrot.safetensors";
  files.vae = root / "ckpts" / "qwen_2_1" / "qwen_vae.safetensors";
  files.checkpoint_root = files.transformer.parent_path();
  files.plugin_dir = ZETHUS_BIN_DIR;
  files.backend = "mock";
  core::dit2d::Dit2dPipeline pipe(files, *spec);

  // a rank-2 PEFT adapter on block 0's img_mlp.out, as dit2d_adapter_test writes it
  zt::adapter_fixture::Tensor a{"transformer_blocks.0.img_mlp.out.lora_A.weight", "F32", {2, 12288},
                                std::vector<std::uint8_t>(2 * 12288 * 4)};
  zt::adapter_fixture::Tensor b{"transformer_blocks.0.img_mlp.out.lora_B.weight", "F32", {4096, 2}, std::vector<std::uint8_t>(4096 * 2 * 4)};
  for (std::size_t i = 0; i < a.bytes.size() / 4; ++i) {
    const float v = 0.05F * static_cast<float>(static_cast<int>(i % 13) - 6);
    std::memcpy(a.bytes.data() + i * 4, &v, 4);
  }
  for (std::size_t i = 0; i < b.bytes.size() / 4; ++i) {
    const float v = 0.05F * static_cast<float>(static_cast<int>(i % 11) - 5);
    std::memcpy(b.bytes.data() + i * 4, &v, 4);
  }
  const std::filesystem::path lora = zt::adapter_fixture::write_safetensors(zt::scratch_dir() / "dit2d_pipeline_key_lora.safetensors", {a, b});

  core::dit2d::PipelineJob job;
  job.family = "qwen21_base";
  job.width = 32;
  job.height = 32;
  job.steps = 2;
  job.seed = 42;
  job.text_tokens = 3;
  job.text_hidden.assign(static_cast<std::size_t>(job.text_tokens) * 4096, 0.01F);
  job.block_count = 1;
  job.cache_model = true;
  const auto run = [&](bool with_adapter, double strength) {
    job.adapters.clear();
    if (with_adapter) job.adapters.push_back({"one", lora, strength, 2, 0.0});
    const Result<core::dit2d::PipelineOutcome> out = pipe.run(job);
    ZT_REQUIRE_OK(out);
    return out.value().model_cache_hit;
  };
  ZT_CHECK(!run(true, 1.0));                    // the cold job
  ZT_CHECK(run(true, 1.0));                     // the same model again
  const double near_one = 1.0 + 4e-7;           // std::to_string reads "1.000000" for it, as it does for 1.0
  if (run(true, near_one)) {
    zt::record_failure(__FILE__, __LINE__, "another strength was served the first one's model: the key rounded it");
  }
  ZT_CHECK(run(true, near_one));
  // the adapter file replaced in place (its time moved on): another adapter
  std::filesystem::last_write_time(lora, std::filesystem::file_time_type::clock::now() + std::chrono::hours(1));
  if (run(true, near_one)) {
    zt::record_failure(__FILE__, __LINE__, "a replaced adapter file was served the old one's model: the key knew only its path");
  }
  ZT_CHECK(!run(false, 0.0));                   // and no adapter at all is another key
}

// A cached job builds the decoder's device buffers before its denoise, beside the cached model, so they are placed while the card
// is unfragmented. When the device has no room for them there the job is not lost: the preallocation is given up, and after the
// denoise the decoder is made the way of a job that preallocated nothing, which lets the cache go if it still does not fit. (It was
// an out of memory that ended the job: on a device that holds the plain job, a cached one failed from the model's size plus a
// little to the model and the decoder together.) The device is sized from a measured plain job, and the cache slot is emptied first:
// it is one for the process, and a model cached on a larger device would be served as it is.
ZT_TEST(dit2d_pipeline, a_cached_job_whose_decoder_does_not_fit_beside_the_model_still_decodes) {
  const MockMemory mock_memory("8192");
  const models::dit2d::FamilySpec* spec = models::dit2d::find_family("qwen21_base");
  ZT_REQUIRE(spec != nullptr);
  const std::filesystem::path root(ZETHUS_REPO_ROOT_DIR);
  core::dit2d::PipelineFiles files;
  files.transformer = root / "ckpts" / "qwen_2_1" / "qwen-image-2.1-turbo-int8-convrot.safetensors";
  files.vae = root / "ckpts" / "qwen_2_1" / "qwen_vae.safetensors";
  files.plugin_dir = ZETHUS_BIN_DIR;
  files.backend = "mock";
  core::dit2d::Dit2dPipeline pipe(files, *spec);

  core::dit2d::PipelineJob job;
  job.family = "qwen21_base";
  job.width = 32;
  job.height = 32;
  job.steps = 2;
  job.seed = 42;
  job.text_tokens = 3;
  job.text_hidden.assign(static_cast<std::size_t>(job.text_tokens) * 4096, 0.01F);
  job.block_count = 1;
  job.cache_model = false;
  const Result<core::dit2d::PipelineOutcome> plain = pipe.run(job);
  ZT_REQUIRE_OK(plain);
  // a device that holds the plain job and a little more
  const std::string size = std::to_string((plain->peak_memory_bytes >> 20) + 8);
  const std::filesystem::path out_file = zt::scratch_dir() / "dit2d_cached_decoder_no_room.png";
  std::error_code ec;
  std::filesystem::remove(out_file, ec);
  job.output_file = out_file;
  {
    const ProcessVariable small("ZETHUS_MOCK_MEMORY_MB", size.c_str());
    ZT_REQUIRE_OK(pipe.run(job));  // empties the slot, and shows the plain job fits this device
    job.cache_model = true;
    const Result<core::dit2d::PipelineOutcome> tight = pipe.run(job);
    if (!tight) {
      zt::record_failure(__FILE__, __LINE__, strf("a cached job whose decoder did not fit beside the model before the denoise was lost: %s",
                                                  zt::error_text(tight).c_str()));
    }
    ZT_REQUIRE(std::filesystem::exists(out_file));
    ZT_REQUIRE(tight && !tight->model_cache_hit);  // the cold job on the tight device
    // The decoder fit beside the model once the denoise's transient buffers were let go, so the model stayed cached. The next job
    // is served from it: released, it leaves the plan more room than it will have once the denoise brings those buffers back, and
    // a preallocation taken on that room is given up for the denoise's sake.
    std::ifstream first(out_file, std::ios::binary);
    const std::vector<char> first_png((std::istreambuf_iterator<char>(first)), std::istreambuf_iterator<char>());
    const Result<core::dit2d::PipelineOutcome> next = pipe.run(job);
    if (!next) {
      zt::record_failure(__FILE__, __LINE__, strf("the job served from the cache ran out of room beside the preallocated decoder: %s",
                                                  zt::error_text(next).c_str()));
    }
    if (next && !next->model_cache_hit) {
      zt::record_failure(__FILE__, __LINE__, "the model that fit beside the decoder after the denoise was not kept");
    }
    std::ifstream again(out_file, std::ios::binary);
    const std::vector<char> next_png((std::istreambuf_iterator<char>(again)), std::istreambuf_iterator<char>());
    ZT_REQUIRE(next_png == first_png);
  }
}

// A start picture with a partial denoise is another job: the ladder starts part way down from the start picture's latent, and the
// picture that comes out is another picture. That is what a Krea job with references and no start picture is - the first reference
// stands in for the start picture (core::dit2d::start_and_conditioning) - and why the first reference's second decode, as a
// conditioning picture, is not folded away inside a speed change.
ZT_TEST(dit2d_pipeline, a_start_picture_with_a_partial_denoise_makes_another_picture) {
  const MockMemory mock_memory("8192");
  const models::dit2d::FamilySpec* spec = models::dit2d::find_family("krea_noct");
  ZT_REQUIRE(spec != nullptr);
  const std::filesystem::path root(ZETHUS_REPO_ROOT_DIR);
  core::dit2d::PipelineFiles files;
  files.transformer = root / "ckpts" / "krea" / "KreaNoct_V4_int8_convrot.safetensors";
  files.vae = root / "ckpts" / "qwen_2_1" / "qwen_vae.safetensors";
  files.plugin_dir = ZETHUS_BIN_DIR;
  files.backend = "mock";
  core::dit2d::Dit2dPipeline pipe(files, *spec);

  const auto render = [&](const char* name, bool with_start, double denoise) {
    const std::filesystem::path out_file = zt::scratch_dir() / name;
    std::error_code ec;
    std::filesystem::remove(out_file, ec);
    core::dit2d::PipelineJob job;
    job.family = "krea_noct";
    job.width = 32;
    job.height = 32;
    job.steps = 2;
    job.seed = 42;
    job.text_tokens = 3;
    job.text_hidden.assign(static_cast<std::size_t>(job.text_tokens) * 12 * 2560, 0.01F);
    job.block_count = 1;
    job.denoise = static_cast<float>(denoise);
    if (with_start) {  // a ramp: every plane a different gradient
      job.start_rgb.assign(static_cast<std::size_t>(3) * 32 * 32, 0.0F);
      for (std::uint32_t c = 0; c < 3; ++c) {
        for (std::uint32_t y = 0; y < 32; ++y) {
          for (std::uint32_t x = 0; x < 32; ++x) {
            job.start_rgb[static_cast<std::size_t>(c) * 32 * 32 + y * 32 + x] = static_cast<float>(c == 0 ? x : c == 1 ? y : 31 - x) / 31.0F;
          }
        }
      }
    }
    job.output_file = out_file;
    const Result<core::dit2d::PipelineOutcome> res = pipe.run(job);
    ZT_REQUIRE_OK(res);
    std::ifstream in(out_file, std::ios::binary);
    ZT_REQUIRE(in.good());
    return std::vector<char>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  };
  const std::vector<char> plain = render("dit2d_start_none.png", false, 1.0);
  const std::vector<char> full = render("dit2d_start_full.png", true, 1.0);
  const std::vector<char> partial = render("dit2d_start_partial.png", true, 0.5);
  ZT_REQUIRE(!plain.empty());
  ZT_CHECK(full == plain);  // a full denoise from a start picture is the plain job: the noise is all there is at the top of the ladder
  if (partial == plain || partial == full) {
    zt::record_failure(__FILE__, __LINE__, "a start picture with a half denoise gave the plain job's picture");
  }
}

// A Krea job with guidance prepares its two legs once, however many steps it runs, with legs of different lengths; its picture is
// not the unguided one; and a guided job cancelled after its first step leaves the next one whole, to the same bytes.
ZT_TEST(dit2d_pipeline, a_krea_cfg_job_runs_both_legs_and_a_cancelled_one_leaves_the_next_whole) {
  const MockMemory mock_memory("8192");
  const models::dit2d::FamilySpec* spec = models::dit2d::find_family("krea_noct");
  ZT_REQUIRE(spec != nullptr);
  const std::filesystem::path root(ZETHUS_REPO_ROOT_DIR);
  core::dit2d::PipelineFiles files;
  files.transformer = root / "ckpts" / "krea" / "KreaNoct_V4_int8_convrot.safetensors";
  files.vae = root / "ckpts" / "qwen_2_1" / "qwen_vae.safetensors";
  files.plugin_dir = ZETHUS_BIN_DIR;
  files.backend = "mock";
  core::dit2d::Dit2dPipeline pipe(files, *spec);

  core::dit2d::PipelineJob job;
  job.family = "krea_noct";
  job.width = 32;
  job.height = 32;
  job.steps = 3;
  job.seed = 42;
  job.text_tokens = 3;
  job.text_hidden.assign(static_cast<std::size_t>(job.text_tokens) * 12 * 2560, 0.02F);
  const std::uint32_t negative_tokens = 2;  // a shorter negative leg
  job.negative_text_hidden.assign(static_cast<std::size_t>(negative_tokens) * 12 * 2560, -0.01F);
  job.guide_scale = 2.0F;
  job.block_count = 1;
  const auto render = [&](const char* name, const std::function<bool()>& cancel) {
    const std::filesystem::path out_file = zt::scratch_dir() / name;
    std::error_code ec;
    std::filesystem::remove(out_file, ec);
    job.output_file = out_file;
    const Result<core::dit2d::PipelineOutcome> res = pipe.run(job, cancel);
    ZT_REQUIRE_OK(res);
    ZT_REQUIRE_EQ(res.value().steps_executed, 3u);
    std::ifstream in(out_file, std::ios::binary);
    ZT_REQUIRE(in.good());
    return std::vector<char>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  };
  const std::vector<char> guided = render("dit2d_krea_cfg.png", {});
  job.guide_scale = 1.0F;
  const std::vector<char> unguided = render("dit2d_krea_cfg_off.png", {});
  if (guided == unguided) {
    zt::record_failure(__FILE__, __LINE__, "the guided Krea job gave the unguided one's picture");
  }
  job.guide_scale = 2.0F;
  int asked = 0;
  const auto cancel_after_a_step = [&asked]() { return ++asked > 1; };
  {
    const std::filesystem::path out_file = zt::scratch_dir() / "dit2d_krea_cfg_cancelled.png";
    std::error_code ec;
    std::filesystem::remove(out_file, ec);
    job.output_file = out_file;
    const Result<core::dit2d::PipelineOutcome> res = pipe.run(job, cancel_after_a_step);
    ZT_CHECK_ERR(res, Errc::Cancelled);
    ZT_CHECK(!std::filesystem::exists(out_file));
  }
  const std::vector<char> whole = render("dit2d_krea_cfg_again.png", {});
  if (whole != guided) {
    zt::record_failure(__FILE__, __LINE__, "the job after a cancelled guided one is not the guided one's picture");
  }
}

// A Krea job with references keeps their order and says what stayed on the card. Two source pictures of different sizes each
// encode at the target's size (the reference's resize_to_target), so they are two equal spans in the order the job lists them:
// the other way round is another picture, and one of them alone is another again. The same job twice is the same file. What the
// job reports is what its steps wrote into the stream: the picture's rows and the references' rows, once a step.
ZT_TEST(dit2d_pipeline, a_krea_job_with_references_keeps_their_order_and_says_what_stayed_on_the_card) {
  const MockMemory mock_memory("8192");
  const models::dit2d::FamilySpec* spec = models::dit2d::find_family("krea_noct");
  ZT_REQUIRE(spec != nullptr);
  const std::filesystem::path root(ZETHUS_REPO_ROOT_DIR);
  core::dit2d::PipelineFiles files;
  files.transformer = root / "ckpts" / "krea" / "KreaNoct_V4_int8_convrot.safetensors";
  files.vae = root / "ckpts" / "qwen_2_1" / "qwen_vae.safetensors";
  files.plugin_dir = ZETHUS_BIN_DIR;
  files.backend = "mock";
  core::dit2d::Dit2dPipeline pipe(files, *spec);

  // two sources: a 24x16 picture of vertical stripes, a 32x48 one of a diagonal ramp
  const auto source = [](int which) {
    const std::uint32_t h = which == 0 ? 16u : 48u, w = which == 0 ? 24u : 32u;
    core::dit2d::PipelineJob::CondPicture pic;
    pic.height = h;
    pic.width = w;
    pic.planes.assign(static_cast<std::size_t>(3) * h * w, 0.0F);
    for (std::uint32_t c = 0; c < 3; ++c) {
      for (std::uint32_t y = 0; y < h; ++y) {
        for (std::uint32_t x = 0; x < w; ++x) {
          const float v = which == 0 ? static_cast<float>((x / 4 + c) % 2) : static_cast<float>(c * 31 + y + x) / 127.0F;
          pic.planes[static_cast<std::size_t>(c) * h * w + static_cast<std::size_t>(y) * w + x] = v;
        }
      }
    }
    return pic;
  };
  struct Render {
    std::vector<char> png;
    std::uint64_t projected{0};
  };
  const auto render = [&](const char* name, std::initializer_list<int> which) {
    const std::filesystem::path out_file = zt::scratch_dir() / name;
    std::error_code ec;
    std::filesystem::remove(out_file, ec);
    core::dit2d::PipelineJob job;
    job.family = "krea_noct";
    job.width = 64;  // a 4x2 latent grid: eight tokens
    job.height = 32;
    job.steps = 2;
    job.seed = 42;
    job.text_tokens = 3;
    job.text_hidden.assign(static_cast<std::size_t>(job.text_tokens) * 12 * 2560, 0.01F);
    job.block_count = 1;
    for (int w : which) job.cond_pictures.push_back(source(w));
    job.output_file = out_file;
    const Result<core::dit2d::PipelineOutcome> res = pipe.run(job);
    ZT_REQUIRE_OK(res);
    Render out;
    out.projected = res.value().projected_row_bytes;
    std::ifstream in(out_file, std::ios::binary);
    ZT_REQUIRE(in.good());
    out.png.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return out;
  };
  const Render both = render("dit2d_refs_first_second.png", {0, 1});
  const Render swapped = render("dit2d_refs_second_first.png", {1, 0});
  const Render one = render("dit2d_refs_first_alone.png", {0});
  const Render again = render("dit2d_refs_first_second_again.png", {0, 1});
  ZT_CHECK(!both.png.empty());
  if (both.png == swapped.png) {
    zt::record_failure(__FILE__, __LINE__, "two references the other way round gave the same picture");
  }
  if (both.png == one.png) {
    zt::record_failure(__FILE__, __LINE__, "the second reference changed nothing");
  }
  ZT_CHECK(again.png == both.png);
  const std::uint64_t row = std::uint64_t{6144} * 4;  // two steps of eight image rows and eight more for each reference
  ZT_REQUIRE_EQ(both.projected, std::uint64_t{2} * (8 + 16) * row);
  ZT_REQUIRE_EQ(one.projected, std::uint64_t{2} * (8 + 8) * row);
}

// A guided Krea job with a streamed tail can run each step's two legs block-major (ZETHUS_CFG_BLOCK_MAJOR, a diagnostic: off until a
// device receipt has shown the gain): every streamed block goes up once a step instead of once a leg, and the picture is the same file
// to the byte. The job's record says how many steps ran that way - none without the knob, every denoise step with it.
ZT_TEST(dit2d_pipeline, a_guided_krea_job_with_a_streamed_tail_can_run_its_legs_block_major_and_is_the_same_picture) {
  const MockMemory mock_memory("8192");
  const models::dit2d::FamilySpec* spec = models::dit2d::find_family("krea_noct");
  ZT_REQUIRE(spec != nullptr);
  const std::filesystem::path root(ZETHUS_REPO_ROOT_DIR);
  core::dit2d::PipelineFiles files;
  files.transformer = root / "ckpts" / "krea" / "KreaNoct_V4_int8_convrot.safetensors";
  files.vae = root / "ckpts" / "qwen_2_1" / "qwen_vae.safetensors";
  files.plugin_dir = ZETHUS_BIN_DIR;
  files.backend = "mock";
  core::dit2d::Dit2dPipeline pipe(files, *spec);

  core::dit2d::PipelineJob job;
  job.family = "krea_noct";
  job.width = 32;
  job.height = 32;
  job.steps = 2;
  job.seed = 42;
  job.text_tokens = 3;
  job.text_hidden.assign(static_cast<std::size_t>(job.text_tokens) * 12 * 2560, 0.02F);
  job.negative_text_hidden.assign(std::size_t{2} * 12 * 2560, -0.01F);  // a shorter negative leg
  job.guide_scale = 2.0F;
  job.block_count = 2;  // more than the mock's zero budget holds: the second block streams through the born set every leg
  const auto render = [&](const char* name, core::dit2d::PipelineOutcome& seen) {
    const std::filesystem::path out_file = zt::scratch_dir() / name;
    std::error_code ec;
    std::filesystem::remove(out_file, ec);
    job.output_file = out_file;
    const Result<core::dit2d::PipelineOutcome> res = pipe.run(job, {});
    ZT_REQUIRE_OK(res);
    seen = res.value();
    std::ifstream in(out_file, std::ios::binary);
    ZT_REQUIRE(in.good());
    return std::vector<char>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  };
  core::dit2d::PipelineOutcome leg_major, block_major;
  std::vector<char> legs, blocks;
  {
    const ProcessVariable off("ZETHUS_CFG_BLOCK_MAJOR", "");
    legs = render("dit2d_krea_cfg_leg_major.png", leg_major);
  }
  {
    const ProcessVariable on("ZETHUS_CFG_BLOCK_MAJOR", "1");
    blocks = render("dit2d_krea_cfg_block_major.png", block_major);
  }
  ZT_CHECK_EQ(leg_major.blocks_streamed, 2u);  // the tail streams: that is what the traversal is for
  ZT_CHECK_EQ(block_major.blocks_streamed, 2u);
  ZT_CHECK_EQ(leg_major.cfg_block_major_steps, std::uint64_t{0});
  ZT_CHECK_EQ(block_major.cfg_block_major_steps, std::uint64_t{2});
  if (blocks != legs) {
    zt::record_failure(__FILE__, __LINE__, "the block-major guided job is not the leg-major one's picture");
  }
}

// The rule for whether a Krea job's steps run their two legs block-major, named and proved apart from any run: a guided job, the
// knob on, and a tail to stream - all three, and nothing else. With every block resident there is no transfer to save and the second
// leg's stream would be paid for nothing; without guidance there are not two legs; and without the knob the verified way stays.
ZT_TEST(dit2d_pipeline, legs_run_block_major_only_for_a_guided_job_with_a_streamed_tail_under_the_knob) {
  using core::dit2d::legs_run_block_major;
  ZT_CHECK(legs_run_block_major(true, true, 2));
  ZT_CHECK(legs_run_block_major(true, true, 12));
  ZT_CHECK(!legs_run_block_major(true, true, 0));   // full residency: nothing to save
  ZT_CHECK(!legs_run_block_major(false, true, 2));  // no guidance: one leg
  ZT_CHECK(!legs_run_block_major(true, false, 2));  // the knob off: the verified way
  ZT_CHECK(!legs_run_block_major(false, false, 0));
}
