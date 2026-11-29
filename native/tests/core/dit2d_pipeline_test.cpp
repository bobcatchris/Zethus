// Z-839 Step 1a: the native 2D DiT pipeline refuses honestly until real inference lands. Dit2dPipeline::run
// loads no model and writes no image; it must return Errc::Unsupported, never a fabricated outcome (the old
// no-op stub reported a fixed 2 GB peak and "png"). These pins catch a revert to fake outputs. Host code only:
// zethus_dit2d links models + runtime, so no checkpoint, no card and no plugin.
#include "zt_test.hpp"

#include "zethus/core/dit2d_pipeline.hpp"
#include "zethus/models/dit2d.hpp"

using namespace zethus;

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
