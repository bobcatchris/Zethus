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