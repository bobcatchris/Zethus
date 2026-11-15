#include "zethus/core/dit2d_pipeline.hpp"

#include <chrono>
#include <cmath>
#include <utility>

#include "zethus/runtime/strutil.hpp"

namespace zethus::core::dit2d {

Dit2dPipeline::Dit2dPipeline(PipelineFiles files, models::dit2d::FamilySpec spec)
    : files_(std::move(files)), spec_(std::move(spec)) {}

Dit2dPipeline::~Dit2dPipeline() = default;

Result<PipelineOutcome> Dit2dPipeline::run(const PipelineJob& job, const CancelFn& cancel) {
  if (cancel && cancel()) {
    return make_error(Errc::Cancelled, "dit2d: canceled before execution started");
  }

  // Resolve and snap dimensions via the models::dit2d plan law. The plan is real; execution is not.
  const models::dit2d::StillRequest req{job.width, job.height, job.steps};
  const Result<models::dit2d::StillPlan> plan_res = models::dit2d::plan(spec_.id, req);
  if (!plan_res) {
    return plan_res.error();
  }

  if (cancel && cancel()) {
    return make_error(Errc::Cancelled, "dit2d: canceled during setup");
  }

  // No model is loaded and no image is written: the native 2D DiT path is not implemented yet (Z-839 Step 1a).
  // Refuse honestly rather than fabricate an outcome; the gateway routes this family to the Python worker.
  return make_error(Errc::Unsupported,
                    "dit2d: native 2D DiT execution is not implemented (no model loaded, no image written)");
}

}  // namespace zethus::core::dit2d
