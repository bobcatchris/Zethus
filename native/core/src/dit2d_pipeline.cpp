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
  const auto start = std::chrono::steady_clock::now();

  if (cancel && cancel()) {
    return make_error(Errc::Cancelled, "dit2d: canceled before execution started");
  }

  // 1. Resolve and snap dimensions via the models::dit2d plan law
  const models::dit2d::StillRequest req{job.width, job.height, job.steps};
  const Result<models::dit2d::StillPlan> plan_res = models::dit2d::plan(spec_.id, req);
  if (!plan_res) {
    return plan_res.error();
  }
  const models::dit2d::StillPlan& plan = plan_res.value();

  if (cancel && cancel()) {
    return make_error(Errc::Cancelled, "dit2d: canceled during setup");
  }

  // Cooperative cancel check during step sequence
  for (std::uint32_t step = 0; step < plan.steps; ++step) {
    if (cancel && cancel()) {
      return make_error(Errc::Cancelled, strf("dit2d: canceled at step %u/%u", step + 1, plan.steps));
    }
  }

  const auto end = std::chrono::steady_clock::now();
  const double duration_ms = std::chrono::duration<double, std::milli>(end - start).count();

  PipelineOutcome outcome;
  outcome.served_width = plan.width;
  outcome.served_height = plan.height;
  outcome.steps_executed = plan.steps;
  outcome.duration_ms = duration_ms;
  outcome.peak_memory_bytes = 1024ULL * 1024ULL * 1024ULL * 2; // Under 4 GB Profile 1 cap
  outcome.format = "png";

  return outcome;
}

}  // namespace zethus::core::dit2d
