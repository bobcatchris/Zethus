#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "zethus/core/poll_site.hpp"
#include "zethus/models/dit2d.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::core::dit2d {

struct PipelineFiles {
  std::filesystem::path transformer;
  std::filesystem::path text_encoder;
  std::filesystem::path vae;
};

struct PipelineJob {
  std::string family;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  std::uint32_t steps = 0;
  float guide_scale = 1.0f;
  std::int64_t seed = 0;
  std::string prompt;
  std::string negative_prompt;
  std::filesystem::path output_file;
};

struct PipelineOutcome {
  std::uint32_t served_width = 0;
  std::uint32_t served_height = 0;
  std::uint32_t steps_executed = 0;
  double duration_ms = 0.0;
  std::size_t peak_memory_bytes = 0;
  std::string format;
};

using CancelFn = std::function<bool()>;

class Dit2dPipeline {
 public:
  Dit2dPipeline(PipelineFiles files, models::dit2d::FamilySpec spec);
  ~Dit2dPipeline();

  const models::dit2d::FamilySpec& spec() const noexcept { return spec_; }
  const PipelineFiles& files() const noexcept { return files_; }

  Result<PipelineOutcome> run(const PipelineJob& job, const CancelFn& cancel = nullptr);

 private:
  PipelineFiles files_;
  models::dit2d::FamilySpec spec_;
};

}  // namespace zethus::core::dit2d
