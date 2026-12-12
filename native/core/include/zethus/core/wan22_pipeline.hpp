#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/wan22_device_sampler.hpp"
#include "zethus/core/wan22_text.hpp"
#include "zethus/core/wan22_transformer.hpp"
#include "zethus/core/wan22_vae.hpp"
#include "zethus/core/wan22_vae_encoder.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/models/adapter_stack.hpp"
#include "zethus/models/wan22_vae.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::wan22 {

struct PipelineFiles {
  std::filesystem::path high_expert;
  std::filesystem::path low_expert;
  std::filesystem::path text_encoder;
  std::filesystem::path vae;
};

struct PipelineConfig {
  models::wan22::ModelConfig model;
  Umt5Config text;
  models::wan22::VaeConfig vae;
};

struct PipelineJob {
  // Channels-first [3,1,H,W], finite in [-1,1].
  bool has_image_start{false};
  models::wan22::VaeTensor image;
  bool has_image_end{false};
  models::wan22::VaeTensor image_end;
  std::vector<std::int64_t> prompt_ids;
  std::vector<std::uint8_t> prompt_mask;
  std::vector<std::int64_t> negative_ids;
  std::vector<std::uint8_t> negative_mask;
  std::uint32_t width{0};
  std::uint32_t height{0};
  std::uint32_t frames{0};  // output frames, 4k+1
  double fps{16.0};
  std::int64_t seed{0};
  SamplerConfig sampler;
  // The attention the denoise runs, the family manifest's attention_modes name the values: "auto" takes the runner's qualified default
  // (FLASH_ATTN, refused as an error when the backend cannot), "sdpa" the score/softmax/merge composition.
  std::string attention{"auto"};
  // The job's opened LoRA stack (borrowed; must outlive run()), applied unmerged beside
  // every block's linears. Null: no adapters.
  const models::AdapterStack* adapters{nullptr};
  std::filesystem::path work_dir;
  std::filesystem::path output_file;
  std::string ffmpeg{"ffmpeg"};
  std::chrono::milliseconds mux_limit{0};
};

struct PipelineTimings {
  double text_encode_ms{0.0};
  double image_encode_ms{0.0};
  double denoise_ms{0.0};
  double vae_decode_ms{0.0};
  double export_ms{0.0};
  double total_ms{0.0};
};

struct PipelineCallbacks {
  std::function<void(const char* phase)> phase;
  std::function<void(std::uint32_t step, std::uint32_t total, double step_seconds)> step;
  std::function<void(double dedicated_mb)> vram;
  std::function<bool()> cancelled;
};

struct PipelineResult {
  std::filesystem::path output_file;
  std::uint64_t file_size_bytes{0};
  std::uint32_t frames_out{0};
  std::uint32_t width_out{0};
  std::uint32_t height_out{0};
  // The attention the denoise actually ran: "flash" or "sdpa".
  std::string attention_ran;
  PipelineTimings timings;
  double vram_dedicated_peak_mb{0.0};
  Wan22Transformer::ResidentStats resident;
};

class Wan22PipelineRunner {
 public:
  static Result<Wan22PipelineRunner> from_checkpoints(host::Context& context,
                                                      const PipelineFiles& files,
                                                      const std::function<bool()>& cancel = {},
                                                      const PipelineConfig& config = {});
  Wan22PipelineRunner(Wan22PipelineRunner&&) noexcept;
  Wan22PipelineRunner& operator=(Wan22PipelineRunner&&) = delete;
  Wan22PipelineRunner(const Wan22PipelineRunner&) = delete;
  Wan22PipelineRunner& operator=(const Wan22PipelineRunner&) = delete;
  ~Wan22PipelineRunner();

  Result<PipelineResult> run(const PipelineJob& job, const PipelineCallbacks& callbacks);

 private:
  struct Impl;
  explicit Wan22PipelineRunner(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace zethus::wan22