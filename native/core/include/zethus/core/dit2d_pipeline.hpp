#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/dit2d_k2_dit.hpp"
#include "zethus/core/h3_block.hpp"
#include "zethus/core/poll_site.hpp"
#include "zethus/models/adapter_stack.hpp"
#include "zethus/models/dit2d.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::core::dit2d {

// The sigma ladder the pipeline runs for a family: the Qwen21 families take the shipped
// flow-match ladders, Krea 2 the reference's bent ladder (krea2_main.py's _timesteps, anchored
// at x1 = (256 // align)^2 and x2 = (1280 // align)^2 with align = compression(8) * patch(2)).
// Exported so a host test can pin the ladder the pipeline actually runs, not a re-derived one.
std::vector<double> ladder_for(std::string_view family, std::uint32_t steps, std::uint64_t tokens);

struct PipelineFiles {
  std::filesystem::path transformer;
  std::filesystem::path text_encoder;
  std::filesystem::path vae;
  // Where the backend plugin lives and which one to load. Empty backend auto-detects (hip first,
  // then mock); the IPC route's config fills these when it is wired.
  std::filesystem::path plugin_dir;
  std::string backend;
  std::filesystem::path checkpoint_root;  // where the family's transformer and the adapters live
};

// Which picture a still job starts from and which condition it: the still route's rule, the one the IPC engine's job follows. The
// start is the explicit start picture when there is one; without one the first reference stands in for it, and the job is then an
// img2img from that reference by the denoising strength. Every reference conditions, the first included - so a job with references
// and no start picture has its first reference on both sides of the rule, decoded at the job's sides as the start and again at its
// own as a conditioning picture. (That second decode is not folded away here: a partial denoise starts from what the first one
// made, and the two are kept apart on purpose.)
struct StartAndConditioning {
  bool starts{false};                // the job starts from a picture
  bool start_is_a_reference{false};  // the first reference stands in for an absent start picture
  std::size_t conditioning{0};       // how many conditioning pictures: every reference
};

constexpr StartAndConditioning start_and_conditioning(bool has_start_picture, std::size_t references) noexcept {
  return {has_start_picture || references != 0, !has_start_picture && references != 0, references};
}

// Whether a Krea job's denoise steps run their two legs block-major (K2DiT::run_pair): only a guided job, only with the knob on
// (the DiT's cfg_block_major, ZETHUS_CFG_BLOCK_MAJOR - a diagnostic, off until a device receipt has shown the gain), and only with a
// tail that streams. With every block resident there is no transfer to save and the second leg's stream would be paid for nothing.
constexpr bool legs_run_block_major(bool guided, bool knob, std::uint32_t blocks_streamed) noexcept {
  return guided && knob && blocks_streamed > 0;
}

struct PipelineJob {
  std::string family;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  std::uint32_t steps = 0;
  float guide_scale = 1.0f;
  std::int64_t seed = 0;
  std::string prompt;
  std::string negative_prompt;
  // Staged text states [text_tokens, hidden] for this family. The core does not invent them from
  // a prompt string: a job without them is refused rather than given fabricated embeddings.
  std::vector<float> text_hidden;
  // The negative prompt's states in the same layout. Empty means no CFG leg (guidance 1).
  // When the staged states are absent, these prompt token ids are encoded with the native
  // Qwen3-VL text encoder (the gateway sends them in IPC 1.4). Both may not be empty.
  std::vector<std::int32_t> token_ids;
  // The negative prompt's token ids (IPC 1.7), encoded by the pipeline through the same text
  // stage as token_ids (Krea grounding visuals included) when guide_scale > 1 makes the CFG leg.
  std::vector<std::int32_t> negative_token_ids;
  std::vector<float> negative_text_hidden;
  std::uint32_t text_tokens{0};
  std::uint32_t block_count{0};  // 0 = the family's full stack; a block prefix is for host tests
  std::vector<models::AdapterRequest> adapters;  // bound to the family's transformer at the core door
  // The gateway's resident-bank budget for this job (MiB, 0 = send nothing). The pipeline treats it
  // as a floor under its own live-memory cap: a still's blocks go fully resident when the card has
  // room, which also keeps adapted blocks from re-folding on every streaming activation.
  std::uint64_t resident_budget_mb{0};
  // img2img: the start image's RGB planes [3, height, width] in [0, 1], channel-major (empty
  // for text-to-image), and the fraction of the ladder to run (1 = the full ladder from pure
  // noise; below 1 = the tail, from the start latent mixed with that much noise). Encoded
  // with the in-core Qwen VAE encoder before the denoise stage opens its mapping.
  std::vector<float> start_rgb;
  float denoise{1.0F};
  // Krea conditioning pictures (edit/style/pose), each [3, height, width] float planes in
  // [0, 1] at the picture's OWN size (the reference grounds the source picture and encodes
  // latents at the target size; the pipeline resizes for the latter), in order (pose first
  // when present, then references). Empty for every other family.
  struct CondPicture {
    std::vector<float> planes;  // [3, height, width]
    std::uint32_t height{0}, width{0};
  };
  std::vector<CondPicture> cond_pictures;
  // The vision checkpoint the grounding tower reads (the Krea 4B vision file beside the
  // family's text checkpoint). Empty when no conditioning picture is carried.
  std::filesystem::path vision_checkpoint;
  std::filesystem::path output_file;
  // Keep the loaded DiT (blocks, text fusion, resident bank) on the card after the job and
  // reuse it for the next job of the same model, adapters and resident budget. The IPC route
  // sets this; a direct caller/test leaves it off so every stage's memory still returns in one run.
  bool cache_model{false};
};

struct PipelineOutcome {
  std::uint32_t served_width = 0;
  std::uint32_t served_height = 0;
  std::uint32_t steps_executed = 0;
  std::uint32_t blocks_resident = 0;
  std::uint64_t resident_weight_bytes = 0;
  // How the Krea DiT's blocks sat for the job (Residency; full for a job that is not Krea's) and how many of them went through the
  // streaming set on every step, and its tail's ledger for the job alone: streamed blocks staged ahead of their run on the copy stream
  // and streamed blocks reloaded in place (both 0 when nothing streamed).
  Residency residency = Residency::Full;
  std::uint32_t blocks_streamed = 0;
  std::uint64_t tail_prefetches = 0;
  std::uint64_t tail_reloads = 0;
  // The bytes of projected image and reference rows the Krea DiT wrote straight into the stream on the card over the job's steps:
  // each a byte that did not come down to the host and go up again (0 for a job that is not Krea's).
  std::uint64_t projected_row_bytes = 0;
  // The denoise steps of a guided Krea job that ran their two legs block-major (K2DiT::run_pair, ZETHUS_CFG_BLOCK_MAJOR): every
  // streamed block loaded once a step instead of once a leg. 0 without the knob, without guidance or without a streamed tail.
  std::uint64_t cfg_block_major_steps = 0;
  double duration_ms = 0.0;
  std::size_t peak_memory_bytes = 0;
  std::string format;
  std::vector<models::AdapterOutcome> adapters;
  // True when the denoise stage reused the model the previous job left cached instead of
  // reading and uploading it again.
  bool model_cache_hit{false};
  // What the job executed, stage by stage, written as each stage ends from what the stage's own calls submitted to the
  // host layer - never stamped from the route. A receipt reads the routes (where each stage ran and which stages this
  // job did not need), the kernels the stages that ran actually used, and their time and transfers.
  struct StageRoute {
    std::string component;
    std::string phase;  // the progress phase the stage runs under
    // native: ran on the core's own backend. staged: the gateway supplied this stage's output (a direct caller's
    // text states; the IPC route never does). unused: a job of this shape has no such stage. host: ran on the core's
    // CPU, with no model (the PNG export).
    std::string route;
    double seconds{0.0};
    std::vector<std::string> kernels;  // one id per kind of work the stage used; empty unless native
    std::uint64_t uploads{0}, upload_bytes{0};      // host-to-device transfers the stage submitted
    std::uint64_t downloads{0}, download_bytes{0};  // device-to-host transfers
    std::uint64_t gemms{0}, ops{0};                 // the GEMM and operation calls the stage submitted
    // The same stage's copies by the plugin's own count (zethus/abi/copy_stats.h says what each field is). The ledger above counts the
    // host's requests; this counts what the driver was handed (a request split over the backend's staging slots is several) and where
    // the host stood waiting. The sum over the contexts the stage used: the job's own and the warm one the denoise stage's model keeps
    // across jobs, each as the difference of two readings of its counters. copy_counted is false when the backend does not count (the
    // mock's own row of zeros is never offered in its place); copy_contexts_lost is how many contexts the stage destroyed before it
    // ended, whose copies until then are not in these numbers. The device-timed fields are booked when the context reads them, at its
    // next synchronize, download or ring wait: one the stage's end had not reached yet lands in the next stage's record.
    host::CopyStats copy{};
    bool copy_counted{false};
    std::uint32_t copy_contexts_lost{0};
    // What the Krea DiT's blocks spent uploading their four norm vectors in the stage (h3::H3Block::VectorStats: the source read, the
    // staging, the upload call), as the difference of the DiT's counters at the stage's two ends. vector_counted is false for a job with no
    // Krea DiT (a Qwen job's); a stage is never given a row of zeros in its place.
    h3::H3Block::VectorStats vector_uploads{};
    bool vector_counted{false};
  };
  std::vector<StageRoute> stages;
};

using CancelFn = std::function<bool()>;

struct PipelineCallbacks {
  std::function<void(const char* name)> phase;
  std::function<void(std::uint32_t step, std::uint32_t total, double step_seconds)> step;
  std::function<void(double dedicated_mb)> vram;
};

class Dit2dPipeline {
 public:
  Dit2dPipeline(PipelineFiles files, models::dit2d::FamilySpec spec);
  ~Dit2dPipeline();

  const models::dit2d::FamilySpec& spec() const noexcept { return spec_; }
  const PipelineFiles& files() const noexcept { return files_; }

  Result<PipelineOutcome> run(const PipelineJob& job, const CancelFn& cancel = nullptr,
                              const PipelineCallbacks& callbacks = {});

 private:
  PipelineFiles files_;
  models::dit2d::FamilySpec spec_;
};

}  // namespace zethus::core::dit2d
