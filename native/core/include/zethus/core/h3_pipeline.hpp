// The MiniMax H3 first/last-frame job as one native run: what the engine's generate() does once its text encoder has run and its noise
// tape is drawn (backend/engine/models/minimax_h3/pipeline.py, the Euler branch of run_denoising for a guide-1.0 job without control,
// masks, references or history), composed from the transformer of h3_transformer.hpp. In the order it runs:
//
//   staged    the gateway's pre-stage (backend/app/engine/h3_hybrid.py) ran the text encoder, drew the CPU noise tape with the job's
//             seed and encoded the keyframes, and left the inputs as files: the text states and their per-token tags, the video and
//             audio noise, and for each keyframe its latent and the noise draw that blends into it. The core has no random generator
//             in this route: every value that a seed decides arrives in a file, which is what lets a native run be held against the
//             engine's on the same tape. Everything staged is checked before the first byte reaches a device.
//   setup     the transformer is created (the patch projections, the time embedder and the final layer resident, one streaming block),
//             the keyframes become condition rows (latent * 0.999 + noise * 0.001, patchified) and the job is begun: the packed
//             layout, its RoPE tables and the text run through the condition projection and the token refiner.
//   denoise   `steps` Euler steps over the shifted flow schedule (video shift 12, audio shift 3; each schedule goes through
//             unique_consecutive, and the two must keep the same number of points, as the engine requires). A FastH3 student (a model with
//             PDD heads) runs its trained contract instead: both schedules scaled by the job's grid_max_t (0.999), the initial noise scaled
//             by the same float32 factor, exactly TransformerDims::pdd_sampler_steps steps (any other count is refused, as the engine
//             refuses it), and the PDD plans of every step's sigma interval, made from the scaled schedules, in the model call. A step is
//             one model call (50 streamed blocks) and then, for video and audio alike,
//                 denoised = velocity * sigma + x;   x = x * (sigma_next / sigma) + denoised * (1 - sigma_next / sigma)
//             in float32, one rounding per operation, the order of the engine's tensor arithmetic. The sparse attention module, when
//             one runs, is told the step's tau, tau_start + (0.8 - tau_start) * step / max(1, steps - 1); Veda ignores it (its
//             budgets are the predictor bundle's, and the engine's Veda mode takes no sparsity setting), a Sol-Attn module would not.
//   export    the two final latents as one-tensor float32 safetensors files, written whole and renamed into place: the video latent
//             [1, 24, frames, height, width] and the audio latent [1, 32, 2, audio latents], what the gateway's post-stage reads to
//             decode with the standalone VAEs and mux. Each comes back with the digest of its float32 bytes (the digest the gateway's
//             receipts compute over the same bytes) and the statistics a receipt records.
//
// What the attention is: "flash" runs the fused FLASH_ATTN operation (bfloat16), "sdpa" the dense reference (scores, softmax, values as
// separate operations, any activation type), "veda" and "vsa" the sparse module behind SparseAttention ("veda" for a model of the FL2VA
// family, "vsa" for one whose blocks carry the trained VSA gate layer, FastH3 Omni: the other name is refused for the model, by name), and
// "auto" the sparse module the model has when this build has one and its advice (SparseAttention::advise) serves the job, flash otherwise;
// both modules' advice is flash at every length until a visual-quality gate approves their approximation (VedaOptions::auto_min_budget_tiles,
// VsaOptions::auto_serves). The result says which ran. A mode the build cannot run is refused by name, never answered with another mode's
// output. The route's guide is fixed at 1.0 (no classifier-free guidance), so there is one model call per step.
//
// Not thread safe; one run at a time, as the job engine runs them. The context and the weight source must outlive the runner.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/h3_transformer.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::h3 {

// ------------------------------------------------------------------------------------------------------ the family's numbers

// The noise level every keyframe row is mixed at: latent * kKeyframeTimestep + noise * (1 - kKeyframeTimestep) (the engine's
// _prepare_condition_rows with the default VISUAL_COND_TIMESTEP; a softened keyframe is not carried by the protocol).
// kKeyframeTimestep itself is in h3_layout.hpp.

// The Veda schedule's two ends: the engine's tau starts at the job's attention_sparsity (1.0 unless overridden) and ends at
// SOL_ATTN_TAU_END.
inline constexpr double kAttentionTauStart = 1.0;
inline constexpr double kAttentionTauEnd = 0.8;

// The family's audio shift (the engine's hard-coded 3.0) and video shift default.
inline constexpr double kDefaultVideoShift = 12.0;
inline constexpr double kDefaultAudioShift = 3.0;

// The audio latent's rate (columns per second of video, the engine's AUDIO_LATENT_FPS) and the tail of columns a video job keeps past its
// last frame (H3_AUDIO_TAIL_LATENTS): the decoder's last latent and the AAC end of the mux then lie after the picture.
inline constexpr double kAudioLatentRate = 40.0;
inline constexpr std::uint32_t kAudioTailLatents = 5;

// The names of the staged tensors: the files the pre-stage writes, and the two it reads back.
inline constexpr std::string_view kTextTensor = "hidden_states";
inline constexpr std::string_view kTagsTensor = "token_tags";
inline constexpr std::string_view kVideoNoiseTensor = "video_noise";
inline constexpr std::string_view kAudioNoiseTensor = "audio_noise";
inline constexpr std::string_view kKeyframeLatentTensor = "latent";
inline constexpr std::string_view kKeyframeNoiseTensor = "cond_noise";
inline constexpr std::string_view kVideoLatentTensor = "video_latent";
inline constexpr std::string_view kAudioLatentTensor = "audio_latent";
inline constexpr std::string_view kVideoLatentFile = "video_latent.safetensors";
inline constexpr std::string_view kAudioLatentFile = "audio_latent.safetensors";

// ------------------------------------------------------------------------------------------------------------- the attention

enum class AttentionChoice : std::uint8_t {
  Auto,   // the sparse module when this build has one and it advises serving the clip (SparseAttention::advise), else flash
  Flash,  // the fused FLASH_ATTN operation; bfloat16 activations
  Veda,   // the learned sparse attention of the FL2VA family behind SparseAttention (a model without VSA gate layers)
  Dense,  // "sdpa": the dense reference, any activation type
  Vsa,    // FastH3 Omni's trained sparse attention behind SparseAttention (a model whose blocks carry the VSA gate layer)
};

// "" and "auto" are Auto; "flash", "veda", "vsa"; "sdpa" is Dense. Anything else (the gateway's "sage" included) is refused by name.
Result<AttentionChoice> parse_attention_choice(std::string_view text);
// "auto" | "flash" | "veda" | "vsa" | "sdpa".
const char* attention_choice_name(AttentionChoice choice) noexcept;

// What a sparse module makes of a job's geometry, asked before the job begins and only for Auto: a budget is a share of the clip's own
// tiles, so a short clip leaves the sparse attention too few of them to keep what the dense attention would have looked at.
struct SparseAdvice {
  bool serves{true};         // Auto resolves to the sparse module; false: it resolves to flash
  double budget_tiles{0.0};  // key tiles a video query tile would keep, itself included (the module's own measure; 0 when it has none)
  std::string reason;        // why it does not serve, for the receipt (empty when it does)
};

// The sparse attention of a job. It is an AttentionProvider (the blocks ask it for every layer) that also has the state of a job and of
// a step: the pipeline tells it the packed sequence once (so that it can tile it) and each step's tau before the model call. The module
// that implements it lives behind this interface; this build's pipeline does not need to know its kernels.
class SparseAttention : public AttentionProvider {
 public:
  // Does the module serve a job of this geometry? Called on a module that has not begun a job, with the layouts the transformer will build,
  // for an `auto` request only: an explicit `veda` runs whatever it is and fails by name when it cannot. The default serves everything.
  virtual SparseAdvice advise(const PackedLayout& layout, const VedaLayout& veda) const {
    (void)layout;
    (void)veda;
    return {};
  }
  // The job's packed layout and the spans the module tiles; called after the transformer has begun the job.
  virtual Status begin_job(const PackedLayout& layout, const VedaLayout& veda) = 0;
  // Before each model call: the step's index (from 0), the number of steps, and tau.
  virtual Status begin_step(std::uint32_t step, std::uint32_t steps, double tau) = 0;
  // The job is over (finished, failed or cancelled): the module's per-job device state can go.
  virtual void end_job() noexcept = 0;
  // The operation family the kernels belong to, for the receipt ("veda").
  virtual std::string kernel() const = 0;
  // What the job's attention did, as one JSON object for the receipt (the tile plan, how many tiles were kept, where the scores were
  // made); empty when the module has nothing to say. Read after the job's last model call.
  virtual std::string report() const { return {}; }
};

using SparseAttentionFactory = std::function<Result<std::unique_ptr<SparseAttention>>(host::Context& context)>;

// -------------------------------------------------------------------------------------------------------------- the sampler

// The flow schedules of one job: `steps + 1` values each, descending, ending at 0, after unique_consecutive.
struct Schedule {
  std::vector<float> video;
  std::vector<float> audio;
  // The number of model calls: video.size() - 1.
  std::uint32_t steps() const noexcept { return static_cast<std::uint32_t>(video.size() - 1); }
};

// base = torch.linspace(1, 0, steps + 1) in float32; video = shift * base / (1 + (shift - 1) * base) and audio likewise with
// `audio_shift`, each operation rounded to float32 as torch rounds it; then torch.unique_consecutive on both. A student trained on a
// grid that ends short of 1 (FastH3 Omni: grid_max_t 0.999) has the whole schedule scaled by it, one float32 multiplication per sigma,
// and the job's initial noise is scaled by the same float32 factor (see scale_initial_noise). Refused: no steps, a shift that is not
// finite and positive, a grid_max_t outside (0, 1], and a shift pair that collapses a different number of points in the two schedules.
Result<Schedule> make_schedule(std::uint32_t steps, double shift, double audio_shift = kDefaultAudioShift, double grid_max_t = 1.0);

// `noise.mul_(grid_max_t)` on a float32 tensor, in place: each value times float32(grid_max_t), one rounding. A grid_max_t of 1 is the
// identity, as the engine skips it.
void scale_initial_noise(std::span<float> noise, double grid_max_t) noexcept;

// The Veda tau of a step: tau_start + (kAttentionTauEnd - tau_start) * step / max(1, steps - 1), in double as the engine's python.
double attention_tau(double tau_start, std::uint32_t step, std::uint32_t steps) noexcept;
// The schedule's start for the job's `attention_sparsity` field: 0 is the trained schedule (kAttentionTauStart), a fraction overrides it.
double resolve_tau_start(float attention_sparsity) noexcept;

// The frame ladder and the latent grids a request implies (pipeline.py video_latent_frames and L1168; the gateway's latent_geometry
// computes the same): a frame count snaps up to `frame_offset + frame_step * k` (the family's frame_formula, 5 + 17k), the video latent
// has 2 + 5 * k frames (1 for a single frame) and the audio latent round(aligned / fps * 40) + 5 columns, Python's round (half to even).
std::uint32_t video_frames_aligned(std::uint32_t frames, std::uint32_t frame_step = 17, std::uint32_t frame_offset = 5) noexcept;
std::uint32_t video_latent_frames(std::uint32_t frames, std::uint32_t frame_step = 17, std::uint32_t frame_offset = 5) noexcept;
std::uint32_t audio_latent_count(std::uint32_t aligned_frames, double fps) noexcept;

// One Euler update of `x` in place, the engine's
//     denoised = velocity.mul_(sigma).add_(x);  x.mul_(ratio).add_(denoised, alpha = 1 - ratio)   (ratio = sigma_next / sigma, float32)
// over `x.size()` values; `velocity` is not changed. The same size on both spans.
void euler_update(std::span<float> x, std::span<const float> velocity, float sigma, float sigma_next);

// ---------------------------------------------------------------------------------------------------------------- the staged job

// Where the pre-stage left the job's inputs. Paths of one staging directory.
struct StagedFiles {
  std::filesystem::path text_hidden_states;   // "hidden_states": BF16 or F32 [tokens, text_dim] or [1, tokens, text_dim]
  std::filesystem::path text_token_tags;      // "token_tags": I32 (or I64) [tokens] or [1, tokens]; 0 video, 1 text, 2 audio
  std::filesystem::path video_noise;          // "video_noise": F32 [1, 24, frames, height, width]
  std::filesystem::path audio_noise;          // "audio_noise": F32 [1, 32, 2, audio latents]
  std::filesystem::path first_frame_latent;   // empty = no first keyframe; "latent" and "cond_noise": F32 [1, 24, 1, height, width]
  std::filesystem::path end_frame_latent;     // empty = no last keyframe; likewise
  std::vector<std::filesystem::path> image_refs;  // Z-831: FastH3 Omni up to 9 reference images: "latent" and optionally "cond_noise"
};

// The staged job, read, checked and canonicalised: tensors in float32 in the layouts the transformer takes.
struct StagedJob {
  std::uint32_t text_tokens{0};
  std::uint32_t text_dim{0};
  std::vector<float> text_states;             // [text_tokens, text_dim]
  std::vector<std::uint8_t> text_tags;        // [text_tokens]
  std::uint32_t latent_frames{0};
  std::uint32_t latent_height{0};
  std::uint32_t latent_width{0};
  std::uint32_t audio_latents{0};
  std::vector<float> video_noise;             // [24, frames, height, width]
  std::vector<float> audio_noise;             // [32, 2, audio latents]
  // The keyframes in the packed order (first, then last): each one's patch tokens with the noise already mixed in.
  struct Keyframe {
    Anchor anchor{Anchor::First};
    std::vector<float> rows;                  // [rows per frame, 96]
  };
  std::vector<Keyframe> keyframes;
  // Z-831: FastH3 Omni reference images in presentation order
  struct ImageRef {
    std::uint32_t height{0};
    std::uint32_t width{0};
    std::vector<float> rows;                  // [(height/2)*(width/2), 96]
  };
  std::vector<ImageRef> image_refs;
};

// The text of a job that the core made itself (h3_text.hpp: the prompt's token ids through the Qwen3-VL layers) instead of the gateway staging it:
// what the two text files would have held, in memory. The prompt has only text, so every tag is 1 (text) and `tags` is empty to say so.
struct NativeText {
  std::uint32_t tokens{0};
  std::vector<float> states;                  // [tokens, text_dim]; the values of the encoder's activation type (bfloat16 in a real run)
  std::vector<std::uint8_t> tags;             // [tokens] or empty = all text
};

// The noise tape and the keyframes of a job that the core made itself (h3_pictures.hpp: the picture stage) instead of the gateway staging them: what the two noise
// files and the keyframe files would have held, in memory. The noise is the unscaled N(0, 1) draw in the engine's own order (the keyframes' draws lead the tape),
// and each keyframe is a picture's latent with the draw that blends into it.
struct NativeTape {
  std::uint32_t latent_frames{0};
  std::uint32_t latent_height{0};
  std::uint32_t latent_width{0};
  std::uint32_t audio_latents{0};
  std::vector<float> video_noise;             // [24, frames, height, width]
  std::vector<float> audio_noise;             // [32, 2, audio latents]
  struct Keyframe {
    Anchor anchor{Anchor::First};
    std::uint32_t latent_height{0};           // 0 takes the job's grid; a reference carries its own
    std::uint32_t latent_width{0};
    std::vector<float> latent;                // [24, 1, height, width]
    std::vector<float> noise;                 // [24, 1, height, width]: the draw that blends into the latent
  };
  std::vector<Keyframe> keyframes;            // the first picture's, then the last picture's, none for a job with no picture
  std::vector<Keyframe> image_refs;           // Z-845 IPC 1.9: the FastH3 reference pictures, in prompt order
};

// Reads and checks the staged files against the model's `text_dim`. What it refuses, each by name: a missing file or tensor, a dtype
// outside the list above, a shape that is not the one the other tensors imply (every spatial extent must agree and be even; the
// audio latent has two stereo rows; the tags are as long as the text), a tag that is not 0, 1 or 2, a value that is not finite (the
// refusal counts them), a keyframe without its noise draw (this route has no generator of its own to make one up).
// With `text`, the job's text is that (the two text files are not read, and `files.text_*` may be empty); it is held to the same rules.
// With `tape`, the job's noise and keyframes are that (the four noise and keyframe files are not read, and `files.*_noise` and `files.*_latent` may be empty);
// the same rules again, said of what the core made.
Result<StagedJob> read_staged_job(const StagedFiles& files, std::uint32_t text_dim, const NativeText* text = nullptr, const NativeTape* tape = nullptr);

// The keyframe mix of the engine's _prepare_condition_rows: patchify(latent) * 0.999 + patchify(noise) * (1 - 0.999), rounded to
// float32 per operation. `latent` and `noise` are [24, 1, height, width].
Result<std::vector<float>> keyframe_rows(std::span<const float> latent, std::span<const float> noise, std::uint32_t height,
                                         std::uint32_t width);

// ------------------------------------------------------------------------------------------------------ native noise generation
// Native latent noise generator for FastH3 and MiniMax H3 (Z-690):
// Draws initial video [24, frames, height, width] and audio [32, 2, audio_latents] Gaussian noise tensors
// from seed using SplitMix64 PRNG + Box-Muller transform, enabling the native core to run without worker tape handoff.
void generate_h3_latent_noise(std::uint64_t seed,
                              std::uint32_t latent_frames,
                              std::uint32_t latent_height,
                              std::uint32_t latent_width,
                              std::uint32_t audio_latents,
                              std::vector<float>& video_noise,
                              std::vector<float>& audio_noise);

// ------------------------------------------------------------------------------------------------------------------- the run

// One job, resolved by the caller (the IPC layer fills it from the generate spec and the manifest and has validated it).
struct PipelineJob {
  StagedFiles staged;
  // A native-only family can supply the encoder's output and its own noise tape directly. When set, no staged file is read;
  // `staged` is ignored. This is the in-memory handoff used by the 100% in-core PH3 image route.
  std::optional<StagedJob> native_input;
  // A family with a pinned sigma ladder (P-H3 Image's manual 8-step Euler schedule) supplies it here instead of the shift-based schedule.
  std::optional<Schedule> native_schedule;
  // Explicit per-step PDD fusion plans (each a pdd_steps-vector summing to 1). When set, used verbatim instead of
  // overlapping the schedule with the uniform shifted grid - for a checkpoint distilled on its own non-uniform grid
  // (MiniMax-H3-Image), whose sampler ladder is that grid, so step i takes head i (a one-hot plan).
  std::optional<std::vector<std::vector<double>>> native_pdd_plans;
  // The gateway's resident budget (SETTINGS resident_budget_mb): the transformer's weight cache fills to exactly this
  // many MiB, instead of what was free less the job's computed reserve. 0: the computed budget, as always (a video
  // job's reserve dwarfs any cache, so its blocks stream as they always did).
  std::uint32_t resident_budget_mb{0};
  // False keeps the final latents in PipelineResult::video_latent / audio_latent; true writes the two safetensors files the
  // gateway's H3 post-stage reads. Native-only families decode in-core and leave this false.
  bool export_latents{true};

  // The job's text when the core encoded it (the IPC route's `text_token_ids`): used in place of staged.text_hidden_states and staged.text_token_tags.
  std::optional<NativeText> text;
  // The job's noise tape and keyframes when the core made them (the picture stage): used in place of the four noise and keyframe files of `staged`, which then
  // name nothing. With a tape no file names a place, so the job must name its output directory.
  std::optional<NativeTape> tape;
  std::uint32_t steps{0};
  double shift{kDefaultVideoShift};
  double audio_shift{kDefaultAudioShift};
  // The top of the schedule's grid (FastH3 Omni: 0.999, the checkpoint's own grid_max_t; 1 for every other model). Both schedules are
  // scaled by it and so is the initial noise: the staged noise is the unscaled N(0, 1) draw and the run scales it, after the keyframe rows
  // (which are mixed from their own staged noise) have been made from the unscaled values, in the engine's order.
  double grid_max_t{1.0};
  double fps{24.0};               // the time axis of the video rows is scaled by 24 / fps
  std::int64_t seed{0};           // recorded in the result only: the noise is staged
  AttentionChoice attention{AttentionChoice::Auto};
  float attention_sparsity{0.0F}; // the Veda schedule's start; 0 = the trained one
  DType activation{DType::BF16};
  // Run the model calls as the engine makes them (TransformerOptions::engine_call_casts): with bfloat16 activations the noisy latents and the
  // noise levels reach the model rounded to bfloat16 and the velocities leave it so. The sampler's own state stays float32. A diagnostic can
  // turn it off (ZETHUS_H3_ENGINE_CASTS=0, from the environment, in the core) to measure what it does; it is the engine's behaviour, so on.
  bool engine_call_casts{true};
  // The sign the sampler multiplies the model's velocity by in the Euler update. The H3 video checkpoints' heads point
  // from the data to the noise (denoised = x + sigma * v, the Zethus convention the video route was verified under);
  // the P-H3 Image release points the other way (denoised = x - sigma * v, the ComfyUI convention its sampler runs),
  // so that family passes -1. Measured against ComfyUI's own model calls: the same numbers, opposite consumed sign.
  float velocity_sign{1.0F};
  // The directory the two output latents are written to: the job's staging directory, where the gateway's post-stage looks for
  // them and cleans up after. Empty: the directory of the staged text file, or of the staged video noise when the core made the text; a job whose text and tape
  // the core made has no file to name a place and is refused when it names none.
  std::filesystem::path output_dir;
  // What the request named, to be held against the staged tape (0 = not checked): the latent grid is ceil(size / size_snap) on each
  // axis, the latent frames video_latent_frames(frames) and the audio latents audio_latent_count(video_frames_aligned(frames), fps).
  std::uint32_t width{0};
  std::uint32_t height{0};
  std::uint32_t size_snap{16};
  std::uint32_t frames{0};
  std::uint32_t frame_step{17};
  std::uint32_t frame_offset{5};
  // A diagnostic, set from the environment by the core (ZETHUS_H3_TAPS, ZETHUS_H3_TAP_BLOCKS) the way ZETHUS_H3_ACTIVATION is: the tensors of
  // the FIRST model call (see TransformerOptions::observe) written to this directory, one single-tensor safetensors file per tap named
  // "<tap>.safetensors", flat (1-D), so a run can be held against the engine's own forward on the same inputs, layer by layer. The hidden
  // state and each block's output are exact bfloat16 values and are written as BF16, the others as float32. `tap_blocks` names the blocks
  // whose output is written (empty = every one, which downloads the whole stream: a long call). Empty `tap_dir`: nothing is written.
  std::filesystem::path tap_dir;
  std::vector<std::uint32_t> tap_blocks;
};

struct PipelineCallbacks {
  std::function<void(const char* phase)> phase;  // "cold_load", "text_encode", "denoise", "export", "end_to_end"
  std::function<void(std::uint32_t step, std::uint32_t total, std::uint32_t pass_no, double step_seconds)> step;  // step is 1-based
  std::function<void(double dedicated_mb)> vram;  // device memory in use, sampled at phase boundaries and after every step
  std::function<bool()> cancelled;                // asked before every block of every step and between phases
};

// The phase timings of the run, milliseconds. text_encode is the job's setup (the condition rows, the text refiner and the embeddings
// of the keyframes); export is the two latent files.
struct PipelineTimings {
  double cold_load_ms{0.0};
  double text_encode_ms{0.0};
  double denoise_ms{0.0};
  double export_ms{0.0};
  double total_ms{0.0};
  // Summed over the steps: where the denoise went (see StepTimings).
  double embed_s{0.0};
  double decode_s{0.0};
  double compute_s{0.0};
  double head_s{0.0};
  // Layers of the streamed blocks, summed over the steps, by where their weights were decoded (see StepTimings).
  std::uint64_t device_decoded_layers{0};
  std::uint64_t host_decoded_layers{0};

  double prestage_ms() const noexcept { return cold_load_ms + text_encode_ms; }
  double component_sum_ms() const noexcept { return prestage_ms() + denoise_ms + export_ms; }
};

// What a finished job records about a latent file it left behind.
struct LatentFacts {
  std::filesystem::path path;
  std::string tensor;                     // "video_latent" | "audio_latent"
  std::vector<std::uint64_t> shape;
  std::string sha256;                     // of the tensor's float32 bytes, lower-case hex
  std::uint64_t bytes{0};                 // of the tensor
  bool finite{true};
  double abs_max{0.0};
  double mean{0.0};
  double std{0.0};
};

struct PipelineResult {
  LatentFacts video;
  LatentFacts audio;
  // Populated when PipelineJob::export_latents is false: [24, frames, height, width] and [32, 2, latents] float32, in that order.
  std::vector<float> video_latent;
  std::vector<float> audio_latent;
  PipelineTimings timings;
  std::vector<double> step_seconds;       // the wall time of each model call, in order
  double vram_dedicated_peak_mb{0.0};     // total minus free device memory, the peak the run sampled
  std::uint32_t steps{0};                 // the model calls made (the schedule's length, after unique_consecutive)
  double grid_max_t{1.0};                 // the scale the schedules and the initial noise carried (FastH3: 0.999)
  std::uint32_t pdd_plans{0};             // the PDD plans the steps were run with, per stream (0 for a model with no PDD heads)
  AttentionChoice attention{AttentionChoice::Flash};  // what ran: Flash, Veda, Vsa or Dense, never Auto
  std::string attention_note;             // why an `auto` request did not run the sparse module (empty when it did, or was not auto)
  double attention_budget_tiles{0.0};     // the sparse module's budget for the grid, as advised for an `auto` request (0 when not asked)
  std::string kernel;                     // "flash" | "veda" | "vsa" | "sdpa": the operation family the attention ran
  std::uint32_t text_tokens{0};
  std::uint32_t packed_tokens{0};         // the sequence every block attended over
  std::uint32_t latent_frames{0};
  std::uint32_t latent_height{0};
  std::uint32_t latent_width{0};
  std::uint32_t audio_latents{0};
  std::uint32_t keyframes{0};
  double tau_start{0.0};                  // the sparse module's tau schedule start, when one ran (0 otherwise; Veda takes no tau)
  std::string attention_report;           // the sparse module's own account of the job (a JSON object), empty when there is none
};

class H3PipelineRunner {
 public:
  // Over a weight source the caller owns (the tests' synthetic models, a checkpoint the caller opened).
  H3PipelineRunner(host::Context& context, const TransformerDims& dims, TransformerWeights& weights,
                   SparseAttentionFactory sparse = {}, BlockOptions block = {});
  // Opens the transformer checkpoint (a safetensors file in the ConvRot layout) and owns it for the runner's lifetime.
  static Result<H3PipelineRunner> from_checkpoint(host::Context& context, const TransformerDims& dims,
                                                  const std::filesystem::path& transformer, SparseAttentionFactory sparse = {},
                                                  BlockOptions block = {});

  H3PipelineRunner(H3PipelineRunner&&) noexcept;
  H3PipelineRunner(const H3PipelineRunner&) = delete;
  H3PipelineRunner& operator=(const H3PipelineRunner&) = delete;
  H3PipelineRunner& operator=(H3PipelineRunner&&) = delete;
  ~H3PipelineRunner();

  // True when this runner can run the sparse attention (a factory was given).
  bool has_sparse_attention() const noexcept;

  Result<PipelineResult> run(const PipelineJob& job, const PipelineCallbacks& callbacks);

 private:
  struct Owned;
  H3PipelineRunner(host::Context& context, const TransformerDims& dims, TransformerWeights* weights, std::unique_ptr<Owned> owned,
                   SparseAttentionFactory sparse, BlockOptions block);

  // Z-819 O1: the checkpoint each run's mapping comes from; the mapping itself is released at every run's denoise -> export
  // boundary and re-opened here from this path at the next run (the runner is reusable; the mapping is per-run).
  std::optional<std::filesystem::path> transformer_path_;

  host::Context* context_;
  TransformerDims dims_;
  TransformerWeights* weights_;
  std::unique_ptr<Owned> owned_;
  SparseAttentionFactory sparse_;
  BlockOptions block_;
};

}  // namespace zethus::h3
