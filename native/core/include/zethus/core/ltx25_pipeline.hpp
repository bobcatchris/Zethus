// The LTX 2.5 distilled pipeline as one native run: what the engine's DistilledPipeline does for a
// two-stage job (ltx_pipelines/distilled.py), composed from the family's native components. The
// composition is stated as data in native/core/ltx25_pipeline_plan.json; this file is its
// execution. In the order it runs:
//
//   text     the staged hidden states (the gateway's text encoder ran already; the states arrive as a
//            file) go through the feature projection and the embeddings connector of each stream
//            (ltx25_text.hpp): a video context of width 4096 and an audio context of 2048
//   stage 1  a joint ancestral pass over the manifest's stage-1 sigmas at half resolution: 8 steps,
//            one joint transformer forward each, video and audio noises drawn video first from one
//            generator seeded with the job seed, the ancestral draws from one seeded seed + 10000
//   upsample the stage-1 video latent is un-normalised with the video encoder's per-channel
//            statistics, run through the spatial LatentUpsampler and normalised back, all per latent
//            channel (the pipeline's upsample_video wrapper)
//   stage 2  a joint Euler pass over the stage-2 sigmas at full resolution: the upsampled latent
//            re-noised at 0.85, the stage-1 audio latent carried over and re-noised at 0.85
//   decode   the video VAE decoder to pixels, the audio VAE decoder to a mel spectrogram, the
//            vocoder to a 48 kHz stereo waveform
//   export   ffmpeg muxes H.264 (yuv420p) and AAC with +faststart to the job's output file; the two raw streams it reads (frames.rgb24 and
//            audio.s16le in the job's work_dir) are deleted once it has succeeded, unless ZETHUS_KEEP_JOB_FRAMES=1 (Z-334)
//
// At guide 1.0 there is no CFG: the negative prompt is never read and every step is one joint
// forward. Noise comes from the runner's own seeded generator (splitmix64, Box-Muller); it does not
// reproduce the engine's device generator stream, so the run is statistically, not bitwise, the
// engine's. Everything the runner can refuse (a guide it does not define, a staged tensor that is
// not the contract, a missing component) is refused before the work it invalidates. Not thread safe;
// one run at a time, as the job engine runs them.
#pragma once

#include "zethus/core/vram_tier.hpp"  // Z-820 O4: the door's default ceiling and the tier table

#include <chrono>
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
#include "zethus/core/ltx25_adapters.hpp"
#include "zethus/core/ltx25_audio_vae.hpp"
#include "zethus/core/ltx25_gemma.hpp"
#include "zethus/core/ltx25_joint.hpp"
#include "zethus/core/ltx25_joint_sampler.hpp"
#include "zethus/core/ltx25_text.hpp"
#include "zethus/core/sliding_window.hpp"  // Z-384: the long-clip sliding window partition, the seam blend and its metric
#include "zethus/core/ltx25_upscaler.hpp"
#include "zethus/core/ltx25_video_vae.hpp"
#include "zethus/core/ltx25_vocoder.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::ltx25 {

// The shape of every component of one run. Default construction is the family's production shape;
// a test shrinks the fields it exercises.
struct PipelineDims {
  JointDims joint;
  ProjectionDims video_projection = video_projection_dims();
  ProjectionDims audio_projection = audio_projection_dims();
  ConnectorDims video_connector = video_connector_dims();
  ConnectorDims audio_connector = audio_connector_dims();
  VideoDecoderPlan video_decoder = ltx25_video_decoder_plan();
  AudioDecoderPlan audio_decoder = ltx25_audio_decoder_plan();
  VocoderDims vocoder = ltx25_vocoder_dims();
  LatentUpscalerDims upscaler = ltx25_spatial_upscaler_dims();
};

// Where one run's weights come from: one source per component, plus the text projection's file (its
// two layers are decoded inside the text phase and dropped after it) and the video encoder's
// per-channel statistics of the upsample wrapper. Every pointer must outlive the run.
struct PipelineWeights {
  JointModelWeightSource* joint{nullptr};
  const SafetensorsFile* text_projection_file{nullptr};
  ConnectorWeightSource* video_connector{nullptr};
  ConnectorWeightSource* audio_connector{nullptr};
  UpscalerWeightSource* upscaler{nullptr};
  VaeWeightSource* video_vae{nullptr};
  VaeWeightSource* audio_vae{nullptr};
  VocoderWeightSource* vocoder{nullptr};
  std::span<const float> encoder_std;   // [latent channels] of the upsample wrapper
  std::span<const float> encoder_mean;
};

// The staged text of one job, canonicalised: the hidden states [tokens, 3840, 49] with the layer
// index fastest, the mask [tokens] (0 padded, 1 real), the token count already padded at the front
// to the engine's fixed text length. Produced by read_staged_text().
struct StagedText {
  std::uint32_t tokens{0};        // after padding: the engine's fixed length (1024), a multiple of 128
  std::uint32_t real_tokens{0};   // the staged count before padding
  std::vector<float> hidden;      // [tokens, 3840, 49]
  std::vector<std::uint8_t> mask; // [tokens]
  float abs_max{0.0F};            // the largest magnitude among the hidden states (all of them finite)
};

// Reads the file a job's text_hidden_states reference names and canonicalises it. The contract: a
// tensor "hidden_states", float32, whose extents are an unambiguous permutation of (tokens,
// source_dim, layers), with one optional leading batch axis of extent 1 (the engine's own
// [1, tokens, source_dim, layers] stack is accepted as staged); an optional "attention_mask"
// ([tokens] or [1, tokens], values 0 or 1).
//
// The engine's tokenizer left-pads every prompt to a fixed length and truncates beyond it, and the
// connector's learned registers fill the padded rows, so the number of context tokens the
// transformer attends over is that fixed length, not the prompt's. padded_tokens is that length
// (1024 for this family); a shorter staged tensor is padded at the front with zero rows (mask 0) to
// it, so a stager may send either the full padded states or only the prompt's rows and the
// conditioning is the same. A staged tensor longer than it is refused. A mask is required when the
// staged tensor already has the full length (its trailing rows are padding and only the mask says
// which); with fewer rows an absent mask means every staged row is real. padded_tokens 0 disables
// the fixed length and pads only up to a multiple of register_period (the connector's), which is
// what the tiny-dimension tests use. The defaults are the production projection's (ProjectionDims),
// the connector's register count and the tokenizer's length.
//
// A staged state that is not finite (NaN or an infinity) is refused, not carried: a text stager is
// another process, and one bad value would reach every token through attention and leave a picture
// that looks like a model failure. The refusal names how many values were bad.
inline constexpr std::uint32_t kTextSourceDim = 3840;     // the feature extractor's embedding width
inline constexpr std::uint32_t kTextLayers = 49;           // the embedding output plus 48 layers
inline constexpr std::uint32_t kTextFixedTokens = 1024;    // the engine tokenizer's fixed length
Result<StagedText> read_staged_text(const std::filesystem::path& path, std::uint32_t source_dim = kTextSourceDim,
                                    std::uint32_t layers = kTextLayers, std::uint32_t register_period = 128,
                                    std::uint32_t padded_tokens = kTextFixedTokens);

// The same canonical form, made from the hidden states the core's own text encoder (ltx25_gemma.hpp) produced instead of from a
// staged file: `states` is [tokens, source_dim, layers] with the layer index fastest, as Ltx25Gemma::run returns it, and every one
// of its rows is a real token (the encoder ran the prompt's rows only). The result is what read_staged_text makes of a file that
// holds the same rows without a mask: padded at the front to the fixed length with zero rows, mask 0 there and 1 on the prompt's
// rows. A state that is not finite is refused here as well (it names the count): an encoder that produced one is wrong, and one bad
// value would reach every token through attention.
Result<StagedText> staged_text_from_states(std::span<const float> states, std::uint32_t tokens, std::uint32_t source_dim = kTextSourceDim,
                                           std::uint32_t layers = kTextLayers, std::uint32_t register_period = 128,
                                           std::uint32_t padded_tokens = kTextFixedTokens);

// The text stage of a job the core encodes itself (IPC 1.4), as one call: the Gemma 4 encoder of `encoder_file` (the family's text_encoder
// component) is opened and made on `context` in bfloat16, run over the prompt's token ids (<bos> and the prompt's tokens, 1 to kGemmaMaxTokens of
// them), and its 49 states are put in the staged form. The encoder's device memory is given back before this returns, on every way out, so the
// transformer that follows finds the device as it was. `cancelled` is asked between layers (a true ends the call with Errc::Cancelled). This is the
// function the core's job engine runs, the real-checkpoint test judges and the direct-drive harness conditions its references on: one code path.
// `keep_states` keeps the encoder's own [tokens, hidden, states] floats in `run` (a test reads them per state); otherwise they are dropped as soon
// as the staged form holds them (a full prompt's are 0.8 GB).
struct EncodedText {
  StagedText staged;
  GemmaResult run;             // the encoder's timings and, with keep_states, its states; the stages list is empty
  double made_seconds{0.0};    // opening the checkpoint and making the encoder
  double seconds{0.0};         // the whole call
};
Result<EncodedText> encode_text_from_ids(host::Context& context, const std::filesystem::path& encoder_file, std::span<const std::int32_t> ids,
                                         const std::function<bool()>& cancelled = {}, bool keep_states = false);

// SHA-256 (lower-case hex) of the ids as the IPC carries them, int32 little endian, so that a gateway's receipt, the core's and a direct-drive run's
// can say they were given the same prompt without carrying it.
std::string text_token_ids_digest(std::span<const std::int32_t> ids);

// The token positions of one stage, as the engine's patchifiers form them (patch size 1):
// video [3, tokens, 2] over the latent grid (frames, height, width of the latent), audio [1, tokens,
// 2]. fps divides the video time axis; the audio timings are seconds.
std::vector<float> video_token_positions(std::uint32_t frames, std::uint32_t height, std::uint32_t width, double fps);
// The same for a video stream that carries keyframes (KeyframeCondition): after the clip's own tokens, each keyframe's one latent frame of height * width
// tokens, in the order given, at the pixel frame it names. A keyframe's time axis is its pixel frame plus the latent frame's 8 pixel frames, with no causal
// shortening (the engine's VideoConditionByKeyframeIndex: get_pixel_coords with causal_fix off for any frame but 0, the pixel frame added, then / fps); its
// height and width axes are the grid's as the clip's own. With no keyframe this is the function above, bit for bit.
std::vector<float> video_token_positions(std::uint32_t frames, std::uint32_t height, std::uint32_t width, double fps,
                                         std::span<const std::uint32_t> keyframe_pixel_frames);
std::vector<float> audio_token_positions(std::uint32_t frames);

// The runner's noise source: splitmix64 with a Box-Muller transform, float32. One stream per
// generator; the pipeline runs two (the job seed, and seed + 10000 for the ancestral draws), each
// drawn in the engine's order.
class PipelineRng {
 public:
  explicit PipelineRng(std::uint64_t seed) : state_(seed) {}
  void fill_gaussian(std::span<float> out);

 private:
  std::uint64_t next_u64();
  std::uint64_t state_;
  float spare_{0.0F};
  bool has_spare_{false};
};

// A picture the clip is held at (image conditioning: the engine's VideoConditionByLatentIndex). The encoder's latent of the picture REPLACES the
// video tokens of one latent frame in each stage, at that stage's size, and those tokens are held at it: their denoise mask is 1 - strength, so
// strength 1 holds them at the picture through the whole denoise (their timestep in the transformer is 0 and the sampler puts the picture back after
// every step, bit for bit), and a smaller strength lets them follow the denoise part of the way. Stage 2 conditions the upsampled stage-1 latent
// afresh with the picture at the full size (the engine does the same: the held frame is the picture, not an upsample of stage 1's).
//
// The latents are the video encoder's, normalised the way the engine's load_image_conditioning leaves them, made by the caller: the core reads no
// pictures. Each is the tokens of ONE latent frame, token-major, [grid height * grid width, channels] row-major (token (y * width + x), channel
// fastest), which is the encoder's [channels, 1, height, width] as the patchifier orders it. The spans must outlive the run.
struct FrameCondition {
  std::uint32_t latent_frame{0};   // the latent frame the picture replaces; 0 is the first frame of the clip
  double strength{1.0};            // in [0, 1]; the denoise mask is the float32 of 1.0 - strength, as the engine's (a Python float into a float32 tensor)
  std::span<const float> stage_1;  // the picture at the stage-1 grid (the job's latent grid halved in height and width)
  std::span<const float> stage_2;  // the picture at the stage-2 grid (the job's latent grid, job_latent_extent)
};

// The latents of a picture as the gateway stages them for a job (GenerateSpec::first_frame_latent): a safetensors file of two float32 tensors, the video
// encoder's latent of the picture as the engine's load_image_conditioning leaves it (the picture resized and centre-cropped to the stage's pixel size,
// scaled to [-1, 1], encoded and normalised by the encoder's statistics), one for each stage's grid:
//   "stage_1"  [1, channels, 1, height / 2, width / 2]
//   "stage_2"  [1, channels, 1, height, width]
// where height x width is the job's latent grid (job_latent_extent) and the leading axis of 1 may be left out. They are read into the token-major
// [grid height * grid width, channels] a FrameCondition takes. Whatever does not fit is refused by name.
struct StagedPicture {
  std::vector<float> stage_1;
  std::vector<float> stage_2;
};
Result<StagedPicture> read_staged_picture(const std::filesystem::path& path, std::uint32_t channels, std::uint32_t height, std::uint32_t width);

// The condition that holds the first frame of the clip at a staged picture, at the strength the job names: a denoising_strength of 0 is the generate spec's
// "not set", which is the engine's default of 1 (held through the whole denoise). The spans point into `picture`, which must outlive the run.
FrameCondition first_frame_condition(const StagedPicture& picture, double denoising_strength);

// Whether the pictures fit a job: the frames named exist and each is named once, the strengths are in [0, 1], and each picture's latent has the
// values of its stage's grid (`height` x `width` is the stage-2 grid, the job's latent grid; the stage-1 grid is half of it), all finite. The pipeline
// asks it before anything is made; the IPC layer asks it at the door. An empty list is a job with no picture.
Status check_frame_conditions(std::span<const FrameCondition> conditions, std::uint32_t latent_frames, std::uint32_t height, std::uint32_t width,
                              std::uint32_t channels);

// A picture the clip is GUIDED by at one pixel frame (the engine's VideoConditionByKeyframeIndex, which is how it takes the last picture of a clip; the first
// picture is a FrameCondition, which replaces a frame of the clip, and this does not). The picture's latent is not put in place of anything: it is EXTRA
// tokens, one latent frame's worth (grid height * grid width) appended to the video stream after the clip's own, in each stage at that stage's size, and
// the stage cuts them away from its result, so what a stage hands on is the clip's own tokens. The extra tokens carry the picture's latent, their rope
// positions say where in the clip's time they sit (video_token_positions with keyframes), their denoise mask is 1 - strength, rounded to bfloat16 as the engine's is (strength 1 holds them at the
// picture through the whole denoise: their timestep in the transformer is 0 and the sampler puts the picture back after every step), and every other token
// can attend to them and they to every other, which is what makes the clip lead to the picture. Stage 2 appends them afresh at the full size, as the engine
// applies its guiding images to both stages.
//
// The latents are the same as a FrameCondition's, made by the caller: the encoder's, normalised the way load_image_conditioning leaves them (for the end
// picture with no resampling filter named, where the first picture's is lanczos), one latent frame each, token-major [grid height * grid width, channels].
struct KeyframeCondition {
  std::uint32_t pixel_frame{0};    // the pixel frame the guide sits at: the clip's last frame is frames - 1
  double strength{1.0};            // in [0, 1]; the denoise mask is 1.0 - strength rounded to bfloat16, the dtype of the engine's guide latents (a replaced frame's is float32)
  std::span<const float> stage_1;  // the picture at the stage-1 grid (the job's latent grid halved in height and width)
  std::span<const float> stage_2;  // the picture at the stage-2 grid (the job's latent grid, job_latent_extent)
};

// The guide that holds the last frame of the clip (pixel frame `frames` - 1, the engine's output_frame_num - 1) at a staged picture, at the strength the job
// names: a denoising_strength of 0 is the generate spec's "not set", which is the engine's default of 1. The spans point into `picture`, which must outlive
// the run.
KeyframeCondition last_frame_condition(const StagedPicture& picture, std::uint32_t frames, double denoising_strength);

// Whether the guides fit a job of `frames` output frames: each sits at a frame the clip has, no two at one frame, the strengths are in [0, 1], and each
// picture's latent has the values of its stage's grid (as check_frame_conditions), all finite. An empty list is a job with none.
Status check_keyframe_conditions(std::span<const KeyframeCondition> keyframes, std::uint32_t frames, std::uint32_t height, std::uint32_t width,
                                 std::uint32_t channels);

// A stage's video stream under the job's pictures and guides, as the engine forms it (state_with_conditionings): `clean` is the stage's clean latent (`base`,
// the clip's own tokens: none for the first stage, which is zeros) with each picture's tokens put in place of its latent frame's, followed by each guide's
// tokens, and `mask` is 1 for every token of the clip but 1 - strength at a picture's and a guide's. `tokens` is the stream's length: the clip's own, then the
// guides'. Both vectors are empty for a job with no picture and no guide, so that the stage is what it was before pictures existed: the caller then passes
// no mask, no clean latent and no token scale to the sampler and the model.
struct ConditionedVideo {
  std::vector<float> clean;  // [tokens, channels]
  std::vector<float> mask;   // [tokens]
  std::uint32_t tokens{0};
  bool held() const noexcept { return !mask.empty(); }
};
// `own_tokens` are the clip's (latent frames * grid), `frame_tokens` one latent frame's (grid height * grid width at this stage).
ConditionedVideo condition_video(std::span<const FrameCondition> pictures, std::span<const KeyframeCondition> keyframes, bool second_stage,
                                 std::span<const float> base, std::uint32_t own_tokens, std::uint32_t frame_tokens, std::uint32_t channels);

// The pictures a job carries, read from the staged files the gateway's video encoder wrote and made into the conditions the pipeline takes: the first frame's
// (a FrameCondition, held at latent frame 0) and the last frame's (a KeyframeCondition, a guide at pixel frame frames - 1), each at the job's
// denoising_strength (0 is "not set": 1), each judged against the job's grid before anything is made. The conditions' spans point into `first` and `last`,
// so this is moved, never copied (a copy would leave the spans pointing into the original), and it must outlive the run.
struct JobPictures {
  JobPictures() = default;
  JobPictures(JobPictures&&) noexcept = default;
  JobPictures& operator=(JobPictures&&) noexcept = default;
  JobPictures(const JobPictures&) = delete;
  JobPictures& operator=(const JobPictures&) = delete;
  std::optional<StagedPicture> first;
  std::optional<StagedPicture> last;
  std::vector<FrameCondition> conditions;
  std::vector<KeyframeCondition> keyframes;
};
// `width` x `height` are the job's output pixels and `frames` its output frames (the grid is job_latent_extent of them); a picture's path is nullopt for a job
// without it. What is wrong with a file or a picture comes back as "the staged first frame: ..." or "the staged last frame: ..." with the reason after it.
Result<JobPictures> read_job_pictures(const std::optional<std::filesystem::path>& first_frame_latent, const std::optional<std::filesystem::path>& end_frame_latent,
                                      std::uint32_t width, std::uint32_t height, std::uint32_t frames, std::uint32_t channels, double denoising_strength);

// The same conditions made from pictures a caller already holds as latents (the core's own picture stage encodes them, ltx25_picture_stage.hpp, instead of reading a
// file the gateway's encoder wrote): the pictures are judged and made into the first frame's FrameCondition and the last frame's KeyframeCondition exactly as
// read_job_pictures does after its reads. `first_label` and `last_label` head the reason of a refusal ("the staged first frame" for a file, "the first frame's
// picture" for an encode).
Result<JobPictures> make_job_pictures(std::optional<StagedPicture> first, std::optional<StagedPicture> last, std::uint32_t width, std::uint32_t height, std::uint32_t frames,
                                      std::uint32_t channels, double denoising_strength, std::string_view first_label = "the first frame's picture",
                                      std::string_view last_label = "the last frame's picture");

// One job of the family, resolved by the caller (the IPC layer fills it from the generate spec and
// the manifest; it is validated there). The sigma spans are the manifest's locked schedules.
struct PipelineJob {
  std::uint32_t width{0};   // output pixels
  std::uint32_t height{0};
  std::uint32_t frames{0};  // output frames, 8k + 1
  double fps{24.0};
  std::int64_t seed{0};
  std::span<const float> stage_1_sigmas;
  std::span<const float> stage_2_sigmas;
  const StagedText* text{nullptr};
  const StagedText* negative_text{nullptr};
  float cfg{1.0f};
  float denoising_strength{1.0f};
  std::optional<std::filesystem::path> base_image_latent;
  DType activation{DType::BF16};
  std::filesystem::path work_dir;     // the latent frames of this job, and the mux's two input streams until the mux has succeeded (Z-334: ZETHUS_KEEP_JOB_FRAMES=1 keeps them)
  std::filesystem::path output_file;  // the mux's destination
  std::string ffmpeg{"ffmpeg"};       // the mux program, by path or name
  // Z-350: the longest the mux may run before ffmpeg is stopped and the job ends LimitExceeded. 0: derived from the size of the two raw streams it
  // reads (mux_time_limit); a test sets it short.
  std::chrono::milliseconds mux_limit{0};
  // The job's adapters (ltx25_adapters.hpp), or none. The transformer's layers carry them as low-rank branches beside their own weights for the
  // whole job, both passes; nothing of the checkpoint's weights is changed. Must outlive the run.
  const AdapterProvider* adapters{nullptr};
  // The device memory, in MB, the transformer may spend on keeping its first blocks' weights resident between the passes of the job (the resident
  // bank, BlockOptions::resident_bank_bytes; the SETTINGS command's resident_budget_mb). 0: none, every pass streams every block. The bank is given
  // back before the decode.
  std::uint32_t resident_budget_mb{0};
  // The attention the blocks run, the family manifest's attention_modes name the values: "auto" takes the qualified composition (SDPA), "flash"
  // the fused kernel (an F32 activation or a backend the probe refuses makes the block, and so the job, an error). The family's stage latents
  // are anchored byte-identical to the composition, so only an explicit "flash" runs it.
  std::string attention{"auto"};

  // The pictures the clip is held at (FrameCondition), or none: no picture is the run it was before this field, bit for bit. The video stream
  // only; the audio is never conditioned. Must outlive the run.
  std::vector<FrameCondition> conditions;
  // The guides the clip is given (KeyframeCondition): extra video tokens after the clip's own, in both stages, cut away from each stage's result. Video stream
  // only. Must outlive the run. No guide is the run it was before this field, bit for bit.
  std::vector<KeyframeCondition> keyframes;
};

// What the plugin holds on the device at one moment of a run (Z-268): the plugin's own count of the device memory it was asked for (ABI 1.16,
// Context::device_memory; no vendor call, no wait). It is read where the run already stops to say what it is doing, so that each sample can be set
// against what the driver says the process holds, dedicated and shared, at the same moment: the two sides of one question, whether everything the
// core asked the device for sits in the card's own memory.
struct DeviceMemorySample {
  double t_s{0.0};        // since the run began
  const char* phase{""};  // the phase the run was in: one of the plan's labels (a string literal), or "setup" before the first
  std::uint32_t step{0};  // the denoise steps done so far over both passes: 0 before the denoise, the total after it
  double live_mb{0.0};    // held now, in the sizes the plugin asked the vendor runtime for
  double peak_mb{0.0};    // the most it has held since the context was created
};

// What leaving run() cost (Z-267). The job's transformer is a local of run(), so on every way out (a completion, a cancel, a failure) its device
// buffers are given back before run() returns, which is before a caller can say that the job ended. Measured in place, around that one destructor,
// from the host wrapper's own books of what it allocated.
struct PipelineExit {
  double model_free_ms{0.0};     // the destructor's wall time
  std::uint64_t model_frees{0};  // the releases it made
  double model_freed_mb{0.0};    // the bytes those releases returned
};

// What the runner reports as it goes; the IPC layer maps these to the wire events.
struct PipelineCallbacks {
  std::function<void(const char* phase)> phase;  // one of the seven phase labels of the plan
  std::function<void(std::uint32_t step, std::uint32_t total, std::uint32_t pass_no, double step_seconds)> step;
  std::function<void(const std::filesystem::path& latent_file, std::uint32_t after_step)> latent_frame;
  std::function<void(double dedicated_mb)> vram;  // device memory in use, sampled at phase boundaries
  std::function<bool()> cancelled;  // asked before every step and between phases
  // Read-only instruments (Z-267, Z-268): nothing the run does depends on them, and a run without them is the same run.
  std::function<void(const DeviceMemorySample&)> device_memory;  // at every phase boundary and after every denoise step, when the plugin counts
  std::function<void(const PipelineExit&)> exit;                  // once, as run() returns, after the job's transformer has been freed
};

// The phase timings of the run, milliseconds. prestage is cold load plus text encode; audio_vae
// covers the audio VAE decode and the vocoder; total is the run's own wall clock.
struct PipelineTimings {
  double cold_load_ms{0.0};
  double text_encode_ms{0.0};
  double denoise_ms{0.0};
  double vae_decode_ms{0.0};
  double audio_vocoder_ms{0.0};
  double export_ms{0.0};
  double total_ms{0.0};

  double prestage_ms() const noexcept { return cold_load_ms + text_encode_ms; }
  // The component phases the timing contract sums: they must not exceed total_ms.
  double component_sum_ms() const noexcept {
    return prestage_ms() + denoise_ms + vae_decode_ms + audio_vocoder_ms + export_ms;
  }
};

// Z-371: what the video decode did, for the log and the finished event: whole, or cut along which axes into how many tiles. No receipt or session log named the tiling a clip
// decoded with, so the next composition question (where the seams are) needed a code read. A tile size is in latent units (a latent frame is 8 video frames, the first
// standing alone; a latent row or column is 32 pixels); 0 on an axis means that axis is not cut. Everything here is read back from the choice the decode acted on.
struct DecodeTilingFacts {
  bool tiled{false};                        // false: the decode was one piece
  std::uint32_t latent_frames{0};           // the latent extent decoded
  std::uint32_t latent_height{0};
  std::uint32_t latent_width{0};
  std::uint32_t tile_frames{0};
  std::uint32_t overlap_frames{0};
  std::uint32_t tile_rows{0};
  std::uint32_t overlap_rows{0};
  std::uint32_t tile_cols{0};
  std::uint32_t overlap_cols{0};
  std::uint32_t tiles{0};                   // how many tiles (1 for a decode in one piece)
  std::uint64_t whole_peak_elements{0};     // the decoder plan's peak for the whole extent (0: not computed, the tiling gate was off)
  std::uint64_t tile_peak_elements{0};      // the largest tile's peak (0 for a decode in one piece)
  std::uint64_t free_bytes{0};              // M1-044: what the card had free when the decode was planned, the decoder's weights on it (0: not read)
  std::uint64_t limit_bytes{0};             // M1-044: the bound the plan was held to (decode_peak_limit_bytes of that reading; 0: the tiling gate was off)
};

// The facts of the choice the decode acted on, for this latent extent.
DecodeTilingFacts describe_decode_tiling(const DecodeChoice& choice, VideoExtent latent);
// The axes cut, in the order frames, height, width, joined by '+': "frames", "width", "frames+width", or "none" for a decode in one piece.
std::string decode_tiling_axes(const DecodeTilingFacts& facts);
// The object the finished event carries as "decode_tiling" (JSON text): tiled, axis (as decode_tiling_axes), tile_size and overlap (the first cut axis's, in latent units, 0 and 0
// for none), count, the three per-axis tile and overlap sizes, the latent extent and the two peaks. One key for each fact, and always all of them.
std::string decode_tiling_json(const DecodeTilingFacts& facts);
// The one log line for the session log, without the job id: "decode_tiling axis=frames tile=46 overlap=2 tiles=3 latent=91x16x26 (frames x rows x columns) ...".
std::string decode_tiling_line(const DecodeTilingFacts& facts);

struct PipelineResult {
  std::filesystem::path output_file;
  std::uint64_t file_size_bytes{0};
  // Z-334: the bytes of the mux's two input streams (frames.rgb24 and audio.s16le) the run deleted once the mux had succeeded: 0 when ZETHUS_KEEP_JOB_FRAMES=1 kept
  // them, or when a file could not be removed (it is not counted and stays where it is).
  std::uint64_t raw_streams_freed_bytes{0};
  std::uint32_t frames_out{0};
  std::uint32_t width_out{0};
  std::uint32_t height_out{0};
  std::uint32_t audio_samples{0};  // per channel, at the vocoder's output rate
  DecodeTilingFacts decode_tiling;  // Z-371: how the video decode was cut (or not)
  PipelineTimings timings;
  double vram_dedicated_peak_mb{0.0};  // total minus free device memory, the peak the run sampled
  std::vector<std::filesystem::path> latent_frames;
  // The resident block bank (PipelineJob::resident_budget_mb): the budget the job ran with, how many of the transformer's blocks it held on the
  // device at the most, and the device memory those blocks were (all 0 when no bank was kept).
  std::uint32_t resident_budget_mb{0};
  std::uint32_t blocks_resident{0};
  double vram_resident_blocks_mb{0.0};
  // Z-384: how the run partitioned a long clip into overlapping sliding windows (or did not: a clip
  // within the single-pass limit records one window and no seam), with the worst seam's rel_l2.
  SlidingWindowFacts sliding_window;
  // The attention the denoise ran: "sdpa" (the composition, what "auto" resolves to) or "flash".
  std::string attention_ran;
};

// What a finished job records about a latent file it left behind, so that two runs can be held
// against each other from their results alone: the digest and size of the whole file, and the
// extents of its one tensor. The digest is the regression anchor of the native reference
// (byte-identical stage latents across runs); it is taken from the file as it lies on disk.
struct LatentFileFacts {
  std::string name;                  // "stage1", "stage2": the file's stem without its "latent_" prefix
  std::filesystem::path path;
  std::string sha256;                // of the whole file, lower-case hex
  std::uint64_t bytes{0};
  std::vector<std::uint64_t> shape;  // [channels, frames, height, width]
};
Result<LatentFileFacts> latent_file_facts(const std::filesystem::path& path);

// The latent a job of this output size and frame count hands the video decoder: the size is rounded up to a multiple of 64 on both axes
// (the run does the same and writes the rounded size), a latent position is 32 pixels wide and high, and a latent frame is 8 frames with the
// first standing alone. The run takes its latent extent from here, so a request judged by it and the run it becomes cannot disagree.
VideoExtent job_latent_extent(std::uint32_t width, std::uint32_t height, std::uint32_t frames);

// Whether the video decoder can hold a job of this size, judged from the request alone: the geometry check the decode itself makes first
// (check_decode_geometry), made at the door instead of after the whole denoise. LimitExceeded names the size and the tensor that does not fit;
// nothing is read and no device is touched. `frames` is the frame count the job runs with (not 0).
Status check_decode_fits(std::uint32_t width, std::uint32_t height, std::uint32_t frames,
                         std::uint64_t tile_peak_bytes = kDecodeTilePeakStandingBytes);

// M1-044: the bound (the chooser's unit: bytes of the largest tensor at four bytes an element) a decode is planned against when the card has `free_bytes`
// free with the decoder's weights already on it: the room the card has for the decode's working set (about three of the largest tensors, two bytes an
// element, less a reserve), never above the ceiling the plan was drawn on. 0 free bytes means the card could not be read and gives that ceiling.
std::uint64_t decode_peak_limit_bytes(std::uint64_t free_bytes);

// Z-350: how long the mux of two raw streams of this many bytes may run before it counts as wedged, not slow: 30 s and the streams at 5 MiB/s, held between
// 60 s and 30 min. The 721-frame clips measured 8 to 14 s for 0.7 to 0.9 GB over 398 receipts (about 65 MB/s), so the bound is about fifteen times the slowest.
std::chrono::milliseconds mux_time_limit(std::uint64_t raw_stream_bytes);

// Runs the mux program (ffmpeg) and waits for it in slices of 50 ms (zethus::detail::wait_in_slices): the job's cancel is asked between slices, and the wait ends at
// `limit` (0: no bound). A cancel ends it Cancelled and the limit LimitExceeded, and in both the process has been stopped and has given up its files before this returns;
// a program that cannot be started, or exits non-zero, is Io. `cancel` may be null. Public so the wait is tested against a real child.
Status run_mux_program(const std::string& program, const std::vector<std::string>& args, const std::function<bool()>* cancel = nullptr,
                       std::chrono::milliseconds limit = std::chrono::milliseconds{0});

// The family's checkpoint files, one per component, resolved from the manifest by the caller.
struct PipelineFiles {
  std::filesystem::path transformer;
  std::filesystem::path text_projection;
  std::filesystem::path video_connector;
  std::filesystem::path audio_connector;
  std::filesystem::path spatial_upscaler;
  std::filesystem::path video_vae;
  std::filesystem::path audio_vae;
  std::filesystem::path vocoder;
};

class Ltx25PipelineRunner {
 public:
  // From weight sources (a test's, or the checkpoint factory's below). `context` and `weights`
  // outlive the runner.
  Ltx25PipelineRunner(host::Context& context, PipelineDims dims, PipelineWeights weights);

  // From the family's checkpoint files: opens them, binds the checkpoint sources and reads the
  // encoder statistics. The files are held until the runner is destroyed.
  static Result<Ltx25PipelineRunner> from_checkpoints(host::Context& context, PipelineDims dims,
                                                      const struct PipelineFiles& files);

  Ltx25PipelineRunner(Ltx25PipelineRunner&&) noexcept;
  Ltx25PipelineRunner& operator=(Ltx25PipelineRunner&&) = delete;  // the context reference cannot rebind
  Ltx25PipelineRunner(const Ltx25PipelineRunner&) = delete;
  Ltx25PipelineRunner& operator=(const Ltx25PipelineRunner&) = delete;
  ~Ltx25PipelineRunner();

  const PipelineDims& dims() const noexcept { return dims_; }

  // One job. A cancel the callbacks report, and any failure of a component, comes back as an error
  // (Errc::Cancelled for the cancel); nothing is substituted or retried.
  Result<PipelineResult> run(const PipelineJob& job, const PipelineCallbacks& callbacks);

 private:
  struct Owned;
  host::Context& context_;
  PipelineDims dims_;
  PipelineWeights weights_;
  std::unique_ptr<Owned> owned_;  // the checkpoint files and sources, when from_checkpoints made them
  std::optional<PipelineFiles> files_;  // Z-819 O1: the checkpoints a released run re-opens at the next run's start
};



}  // namespace zethus::ltx25
