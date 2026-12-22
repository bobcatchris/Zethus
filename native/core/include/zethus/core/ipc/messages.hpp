// The messages of the gateway <-> core protocol, version 1.7: the C++ mirror of
// backend/app/engine/ipc/proto/zethus_ipc.proto. The field numbers in messages.cpp are that file's, and the
// golden frames in backend/app/engine/ipc/proto/golden_frames.json pin the bytes they produce.
// 1.1 is minor-additive over 1.0: GenerateSpec gained the staged text states, the camera motion and the
// LoRAs (fields 21 to 24); a 1.0 peer ignores them, and only a major mismatch fails the handshake.
// 1.2 is minor-additive over 1.1 in the same way: GenerateSpec gained the staged tensors of the H3 hybrid route (token tags, the
// two noise tapes, the two keyframe latents) and the attention choice (fields 25 to 31), and JobOutcome the two output latents
// (fields 7 and 8).
// 1.3 is minor-additive over 1.2 (Z-175): the adapter descriptor LoraSpec gained the resolved file, the rank and the alpha
// (fields 3 to 5). GenerateSpec.loras stays field 24; a 1.2 peer skips the new inner fields, and a 1.2 frame decodes with them unset.
// 1.4 is minor-additive over 1.3: GenerateSpec gained text_token_ids (field 33), the prompt's token ids for a core that runs the text
// encoder itself (the capability text.gemma4 for the LTX 2.5 families' Gemma 4, text.qwen3vl for the H3 families' Qwen3-VL language model);
// a 1.3 peer skips the field, and a 1.3 frame decodes with it unset.
// 1.5 is minor-additive over 1.4: GenerateSpec gained decode_outputs (field 34), the H3 families' request that the core decode the two final latents itself
// (the capability decode.h3): the clip's raw frames and its waveform come back as two files beside the latents, and the gateway only muxes them. A 1.4 peer
// skips the field and answers with the latents alone, which is how a gateway sees that the core did not decode.
// 1.6 is minor-additive over 1.5: GenerateSpec gained first_picture_rgb and last_picture_rgb (fields 36 and 37), the H3 families' first and last pictures as 8-bit
// pixels at the job's size (the capability pictures.h3): the core draws the noise tape itself, encodes the pictures into latents and shows them to its own text
// encoder with the prompt (text_token_ids, one placeholder per picture), so the job carries no staged text, noise or keyframe files. A 1.5 peer skips the fields.
// 1.7 is minor-additive over 1.6: GenerateSpec gained first_frame_pixels and end_frame_pixels (fields 38 and 39), the LTX families' start and end picture as
// prepared pixels for a core that runs the video VAE encoder itself (the capability ltx.picture_encode); a 1.6 peer skips the fields, and a 1.6 frame decodes
// with them unset. (The AMD lane had these as its own 1.5 with the fields 34 and 35, which the NVIDIA lane's H3 fields held; they moved to 38 and 39.)
// 1.8 is minor-additive over 1.7: GenerateSpec gained negative_token_ids (field 35), the negative prompt's ids for the dit2d stills'
// CFG leg; a 1.7 peer skips the field and runs guide 1.0.
//
// Every message has an encode_* that gives its serialized form and a decode_* that takes untrusted bytes.
// A decode_* fails with Errc::Corrupt on anything that is not a well formed message of that type; it never
// reads past its input and never trusts a length it has not checked.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "zethus/runtime/result.hpp"

namespace zethus::ipc {

inline constexpr std::uint32_t kProtocolMajor = 1;
inline constexpr std::uint32_t kProtocolMinor = 9;  // 1.9: EnhancePromptSpec 7 (thinking_tokens), capability prompt.enhancer.thinking
inline constexpr std::uint32_t kSchemaRevision = 1;
inline constexpr std::string_view kCoreImplementation = "zethus-core";
inline constexpr std::string_view kGatewayImplementation = "zethus-gateway";

// Any text as the bytes the wire carries.
inline std::span<const std::uint8_t> byte_view(std::string_view text) noexcept {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

enum class MessageKind : std::uint32_t { Unspecified = 0, Hello = 1, HelloOk = 2, Command = 3, Event = 4, Reject = 5 };

enum class RejectCode : std::uint32_t {
  Unspecified = 0,
  ProtocolMajorMismatch = 1,
  FrameTooLarge = 2,
  SequenceReplayed = 3,
  PayloadCrcMismatch = 4,
  CapabilityMissing = 5,
  RegionOutOfRange = 6,
  SchemaUnknown = 7,
};

// "PROTOCOL_MAJOR_MISMATCH" ... "SCHEMA_UNKNOWN"; "UNKNOWN" for a code this build does not know.
const char* reject_code_name(std::uint32_t code) noexcept;

// ------------------------------------------------------------------------------------------- envelope

// Every frame is one Envelope. payload_length and payload_crc32 are what the sender wrote; encode_envelope
// ignores them and computes both from `payload`, so a frame this side writes cannot lie about its own body.
struct Envelope {
  std::uint32_t protocol_major{0};
  std::uint32_t protocol_minor{0};
  std::uint32_t kind{0};
  std::uint32_t schema_revision{0};
  std::string request_id;
  std::string job_id;
  std::uint64_t sequence{0};
  std::uint64_t monotonic_ns{0};
  std::uint32_t capability_epoch{0};
  std::uint32_t payload_length{0};
  std::uint32_t payload_crc32{0};
  std::string trace_id;
  std::string parent_span_id;
  std::vector<std::uint8_t> payload;
};

// Structure only. A frame that decodes can still be one to refuse (a bad length, checksum, major version
// or sequence); the channel layer applies those rules.
Result<Envelope> decode_envelope(std::span<const std::uint8_t> bytes);
std::vector<std::uint8_t> encode_envelope(const Envelope& envelope);

// -------------------------------------------------------------------------------------------- handshake

struct Capability {
  std::string key;
  std::string value;
};
using Capabilities = std::vector<Capability>;

// The value of `key`, if it is advertised.
std::optional<std::string_view> find_capability(const Capabilities& capabilities, std::string_view key) noexcept;

struct Hello {
  std::string implementation;
  std::uint32_t major{0};
  std::uint32_t minor{0};
  Capabilities capabilities;
  std::string auth_token;
};

struct HelloOk {
  std::uint32_t major{0};
  std::uint32_t minor{0};
  std::uint32_t capability_epoch{0};
  Capabilities capabilities;
};

struct Reject {
  std::uint32_t code{0};
  std::string detail;
  std::uint64_t offending_sequence{0};
};

std::vector<std::uint8_t> encode_hello(const Hello& message);
Result<Hello> decode_hello(std::span<const std::uint8_t> bytes);
std::vector<std::uint8_t> encode_hello_ok(const HelloOk& message);
Result<HelloOk> decode_hello_ok(std::span<const std::uint8_t> bytes);
std::vector<std::uint8_t> encode_reject(const Reject& message);
Result<Reject> decode_reject(std::span<const std::uint8_t> bytes);

// --------------------------------------------------------------------------------------------- commands

struct SharedRegion {
  std::string region_id;
  std::uint64_t offset{0};
  std::uint64_t length{0};
  std::string media_type;
  std::uint64_t generation{0};
  std::uint32_t crc32{0};  // 0 = unchecked
};

// A conditioning input: inline bytes or a shared-memory window (one of the two), and/or a path the core
// reads itself.
struct PayloadRef {
  std::optional<std::vector<std::uint8_t>> inline_bytes;
  std::optional<SharedRegion> region;
  std::string path;
};

// One adapter (LoRA) the generate asks for: a file in the workspace's LoRA store and its strength. 1.3 adds what the core needs
// to take the adapter in without asking the gateway again; all three are optional on the wire, so a 1.1/1.2 gateway's entry
// (name and strength) decodes with them unset.
struct LoraSpec {
  std::string name;
  double strength{0.0};
  // Every 1.3 member carries an initializer, `path` included: `LoraSpec{"style", 0.8}` is how a 1.2-shaped entry is written, and GCC's
  // -Wextra (-Wmissing-field-initializers) is an error under this project's flags for a member that has none.
  std::string path{};     // 1.3: the absolute file the gateway resolved `name` to; empty = the core resolves `name`
  std::uint32_t rank{0};  // 1.3: the adapter's rank as the gateway read it from the file; 0 = not declared, else 1 to 512
  double alpha{0.0};      // 1.3: the adapter's lora_alpha; 0 = not declared (the file's own alpha, else alpha = rank), else to 1024
  // The engine judges both, and the family's declared ranks, in models/adapters.hpp (check_adapter); this struct only carries them.
};

struct GenerateSpec {
  std::string model_id;
  std::string prompt;
  std::string negative_prompt;
  std::uint32_t steps{0};
  std::uint32_t width{0};
  std::uint32_t height{0};
  std::int64_t seed{0};  // negative: the engine picks one and reports it
  double cfg{0.0};
  double denoising_strength{0.0};
  std::uint32_t frames{0};  // 0 = the family's shortest clip
  std::string format;
  bool teacache{false};
  std::optional<PayloadRef> image_start;
  std::optional<PayloadRef> image_end;
  std::vector<PayloadRef> guide_frames;
  std::string guide_mode;
  std::optional<PayloadRef> mask;
  std::optional<PayloadRef> base_image;
  std::string prompt_enhancer;
  bool rgba{false};
  // 1.1 / 1.2 hybrid pre-stage fields. All PayloadRef fields (including image_start and fields 21..32)
  // are wire-optional: hybrid routes require staged tensors until native text/vision/VAE pipelines land,
  // whereas native routes and standalone `zethus-core generate` run from raw prompt and image PayloadRefs.
  std::optional<PayloadRef> text_hidden_states;
  std::optional<PayloadRef> negative_text_hidden_states;
  std::string camera_motion;  // the Studio's motion preset id; empty = none
  std::vector<LoraSpec> loras;
  std::optional<PayloadRef> text_token_tags;       // I32 [1, text tokens], aligned to text_hidden_states
  std::optional<PayloadRef> initial_video_noise;   // F32 [1, 24, latent_t, latent_h, latent_w]
  std::optional<PayloadRef> initial_audio_noise;   // F32 [1, 32, 2, audio_t]
  std::string attention_mode;                      // "auto" | "veda" | "flash" | "sdpa"; empty = the family's default
  float attention_sparsity{0.0F};                  // 0 = the trained schedule; a fraction overrides its start (diagnostic)
  std::optional<PayloadRef> first_frame_latent;    // F32 {latent, cond_noise} [1, 24, 1, latent_h, latent_w]: image_start
  std::optional<PayloadRef> end_frame_latent;      // likewise: image_end
  std::vector<PayloadRef> image_refs;              // Z-831: FastH3 multi-reference image conditioning (up to 9 reference images)

  // 1.4: the core's own text stage. The gateway tokenises the prompt (backend/app/engine/gemma_tokens.py) and sends <bos> and the prompt's
  // token ids, inline int32 little endian, 1 to 1024 of them; the core runs the text encoder on those rows and nothing is staged.
  std::optional<PayloadRef> text_token_ids;
  // 1.7: the negative prompt's token ids (same inline int32 form), for routes with a CFG leg
  // (dit2d stills): the core encodes them through the same text stage (grounding included)
  // and combines guide_scale * (cond - uncond) + uncond per step. Absent = no CFG leg.
  std::optional<PayloadRef> negative_token_ids;
  // 1.5: the core decodes the clip itself (H3 families, capability decode.h3). The video VAE and the audio VAE run on the job's context once the denoise is
  // done, and the receipt names the two files they wrote (output_video_frames, output_audio_wave); the latents stay in place for the receipt. False: the core's
  // product is the latents alone, which the gateway's post-stage decodes and muxes.
  bool decode_outputs{false};
  // 1.6: the core's own picture stage (H3 families, capability pictures.h3). The first and the last picture of the clip as 8-bit RGB, [height][width][3] bytes, rows
  // from the top, at the job's size (the gateway has done the EXIF turn and `image.resize((width, height))`); a path to a raw file, or inline. A job with either
  // sends text_token_ids with one <|image_pad|> placeholder per picture between the vision markers and stages no text, noise or keyframe file: the core draws the
  // tape from the job's seed (which must be given), encodes the pictures and runs its text encoder over the prompt with them. image_start and image_end may ride
  // along as the user's originals; with these fields they are a record and are not read.
  std::optional<PayloadRef> first_picture_rgb;
  std::optional<PayloadRef> last_picture_rgb;
  // 1.7: the LTX core's own picture stage (capability ltx.picture_encode). The start and the end picture as the path of a safetensors file of prepared float32 pixels, "stage_1"
  // [1, H/2, W/2, 3] and "stage_2" [1, H, W, 3], channels last, values in [-1, 1] (ltx25::read_staged_pixels); the core encodes them with its own video
  // VAE encoder (ltx25::encode_job_pictures). A picture is pixels or a staged latent (first_frame_latent, end_frame_latent), never both.
  std::optional<PayloadRef> first_frame_pixels;
  std::optional<PayloadRef> end_frame_pixels;
};

struct CancelCmd {
  std::string job_id;
  std::string reason;
};

struct SettingsCmd {
  std::uint32_t memory_profile{0};  // 0 = not given
  std::string attention;            // empty = not given
  // The device memory, in MB, the next job's transformer may spend on keeping the first blocks' weights resident between its passes (the
  // resident block bank, Z-188): fewer blocks cross the link in every pass. 0 = not given, which is no bank. Like the others, it applies to the next
  // job start only; the sender repeats it for every job.
  std::uint32_t resident_budget_mb{0};
};

struct ShutdownCmd {
  bool graceful{false};
};

struct PingCmd {
  std::uint64_t nonce{0};
};

struct UpscaleSpec {
  std::string mode;
  std::string input_path;
  std::optional<PayloadRef> input;
  double fps{0.0};
  std::string format;
  double scale{0.0};
};

struct EnhancePromptSpec {
  std::string prompt;
  std::string mode;
  std::optional<PayloadRef> image;
  std::int64_t seed{0};
  std::string family;
  std::string generation_kind;
  // The reasoning allowance the request names (handoff Section 5): absent, the family's own is used; 0, none. A gateway sends it
  // only to a core that advertises the capability `prompt.enhancer.thinking`, which carries the most this core takes.
  std::optional<std::int64_t> thinking_tokens;
};

// A command of the protocol that this core does not implement (benchmark). Only
// its identity is kept: the core refuses it by name instead of guessing at a body it will not act on.
struct UnimplementedCommand {
  std::uint32_t field{0};
};

struct Command {
  // monostate: the Command message carried no body at all.
  std::variant<std::monostate, GenerateSpec, CancelCmd, SettingsCmd, UpscaleSpec, EnhancePromptSpec, ShutdownCmd, PingCmd,
               UnimplementedCommand>
      body;
};

// "generate", "cancel", "settings", "upscale", "enhance_prompt", "benchmark", "shutdown", "ping"; "unknown".
const char* command_name(std::uint32_t field) noexcept;

std::vector<std::uint8_t> encode_command(const Command& message);
Result<Command> decode_command(std::span<const std::uint8_t> bytes);

// ----------------------------------------------------------------------------------------------- events

struct StepProgress {
  std::uint32_t step{0};
  std::uint32_t total_steps{0};
  std::optional<double> step_time_s;
  std::optional<double> eta_seconds;
  std::optional<double> tflops_sustained;
  std::optional<double> vram_dedicated_mb;
  std::optional<double> vram_shared_mb;  // the spill reading the guard judges; set only when it was measured
  std::string status;
  std::string phase;
  std::uint32_t pass_no{0};
};

struct VramSample {
  std::optional<double> vram_dedicated_mb;
  std::optional<double> vram_shared_mb;
  std::optional<double> vram_shared_process_mb;
  std::optional<double> vram_shared_system_mb;
  std::optional<double> vram_pinned_registered_mb;
  std::optional<double> vram_pinned_allocator_mb;
  std::optional<double> vram_shared_allowance_mb;
};

struct LatentFrame {
  std::uint32_t step{0};
  std::uint32_t frame_idx{0};
  PayloadRef payload;
};

// The lifecycle events (job_started, job_completed, job_failed, job_cancelled, job_rejected, job_released,
// cancel_ack, worker_stopped, settings_queued, ...): `status` is the event name and `result_json` holds the
// event's other fields as compact JSON, so the gateway sees the same event it would from the Python worker.
struct JobOutcome {
  std::string status;
  std::string result_json;
  std::string error;
  double cancel_latency_ms{0.0};
  double flag_set_ms{0.0};
  double wall_s{0.0};
  // 1.2: the H3 core's two final latents as staged files for the gateway's post-stage (video F32 [1, 24, latent_t, latent_h,
  // latent_w], audio F32 [1, 32, 2, audio_t]). Unset on every other outcome and on a completion that produced neither.
  std::optional<PayloadRef> output_video_latent;
  std::optional<PayloadRef> output_audio_latent;
};

// Every other event (pong, ...): the event's fields, minus name/job_id/ts, as compact JSON.
struct GenericEvent {
  std::string json;
};

struct Event {
  std::string name;
  std::string job_id;
  std::uint64_t ts_unix_ns{0};
  std::string mode;    // the execution mode that produced it: "native" | "legacy"
  std::string reason;  // route or failure reason, where there is one
  std::variant<std::monostate, StepProgress, VramSample, LatentFrame, JobOutcome, GenericEvent> body;
};

std::vector<std::uint8_t> encode_event(const Event& message);
Result<Event> decode_event(std::span<const std::uint8_t> bytes);

}  // namespace zethus::ipc
