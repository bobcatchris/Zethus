// zethus-h3-vae-decode: the MiniMax H3 video VAE's decode on the core as a command. A staged video latent in (the safetensors file the core leaves at the end of
// an H3 job), the clip's frames out as raw 8-bit RGB (every frame height x width x 3 bytes, one after the other), and a JSON report of what ran and how long it
// took. The decode is zethus::h3::vae::VideoVaeDecoder, so the command is the library's behaviour behind a file interface, not a second implementation.
//
//   zethus-h3-vae-decode --vae FILE --latent FILE --out FILE [--report FILE] [--frames N] [--backend NAME] [--device N] [--plugin-dir DIR]
//                        [--linear w8a16|w8a8] [--attention auto|dense|flash] [--act bf16|f32] [--tensor NAME]
//
// Why a command: the gateway's H3 job ends in the worker, which decodes the video (and the audio) with the engine's torch VAEs. A hybrid job that opts in (the
// worker's ZETHUS_NATIVE_VAE=1) runs this program instead of the video half of that, without a change to the core's protocol. It is a way to measure and judge
// the native decode inside the real job; it is not a route, and nothing here is a qualification claim.
//
// Exit status: 0 success, 1 the decode failed, 2 the command line is wrong. The output file is written under a `.part` name and renamed when every frame is in
// it, so a failed or killed decode leaves no file that could be read as a clip. A backend that runs on an accelerator is refused unless the GPU lease is held
// (ZETHUS_GPU_LEASE_HELD=1, the same gate as `zethus-core serve`).
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <iosfwd>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "zethus/core/h3_video_vae_decoder.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::h3::vae::cli {

inline constexpr int kExitOk = 0;
inline constexpr int kExitFailure = 1;
inline constexpr int kExitUsage = 2;

struct Options {
  std::filesystem::path vae;         // the decoder's checkpoint (video_vae.safetensors)
  std::filesystem::path latent;      // the staged video latent, [1, 24, T, H, W] (or [24, T, H, W]) in float32, bfloat16 or float16
  std::filesystem::path out;         // the frames, raw RGB24
  std::filesystem::path report;      // the JSON report (none when empty)
  std::filesystem::path plugin_dir;  // where the backend plugins are (empty: beside this program)
  std::string backend{"cuda"};
  std::int32_t device{0};
  std::string tensor;                // the latent's tensor name (empty: video_latent, latent or video; else the file's only tensor)
  std::optional<std::uint32_t> frames;  // keep the first N frames (the decode yields four per latent frame and the job asked for fewer)
  DType activation{DType::BF16};
  std::optional<DecoderOptions::Linear> linear;           // empty: the decoder's default (W8A16)
  std::optional<DecoderOptions::AttentionMode> attention;  // empty: Auto
};

// The command line without the program name. `--help` is not an Options: run() prints the usage for it. InvalidArgument names the argument at fault.
Result<Options> parse_args(const std::vector<std::string>& args);

// The latent as the decoder takes it: [frames][rows][cols][24] float32, the cells' channels last.
struct LatentGrid {
  std::uint32_t frames{0};
  std::uint32_t rows{0};
  std::uint32_t cols{0};
  std::vector<float> cells;
};

// Reads the video latent out of a staged file. `tensor` names it; empty takes the first of video_latent, latent and video the file carries, else its only
// tensor. The tensor is [1, 24, T, H, W] or [24, T, H, W] (channels first, as the denoiser leaves it) in float32, bfloat16 or float16; it comes back
// channel-last in float32. A value that is not finite is refused here, before a card is asked to decode it.
Result<LatentGrid> read_latent(const SafetensorsFile& file, std::string_view tensor = {});

// What a decode did, for the report.
struct Report {
  std::uint32_t latent_frames{0};
  std::uint32_t latent_rows{0};
  std::uint32_t latent_cols{0};
  std::uint32_t frames_decoded{0};  // what the decode produced (four per latent frame, less the encoder's padding)
  std::uint32_t frames_written{0};  // what is in the file (`--frames` cuts the tail)
  std::uint32_t height{0};
  std::uint32_t width{0};
  std::uint64_t bytes_written{0};
  std::string backend;
  VideoVaeDecoder::Effective effective;
  double read_ms{0.0};    // the two checkpoints opened and the latent read
  double create_ms{0.0};  // the context and the decoder made (the embedder and the head uploaded)
  double decode_ms{0.0};  // the decode call, the conversion and the file writes included
  double total_ms{0.0};
  DecodeTimings timings;
};

// The whole job on a context that already exists (a test hands it the mock plugin's, a program its own after the lease check). `dims` are the decoder's: the
// real checkpoint's are the defaults. Nothing is left at options.out when it fails. `cancel` (null: nothing to ask) is asked between the units of the decode
// (VideoVaeDecoder::decode): a yes ends it with Errc::Cancelled and leaves no file.
Result<Report> decode_with(host::Context& context, const Options& options, const VaeDims& dims = {}, const std::function<bool()>* cancel = nullptr);

// Loads options.backend from options.plugin_dir (default: beside this program), refuses a device backend without the lease, makes a context, and decodes.
Result<Report> decode_file(const Options& options, const VaeDims& dims = {});

// The report as JSON.
std::string report_json(const Report& report, const Options& options);

// args excludes the program name and is UTF-8.
int run(const std::vector<std::string>& args, std::ostream& out, std::ostream& err);

}  // namespace zethus::h3::vae::cli
